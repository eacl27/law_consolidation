from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mv_law.repro.local_runtime import (
    LOCAL_API_KEY_ENV,
    LOCAL_ENDPOINTS_FILE_ENV,
    LocalEndpointRuntimeError,
    acquire_local_credential,
    build_local_runner,
    is_local_profile,
    load_local_endpoints,
    load_local_runtime_profile,
    load_matching_local_lock,
    run_local_doctor,
    verify_and_write_local_lock,
    verify_current_local_endpoints,
)

CONFIG_DIR = Path(__file__).parents[1] / "configs"
PROFILES = CONFIG_DIR / "local_endpoint.yaml"
PROFILE = "local_qwen36_fp8_shipped_caps"
MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
# The addresses are built at run time so that no private-looking address
# stands in a tracked file.
HOST_A = "endpoint-a.test"
HOST_B = "endpoint-b.test"


class _BytesResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, sort_keys=True).encode()

    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


def _endpoints_file(
    tmp_path: Path,
    *,
    hosts: tuple[str, ...] = (HOST_A, HOST_B),
    limits: tuple[int, ...] = (2, 4),
) -> dict[str, str]:
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "mv_law_local_endpoints_v1",
                "endpoints": [
                    {
                        "name": f"card-{index}",
                        "api_base": f"http://{host}/v1",
                        "max_parallel_requests": limit,
                        "runtime_condition": f"condition-{index}",
                    }
                    for index, (host, limit) in enumerate(
                        zip(hosts, limits, strict=True)
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    return {LOCAL_ENDPOINTS_FILE_ENV: str(path), LOCAL_API_KEY_ENV: "test-only-key"}


def _server(
    *,
    model: str = MODEL,
    max_model_len: int | None = 262144,
    versions: dict[str, str] | None = None,
    seen: list[tuple[str, str | None]] | None = None,
):
    def opener(request: Any, *, timeout: float) -> _BytesResponse:
        url = request.full_url
        if seen is not None:
            seen.append((url, request.get_header("Authorization")))
        if url.endswith("/v1/models"):
            entry: dict[str, Any] = {"id": model, "object": "model"}
            if max_model_len is not None:
                entry["max_model_len"] = max_model_len
            return _BytesResponse({"object": "list", "data": [entry]})
        if url.endswith("/version"):
            host = url.split("//", 1)[1].split("/", 1)[0]
            return _BytesResponse({"version": (versions or {}).get(host, "0.19.0")})
        raise AssertionError(f"unexpected request: {url}")

    return opener


def test_profile_kinds_are_told_apart() -> None:
    assert is_local_profile(profiles_path=PROFILES, profile_name=PROFILE)
    assert not is_local_profile(
        profiles_path=CONFIG_DIR / "deepinfra.yaml",
        profile_name="deepinfra_qwen_parallel_4",
    )


def test_credential_comes_from_the_environment_and_is_opaque() -> None:
    credential = acquire_local_credential(environ={LOCAL_API_KEY_ENV: "a-secret"})
    assert "a-secret" not in repr(credential)
    assert "a-secret" not in credential.model_dump_json()
    with pytest.raises(LocalEndpointRuntimeError, match=LOCAL_API_KEY_ENV):
        acquire_local_credential(environ={})


def test_endpoints_file_is_required_and_validated(tmp_path: Path) -> None:
    with pytest.raises(LocalEndpointRuntimeError, match=LOCAL_ENDPOINTS_FILE_ENV):
        load_local_endpoints(environ={})
    missing = {LOCAL_ENDPOINTS_FILE_ENV: str(tmp_path / "none.json")}
    with pytest.raises(LocalEndpointRuntimeError, match="not found"):
        load_local_endpoints(environ=missing)
    environ = _endpoints_file(tmp_path, hosts=(HOST_A, HOST_A), limits=(1, 1))
    with pytest.raises(LocalEndpointRuntimeError, match="invalid"):
        load_local_endpoints(environ=environ)


def test_profile_without_endpoints_keeps_its_placeholder() -> None:
    profile = load_local_runtime_profile(profiles_path=PROFILES, profile_name=PROFILE)
    assert [deployment.name for deployment in profile.deployments] == ["placeholder"]
    assert profile.deployments[0].api_base.endswith(".invalid/v1")


def test_profile_with_endpoints_takes_their_capacity(tmp_path: Path) -> None:
    endpoints = load_local_endpoints(environ=_endpoints_file(tmp_path))
    profile = load_local_runtime_profile(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        endpoints=endpoints,
    )
    assert [deployment.name for deployment in profile.deployments] == [
        "card-0",
        "card-1",
    ]
    assert [d.max_parallel_requests for d in profile.deployments] == [2, 4]
    assert profile.max_parallel_requests == 6
    capped = load_local_runtime_profile(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        endpoints=endpoints,
        max_parallel_requests=3,
    )
    assert capped.max_parallel_requests == 3


def test_hosted_profile_is_refused() -> None:
    with pytest.raises(LocalEndpointRuntimeError, match="not a self-hosted"):
        load_local_runtime_profile(
            profiles_path=CONFIG_DIR / "deepinfra.yaml",
            profile_name="deepinfra_qwen_parallel_4",
        )


def test_lock_round_trip_holds_no_address_and_no_key(tmp_path: Path) -> None:
    environ = _endpoints_file(tmp_path)
    credential = acquire_local_credential(environ=environ)
    seen: list[tuple[str, str | None]] = []
    lock_path = tmp_path / "locks" / "qwen36.json"
    lock = verify_and_write_local_lock(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        credential=credential,
        lock_path=lock_path,
        environ=environ,
        urlopen=_server(seen=seen),
    )
    assert lock.model == MODEL and lock.request_model == MODEL
    assert lock.server_version == "0.19.0"
    assert lock.served_max_model_len == 262144
    assert lock.endpoint_count_at_lock == 2
    assert lock.runtime_conditions_at_lock == ("condition-0", "condition-1")
    assert lock.revision_evidence == "declared_in_profile_not_verified_by_server"
    assert {auth for _url, auth in seen} == {"Bearer test-only-key"}
    assert len(seen) == 4
    written = lock_path.read_text(encoding="utf-8")
    assert HOST_A not in written and HOST_B not in written
    assert "test-only-key" not in written
    loaded = load_matching_local_lock(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        lock_path=lock_path,
    )
    assert loaded == lock


@pytest.mark.parametrize(
    ("server", "message"),
    [
        (_server(model="another/model"), "does not serve"),
        (_server(max_model_len=32768), "below the profile's context window"),
        (_server(versions={HOST_B: "0.20.0"}), "different server versions"),
    ],
)
def test_lock_refuses_endpoints_that_do_not_fit_the_profile(
    tmp_path: Path,
    server: Any,
    message: str,
) -> None:
    environ = _endpoints_file(tmp_path)
    with pytest.raises(LocalEndpointRuntimeError, match=message):
        verify_and_write_local_lock(
            profiles_path=PROFILES,
            profile_name=PROFILE,
            credential=acquire_local_credential(environ=environ),
            lock_path=tmp_path / "lock.json",
            environ=environ,
            urlopen=server,
        )
    assert not (tmp_path / "lock.json").exists()


def test_unreachable_endpoint_is_named_without_its_address(tmp_path: Path) -> None:
    environ = _endpoints_file(tmp_path)

    def refuse(_request: Any, *, timeout: float) -> Any:
        raise OSError("connection refused")

    with pytest.raises(LocalEndpointRuntimeError) as caught:
        verify_and_write_local_lock(
            profiles_path=PROFILES,
            profile_name=PROFILE,
            credential=acquire_local_credential(environ=environ),
            lock_path=tmp_path / "lock.json",
            environ=environ,
            urlopen=refuse,
        )
    assert "card-0" in str(caught.value)
    assert HOST_A not in str(caught.value)


def test_matching_lock_rejects_another_revision(tmp_path: Path) -> None:
    environ = _endpoints_file(tmp_path)
    lock_path = tmp_path / "lock.json"
    verify_and_write_local_lock(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        credential=acquire_local_credential(environ=environ),
        lock_path=lock_path,
        environ=environ,
        urlopen=_server(),
    )
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["revision"] = "0" * 40
    lock_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LocalEndpointRuntimeError, match="does not match"):
        load_matching_local_lock(
            profiles_path=PROFILES,
            profile_name=PROFILE,
            lock_path=lock_path,
        )


def test_resume_accepts_another_endpoint_set_but_not_another_server_version(
    tmp_path: Path,
) -> None:
    environ = _endpoints_file(tmp_path)
    credential = acquire_local_credential(environ=environ)
    lock_path = tmp_path / "lock.json"
    lock = verify_and_write_local_lock(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        credential=credential,
        lock_path=lock_path,
        environ=environ,
        urlopen=_server(),
    )
    before = lock_path.read_bytes()

    one_card = tmp_path / "later"
    one_card.mkdir()
    later_environ = _endpoints_file(one_card, hosts=(HOST_B,), limits=(4,))
    log = tmp_path / "application" / "endpoint_observations.jsonl"
    observed = verify_current_local_endpoints(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        credential=credential,
        lock=lock,
        observation_log=log,
        environ=later_environ,
        urlopen=_server(),
    )
    assert observed["endpoint_count"] == 1
    assert lock_path.read_bytes() == before
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["endpoints"] == [
        {
            "name": "card-0",
            "max_parallel_requests": 4,
            "routing_weight": 1,
            "runtime_condition": "condition-0",
        }
    ]
    assert HOST_B not in log.read_text(encoding="utf-8")

    with pytest.raises(LocalEndpointRuntimeError, match="locked to '0.19.0'"):
        verify_current_local_endpoints(
            profiles_path=PROFILES,
            profile_name=PROFILE,
            credential=credential,
            lock=lock,
            observation_log=log,
            environ=later_environ,
            urlopen=_server(versions={HOST_B: "0.21.0"}),
        )
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_runner_calls_a_declared_endpoint_with_the_isolated_key(
    tmp_path: Path,
) -> None:
    environ = _endpoints_file(tmp_path, hosts=(HOST_A,), limits=(2,))
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {
            "model": MODEL,
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"status":"ok"}'}}
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    report = asyncio.run(
        run_local_doctor(
            profiles_path=PROFILES,
            profile_name=PROFILE,
            credential=acquire_local_credential(environ=environ),
            environ=environ,
            completion_callable=completion,
        )
    )
    assert report["endpoints"] == [
        {"endpoint": "card-0", "strict_schema_validated": True}
    ]
    assert len(calls) == 1
    assert calls[0]["base_url"] == f"http://{HOST_A}/v1"
    assert calls[0]["api_key"] == "test-only-key"
    assert calls[0]["max_tokens"] == 64
    assert calls[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}

    runner = build_local_runner(
        profiles_path=PROFILES,
        profile_name=PROFILE,
        credential=acquire_local_credential(environ=environ),
        environ=environ,
        completion_callable=completion,
    )
    assert runner.profile.max_parallel_requests == 2
    assert [d.name for d in runner.profile.deployments] == ["card-0"]
