from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mv_law.llm import (
    LLMProviderCallError,
    ProviderStructuredLLM,
    load_provider_profile,
)
from mv_law.repro.journal import JournalingStructuredLLM
from mv_law.repro.provider_runtime import (
    DeepInfraDoctorResponse,
    DeepInfraRuntimeError,
    acquire_deepinfra_credential,
    build_deepinfra_runner,
    build_deepinfra_telemetry_finalizer,
    load_deepinfra_runtime_profile,
    load_matching_deepinfra_lock,
    run_paid_deepinfra_doctor,
    verify_and_write_deepinfra_lock,
    verify_current_deepinfra_pin,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "deepinfra.yaml"
PROFILE = "deepinfra_qwen_parallel_4"


class _BytesResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, sort_keys=True).encode()

    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


def _metadata_opener(spec: Any, seen_auth: list[str | None]):
    metadata = {
        "model_name": spec.model,
        "version": spec.version,
        "max_tokens": spec.context_window,
        "max_output_tokens": spec.max_output_tokens,
        "quantization": spec.quantization,
        "deprecated": None,
        "replaced_by": None,
        "tags": list(spec.required_tags),
    }
    versions = [{"model_name": spec.model, "version": spec.version}]
    schema = {
        "fields_in": [
            {"name": name} for name in spec.required_openai_input_fields
        ]
    }

    def opener(request: Any, *, timeout: float) -> _BytesResponse:
        assert timeout == 5
        seen_auth.append(request.get_header("Authorization"))
        if request.full_url.endswith("/versions"):
            return _BytesResponse(versions)
        if request.full_url.endswith("/schema/openai-chat-completions"):
            return _BytesResponse(schema)
        return _BytesResponse(metadata)

    return opener


def test_noninteractive_environment_credential_is_opaque() -> None:
    secret = "environment-secret"

    def must_not_prompt(_message: str) -> str:
        raise AssertionError("non-interactive acquisition must not prompt")

    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": secret},
        interactive=False,
        hidden_prompt=must_not_prompt,
    )

    assert credential.source == "environment"
    assert secret not in repr(credential)
    assert secret not in credential.model_dump_json()
    assert credential.model_dump() == {
        "env_name": "DEEPINFRA_TOKEN",
        "source": "environment",
    }


def test_interactive_hidden_prompt_precedes_environment_fallback() -> None:
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "fallback-secret"},
        interactive=True,
        hidden_prompt=lambda message: (
            "prompt-secret" if "input hidden" in message else ""
        ),
    )
    assert credential.source == "hidden_prompt"
    assert credential.secret.get_secret_value() == "prompt-secret"

    fallback = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "fallback-secret"},
        interactive=True,
        hidden_prompt=lambda _message: "",
    )
    assert fallback.source == "environment"
    assert fallback.secret.get_secret_value() == "fallback-secret"


def test_missing_noninteractive_credential_fails_with_safe_guidance() -> None:
    with pytest.raises(DeepInfraRuntimeError, match="DEEPINFRA_TOKEN") as caught:
        acquire_deepinfra_credential(environ={}, interactive=False)
    assert "secret" not in str(caught.value).lower()


def test_runner_uses_only_isolated_credential_environment() -> None:
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "runner-secret", "UNRELATED": "do-not-copy"},
        interactive=False,
    )
    runner = build_deepinfra_runner(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        credential=credential,
        max_parallel_requests=3,
        completion_callable=lambda **_kwargs: None,  # type: ignore[arg-type]
    )

    assert runner.profile.name == PROFILE
    assert runner.profile.max_parallel_requests == 3
    assert runner._call_semaphore._value == 3  # noqa: SLF001
    assert runner._environ == {  # noqa: SLF001 - isolation contract test
        "DEEPINFRA_TOKEN": "runner-secret"
    }

    with pytest.raises(ValueError, match="positive integer"):
        build_deepinfra_runner(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            credential=credential,
            max_parallel_requests=0,
        )


def test_mixed_model_telemetry_sidecars_are_alias_specific(tmp_path: Path) -> None:
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "runner-secret"}, interactive=False
    )
    runners = [
        build_deepinfra_runner(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            credential=credential,
            telemetry_path=tmp_path / f"{alias}.jsonl",
        )
        for alias in ("model-a", "model-b")
    ]
    try:
        for runner in runners:
            runner.flush_token_usage_summary(run_status="test")
    finally:
        for runner in runners:
            runner.close_telemetry_writer()

    assert {path.name for path in tmp_path.iterdir()} == {
        "model-a.health.json",
        "model-a.jsonl",
        "model-a.token_usage.json",
        "model-b.health.json",
        "model-b.jsonl",
        "model-b.token_usage.json",
    }
    for alias in ("model-a", "model-b"):
        health = json.loads(
            (tmp_path / f"{alias}.health.json").read_text(encoding="utf-8")
        )
        assert health["status"] == "closed"


def test_offline_telemetry_finalizer_rejects_malformed_crash_state(
    tmp_path: Path,
) -> None:
    telemetry = tmp_path / "qwen.jsonl"
    telemetry.write_text("{malformed-json", encoding="utf-8")

    with pytest.raises(DeepInfraRuntimeError, match="telemetry is invalid"):
        build_deepinfra_telemetry_finalizer(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            telemetry_path=telemetry,
            journal_dir=tmp_path / "responses" / "qwen",
            telemetry_session_id="a" * 64,
            routing_identity="qwen",
            require_journal_outcomes=False,
        )


def test_offline_telemetry_finalizer_reconstructs_complete_sidecars(
    tmp_path: Path,
) -> None:
    telemetry = tmp_path / "qwen.jsonl"
    telemetry.touch()
    runner = build_deepinfra_telemetry_finalizer(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        telemetry_path=telemetry,
        journal_dir=tmp_path / "responses" / "qwen",
        telemetry_session_id="b" * 64,
        routing_identity="qwen",
        require_journal_outcomes=False,
    )

    summary = runner.flush_token_usage_summary(run_status="complete")
    runner.close_telemetry_writer()

    assert summary is not None
    assert summary["run_status"] == "complete"
    persisted_summary = json.loads(
        (tmp_path / "qwen.token_usage.json").read_text(encoding="utf-8")
    )
    persisted_health = json.loads(
        (tmp_path / "qwen.health.json").read_text(encoding="utf-8")
    )
    assert persisted_summary["source"]["row_count"] == 0
    assert persisted_health["status"] == "closed"


def test_offline_finalizer_rejects_telemetry_missing_a_journaled_outcome(
    tmp_path: Path,
) -> None:
    class JournalOnlyRunner:
        async def run_structured_messages(self, **_kwargs):
            return DeepInfraDoctorResponse(status="ok")

    contract_sha256 = "c" * 64
    journal_dir = tmp_path / "responses" / "qwen"
    journal = JournalingStructuredLLM(
        runner=JournalOnlyRunner(),
        journal_dir=journal_dir,
        contract_sha256=contract_sha256,
        model_alias="qwen",
    )
    asyncio.run(
        journal.run_structured_messages(
            role="step",
            prompt_name="fixture",
            prompt_version="v1",
            messages=[{"role": "user", "content": "fixture"}],
            output_type=DeepInfraDoctorResponse,
            logical_request_id="window:unit:plan",
        )
    )
    telemetry = tmp_path / "qwen.jsonl"
    telemetry.touch()

    with pytest.raises(DeepInfraRuntimeError, match="does not cover"):
        build_deepinfra_telemetry_finalizer(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            telemetry_path=telemetry,
            journal_dir=journal_dir,
            telemetry_session_id=contract_sha256,
            routing_identity="qwen",
            require_journal_outcomes=True,
        )


def test_offline_finalizer_rejects_journal_missing_a_terminal_outcome(
    tmp_path: Path,
) -> None:
    async def completion(**_kwargs: Any) -> dict[str, Any]:
        return {
            "model": "Qwen/Qwen3.6-35B-A3B",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"status":"ok"}'},
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        }

    contract_sha256 = "d" * 64
    telemetry = tmp_path / "qwen.jsonl"
    profile = load_provider_profile(PROFILE, path=CONFIG_PATH, environ={})
    runner = ProviderStructuredLLM(
        profile=profile.model_copy(update={"streaming_progress": None}),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "test-only"},
        telemetry_path=telemetry,
        telemetry_session_id=contract_sha256,
        routing_identity="qwen",
    )
    journal_dir = tmp_path / "responses" / "qwen"
    journal = JournalingStructuredLLM(
        runner=runner,
        journal_dir=journal_dir,
        contract_sha256=contract_sha256,
        model_alias="qwen",
    )

    async def make_two_calls() -> None:
        for index in (1, 2):
            await journal.run_structured_messages(
                role="step",
                step_name="step1_plan",
                prompt_name="fixture",
                prompt_version="v1",
                messages=[{"role": "user", "content": f"fixture {index}"}],
                output_type=DeepInfraDoctorResponse,
                logical_request_id=f"window:unit:plan:{index}",
            )

    try:
        asyncio.run(make_two_calls())
    finally:
        runner.close_telemetry_writer()
    journal_entries = sorted(journal_dir.rglob("*.json"))
    assert len(journal_entries) == 2
    journal_entries[0].unlink()

    with pytest.raises(DeepInfraRuntimeError, match="journal does not cover"):
        build_deepinfra_telemetry_finalizer(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            telemetry_path=telemetry,
            journal_dir=journal_dir,
            telemetry_session_id=contract_sha256,
            routing_identity="qwen",
            require_journal_outcomes=True,
        )


def test_live_metadata_lock_round_trip_is_exact_and_secret_free(
    tmp_path: Path,
) -> None:
    profile = load_deepinfra_runtime_profile(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
    )
    assert profile.deepinfra_model_spec is not None
    secret = "lock-secret"
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": secret}, interactive=False
    )
    seen_auth: list[str | None] = []
    lock_path = tmp_path / "provider-lock.json"

    written = verify_and_write_deepinfra_lock(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        credential=credential,
        lock_path=lock_path,
        timeout_seconds=5,
        urlopen=_metadata_opener(profile.deepinfra_model_spec, seen_auth),
    )
    loaded = load_matching_deepinfra_lock(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        lock_path=lock_path,
    )

    assert written == loaded
    assert seen_auth == [f"Bearer {secret}"] * 3
    assert secret not in lock_path.read_text(encoding="utf-8")


def test_matching_lock_rejects_a_different_version(tmp_path: Path) -> None:
    profile = load_deepinfra_runtime_profile(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
    )
    assert profile.deepinfra_model_spec is not None
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "secret"}, interactive=False
    )
    lock_path = tmp_path / "provider-lock.json"
    lock = verify_and_write_deepinfra_lock(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        credential=credential,
        lock_path=lock_path,
        timeout_seconds=5,
        urlopen=_metadata_opener(profile.deepinfra_model_spec, []),
    )
    lock_path.write_text(
        lock.model_copy(update={"version": "different"}).model_dump_json(indent=2)
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DeepInfraRuntimeError, match="does not match"):
        load_matching_deepinfra_lock(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            lock_path=lock_path,
        )


def test_unfinished_resume_revalidates_current_exact_pin_without_rewriting_lock(
    tmp_path: Path,
) -> None:
    profile = load_deepinfra_runtime_profile(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
    )
    assert profile.deepinfra_model_spec is not None
    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "resume-secret"}, interactive=False
    )
    seen_auth: list[str | None] = []

    observed = verify_current_deepinfra_pin(
        profiles_path=CONFIG_PATH,
        profile_name=PROFILE,
        credential=credential,
        timeout_seconds=5,
        urlopen=_metadata_opener(profile.deepinfra_model_spec, seen_auth),
    )

    assert observed.request_model == profile.deepinfra_model_spec.request_model
    assert seen_auth == ["Bearer resume-secret"] * 3
    assert not list(tmp_path.iterdir())


def test_paid_doctor_uses_one_64_token_strict_schema_call() -> None:
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {
            "model": "Qwen/Qwen3.6-35B-A3B",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"status":"ok"}'},
                }
            ],
            "usage": {
                "prompt_tokens": 30,
                "completion_tokens": 5,
                "total_tokens": 35,
            },
        }

    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "doctor-secret"}, interactive=False
    )
    report = asyncio.run(
        run_paid_deepinfra_doctor(
            profiles_path=CONFIG_PATH,
            profile_name=PROFILE,
            credential=credential,
            completion_callable=completion,
        )
    )

    assert report.strict_schema_validated is True
    assert report.requested_output_tokens == 64
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 64
    assert calls[0]["response_format"] is DeepInfraDoctorResponse
    assert calls[0]["num_retries"] == 0
    assert calls[0]["api_key"] == "doctor-secret"
    assert "stream" not in calls[0]


def test_paid_doctor_does_not_retry_a_provider_failure() -> None:
    class ServerError(Exception):
        status_code = 503

    calls = 0

    async def completion(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise ServerError("unavailable")

    credential = acquire_deepinfra_credential(
        environ={"DEEPINFRA_TOKEN": "doctor-secret"}, interactive=False
    )
    with pytest.raises(LLMProviderCallError):
        asyncio.run(
            run_paid_deepinfra_doctor(
                profiles_path=CONFIG_PATH,
                profile_name=PROFILE,
                credential=credential,
                completion_callable=completion,
            )
        )
    assert calls == 1
