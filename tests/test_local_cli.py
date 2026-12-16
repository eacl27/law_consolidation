"""The self-hosted route and the window subset through the real command line."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import mv_law.repro.cli as cli
from mv_law.repro.checkpoint import verify_application_seal
from mv_law.repro.io import load_model
from mv_law.repro.local_runtime import LOCAL_API_KEY_ENV, LOCAL_ENDPOINTS_FILE_ENV
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import canonical_window_key, load_assignment_manifest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPOSITORY_ROOT / "configs" / "local.toml"
MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
HOST = "endpoint-a.test"


class _JsonResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, sort_keys=True).encode("utf-8")

    def __enter__(self) -> _JsonResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


class _EmptyPlanRunner:
    """Answer every planning request with an empty plan."""

    def __init__(self) -> None:
        self.calls = 0

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls += 1
        return kwargs["output_type"](ops=[])


def _smallest_windows(count: int) -> list[str]:
    manifest = load_model(
        REPOSITORY_ROOT / "data" / "application.json",
        BlindApplicationManifest,
    )
    ordered = sorted(
        manifest.windows,
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )
    return [canonical_window_key(window) for window in ordered[:count]]


@pytest.fixture
def offline_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One fake self-hosted endpoint and a model that plans nothing."""

    endpoints = tmp_path / "endpoints.json"
    endpoints.write_text(
        json.dumps(
            {
                "schema_version": "mv_law_local_endpoints_v1",
                "endpoints": [
                    {
                        "name": "card-0",
                        "api_base": f"http://{HOST}/v1",
                        "max_parallel_requests": 2,
                        "runtime_condition": "test-card",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(LOCAL_ENDPOINTS_FILE_ENV, str(endpoints))
    monkeypatch.setenv(LOCAL_API_KEY_ENV, "test-only-key")
    requests: list[str] = []

    def offline_urlopen(request: Any, *, timeout: float) -> _JsonResponse:
        del timeout
        requests.append(request.full_url)
        if request.full_url.endswith("/v1/models"):
            return _JsonResponse(
                {"data": [{"id": MODEL, "max_model_len": 262144}], "object": "list"}
            )
        if request.full_url.endswith("/version"):
            return _JsonResponse({"version": "0.19.0"})
        raise AssertionError(request.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", offline_urlopen)
    runner = _EmptyPlanRunner()
    monkeypatch.setattr(cli, "build_local_runner", lambda **_kwargs: runner)
    return {"runner": runner, "requests": requests}


def _subset_file(tmp_path: Path, name: str, keys: list[str]) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "mv_law_window_subset_v1",
                "name": name,
                "window_keys": keys,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.slow
def test_apply_runs_and_seals_exactly_the_named_windows_without_scoring(
    tmp_path: Path,
    offline_endpoint: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys = _smallest_windows(2)
    subset = _subset_file(tmp_path, "two-smallest", keys)
    output = tmp_path / "run"

    exit_code = cli.main(
        [
            "apply",
            "--config",
            str(CONFIG),
            "--output",
            str(output),
            "--windows-file",
            str(subset),
        ]
    )
    summary = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert summary["mode"] == "subset"
    assert summary["window_subset"] == "two-smallest"
    assert summary["scored"] is False
    application = output / "application"
    verify_application_seal(application)
    assignments = load_assignment_manifest(application / "window_assignments.json")
    assert sorted(item.window_key for item in assignments.assignments) == sorted(keys)
    assert not (output / "score").exists()
    assert not (output / "lag").exists()
    assert offline_endpoint["runner"].calls == sum(
        item.unit_count for item in assignments.assignments
    )

    lock = (application / "provider_locks" / "qwen36.json").read_text(
        encoding="utf-8"
    )
    observations = (application / "endpoint_observations.jsonl").read_text(
        encoding="utf-8"
    )
    assert json.loads(lock)["server_version"] == "0.19.0"
    assert len(observations.splitlines()) == 1
    for written in (lock, observations):
        assert HOST not in written and "test-only-key" not in written

    # A second call finds the seal and neither asks the endpoint nor the model.
    requests_before = len(offline_endpoint["requests"])
    calls_before = offline_endpoint["runner"].calls
    assert cli.main(
        [
            "apply",
            "--config",
            str(CONFIG),
            "--output",
            str(output),
            "--windows-file",
            str(subset),
        ]
    ) == 0
    capsys.readouterr()
    assert len(offline_endpoint["requests"]) == requests_before
    assert offline_endpoint["runner"].calls == calls_before

    # The sealed subset is scorable by the ordinary command.
    assert cli.main(["score", "--config", str(CONFIG), "--output", str(output)]) == 0
    score = json.loads(capsys.readouterr().out)
    assert score["window_count"] == 2


@pytest.mark.slow
def test_apply_refuses_another_subset_in_the_same_output_folder(
    tmp_path: Path,
    offline_endpoint: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    keys = _smallest_windows(2)
    output = tmp_path / "run"
    first = _subset_file(tmp_path, "first", keys[:1])
    second = _subset_file(tmp_path, "second", keys)
    arguments = ["apply", "--config", str(CONFIG), "--output", str(output)]

    assert cli.main([*arguments, "--windows-file", str(first)]) == 0
    capsys.readouterr()
    assert cli.main([*arguments, "--windows-file", str(second)]) == 2
    assert "window assignments differ" in capsys.readouterr().err


def test_apply_refuses_unknown_windows_and_an_unconfirmed_full_run(
    tmp_path: Path,
    offline_endpoint: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    unknown = _subset_file(tmp_path, "unknown", ["bgb-1900-01-01__1900-01-02"])
    arguments = ["apply", "--config", str(CONFIG), "--output", str(tmp_path / "run")]

    assert cli.main([*arguments, "--windows-file", str(unknown)]) == 2
    assert "does not hold" in capsys.readouterr().err
    assert cli.main(arguments) == 2
    assert "--confirm-full-run" in capsys.readouterr().err
    assert offline_endpoint["runner"].calls == 0
