from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

import mv_law.repro.checkpoint as checkpoint_module
from mv_law.llm import LLMStructuredResponseError
from mv_law.repro.checkpoint import (
    IncompleteApplicationRun,
    application_run_lock,
    run_checkpointed_application,
)
from mv_law.repro.config import load_reviewer_config
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.journal import JournalingStructuredLLM
from mv_law.repro.models import (
    BlindApplicationManifest,
    BlindApplicationWindow,
    BlindSourceUnit,
)
from mv_law.repro.routing import ModelRouteSpec, assign_windows

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str


class _FakeRunner:
    def __init__(self) -> None:
        self.calls = 0

    async def run_structured_messages(self, **kwargs):
        self.calls += 1
        return kwargs["output_type"](value="accepted")


def _retained_assignments(count: int = 1):
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    windows = sorted(
        manifest.windows,
        key=lambda item: (
            len(item.source_units),
            item.law,
            item.from_date,
            item.to_date,
        ),
    )[:count]
    assignments = assign_windows(
        windows=windows,
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=(
            ModelRouteSpec(
                alias="mock",
                profile="mock-profile",
                max_parallel_requests=1,
            ),
        ),
    )
    return manifest_path, assignments


def test_structured_response_journal_replays_without_a_second_call(
    tmp_path: Path,
) -> None:
    runner = _FakeRunner()
    first = JournalingStructuredLLM(
        runner=runner,
        journal_dir=tmp_path / "responses",
        contract_sha256="a" * 64,
        model_alias="qwen36",
    )
    kwargs = {
        "role": "step",
        "extractor_name": "fixture",
        "step_name": "step1_plan",
        "prompt_name": "fixture",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "bounded fixture"}],
        "output_type": _Answer,
        "logical_request_id": "window:unit:plan",
    }
    assert asyncio.run(first.run_structured_messages(**kwargs)).value == "accepted"
    assert runner.calls == 1

    replay_runner = _FakeRunner()
    replay = JournalingStructuredLLM(
        runner=replay_runner,
        journal_dir=tmp_path / "responses",
        contract_sha256="a" * 64,
        model_alias="qwen36",
    )
    assert asyncio.run(replay.run_structured_messages(**kwargs)).value == "accepted"
    assert replay_runner.calls == 0


def test_structured_response_journal_rejects_tampering(tmp_path: Path) -> None:
    runner = _FakeRunner()
    journal = JournalingStructuredLLM(
        runner=runner,
        journal_dir=tmp_path / "responses",
        contract_sha256="b" * 64,
        model_alias="qwen36",
    )
    kwargs = {
        "role": "step",
        "prompt_name": "fixture",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "bounded fixture"}],
        "output_type": _Answer,
        "logical_request_id": "window:unit:plan",
    }
    asyncio.run(journal.run_structured_messages(**kwargs))
    entry = next((tmp_path / "responses").rglob("*.json"))
    payload = json.loads(entry.read_text(encoding="utf-8"))
    payload["response"]["value"] = "changed"
    entry.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        asyncio.run(journal.run_structured_messages(**kwargs))


def test_terminal_structured_error_is_journaled_replayed_and_tamper_checked(
    tmp_path: Path,
) -> None:
    class ErrorRunner:
        def __init__(self) -> None:
            self.calls = 0

        async def run_structured_messages(self, **_kwargs):
            self.calls += 1
            raise LLMStructuredResponseError(
                "structured generation reached its configured total stage "
                "service-time limit"
            )

    kwargs = {
        "role": "step",
        "prompt_name": "fixture",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "bounded fixture"}],
        "output_type": _Answer,
        "logical_request_id": "window:unit:bounded-error",
    }
    first_runner = ErrorRunner()
    first = JournalingStructuredLLM(
        runner=first_runner,
        journal_dir=tmp_path / "responses",
        contract_sha256="d" * 64,
        model_alias="qwen36",
    )
    with pytest.raises(LLMStructuredResponseError, match="service-time limit"):
        asyncio.run(first.run_structured_messages(**kwargs))
    assert first_runner.calls == 1

    replay_runner = _FakeRunner()
    replay = JournalingStructuredLLM(
        runner=replay_runner,
        journal_dir=tmp_path / "responses",
        contract_sha256="d" * 64,
        model_alias="qwen36",
    )
    with pytest.raises(LLMStructuredResponseError, match="service-time limit"):
        asyncio.run(replay.run_structured_messages(**kwargs))
    assert replay_runner.calls == 0

    entry = next((tmp_path / "responses").rglob("*.json"))
    payload = json.loads(entry.read_text(encoding="utf-8"))
    payload["error"]["message"] = "changed"
    entry.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        asyncio.run(replay.run_structured_messages(**kwargs))


def test_application_cancellation_propagates_without_starting_next_window(
    tmp_path: Path,
) -> None:
    class BlockingRunner:
        def __init__(self) -> None:
            self.calls = 0
            self.started = asyncio.Event()

        async def run_structured_messages(self, **_kwargs):
            self.calls += 1
            self.started.set()
            await asyncio.Future()

    manifest_path, assignments = _retained_assignments(count=2)
    runner = BlockingRunner()
    output = tmp_path / "application"

    async def scenario() -> None:
        task = asyncio.create_task(
            run_checkpointed_application(
                manifest_path=manifest_path,
                output_dir=output,
                assignments=assignments,
                runners={"mock": runner},
                contract_sha256="e" * 64,
                input_closure_sha256="f" * 64,
                jobs=1,
                plan_path_concurrency=1,
            )
        )
        await asyncio.wait_for(runner.started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

    asyncio.run(scenario())
    assert runner.calls == 1
    assert not list((output / "failures").glob("*.json"))
    assert not list((output / ".staging").rglob("*"))


@pytest.mark.parametrize("worker_error", [asyncio.CancelledError, OSError])
def test_worker_exit_reaches_the_caller_and_cancels_siblings(
    worker_error, tmp_path: Path, monkeypatch
) -> None:
    windows = [
        BlindApplicationWindow(
            law="test",
            from_date=f"2020-01-0{i}",
            to_date=f"2020-01-0{i + 1}",
            earlier_snapshot=f"snapshots/test/2020-01-0{i}.xml",
            source_units=[],
        )
        for i in (1, 2, 3)
    ]
    (tmp_path / "snapshots" / "test").mkdir(parents=True)
    for window in windows:
        (tmp_path / window.earlier_snapshot).write_text("<test/>", encoding="utf-8")
    manifest = BlindApplicationManifest(
        schema_version="mv_law_blind_application_v1", windows=windows
    )
    manifest_path = tmp_path / "application.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    assignments = assign_windows(
        windows=windows,
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=(ModelRouteSpec(alias="mock", profile="mock"),),
    )

    async def check():
        started = []
        sibling_started = asyncio.Event()
        sibling_stopped = asyncio.Event()

        async def run_window(*, window, **kwargs):
            started.append(window.from_date)
            if window == windows[0]:
                await sibling_started.wait()
                if worker_error is asyncio.CancelledError:
                    raise asyncio.CancelledError()
                raise RuntimeError("fixture window failed")
            sibling_started.set()
            try:
                await asyncio.Future()
            finally:
                sibling_stopped.set()

        def fail_to_record(**kwargs):
            raise OSError("fixture failure record cannot be written")

        monkeypatch.setattr(checkpoint_module, "_run_one_window", run_window)
        monkeypatch.setattr(checkpoint_module, "_record_window_failure", fail_to_record)
        with pytest.raises(worker_error) as error:
            await asyncio.wait_for(
                run_checkpointed_application(
                    manifest_path=manifest_path,
                    output_dir=tmp_path / "output",
                    assignments=assignments,
                    runners={"mock": _FakeRunner()},
                    contract_sha256="e" * 64,
                    input_closure_sha256="f" * 64,
                    jobs=2,
                    plan_path_concurrency=1,
                ),
                timeout=2,
            )
        assert type(error.value) is worker_error  # TimeoutError subclasses OSError.
        assert started == [w.from_date for w in windows[:2]]
        assert sibling_stopped.is_set()

    asyncio.run(check())


def test_window_failure_omits_exception_text_and_discards_stale_staging(
    tmp_path: Path,
) -> None:
    sensitive_value = "reviewer-" + "secret-token"

    class FailingRunner:
        async def run_structured_messages(self, **_kwargs):
            raise RuntimeError(f"Authorization: Bearer {sensitive_value}")

    manifest_path, assignments = _retained_assignments()
    output = tmp_path / "application"
    orphan = output / ".staging" / "orphan" / "partial.json"
    orphan.parent.mkdir(parents=True)
    orphan.write_text("partial\n", encoding="utf-8")

    with pytest.raises(IncompleteApplicationRun):
        asyncio.run(
            run_checkpointed_application(
                manifest_path=manifest_path,
                output_dir=output,
                assignments=assignments,
                runners={"mock": FailingRunner()},
                contract_sha256="1" * 64,
                input_closure_sha256="2" * 64,
                jobs=1,
                plan_path_concurrency=1,
            )
        )

    failure_text = next((output / "failures").glob("*.json")).read_text(
        encoding="utf-8"
    )
    assert sensitive_value not in failure_text
    assert "traceback" not in failure_text
    assert '"message"' not in failure_text
    assert not orphan.exists()


def test_application_lock_discards_only_unsealed_temporary_state(
    tmp_path: Path,
) -> None:
    unsealed = tmp_path / "unsealed"
    temporary = unsealed / "responses" / "aa" / ".entry.json.crash.tmp"
    staging = unsealed / ".staging" / "orphan" / "partial.json"
    temporary.parent.mkdir(parents=True)
    temporary.write_text("partial\n", encoding="utf-8")
    staging.parent.mkdir(parents=True)
    staging.write_text("partial\n", encoding="utf-8")

    with application_run_lock(unsealed):
        assert not temporary.exists()
        assert not staging.exists()

    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "run_seal.json").write_text("{}\n", encoding="utf-8")
    sealed_staging = sealed / ".staging" / "rogue.json"
    sealed_staging.parent.mkdir()
    sealed_staging.write_text("must remain detectable\n", encoding="utf-8")

    with application_run_lock(sealed):
        assert sealed_staging.exists()


def test_window_retry_replays_terminal_outcome_without_another_provider_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetryRunner:
        def __init__(self) -> None:
            self.calls = {"terminal": 0, "transport": 0}

        async def run_structured_messages(self, **kwargs):
            logical_id = kwargs["logical_request_id"]
            self.calls[logical_id] += 1
            if logical_id == "terminal":
                raise LLMStructuredResponseError("bounded structured failure")
            raise RuntimeError("transient transport failure")

    async def fail_after_terminal_outcome(**kwargs) -> None:
        runner = kwargs["runner"]
        request = {
            "role": "step",
            "prompt_name": "fixture",
            "prompt_version": "v1",
            "messages": [{"role": "user", "content": "fixture"}],
            "output_type": _Answer,
        }
        with pytest.raises(
            LLMStructuredResponseError,
            match="bounded structured failure",
        ):
            await runner.run_structured_messages(
                **request,
                logical_request_id="terminal",
            )
        await runner.run_structured_messages(
            **request,
            logical_request_id="transport",
        )

    monkeypatch.setattr(
        checkpoint_module,
        "_run_one_window",
        fail_after_terminal_outcome,
    )
    manifest_path, assignments = _retained_assignments()
    runner = RetryRunner()
    arguments = {
        "manifest_path": manifest_path,
        "output_dir": tmp_path / "application",
        "assignments": assignments,
        "runners": {"mock": runner},
        "contract_sha256": "3" * 64,
        "input_closure_sha256": "4" * 64,
        "jobs": 1,
        "plan_path_concurrency": 1,
    }

    for _ in range(2):
        with pytest.raises(IncompleteApplicationRun):
            asyncio.run(run_checkpointed_application(**arguments))

    assert runner.calls == {"terminal": 1, "transport": 2}


def test_seal_failure_is_not_masked_by_second_telemetry_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SealFailure(RuntimeError):
        pass

    class FinalizationRunner:
        def __init__(self) -> None:
            self.statuses: list[str] = []
            self.close_calls = 0

        async def run_structured_messages(self, **_kwargs):
            raise AssertionError("the synthetic checkpoint must make no model call")

        def flush_token_usage_summary(self, *, run_status: str) -> None:
            self.statuses.append(run_status)

        def close_telemetry_writer(self) -> None:
            self.close_calls += 1
            if self.close_calls > 1:
                raise RuntimeError("writer already closed")

    async def complete_window(**_kwargs) -> None:
        return None

    def fail_seal(**_kwargs):
        raise SealFailure("injected seal write failure")

    monkeypatch.setattr(checkpoint_module, "_run_one_window", complete_window)
    monkeypatch.setattr(
        checkpoint_module,
        "_write_combined_reports",
        lambda **_kwargs: {},
    )
    monkeypatch.setattr(checkpoint_module, "_write_application_seal", fail_seal)
    manifest_path, assignments = _retained_assignments()
    runner = FinalizationRunner()

    with pytest.raises(SealFailure, match="injected seal write failure") as caught:
        asyncio.run(
            run_checkpointed_application(
                manifest_path=manifest_path,
                output_dir=tmp_path / "application",
                assignments=assignments,
                runners={"mock": runner},
                contract_sha256="5" * 64,
                input_closure_sha256="6" * 64,
                jobs=1,
                plan_path_concurrency=1,
            )
        )

    assert runner.statuses == ["complete", "incomplete"]
    assert runner.close_calls == 2
    assert caught.value.__notes__ == [
        "provider telemetry finalization also failed: RuntimeError"
    ]


def test_weighted_window_assignment_is_stable_and_whole_window_pinned(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    (data / "snapshots" / "bgb").mkdir(parents=True)
    (data / "amendment_trees" / "bgb").mkdir(parents=True)
    windows = []
    for index, size in enumerate((30, 10, 20), start=1):
        from_date = f"2020-01-0{index}"
        to_date = f"2020-01-1{index}"
        (data / "snapshots" / "bgb" / f"{from_date}.xml").write_text(
            "x" * size,
            encoding="utf-8",
        )
        tree = f"amendment_trees/bgb/unit-{index}.md"
        (data / tree).write_text("y" * size, encoding="utf-8")
        windows.append(
            BlindApplicationWindow(
                law="bgb",
                from_date=from_date,
                to_date=to_date,
                earlier_snapshot=f"snapshots/bgb/{from_date}.xml",
                source_units=[
                    BlindSourceUnit(
                        document_id=f"doc-{index}",
                        unit_id=f"unit-{index}",
                        amendment_tree=tree,
                    )
                ],
            )
        )
    models = (
        ModelRouteSpec(alias="a", profile="profile-a", weight=1),
        ModelRouteSpec(alias="b", profile="profile-b", weight=2),
    )
    first = assign_windows(
        windows=windows,
        manifest_path=data / "application.json",
        blind_manifest_sha256="c" * 64,
        models=models,
    )
    second = assign_windows(
        windows=list(reversed(windows)),
        manifest_path=data / "application.json",
        blind_manifest_sha256="c" * 64,
        models=models,
    )
    assert first == second
    assert len(first.assignments) == len(windows)
    assert all(assignment.model_alias in {"a", "b"} for assignment in first.assignments)


def test_reviewer_config_resolves_only_repository_relative_paths(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    configs = repo / "configs"
    configs.mkdir(parents=True)
    config = configs / "reviewer.toml"
    config.write_text(
        """
schema_version = "mv_law_reviewer_config_v1"
[[models]]
alias = "qwen"
profile = "deepinfra-qwen"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    resolved = load_reviewer_config(config)
    assert resolved.application_manifest == repo / "data" / "application.json"
