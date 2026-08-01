from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from mv_law.repro.config import load_reviewer_config
from mv_law.repro.journal import JournalingStructuredLLM
from mv_law.repro.models import BlindApplicationWindow, BlindSourceUnit
from mv_law.repro.routing import ModelRouteSpec, assign_windows


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str


class _FakeRunner:
    def __init__(self) -> None:
        self.calls = 0

    async def run_structured_messages(self, **kwargs):
        self.calls += 1
        return kwargs["output_type"](value="accepted")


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
