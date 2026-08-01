from __future__ import annotations

import asyncio
import builtins
import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import mv_law.repro.cli as cli
from mv_law.repro.checkpoint import application_run_lock
from mv_law.repro.config import load_reviewer_config
from mv_law.repro.contract import (
    build_run_contract,
    initialize_or_verify_run_contract,
)
from mv_law.repro.data import RETAINED_BLIND_APPLICATION_CLOSURE_SHA256

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REVIEWER_CONFIG = REPOSITORY_ROOT / "configs" / "reviewer.toml"


def _blind_verification() -> dict[str, Any]:
    return {
        "input_closure_sha256": RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    }


def _tree_contents(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): (
            None if path.is_dir() else path.read_bytes()
        )
        for path in sorted(root.rglob("*"))
    }


def test_contending_application_run_stops_before_initialization_or_provider_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = load_reviewer_config(REVIEWER_CONFIG)
    layout = cli.RunLayout.from_root(tmp_path / "run")
    calls = {
        "assignments": 0,
        "provider_locks": 0,
        "credential": 0,
        "runner": 0,
        "checkpoint": 0,
    }

    def fail_sync(name: str) -> Callable[..., Any]:
        def fail(*_args: Any, **_kwargs: Any) -> Any:
            calls[name] += 1
            raise AssertionError(f"{name} reached while the run lock was held")

        return fail

    async def fail_checkpoint(*_args: Any, **_kwargs: Any) -> None:
        calls["checkpoint"] += 1
        raise AssertionError("paid application runner reached while lock was held")

    monkeypatch.setattr(
        cli,
        "verify_blind_application_bundle",
        lambda *_args, **_kwargs: _blind_verification(),
    )
    monkeypatch.setattr(
        cli,
        "_initialize_or_verify_assignments",
        fail_sync("assignments"),
    )
    monkeypatch.setattr(
        cli,
        "_initialize_or_verify_locks",
        fail_sync("provider_locks"),
    )
    monkeypatch.setattr(
        cli,
        "acquire_deepinfra_credential",
        fail_sync("credential"),
    )
    monkeypatch.setattr(cli, "build_deepinfra_runner", fail_sync("runner"))
    monkeypatch.setattr(cli, "run_checkpointed_application", fail_checkpoint)

    with application_run_lock(layout.application):
        with pytest.raises(RuntimeError, match="another process is using"):
            asyncio.run(
                cli._run_application(
                    resolved=resolved,
                    layout=layout,
                    smoke=True,
                )
            )

    assert calls == {
        "assignments": 0,
        "provider_locks": 0,
        "credential": 0,
        "runner": 0,
        "checkpoint": 0,
    }
    assert not layout.application.exists()
    assert not layout.assignment.exists()
    assert not layout.provider_locks.exists()
    assert not (layout.application / "run_contract.json").exists()


@pytest.mark.parametrize(
    ("missing_artifact", "expected_error"),
    [
        ("assignment", "missing window_assignments.json"),
        ("provider_directory", "has no provider_locks directory"),
        ("provider_lock", "missing provider lock: qwen36"),
    ],
)
def test_existing_contract_missing_bound_artifact_fails_without_side_effects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_artifact: str,
    expected_error: str,
) -> None:
    resolved = load_reviewer_config(REVIEWER_CONFIG)
    layout = cli.RunLayout.from_root(tmp_path / "run")
    assignments = cli._initialize_or_verify_assignments(
        resolved=resolved,
        layout=layout,
        smoke=True,
        allow_create=True,
    )
    embedded_locks = {
        route.alias: {
            "profile_name": route.profile,
            "request_model": "Qwen/Qwen3.6-35B-A3B",
        }
        for route in resolved.config.models
    }
    contract = build_run_contract(
        reviewer_config_path=resolved.source_path,
        provider_profiles_path=resolved.provider_profiles,
        application_manifest_path=resolved.application_manifest,
        blind_input_closure_sha256=(
            RETAINED_BLIND_APPLICATION_CLOSURE_SHA256
        ),
        assignments=assignments,
        provider_locks=embedded_locks,
        response_protocol=resolved.config.response_protocol,
        scoring_protocol=resolved.config.scoring_protocol,
        jobs=resolved.config.jobs,
        plan_path_concurrency=resolved.config.plan_path_concurrency,
    )
    initialize_or_verify_run_contract(
        application_dir=layout.application,
        contract=contract,
    )

    if missing_artifact == "assignment":
        layout.assignment.unlink()
    elif missing_artifact == "provider_lock":
        layout.provider_locks.mkdir()

    # Create the synchronization file before the snapshot so even that expected
    # lock metadata is not mistaken for application-state mutation.
    with application_run_lock(layout.application):
        pass
    before = _tree_contents(layout.root)
    calls = {"credential": 0, "lock_write": 0, "runner": 0, "checkpoint": 0}

    def fail_sync(name: str) -> Callable[..., Any]:
        def fail(*_args: Any, **_kwargs: Any) -> Any:
            calls[name] += 1
            raise AssertionError(f"{name} reached after a bound artifact was lost")

        return fail

    async def fail_checkpoint(*_args: Any, **_kwargs: Any) -> None:
        calls["checkpoint"] += 1
        raise AssertionError("application execution reached with missing artifacts")

    monkeypatch.setattr(
        cli,
        "verify_blind_application_bundle",
        lambda *_args, **_kwargs: _blind_verification(),
    )
    monkeypatch.setattr(
        cli,
        "acquire_deepinfra_credential",
        fail_sync("credential"),
    )
    monkeypatch.setattr(
        cli,
        "verify_and_write_deepinfra_lock",
        fail_sync("lock_write"),
    )
    monkeypatch.setattr(cli, "build_deepinfra_runner", fail_sync("runner"))
    monkeypatch.setattr(cli, "run_checkpointed_application", fail_checkpoint)

    with pytest.raises(FileNotFoundError, match=expected_error):
        asyncio.run(
            cli._run_application(
                resolved=resolved,
                layout=layout,
                smoke=True,
            )
        )

    assert calls == {
        "credential": 0,
        "lock_write": 0,
        "runner": 0,
        "checkpoint": 0,
    }
    assert _tree_contents(layout.root) == before


def test_config_loading_never_touches_withheld_evaluation_or_lag_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "repository"
    config_dir = repository / "configs"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "reviewer.toml"
    config_path.write_text(
        """
schema_version = "mv_law_reviewer_config_v1"

[paths]
application_manifest = "../data/application.json"
evaluation_manifest = "../withheld/evaluation.json"
lag_manifest = "../withheld/lag.json"
provider_profiles = "deepinfra.yaml"

[[models]]
alias = "qwen36"
profile = "deepinfra_qwen_parallel_4"
weight = 1.0
max_parallel_requests = 4
""".lstrip(),
        encoding="utf-8",
    )
    evaluation = Path(
        os.path.abspath(repository / "withheld" / "evaluation.json")
    )
    lag = Path(os.path.abspath(repository / "withheld" / "lag.json"))
    withheld = {os.fspath(evaluation), os.fspath(lag)}
    accesses: list[tuple[str, str]] = []

    def normalized(path: Any) -> str | None:
        if isinstance(path, int):
            return None
        try:
            return os.path.abspath(os.fsdecode(os.fspath(path)))
        except TypeError:
            return None

    def reject(operation: str, path: Any) -> None:
        candidate = normalized(path)
        if candidate in withheld:
            accesses.append((operation, candidate))
            raise AssertionError(f"{operation} touched withheld input {candidate}")

    original_path_open = Path.open
    original_path_stat = Path.stat
    original_path_lstat = Path.lstat
    original_builtin_open = builtins.open
    original_io_open = io.open
    original_os_stat = os.stat
    original_os_lstat = os.lstat

    def guarded_path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        reject("Path.open", self)
        return original_path_open(self, *args, **kwargs)

    def guarded_path_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        reject("Path.stat", self)
        return original_path_stat(self, *args, **kwargs)

    def guarded_path_lstat(self: Path, *args: Any, **kwargs: Any) -> Any:
        reject("Path.lstat", self)
        return original_path_lstat(self, *args, **kwargs)

    def guarded_builtin_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        reject("open", path)
        return original_builtin_open(path, *args, **kwargs)

    def guarded_io_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        reject("io.open", path)
        return original_io_open(path, *args, **kwargs)

    def guarded_os_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        reject("os.stat", path)
        return original_os_stat(path, *args, **kwargs)

    def guarded_os_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        reject("os.lstat", path)
        return original_os_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(Path, "stat", guarded_path_stat)
    monkeypatch.setattr(Path, "lstat", guarded_path_lstat)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)
    monkeypatch.setattr(io, "open", guarded_io_open)
    monkeypatch.setattr(os, "stat", guarded_os_stat)
    monkeypatch.setattr(os, "lstat", guarded_os_lstat)

    resolved = load_reviewer_config(config_path)

    assert resolved.evaluation_manifest == evaluation
    assert resolved.lag_manifest == lag
    assert accesses == []
