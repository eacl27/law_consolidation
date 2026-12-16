"""Hash closures: what a run contract binds and what a score output records.

The run contract and the application seal bind the application closure. The
scoring closure is recorded in every score output instead. The tests derive the
membership of both closures from the import graph and check, on a sealed run,
that a scorer change keeps the run scorable while an application change makes
scoring refuse.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_reviewer_end_to_end import _EmptyPlanRunner

import mv_law
import mv_law.repro.cli as cli
import mv_law.repro.contract as contract_module
from mv_law.llm import DEEPINFRA_DEFAULT_API_KEY_ENV
from mv_law.repro.checkpoint import run_checkpointed_application
from mv_law.repro.config import ResolvedReviewerRunConfig, load_reviewer_config
from mv_law.repro.contract import (
    SCORING_CLOSURE_FILES,
    SCORING_CLOSURE_PACKAGE,
    RunContract,
    application_closure_file_hashes,
    build_run_contract,
    canonical_sha256,
    initialize_or_verify_run_contract,
    is_scoring_closure_file,
    protocol_file_hashes,
    scoring_closure_file_hashes,
    scoring_closure_sha256,
)
from mv_law.repro.data import RETAINED_BLIND_APPLICATION_CLOSURE_SHA256
from mv_law.repro.scoring import score_legacy_sealed_run, verify_legacy_score

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REVIEWER_CONFIG = REPOSITORY_ROOT / "configs" / "reviewer.toml"
PACKAGE_ROOT = Path(mv_law.__file__).resolve().parent
PROBE = Path(__file__).with_name("closure_import_probe.py")

# The only places where application-closure code may import the scoring
# closure: the three CLI functions that run after the application seal.
_POST_SEAL_IMPORT_SITES = {
    ("repro/cli.py", "_run_score"),
    ("repro/cli.py", "_run_lag"),
    ("repro/cli.py", "inspect_run_status"),
}

# Files whose change must make scoring refuse a sealed run.
_APPLICATION_CLOSURE_EXAMPLES = (
    # application code
    "repro/runner.py",
    # metrics code that the application path imports
    "matcher_graph/application_provenance/metrics.py",
    # prompt template
    "application/contracts/prompts/Step1_Plan.j2",
    # scope configuration
    "application/canonical/canonical_application_scope.yaml",
    # a module added after the seal, outside the reserved package: its
    # scorer-like name does not put it into the scoring closure
    "repro/scoring_extras.py",
)

SealedRun = tuple[ResolvedReviewerRunConfig, cli.RunLayout, RunContract]


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _seal_smoke_window(root: Path) -> SealedRun:
    """Seal the smoke window offline, laid out as ``mv-law smoke`` lays it out.

    The contract is built from the shipped reviewer configuration, so both the
    scoring function and the ``mv-law score`` command accept the run. The model
    is the empty-plan fake of the existing end-to-end test.
    """

    resolved = load_reviewer_config(REVIEWER_CONFIG)
    layout = cli.RunLayout.from_root(root)
    assignments = cli._initialize_or_verify_assignments(
        resolved=resolved,
        layout=layout,
        smoke=True,
        allow_create=True,
    )
    contract = build_run_contract(
        reviewer_config_path=resolved.source_path,
        provider_profiles_path=resolved.provider_profiles,
        application_manifest_path=resolved.application_manifest,
        blind_input_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
        assignments=assignments,
        provider_locks={
            route.alias: {
                "profile_name": route.profile,
                "request_model": "Qwen/Qwen3.6-35B-A3B",
            }
            for route in resolved.config.models
        },
        response_protocol=resolved.config.response_protocol,
        scoring_protocol=resolved.config.scoring_protocol,
        jobs=resolved.config.jobs,
        plan_path_concurrency=resolved.config.plan_path_concurrency,
    )
    initialize_or_verify_run_contract(
        application_dir=layout.application,
        contract=contract,
    )
    runner = _EmptyPlanRunner()
    asyncio.run(
        run_checkpointed_application(
            manifest_path=resolved.application_manifest,
            output_dir=layout.application,
            assignments=assignments,
            runners={route.alias: runner for route in assignments.models},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
            jobs=resolved.config.jobs,
            plan_path_concurrency=resolved.config.plan_path_concurrency,
        )
    )
    assert runner.calls > 0
    return resolved, layout, contract


def _mv_law(command: str, root: Path) -> int:
    return cli.main(
        [
            command,
            "--config",
            os.fspath(REVIEWER_CONFIG),
            "--output",
            os.fspath(root),
        ]
    )


def _score(sealed_run: SealedRun, output_dir: Path) -> dict[str, Any]:
    resolved, layout, _contract = sealed_run
    return score_legacy_sealed_run(
        application_run_dir=layout.application,
        application_manifest_path=resolved.application_manifest,
        evaluation_manifest_path=resolved.evaluation_manifest,
        assignment_manifest_path=layout.assignment,
        output_dir=output_dir,
    )


@pytest.fixture(scope="module")
def sealed_run(tmp_path_factory: pytest.TempPathFactory) -> SealedRun:
    """One sealed run for the tests that only expect scoring to refuse."""

    return _seal_smoke_window(tmp_path_factory.mktemp("sealed") / "run")


@pytest.fixture
def hashed_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the closure hashing at a byte-identical copy of the package.

    A test edits a file in the copy to stand for a code change after the seal.
    The code that executes stays the installed package, so the working tree is
    never modified.
    """

    installed = protocol_file_hashes()
    copy = tmp_path / "hashed_package" / "mv_law"
    shutil.copytree(
        PACKAGE_ROOT,
        copy,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    monkeypatch.setattr(contract_module, "_package_root", lambda: copy)
    assert protocol_file_hashes() == installed
    return copy


@pytest.fixture
def evaluation_opens(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every open of the withheld evaluation manifest."""

    evaluation = load_reviewer_config(REVIEWER_CONFIG).evaluation_manifest.resolve()
    opened: list[str] = []
    original_open = Path.open

    def recording_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.resolve() == evaluation:
            opened.append(os.fspath(path))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    return opened


def test_closures_partition_the_protocol_files() -> None:
    everything = protocol_file_hashes()
    application = application_closure_file_hashes()
    scoring = scoring_closure_file_hashes()

    assert set(application).isdisjoint(scoring)
    assert {**application, **scoring} == everything
    assert SCORING_CLOSURE_FILES <= set(scoring)
    assert all(is_scoring_closure_file(relative_path) for relative_path in scoring)
    assert scoring_closure_sha256() == canonical_sha256(scoring)
    # Prompts and configuration files are application inputs.
    assert {
        relative_path
        for relative_path in everything
        if not relative_path.endswith(".py")
    } <= set(application)


def test_new_file_joins_the_scoring_closure_only_in_the_reserved_package(
    hashed_package: Path,
) -> None:
    application = application_closure_file_hashes()
    scoring = scoring_closure_sha256()

    _append(hashed_package / SCORING_CLOSURE_PACKAGE / "unit_table.py", "ROWS = ()\n")

    assert application_closure_file_hashes() == application
    assert scoring_closure_sha256() != scoring
    assert f"{SCORING_CLOSURE_PACKAGE}unit_table.py" in scoring_closure_file_hashes()

    # Anywhere else a new file is application closure, whatever its name.
    scoring = scoring_closure_sha256()
    _append(hashed_package / "repro" / "scoring_extras.py", "ROWS = ()\n")

    assert "repro/scoring_extras.py" in application_closure_file_hashes()
    assert scoring_closure_sha256() == scoring


def _module_name(relative_path: str) -> str:
    parts = ["mv_law", *Path(relative_path).with_suffix("").parts]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_module_names(
    node: ast.Import | ast.ImportFrom,
    *,
    importer: str,
    importer_is_package: bool,
) -> set[str]:
    """Name every module that one import statement can load."""

    if isinstance(node, ast.Import):
        return {alias.name for alias in node.names}
    base: list[str] = []
    if node.level:
        package = importer.split(".")
        if not importer_is_package:
            package = package[:-1]
        base = package[: len(package) - (node.level - 1)]
    if node.module:
        base = [*base, *node.module.split(".")]
    prefix = ".".join(base)
    # ``from package import name`` loads ``package.name`` when it is a module.
    return {prefix, *(f"{prefix}.{alias.name}" for alias in node.names)}


def _package_file(module_name: str, protocol_files: set[str]) -> str | None:
    if not module_name.startswith("mv_law."):
        return None
    relative = "/".join(module_name.split(".")[1:])
    for candidate in (f"{relative}.py", f"{relative}/__init__.py"):
        if candidate in protocol_files:
            return candidate
    return None


def _scoring_closure_imports(
    relative_path: str,
    source: str,
    protocol_files: set[str],
) -> set[tuple[str | None, str]]:
    """Find imports of scoring-closure files at any depth of one source file.

    Each hit is paired with the name of the top-level function that contains
    the import statement, or ``None`` for an import at module level.
    """

    importer = _module_name(relative_path)
    importer_is_package = relative_path.endswith("__init__.py")
    hits: set[tuple[str | None, str]] = set()

    def visit(node: ast.AST, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import | ast.ImportFrom):
                for name in _imported_module_names(
                    child,
                    importer=importer,
                    importer_is_package=importer_is_package,
                ):
                    target = _package_file(name, protocol_files)
                    if target is not None and is_scoring_closure_file(target):
                        hits.add((function, target))
            inner = function
            if function is None and isinstance(
                child, ast.FunctionDef | ast.AsyncFunctionDef
            ):
                inner = child.name
            visit(child, inner)

    visit(ast.parse(source), None)
    return hits


@pytest.mark.slow
def test_application_entry_path_loads_no_scoring_closure_module(
    tmp_path: Path,
) -> None:
    """Derive both closures from what the real entry path imports, and when."""

    report_path = tmp_path / "probe_report.json"
    completed = subprocess.run(
        [
            sys.executable,
            os.fspath(PROBE),
            "--config",
            os.fspath(REVIEWER_CONFIG),
            "--output",
            os.fspath(tmp_path / "smoke"),
            "--report",
            os.fspath(report_path),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            DEEPINFRA_DEFAULT_API_KEY_ENV: "offline-probe-placeholder",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    report = _load_json(report_path)

    # The probe ran the whole smoke pipeline: application, seal, score, lag.
    assert report["exit_code"] == 0
    assert report["sealed_at_snapshot"] is True
    assert report["provider_calls"] > 0

    loaded_by_application = set(report["loaded_at_seal"])
    loaded_after_seal_only = set(report["loaded_at_exit"]) - loaded_by_application
    application = set(application_closure_file_hashes())
    scoring = set(scoring_closure_file_hashes())

    assert {
        "repro/cli.py",
        "repro/checkpoint.py",
        "repro/runner.py",
        "matcher_graph/application_provenance/canonical_tx_runner.py",
    } <= loaded_by_application
    # What the application path imports belongs to the application closure.
    assert loaded_by_application.isdisjoint(scoring)
    assert loaded_by_application <= application
    # What only the stages after the seal import is the scoring closure. A
    # module that shows up here without being declared would otherwise sit in
    # the application closure, and its next fix would block every sealed run.
    assert loaded_after_seal_only <= scoring
    assert SCORING_CLOSURE_FILES <= loaded_after_seal_only


def test_application_closure_imports_the_scoring_closure_only_after_the_seal() -> None:
    """Cover the branches that the smoke run of the probe does not execute."""

    protocol_files = set(protocol_file_hashes())
    sites = {
        (relative_path, function)
        for relative_path in sorted(application_closure_file_hashes())
        if relative_path.endswith(".py")
        for function, _target in _scoring_closure_imports(
            relative_path,
            (PACKAGE_ROOT / relative_path).read_text(encoding="utf-8"),
            protocol_files,
        )
    }

    assert sites == _POST_SEAL_IMPORT_SITES

    # The scan resolves absolute, submodule and relative import forms.
    assert _scoring_closure_imports(
        "repro/checkpoint.py",
        "import mv_law.repro.scoring\n"
        "from mv_law.repro import lag\n"
        "def seal():\n"
        "    from .scoring import score_legacy_sealed_run\n"
        "    from ..matcher_graph.application_provenance import application_metrics\n",
        protocol_files,
    ) == {
        (None, "repro/scoring.py"),
        (None, "repro/lag.py"),
        ("seal", "repro/scoring.py"),
        ("seal", "matcher_graph/application_provenance/application_metrics.py"),
    }


@pytest.mark.slow
def test_scoring_closure_change_keeps_a_sealed_run_scorable(
    tmp_path: Path,
    hashed_package: Path,
    evaluation_opens: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "run"
    run = _seal_smoke_window(root)
    _resolved, layout, contract = run

    # The contract, and through it the seal, binds the application closure only.
    assert contract.protocol_files_sha256 == application_closure_file_hashes()
    assert set(contract.protocol_files_sha256).isdisjoint(scoring_closure_file_hashes())
    # The application stage sealed without opening the evaluation manifest.
    assert evaluation_opens == []

    first = _score(run, layout.score)
    assert evaluation_opens
    first_closure = scoring_closure_sha256()
    assert first["scoring_closure_sha256"] == first_closure
    assert _load_json(layout.score / "score_summary.json") == first
    assert (
        _load_json(layout.score / "score_completion.json")["scoring_closure_sha256"]
        == first_closure
    )
    assert cli.inspect_run_status(layout)["score"]["state"] == "verified"

    # A scorer fix after the seal changes the scoring closure and nothing else.
    _append(hashed_package / "repro" / "scoring.py", "\n# scorer fix after the seal\n")
    second_closure = scoring_closure_sha256()
    assert second_closure != first_closure
    assert application_closure_file_hashes() == contract.protocol_files_sha256

    # The earlier score names another scorer: neither reused nor overwritten.
    earlier_score = _tree_bytes(layout.score)
    with pytest.raises(FileExistsError, match="different scoring implementation"):
        _score(run, layout.score)
    with pytest.raises(RuntimeError, match="different scoring implementation"):
        verify_legacy_score(layout.score)
    assert _tree_bytes(layout.score) == earlier_score
    assert cli.inspect_run_status(layout)["score"]["state"] == "invalid:RuntimeError"

    # With that directory moved aside, ``mv-law score`` accepts the sealed run.
    layout.score.rename(root / "score_before_fix")
    capsys.readouterr()
    assert _mv_law("score", root) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["scoring_closure_sha256"] == second_closure
    assert (
        _load_json(layout.score / "score_completion.json")["scoring_closure_sha256"]
        == second_closure
    )
    assert verify_legacy_score(layout.score) == second
    assert cli.inspect_run_status(layout)["score"]["state"] == "verified"
    # Same sealed run and same result; only the identity of the scorer differs.
    assert {key for key in first if first[key] != second[key]} == {
        "implementation_sha256",
        "scoring_closure_sha256",
    }
    assert _tree_bytes(root / "score_before_fix") == earlier_score

    # The lag stage of the sealed run passes the same application check.
    assert _mv_law("lag", root) == 0
    lag = json.loads(capsys.readouterr().out)
    assert lag["application_seal_sha256"] == first["application_seal_sha256"]
    assert lag["run_contract_sha256"] == contract.contract_sha256


@pytest.mark.slow
def test_run_sealed_with_every_package_file_in_its_contract_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run sealed by the rule of the tag is not scored by this code."""

    with monkeypatch.context() as rule_of_the_tag:
        rule_of_the_tag.setattr(
            contract_module,
            "application_closure_file_hashes",
            protocol_file_hashes,
        )
        run = _seal_smoke_window(tmp_path / "run")
    _resolved, layout, contract = run
    assert contract.protocol_files_sha256 == protocol_file_hashes()

    with pytest.raises(RuntimeError, match="sealed run contract"):
        _score(run, layout.score)
    assert not layout.score.exists()


@pytest.mark.slow
@pytest.mark.parametrize("relative_path", _APPLICATION_CLOSURE_EXAMPLES)
def test_application_closure_change_makes_scoring_refuse(
    relative_path: str,
    sealed_run: SealedRun,
    hashed_package: Path,
    evaluation_opens: list[str],
) -> None:
    _resolved, layout, contract = sealed_run
    scoring_closure = scoring_closure_sha256()

    _append(hashed_package / relative_path, "\n# changed after the seal\n")

    assert application_closure_file_hashes() != contract.protocol_files_sha256
    assert scoring_closure_sha256() == scoring_closure
    with pytest.raises(RuntimeError, match="sealed run contract"):
        _score(sealed_run, layout.score)
    # The refusal comes before any withheld input is opened or output written.
    assert evaluation_opens == []
    assert not layout.score.exists()


@pytest.mark.slow
def test_score_command_refuses_after_an_application_closure_change(
    sealed_run: SealedRun,
    hashed_package: Path,
    evaluation_opens: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _resolved, layout, _contract = sealed_run
    _append(hashed_package / "repro" / "runner.py", "\n# changed after the seal\n")

    assert _mv_law("score", layout.root) == 2
    assert "sealed application run contract" in capsys.readouterr().err
    assert evaluation_opens == []
    assert not layout.score.exists()
