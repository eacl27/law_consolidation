"""Command-line interface for the reviewer reproduction package."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mv_law.baselines.rule_applier import RULE_BASELINE_VERSION, NoModelRunner
from mv_law.llm import verify_deepinfra_model, write_deepinfra_provider_lock
from mv_law.repro.checkpoint import (
    application_run_lock,
    run_checkpointed_application,
    verify_application_seal,
    verify_window_checkpoint,
)
from mv_law.repro.config import (
    ResolvedReviewerRunConfig,
    load_reviewer_config,
)
from mv_law.repro.contract import (
    RunContract,
    build_run_contract,
    initialize_or_verify_run_contract,
    load_run_contract,
)
from mv_law.repro.data import (
    RETAINED_APPLICATION_MANIFEST_SHA256,
    RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    verify_blind_application_bundle,
    verify_reviewer_bundle,
)
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.local_runtime import (
    LocalEndpointCredential,
    acquire_local_credential,
    build_local_runner,
    is_local_profile,
    load_local_runtime_profile,
    load_matching_local_lock,
    run_local_doctor,
    verify_and_write_local_lock,
    verify_current_local_endpoints,
)
from mv_law.repro.models import BlindApplicationManifest, EvaluationManifest, RunSeal
from mv_law.repro.plan_donor import DonorPlanRunner, PlanDonor
from mv_law.repro.provider_runtime import (
    DeepInfraCredential,
    acquire_deepinfra_credential,
    build_deepinfra_runner,
    build_deepinfra_telemetry_finalizer,
    build_telemetry_finalizer_for_profile,
    load_deepinfra_runtime_profile,
    load_matching_deepinfra_lock,
    run_paid_deepinfra_doctor,
    verify_and_write_deepinfra_lock,
    verify_current_deepinfra_pin,
)
from mv_law.repro.routing import (
    WindowAssignmentManifest,
    WindowSubset,
    assign_windows,
    canonical_window_key,
    load_assignment_manifest,
    load_window_subset,
    write_assignment_manifest,
)

# The scoring closure (``mv_law.repro.scoring``, ``mv_law.repro.lag`` and what
# only they import) is deliberately not imported here. The application stage
# must run without it, so ``_run_score``, ``_run_lag`` and
# ``inspect_run_status`` import it themselves; ``tests/test_hash_closures.py``
# fails on any other import of it from application code.

DEFAULT_CONFIG = Path("configs/reviewer.toml")


@dataclass(frozen=True)
class RunLayout:
    root: Path
    application: Path
    assignment: Path
    provider_locks: Path
    score: Path
    lag: Path

    @classmethod
    def from_root(cls, root: Path) -> RunLayout:
        resolved = root.resolve()
        application = resolved / "application"
        return cls(
            root=resolved,
            application=application,
            assignment=application / "window_assignments.json",
            provider_locks=application / "provider_locks",
            score=resolved / "score",
            lag=resolved / "lag",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mv-law",
        description="Blind MV-Law application and reviewer reproduction",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 2.0.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data = subparsers.add_parser("data", help="verify retained input data")
    data_subparsers = data.add_subparsers(dest="data_command", required=True)
    verify = data_subparsers.add_parser("verify", help="verify input checksums")
    verify.add_argument("--data-dir", type=Path, default=Path("data"))
    verify.add_argument(
        "--blind-only",
        action="store_true",
        help="verify only files visible to application",
    )

    doctor = subparsers.add_parser("doctor", help="verify provider configuration")
    _add_config_argument(doctor)
    doctor.add_argument("--output", type=Path, default=Path("runs/doctor"))
    doctor.add_argument(
        "--live",
        action="store_true",
        help="make one paid 64-token strict-schema call per selected model",
    )

    smoke = subparsers.add_parser(
        "smoke",
        help="run the smallest retained window, score, and lag",
    )
    _add_run_arguments(smoke)

    reproduce = subparsers.add_parser(
        "reproduce",
        help="run all retained windows, legacy scoring, and lag",
    )
    _add_run_arguments(reproduce)
    reproduce.add_argument(
        "--confirm-full-run",
        action="store_true",
        help="acknowledge that the full provider run is paid and long-running",
    )

    apply = subparsers.add_parser(
        "apply",
        help="run and seal the blind application stage only (no scoring)",
    )
    _add_run_arguments(apply)
    apply.add_argument(
        "--windows-file",
        type=Path,
        default=None,
        help=(
            "JSON file with the window keys to run "
            "(schema mv_law_window_subset_v1); without it all windows run"
        ),
    )
    apply.add_argument(
        "--confirm-full-run",
        action="store_true",
        help="required when no --windows-file is given",
    )

    score = subparsers.add_parser("score", help="score a sealed application run")
    _add_run_arguments(score)

    lag = subparsers.add_parser("lag", help="reproduce temporal-lag analysis")
    _add_run_arguments(lag)
    lag.add_argument(
        "--standalone",
        action="store_true",
        help=(
            "run the deterministic lag experiment without a paid application "
            "run or seal"
        ),
    )

    status = subparsers.add_parser("status", help="inspect durable run progress")
    status.add_argument("--output", type=Path, required=True)
    status.add_argument(
        "--json",
        action="store_true",
        help="retained for script readability; output is always JSON",
    )
    return parser


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    _add_config_argument(parser)
    parser.add_argument("--output", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = _dispatch(args)
    except KeyboardInterrupt:
        print(
            "Interrupted; durable journals and completed windows are reusable.",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    _print_json(result)
    return 0


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "data":
        return _verify_data(args.data_dir, blind_only=args.blind_only)
    if args.command == "doctor":
        return asyncio.run(
            _doctor(
                config_path=args.config,
                output_dir=args.output,
                live=args.live,
            )
        )
    if args.command == "smoke":
        return asyncio.run(
            _run_pipeline(
                config_path=args.config,
                output_root=args.output,
                smoke=True,
            )
        )
    if args.command == "reproduce":
        if not args.confirm_full_run:
            raise RuntimeError(
                "full reproduction requires --confirm-full-run after a smoke run"
            )
        return asyncio.run(
            _run_pipeline(
                config_path=args.config,
                output_root=args.output,
                smoke=False,
            )
        )
    if args.command == "apply":
        if args.windows_file is None and not args.confirm_full_run:
            raise RuntimeError(
                "applying all windows requires --confirm-full-run; "
                "use --windows-file for a subset"
            )
        return asyncio.run(
            _apply_only(
                config_path=args.config,
                output_root=args.output,
                windows_file=args.windows_file,
            )
        )
    if args.command == "score":
        resolved = _load_and_validate_config(args.config)
        layout = RunLayout.from_root(args.output)
        return _run_score(resolved=resolved, layout=layout)
    if args.command == "lag":
        resolved = _load_and_validate_config(args.config)
        layout = RunLayout.from_root(args.output)
        return _run_lag(
            resolved=resolved,
            layout=layout,
            standalone=args.standalone,
        )
    if args.command == "status":
        return inspect_run_status(RunLayout.from_root(args.output))
    raise AssertionError(f"unhandled command: {args.command}")


def _verify_data(data_dir: Path, *, blind_only: bool) -> dict[str, Any]:
    resolved = data_dir.resolve()
    if blind_only:
        return verify_blind_application_bundle(
            resolved / "application.json",
            expected_manifest_sha256=RETAINED_APPLICATION_MANIFEST_SHA256,
            expected_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
        )
    return verify_reviewer_bundle(resolved)


async def _doctor(
    *,
    config_path: Path,
    output_dir: Path,
    live: bool,
) -> dict[str, Any]:
    resolved = _load_and_validate_config(config_path)
    destination = output_dir.resolve()
    lock_dir = destination / "provider_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    if _uses_local_endpoints(resolved):
        return await _doctor_local(
            resolved=resolved,
            destination=destination,
            lock_dir=lock_dir,
            live=live,
        )
    credential: DeepInfraCredential | None = None
    models: dict[str, Any] = {}
    for route in resolved.config.models:
        profile = load_deepinfra_runtime_profile(
            profiles_path=resolved.provider_profiles,
            profile_name=route.profile,
        )
        assert profile.deepinfra_model_spec is not None
        if live:
            credential = credential or acquire_deepinfra_credential()
            lock = verify_and_write_deepinfra_lock(
                profiles_path=resolved.provider_profiles,
                profile_name=route.profile,
                credential=credential,
                lock_path=lock_dir / f"{route.alias}.json",
            )
            _announce_model_lock(
                alias=route.alias,
                profile=route.profile,
                request_model=lock.request_model,
            )
            doctor_report = await run_paid_deepinfra_doctor(
                profiles_path=resolved.provider_profiles,
                profile_name=route.profile,
                credential=credential,
            )
            report_payload = doctor_report.model_dump(mode="json")
            _write_json(destination / f"{route.alias}.doctor.json", report_payload)
        else:
            lock = verify_deepinfra_model(
                profile.deepinfra_model_spec,
                environ={},
            )
            write_deepinfra_provider_lock(
                lock,
                lock_dir / f"{route.alias}.json",
            )
            report_payload = None
        models[route.alias] = {
            "profile": route.profile,
            "request_model": lock.request_model,
            "context_window": lock.context_window,
            "max_output_tokens": lock.max_output_tokens,
            "quantization": lock.quantization,
            "metadata_verified": True,
            "paid_strict_schema_call": report_payload,
        }
    return {
        "schema_version": "mv_law_doctor_summary_v1",
        "live_paid_call": live,
        "model_count": len(models),
        "models": models,
        "output_dir": str(destination),
        "ok": True,
    }


async def _doctor_local(
    *,
    resolved: ResolvedReviewerRunConfig,
    destination: Path,
    lock_dir: Path,
    live: bool,
) -> dict[str, Any]:
    """Doctor for self-hosted endpoints: observe them, optionally call each."""

    credential = acquire_local_credential()
    models: dict[str, Any] = {}
    for route in resolved.config.models:
        lock = verify_and_write_local_lock(
            profiles_path=resolved.provider_profiles,
            profile_name=route.profile,
            credential=credential,
            lock_path=lock_dir / f"{route.alias}.json",
        )
        _announce_model_lock(
            alias=route.alias,
            profile=route.profile,
            request_model=lock.request_model,
        )
        report_payload = None
        if live:
            report_payload = await run_local_doctor(
                profiles_path=resolved.provider_profiles,
                profile_name=route.profile,
                credential=credential,
            )
            _write_json(destination / f"{route.alias}.doctor.json", report_payload)
        models[route.alias] = {
            "profile": route.profile,
            "request_model": lock.request_model,
            "context_window": lock.context_window,
            "served_max_model_len": lock.served_max_model_len,
            "server_version": lock.server_version,
            "revision": lock.revision,
            "revision_evidence": lock.revision_evidence,
            "endpoint_count": lock.endpoint_count_at_lock,
            "metadata_verified": True,
            "strict_schema_call": report_payload,
        }
    return {
        "schema_version": "mv_law_doctor_summary_v1",
        "live_paid_call": False,
        "live_local_call": live,
        "model_count": len(models),
        "models": models,
        "output_dir": str(destination),
        "ok": True,
    }


async def _run_pipeline(
    *,
    config_path: Path,
    output_root: Path,
    smoke: bool,
) -> dict[str, Any]:
    resolved = _load_and_validate_config(config_path)
    layout = RunLayout.from_root(output_root)
    application = await _run_application(
        resolved=resolved,
        layout=layout,
        smoke=smoke,
    )

    # Withheld manifests and later snapshots are first opened after the seal.
    score = _run_score(resolved=resolved, layout=layout)
    lag = _run_lag(resolved=resolved, layout=layout)
    return {
        "schema_version": "mv_law_reproduction_summary_v1",
        "mode": "smoke" if smoke else "full",
        "output_dir": str(layout.root),
        "application": {
            "sealed": True,
            "window_count": len(application["assignments"].assignments),
            "seal_sha256": sha256_file(layout.application / "run_seal.json"),
        },
        "score": {
            "protocol": score["scoring_protocol"],
            "window_count": score["window_count"],
            "unit_count": score["unit_count"],
        },
        "lag": {
            "protocol": lag["lag_protocol"],
            "input_case_count": lag["input_case_count"],
        },
        "completion_semantics": (
            "operational_pipeline_complete_not_application_quality_threshold"
        ),
        "complete": True,
    }


async def _apply_only(
    *,
    config_path: Path,
    output_root: Path,
    windows_file: Path | None,
) -> dict[str, Any]:
    """Run and seal the application stage; open no withheld input."""

    resolved = _load_and_validate_config(config_path)
    layout = RunLayout.from_root(output_root)
    subset = None if windows_file is None else load_window_subset(windows_file)
    application = await _run_application(
        resolved=resolved,
        layout=layout,
        smoke=False,
        window_subset=subset,
    )
    return {
        "schema_version": "mv_law_application_summary_v1",
        "mode": "subset" if subset is not None else "full",
        "window_subset": None if subset is None else subset.name,
        "output_dir": str(layout.root),
        "application": {
            "sealed": True,
            "window_count": len(application["assignments"].assignments),
            "seal_sha256": sha256_file(layout.application / "run_seal.json"),
        },
        "scored": False,
    }


async def _run_application(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
    smoke: bool,
    window_subset: WindowSubset | None = None,
) -> dict[str, Any]:
    blind_verification = verify_blind_application_bundle(
        resolved.application_manifest,
        expected_manifest_sha256=RETAINED_APPLICATION_MANIFEST_SHA256,
        expected_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    )
    with application_run_lock(layout.application):
        return await _run_application_locked(
            resolved=resolved,
            layout=layout,
            smoke=smoke,
            blind_verification=blind_verification,
            window_subset=window_subset,
        )


async def _run_application_locked(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
    smoke: bool,
    blind_verification: dict[str, Any],
    window_subset: WindowSubset | None = None,
) -> dict[str, Any]:
    layout.application.mkdir(parents=True, exist_ok=True)
    seal_path = layout.application / "run_seal.json"
    sealed = seal_path.exists()
    if sealed:
        seal = verify_application_seal(layout.application)
        if seal.input_closure_sha256 != blind_verification["input_closure_sha256"]:
            raise RuntimeError(
                "sealed application belongs to a different input closure"
            )
    contract_path = layout.application / "run_contract.json"
    contract_exists = contract_path.exists()
    if sealed and not contract_exists:
        raise RuntimeError("sealed application has no run contract")
    allow_initialization = not contract_exists and not sealed
    assignments = _initialize_or_verify_assignments(
        resolved=resolved,
        layout=layout,
        smoke=smoke,
        allow_create=allow_initialization,
        window_subset=window_subset,
    )
    all_complete = _all_window_markers_exist(
        application_dir=layout.application,
        assignments=assignments,
    )
    rule_run = resolved.config.executor == "rule_applier"
    locks: dict[str, dict[str, Any]]
    credential: DeepInfraCredential | LocalEndpointCredential | None
    if rule_run:
        # No provider: the lock names the rule set instead of a model.
        locks = {
            route.alias: {"executor": RULE_BASELINE_VERSION, "request_model": "none"}
            for route in resolved.config.models
        }
        credential = None
    else:
        locks, credential = _initialize_or_verify_locks(
            resolved=resolved,
            layout=layout,
            allow_create=allow_initialization,
        )
    contract = build_run_contract(
        reviewer_config_path=resolved.source_path,
        provider_profiles_path=resolved.provider_profiles,
        application_manifest_path=resolved.application_manifest,
        blind_input_closure_sha256=blind_verification["input_closure_sha256"],
        assignments=assignments,
        provider_locks=locks,
        response_protocol=resolved.config.response_protocol,
        scoring_protocol=resolved.config.scoring_protocol,
        jobs=resolved.config.jobs,
        plan_path_concurrency=resolved.config.plan_path_concurrency,
        information_condition=resolved.config.information_condition,
    )
    initialize_or_verify_run_contract(
        application_dir=layout.application,
        contract=contract,
    )

    if sealed:
        assert seal is not None
        if seal.run_contract_sha256 != contract.contract_sha256:
            raise RuntimeError("sealed application belongs to a different run contract")
        return {"assignments": assignments, "contract": contract}

    if rule_run:
        await run_checkpointed_application(
            manifest_path=resolved.application_manifest,
            output_dir=layout.application,
            assignments=assignments,
            runners={route.alias: NoModelRunner() for route in assignments.models},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256=blind_verification["input_closure_sha256"],
            jobs=resolved.config.jobs,
            plan_path_concurrency=resolved.config.plan_path_concurrency,
            lock_already_held=True,
            executor="rule_applier",
            dependency_planner=resolved.config.dependency_planner,
        )
        return {"assignments": assignments, "contract": contract}

    # The supplied-targets condition is the one labelled exception to the
    # blind boundary: it reads the reviewed target keys before the seal.
    oracle_targets = (
        _load_supplied_targets(resolved)
        if resolved.config.information_condition == "oracle_targets"
        else None
    )
    # Plans reused from a sealed donor run; the donor's seal is named in the
    # run configuration and therefore bound by the run contract.
    plan_donor = (
        None
        if resolved.config.plan_donor_seal_sha256 is None
        else PlanDonor.load(
            expected_seal_sha256=resolved.config.plan_donor_seal_sha256,
        )
    )
    needs_generation = not all_complete
    local = _uses_local_endpoints(resolved)
    if not all_complete and credential is None:
        credential = (
            acquire_local_credential() if local else acquire_deepinfra_credential()
        )
    if needs_generation:
        assert credential is not None
        for route in resolved.config.models:
            if local:
                assert isinstance(credential, LocalEndpointCredential)
                verify_current_local_endpoints(
                    profiles_path=resolved.provider_profiles,
                    profile_name=route.profile,
                    credential=credential,
                    lock=load_matching_local_lock(
                        profiles_path=resolved.provider_profiles,
                        profile_name=route.profile,
                        lock_path=layout.provider_locks / f"{route.alias}.json",
                    ),
                    observation_log=(
                        layout.application / "endpoint_observations.jsonl"
                    ),
                )
            else:
                assert isinstance(credential, DeepInfraCredential)
                verify_current_deepinfra_pin(
                    profiles_path=resolved.provider_profiles,
                    profile_name=route.profile,
                    credential=credential,
                )
            _announce_model_lock(
                alias=route.alias,
                profile=route.profile,
                request_model=str(locks[route.alias]["request_model"]),
            )
    if all_complete:
        runners = {}
        assigned_aliases = {
            assignment.model_alias for assignment in assignments.assignments
        }
        try:
            for route in assignments.models:
                finalizer_arguments = {
                    "telemetry_path": (
                        layout.application / "telemetry" / f"{route.alias}.jsonl"
                    ),
                    "journal_dir": layout.application / "responses" / route.alias,
                    "telemetry_session_id": contract.contract_sha256,
                    "routing_identity": route.alias,
                    "require_journal_outcomes": route.alias in assigned_aliases,
                }
                if local:
                    runners[route.alias] = build_telemetry_finalizer_for_profile(
                        profile=load_local_runtime_profile(
                            profiles_path=resolved.provider_profiles,
                            profile_name=route.profile,
                        ),
                        **finalizer_arguments,
                    )
                else:
                    runners[route.alias] = build_deepinfra_telemetry_finalizer(
                        profiles_path=resolved.provider_profiles,
                        profile_name=route.profile,
                        **finalizer_arguments,
                    )
        except BaseException:
            for runner in runners.values():
                runner.close_telemetry_writer()
            raise
    else:
        assert credential is not None
        build_runner = build_local_runner if local else build_deepinfra_runner
        runners = {
            route.alias: build_runner(
                profiles_path=resolved.provider_profiles,
                profile_name=route.profile,
                credential=credential,
                max_parallel_requests=route.max_parallel_requests,
                telemetry_path=(
                    layout.application / "telemetry" / f"{route.alias}.jsonl"
                ),
                telemetry_session_id=contract.contract_sha256,
                routing_identity=route.alias,
            )
            for route in assignments.models
        }
    await run_checkpointed_application(
        manifest_path=resolved.application_manifest,
        output_dir=layout.application,
        assignments=assignments,
        runners=runners,
        contract_sha256=contract.contract_sha256,
        input_closure_sha256=blind_verification["input_closure_sha256"],
        jobs=resolved.config.jobs,
        plan_path_concurrency=resolved.config.plan_path_concurrency,
        lock_already_held=True,
        executor=resolved.config.executor,
        dependency_planner=resolved.config.dependency_planner,
        direct_edit_max_characters=resolved.config.direct_edit_max_characters,
        given_targets_check=resolved.config.given_targets_check,
        record_transaction_changes=resolved.config.record_transaction_changes,
        plan_runner=None if plan_donor is None else DonorPlanRunner(plan_donor),
        run_notes=None if plan_donor is None else plan_donor.summary,
        oracle_targets=oracle_targets,
    )
    return {"assignments": assignments, "contract": contract}


def _initialize_or_verify_assignments(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
    smoke: bool,
    allow_create: bool,
    window_subset: WindowSubset | None = None,
) -> WindowAssignmentManifest:
    manifest = load_model(
        resolved.application_manifest,
        BlindApplicationManifest,
    )
    windows = list(manifest.windows)
    manifest_sha256 = sha256_file(resolved.application_manifest)
    if smoke and window_subset is not None:
        raise RuntimeError("the smoke run takes no window subset")
    if window_subset is not None:
        # The subset names windows of the blind manifest only; no withheld
        # input is read to resolve it.
        wanted = set(window_subset.window_keys)
        windows = [
            window for window in windows if canonical_window_key(window) in wanted
        ]
        unknown = sorted(
            wanted.difference(canonical_window_key(window) for window in windows)
        )
        if unknown:
            raise RuntimeError(
                "window subset names windows that the application manifest "
                "does not hold: " + ", ".join(unknown)
            )
    if smoke:
        full = assign_windows(
            windows=windows,
            manifest_path=resolved.application_manifest,
            blind_manifest_sha256=manifest_sha256,
            models=resolved.config.models,
        )
        smallest = min(
            full.assignments,
            key=lambda item: (
                item.estimated_input_bytes,
                item.unit_count,
                item.window_key,
            ),
        )
        windows = [
            window
            for window in windows
            if canonical_window_key(window) == smallest.window_key
        ]
        if len(windows) != 1:
            raise RuntimeError("could not resolve deterministic smoke window")
    expected = assign_windows(
        windows=windows,
        manifest_path=resolved.application_manifest,
        blind_manifest_sha256=manifest_sha256,
        models=resolved.config.models,
    )
    if layout.assignment.exists():
        existing = load_assignment_manifest(layout.assignment)
        if existing != expected:
            raise RuntimeError(
                "window assignments differ from this run mode or config; "
                "use a fresh output directory"
            )
        return existing
    if not allow_create:
        raise FileNotFoundError(
            "existing run contract is missing window_assignments.json"
        )
    write_assignment_manifest(expected, layout.assignment)
    return expected


def _initialize_or_verify_locks(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
    allow_create: bool,
) -> tuple[
    dict[str, dict[str, Any]],
    DeepInfraCredential | LocalEndpointCredential | None,
]:
    if layout.provider_locks.exists():
        if layout.provider_locks.is_symlink() or not layout.provider_locks.is_dir():
            raise RuntimeError(
                f"provider lock path is not a safe directory: {layout.provider_locks}"
            )
    elif allow_create:
        layout.provider_locks.mkdir(parents=True)
    else:
        raise FileNotFoundError("existing run contract has no provider_locks directory")
    local = _uses_local_endpoints(resolved)
    credential: DeepInfraCredential | LocalEndpointCredential | None = None
    locks: dict[str, dict[str, Any]] = {}
    for route in resolved.config.models:
        lock_path = layout.provider_locks / f"{route.alias}.json"
        lock: Any
        if lock_path.exists():
            load_lock = (
                load_matching_local_lock if local else load_matching_deepinfra_lock
            )
            lock = load_lock(
                profiles_path=resolved.provider_profiles,
                profile_name=route.profile,
                lock_path=lock_path,
            )
        else:
            if not allow_create:
                raise FileNotFoundError(
                    f"existing run contract is missing provider lock: {route.alias}"
                )
            if local:
                credential = credential or acquire_local_credential()
                assert isinstance(credential, LocalEndpointCredential)
                lock = verify_and_write_local_lock(
                    profiles_path=resolved.provider_profiles,
                    profile_name=route.profile,
                    credential=credential,
                    lock_path=lock_path,
                )
            else:
                credential = credential or acquire_deepinfra_credential()
                assert isinstance(credential, DeepInfraCredential)
                lock = verify_and_write_deepinfra_lock(
                    profiles_path=resolved.provider_profiles,
                    profile_name=route.profile,
                    credential=credential,
                    lock_path=lock_path,
                )
        locks[route.alias] = lock.model_dump(mode="json")
    return locks, credential


def _load_supplied_targets(
    resolved: ResolvedReviewerRunConfig,
) -> dict[tuple[str, str, str, str | None, str], list[str]]:
    """Reviewed target keys per unit, for the supplied-targets condition only."""

    verify_reviewer_bundle(resolved.application_manifest.parent)
    manifest = load_model(resolved.evaluation_manifest, EvaluationManifest)
    return {
        (
            window.law.lower(),
            window.from_date,
            window.to_date,
            unit.document_id,
            unit.unit_id,
        ): list(unit.expected_target_keys)
        for window in manifest.windows
        for unit in window.source_units
    }


def _uses_local_endpoints(resolved: ResolvedReviewerRunConfig) -> bool:
    """Say whether the run's models are self-hosted; mixing routes is refused."""

    kinds = {
        is_local_profile(
            profiles_path=resolved.provider_profiles,
            profile_name=route.profile,
        )
        for route in resolved.config.models
    }
    if len(kinds) != 1:
        raise RuntimeError(
            "a run uses either hosted or self-hosted profiles, not both"
        )
    return kinds.pop()


def _all_window_markers_exist(
    *,
    application_dir: Path,
    assignments: WindowAssignmentManifest,
) -> bool:
    return all(
        (
            application_dir
            / assignment.law
            / "windows"
            / assignment.window_key
            / "completion.json"
        ).is_file()
        for assignment in assignments.assignments
    )


def _run_score(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
) -> dict[str, Any]:
    from mv_law.repro.scoring import score_legacy_sealed_run

    _verify_current_application_contract(resolved=resolved, layout=layout)
    verify_reviewer_bundle(resolved.application_manifest.parent)
    return score_legacy_sealed_run(
        application_run_dir=layout.application,
        application_manifest_path=resolved.application_manifest,
        evaluation_manifest_path=resolved.evaluation_manifest,
        assignment_manifest_path=layout.assignment,
        output_dir=layout.score,
    )


def _run_lag(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
    standalone: bool = False,
) -> dict[str, Any]:
    from mv_law.repro.lag import reproduce_lag

    if standalone:
        verify_reviewer_bundle(resolved.application_manifest.parent)
        return reproduce_lag(
            manifest_path=resolved.lag_manifest,
            output_dir=layout.lag,
        )
    _seal, contract = _verify_current_application_contract(
        resolved=resolved,
        layout=layout,
    )
    verify_reviewer_bundle(resolved.application_manifest.parent)
    return reproduce_lag(
        manifest_path=resolved.lag_manifest,
        output_dir=layout.lag,
        application_seal_sha256=sha256_file(layout.application / "run_seal.json"),
        run_contract_sha256=contract.contract_sha256,
    )


def _verify_current_application_contract(
    *,
    resolved: ResolvedReviewerRunConfig,
    layout: RunLayout,
) -> tuple[RunSeal, RunContract]:
    """Prove later phases still execute under the sealed application code.

    The rebuilt contract covers the application closure only, so a change to
    the scoring closure does not make a sealed run unscorable.
    """

    seal = verify_application_seal(layout.application)
    contract = load_run_contract(layout.application / "run_contract.json")
    assignments = load_assignment_manifest(layout.assignment)
    blind_verification = verify_blind_application_bundle(
        resolved.application_manifest,
        expected_manifest_sha256=RETAINED_APPLICATION_MANIFEST_SHA256,
        expected_closure_sha256=RETAINED_BLIND_APPLICATION_CLOSURE_SHA256,
    )
    current = build_run_contract(
        reviewer_config_path=resolved.source_path,
        provider_profiles_path=resolved.provider_profiles,
        application_manifest_path=resolved.application_manifest,
        blind_input_closure_sha256=blind_verification["input_closure_sha256"],
        assignments=assignments,
        provider_locks=contract.provider_locks,
        response_protocol=resolved.config.response_protocol,
        scoring_protocol=resolved.config.scoring_protocol,
        jobs=resolved.config.jobs,
        plan_path_concurrency=resolved.config.plan_path_concurrency,
        information_condition=resolved.config.information_condition,
    )
    if current != contract:
        raise RuntimeError(
            "current application code, dependencies, config, or inputs differ "
            "from the sealed application run contract"
        )
    if seal.run_contract_sha256 != contract.contract_sha256:
        raise RuntimeError("application seal belongs to a different run contract")
    if seal.input_closure_sha256 != blind_verification["input_closure_sha256"]:
        raise RuntimeError("application seal belongs to a different input closure")
    return seal, contract


def inspect_run_status(layout: RunLayout) -> dict[str, Any]:
    from mv_law.repro.lag import verify_lag_result
    from mv_law.repro.scoring import verify_legacy_score

    assignments: WindowAssignmentManifest | None = None
    assignment_state = "not_started"
    if layout.assignment.exists() or layout.assignment.is_symlink():
        try:
            assignments = load_assignment_manifest(layout.assignment)
        except Exception as exc:
            assignment_state = f"invalid:{type(exc).__name__}"
        else:
            assignment_state = "verified"
    completed: list[str] = []
    invalid_markers: list[str] = []
    unresolved_failures: list[str] = []
    models: dict[str, dict[str, int]] = {}
    contract_sha256: str | None = None
    contract_state = "not_started"
    if (layout.application / "run_contract.json").is_file():
        try:
            contract_sha256 = load_run_contract(
                layout.application / "run_contract.json"
            ).contract_sha256
        except Exception:
            contract_state = "invalid"
        else:
            contract_state = "verified"
    if assignments is not None:
        for route in assignments.models:
            models[route.alias] = {"assigned": 0, "completed": 0, "open": 0}
        for assignment in assignments.assignments:
            marker = (
                layout.application
                / assignment.law
                / "windows"
                / assignment.window_key
                / "completion.json"
            )
            failure = layout.application / "failures" / f"{assignment.window_key}.json"
            models[assignment.model_alias]["assigned"] += 1
            if marker.is_file():
                try:
                    if contract_sha256 is None:
                        raise RuntimeError("run contract is unavailable")
                    verify_window_checkpoint(
                        application_dir=layout.application,
                        assignment=assignment,
                        assignment_sha256=assignments.assignment_sha256,
                        contract_sha256=contract_sha256,
                    )
                except Exception:
                    invalid_markers.append(assignment.window_key)
                    models[assignment.model_alias]["open"] += 1
                else:
                    completed.append(assignment.window_key)
                    models[assignment.model_alias]["completed"] += 1
            else:
                models[assignment.model_alias]["open"] += 1
                if failure.is_file():
                    unresolved_failures.append(assignment.window_key)

    seal_state = _verified_state(
        layout.application / "run_seal.json",
        lambda: verify_application_seal(layout.application),
    )
    seal_sha256 = (
        sha256_file(layout.application / "run_seal.json")
        if seal_state == "verified"
        else None
    )
    score_completion = layout.score / "score_completion.json"
    if score_completion.exists() and (
        seal_state != "verified"
        or assignment_state != "verified"
        or contract_state != "verified"
    ):
        score_state = "invalid:UpstreamState"
    else:
        score_state = _verified_state(
            score_completion,
            lambda: verify_legacy_score(
                layout.score,
                expected_application_seal_sha256=seal_sha256,
                expected_assignment_sha256=(
                    None if assignments is None else assignments.assignment_sha256
                ),
            ),
        )
    lag_completion = layout.lag / "lag_completion.json"
    standalone_lag = _is_standalone_lag_completion(lag_completion)
    if (
        lag_completion.exists()
        and not standalone_lag
        and (seal_state != "verified" or contract_state != "verified")
    ):
        lag_state = "invalid:UpstreamState"
    else:
        lag_state = _verified_state(
            lag_completion,
            lambda: verify_lag_result(
                layout.lag,
                expected_application_seal_sha256=seal_sha256,
                expected_run_contract_sha256=contract_sha256,
                require_unbound=standalone_lag,
            ),
        )
    response_count = (
        sum(1 for _ in (layout.application / "responses").rglob("*.json"))
        if (layout.application / "responses").is_dir()
        else 0
    )
    total = 0 if assignments is None else len(assignments.assignments)
    return {
        "schema_version": "mv_law_run_status_v1",
        "output_dir": str(layout.root),
        "application": {
            "state": seal_state,
            "run_contract_state": contract_state,
            "assignment_state": assignment_state,
            "assigned_windows": total,
            "completed_windows": len(completed),
            "open_windows": total - len(completed),
            "invalid_window_markers": sorted(invalid_markers),
            "unresolved_failure_windows": sorted(unresolved_failures),
            "journaled_structured_outcomes": response_count,
            "models": models,
        },
        "score": {"state": score_state},
        "lag": {"state": lag_state},
        "complete": (
            seal_state == "verified"
            and score_state == "verified"
            and lag_state == "verified"
            and total > 0
            and len(completed) == total
            and not invalid_markers
        ),
    }


def _is_standalone_lag_completion(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("application_seal_sha256") is None
        and payload.get("run_contract_sha256") is None
    )


def _verified_state(
    completion_path: Path,
    verifier: Any,
) -> str:
    if not completion_path.exists():
        return "not_started"
    try:
        verifier()
    except Exception as exc:
        return f"invalid:{type(exc).__name__}"
    return "verified"


def _load_and_validate_config(path: Path) -> ResolvedReviewerRunConfig:
    resolved = load_reviewer_config(path)
    required = {
        "application manifest": resolved.application_manifest,
        "provider profiles": resolved.provider_profiles,
    }
    missing = [
        label for label, candidate in required.items() if not candidate.is_file()
    ]
    if missing:
        raise FileNotFoundError("missing configured files: " + ", ".join(missing))
    return resolved


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _announce_model_lock(*, alias: str, profile: str, request_model: str) -> None:
    print(
        f"MODEL LOCK alias={alias} profile={profile} request_model={request_model}",
        file=sys.stderr,
        flush=True,
    )


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))


__all__ = ["RunLayout", "build_parser", "inspect_run_status", "main"]
