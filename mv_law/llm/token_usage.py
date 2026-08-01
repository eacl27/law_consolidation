from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

TELEMETRY_SCHEMA_VERSION = "mv_law_llm_request_telemetry_v1"
TOKEN_USAGE_SUMMARY_SCHEMA_VERSION = "mv_law_token_usage_summary_v1"
TOKEN_USAGE_SUMMARY_NAME = "token_usage_summary.json"
_MISSING_DIMENSION = "__missing__"


class TokenUsageSummaryError(RuntimeError):
    """Raised when exact token accounting cannot be built or persisted."""


@dataclass
class _UsageBucket:
    provider_call_attempt_count: int = 0
    successful_provider_call_count: int = 0
    instrumented_successful_provider_call_count: int = 0
    usage_reported_successful_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    def add_attempt(self) -> None:
        self.provider_call_attempt_count += 1

    def add_success(
        self,
        *,
        instrumented: bool,
        token_counts: tuple[int, int, int] | None,
    ) -> None:
        self.successful_provider_call_count += 1
        if instrumented:
            self.instrumented_successful_provider_call_count += 1
        if token_counts is None:
            return
        self.usage_reported_successful_call_count += 1
        self.input_tokens += token_counts[0]
        self.output_tokens += token_counts[1]
        self.total_tokens += token_counts[2]

    def as_payload(self) -> dict[str, Any]:
        missing_usage = (
            self.successful_provider_call_count
            - self.usage_reported_successful_call_count
        )
        no_response = (
            self.provider_call_attempt_count
            - self.instrumented_successful_provider_call_count
        )
        if missing_usage < 0 or no_response < 0:
            raise TokenUsageSummaryError("token-usage bucket counters underflow")
        return {
            "provider_call_attempt_count": self.provider_call_attempt_count,
            "successful_provider_call_count": (
                self.successful_provider_call_count
            ),
            "instrumented_successful_provider_call_count": (
                self.instrumented_successful_provider_call_count
            ),
            "usage_reported_successful_call_count": (
                self.usage_reported_successful_call_count
            ),
            "usage_missing_successful_call_count": missing_usage,
            "no_response_provider_call_count": no_response,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class TokenUsageAccumulator:
    """Incrementally account for provider calls without counting terminal totals."""

    source_row_count: int = 0
    source_last_sequence: int = 0
    legacy_start_event_count: int = 0
    start_event_count: int = 0
    instrumented_start_event_count: int = 0
    _overall: _UsageBucket = field(default_factory=_UsageBucket)
    _breakdowns: dict[str, dict[str, _UsageBucket]] = field(
        default_factory=lambda: {
            "stage": defaultdict(_UsageBucket),
            "endpoint": defaultdict(_UsageBucket),
            "call_kind": defaultdict(_UsageBucket),
            "worker_attempt": defaultdict(_UsageBucket),
            "runtime_attempt": defaultdict(_UsageBucket),
            "execution_epoch_id": defaultdict(_UsageBucket),
        }
    )
    _provider_calls: dict[str, dict[str, str]] = field(default_factory=dict)
    _successful_provider_calls: set[str] = field(default_factory=set)

    def add_row(self, row: Mapping[str, Any]) -> None:
        expected_sequence = self.source_last_sequence + 1
        if (
            row.get("schema_version") != TELEMETRY_SCHEMA_VERSION
            or row.get("sequence") != expected_sequence
        ):
            raise TokenUsageSummaryError(
                "telemetry schema/sequence mismatch at "
                f"sequence {expected_sequence}"
            )
        self.source_row_count += 1
        self.source_last_sequence = expected_sequence

        event = row.get("event")
        provider_call_id = row.get("provider_call_id")
        if event == "start":
            self.start_event_count += 1
            if _nonempty_string(provider_call_id) is not None:
                self.instrumented_start_event_count += 1
            else:
                self.legacy_start_event_count += 1
            return

        if event == "provider_call":
            call_id = _required_nonempty_string(
                provider_call_id,
                field_name="provider_call_id",
                sequence=expected_sequence,
            )
            if call_id in self._provider_calls:
                raise TokenUsageSummaryError(
                    f"duplicate provider_call_id at sequence {expected_sequence}"
                )
            dimensions = _row_dimensions(row)
            self._provider_calls[call_id] = dimensions
            self._overall.add_attempt()
            self._add_attempt_to_breakdowns(dimensions)
            return

        if event != "success":
            return

        token_counts = _successful_token_counts(row.get("token_counts"))
        call_id = _nonempty_string(provider_call_id)
        instrumented = call_id is not None
        if instrumented:
            assert call_id is not None
            if call_id in self._successful_provider_calls:
                raise TokenUsageSummaryError(
                    f"duplicate provider success at sequence {expected_sequence}"
                )
            dimensions = self._provider_calls.get(call_id)
            if dimensions is None:
                raise TokenUsageSummaryError(
                    "provider success has no preceding provider_call event at "
                    f"sequence {expected_sequence}"
                )
            if dimensions != _row_dimensions(row):
                raise TokenUsageSummaryError(
                    "provider success dimensions disagree with its call at "
                    f"sequence {expected_sequence}"
                )
            self._successful_provider_calls.add(call_id)
        else:
            dimensions = _row_dimensions(row)

        self._overall.add_success(
            instrumented=instrumented,
            token_counts=token_counts,
        )
        self._add_success_to_breakdowns(
            dimensions,
            instrumented=instrumented,
            token_counts=token_counts,
        )

    def summary(
        self,
        *,
        telemetry_path: Path,
        run_status: str | None = None,
    ) -> dict[str, Any]:
        overall = self._overall.as_payload()
        successful_calls = overall["successful_provider_call_count"]
        usage_reported = overall["usage_reported_successful_call_count"]
        no_response = overall["no_response_provider_call_count"]
        usage_complete = successful_calls == usage_reported
        instrumentation_complete = (
            self.start_event_count == self.instrumented_start_event_count
        )
        unattributed_worker = self._breakdowns["worker_attempt"].get(
            _MISSING_DIMENSION
        )
        unattributed_runtime = self._breakdowns["runtime_attempt"].get(
            _MISSING_DIMENSION
        )
        unattributed_worker_count = (
            0
            if unattributed_worker is None
            else (
                unattributed_worker.provider_call_attempt_count
                + unattributed_worker.successful_provider_call_count
                - unattributed_worker.instrumented_successful_provider_call_count
            )
        )
        unattributed_runtime_count = (
            0
            if unattributed_runtime is None
            else (
                unattributed_runtime.provider_call_attempt_count
                + unattributed_runtime.successful_provider_call_count
                - unattributed_runtime.instrumented_successful_provider_call_count
            )
        )
        attempt_attribution_complete = (
            unattributed_worker_count == 0 and unattributed_runtime_count == 0
        )
        cost_coverage_complete = (
            instrumentation_complete
            and usage_complete
            and no_response == 0
        )
        breakdowns = {
            dimension: {
                name: bucket.as_payload()
                for name, bucket in sorted(groups.items())
            }
            for dimension, groups in self._breakdowns.items()
        }
        payload: dict[str, Any] = {
            "schema_version": TOKEN_USAGE_SUMMARY_SCHEMA_VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source": {
                "path": telemetry_path.name,
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "row_count": self.source_row_count,
                "last_sequence": self.source_last_sequence,
                "aggregation_rule": (
                    "sum each event=success provider response exactly once; "
                    "never sum cumulative terminal/error token_counts"
                ),
            },
            "scope": "provider_calls_observed_in_this_run_directory",
            "run_status": run_status,
            "usage_complete_for_successful_calls": usage_complete,
            "provider_call_instrumentation_complete": instrumentation_complete,
            "attempt_attribution_complete": attempt_attribution_complete,
            "unattributed_worker_call_count": unattributed_worker_count,
            "unattributed_runtime_call_count": unattributed_runtime_count,
            "cost_token_coverage_complete": cost_coverage_complete,
            "legacy_uninstrumented_start_event_count": (
                self.legacy_start_event_count
            ),
            **overall,
            "breakdowns": breakdowns,
            "notes": {
                "successful_totals": (
                    "Exact provider-reported usage for successful responses, "
                    "including structured repairs and transport-retry successes."
                ),
                "no_response_calls": (
                    "Calls without a successful response have unknown token "
                    "usage and are excluded from token totals."
                ),
            },
        }
        return payload

    def _add_attempt_to_breakdowns(self, dimensions: Mapping[str, str]) -> None:
        for dimension, value in dimensions.items():
            self._breakdowns[dimension][value].add_attempt()

    def _add_success_to_breakdowns(
        self,
        dimensions: Mapping[str, str],
        *,
        instrumented: bool,
        token_counts: tuple[int, int, int] | None,
    ) -> None:
        for dimension, value in dimensions.items():
            self._breakdowns[dimension][value].add_success(
                instrumented=instrumented,
                token_counts=token_counts,
            )


class DurableTokenUsageTracker:
    """Accumulate durable telemetry and flush its derived summary explicitly."""

    def __init__(
        self,
        *,
        telemetry_path: Path,
        summary_path: Path | None = None,
        run_status: str | None = "running",
    ) -> None:
        self.telemetry_path = telemetry_path
        self.summary_path = (
            telemetry_path.with_name(TOKEN_USAGE_SUMMARY_NAME)
            if summary_path is None
            else summary_path
        )
        self.run_status = run_status
        self._lock = threading.RLock()
        self.accumulator = load_token_usage_accumulator(telemetry_path)

    def add_row(self, row: Mapping[str, Any]) -> None:
        """Validate and account for one row already appended to durable JSONL."""

        with self._lock:
            self.accumulator.add_row(row)

    def flush(
        self,
        *,
        run_status: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist an exact snapshot of the in-memory accumulator."""

        with self._lock:
            if run_status is not None:
                self.run_status = run_status
            summary = self.accumulator.summary(
                telemetry_path=self.telemetry_path,
                run_status=self.run_status,
            )
            _write_json_atomic(self.summary_path, summary)
            return summary

    def write(self) -> dict[str, Any]:
        """Backward-compatible alias for an explicit summary flush."""

        return self.flush()


def load_token_usage_accumulator(path: Path) -> TokenUsageAccumulator:
    accumulator = TokenUsageAccumulator()
    for row in read_telemetry_rows(path):
        accumulator.add_row(row)
    return accumulator


def build_token_usage_summary(
    telemetry_path: Path,
    *,
    run_status: str | None = None,
) -> dict[str, Any]:
    return load_token_usage_accumulator(telemetry_path).summary(
        telemetry_path=telemetry_path,
        run_status=run_status,
    )


def write_token_usage_summary(
    telemetry_path: Path,
    *,
    summary_path: Path | None = None,
    run_status: str | None = None,
) -> dict[str, Any]:
    destination = (
        telemetry_path.with_name(TOKEN_USAGE_SUMMARY_NAME)
        if summary_path is None
        else summary_path
    )
    payload = build_token_usage_summary(
        telemetry_path,
        run_status=run_status,
    )
    _write_json_atomic(destination, payload)
    return payload


def read_telemetry_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if path.is_symlink() or not path.is_file():
        raise TokenUsageSummaryError(
            f"telemetry path is not a regular file: {path}"
        )
    rows: list[dict[str, Any]] = []
    try:
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.endswith(b"\n"):
                    raise TokenUsageSummaryError(
                        "telemetry has an unterminated crash tail at "
                        f"line {line_number}: {path}"
                    )
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise TokenUsageSummaryError(
                        f"telemetry contains invalid JSON at line "
                        f"{line_number}: {path}"
                    ) from exc
                if not isinstance(row, dict):
                    raise TokenUsageSummaryError(
                        f"telemetry row is not an object at line "
                        f"{line_number}: {path}"
                    )
                rows.append(row)
    except OSError as exc:
        raise TokenUsageSummaryError(f"unable to read telemetry: {path}") from exc
    return rows


def make_provider_call_id(
    *,
    telemetry_session_id: str,
    request_id: str,
    invocation_id: str,
    call_index: int,
) -> str:
    encoded = (
        f"{telemetry_session_id}\0{invocation_id}\0"
        f"{request_id}\0{call_index}".encode("utf-8")
    )
    return hashlib.sha256(encoded).hexdigest()


def _row_dimensions(row: Mapping[str, Any]) -> dict[str, str]:
    return {
        dimension: _nonempty_string(row.get(dimension)) or _MISSING_DIMENSION
        for dimension in (
            "stage",
            "endpoint",
            "call_kind",
            "worker_attempt",
            "runtime_attempt",
            "execution_epoch_id",
        )
    }


def _successful_token_counts(
    raw: Any,
) -> tuple[int, int, int] | None:
    if not isinstance(raw, Mapping):
        return None
    values: list[int] = []
    for field_name in ("input_tokens", "output_tokens", "total_tokens"):
        value = raw.get(field_name)
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            return None
        values.append(value)
    return values[0], values[1], values[2]


def _nonempty_string(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _required_nonempty_string(
    value: Any,
    *,
    field_name: str,
    sequence: int,
) -> str:
    result = _nonempty_string(value)
    if result is None:
        raise TokenUsageSummaryError(
            f"{field_name} is absent at sequence {sequence}"
        )
    return result


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists() and (path.is_symlink() or not path.is_file()):
        raise TokenUsageSummaryError(
            f"token summary destination is not a regular file: {path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            written = stream.write(encoded)
            if written != len(encoded):
                raise OSError("short write while writing token summary")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except OSError as exc:
        raise TokenUsageSummaryError(
            f"unable to write token summary: {path}"
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)


__all__: Sequence[str] = [
    "DurableTokenUsageTracker",
    "TOKEN_USAGE_SUMMARY_NAME",
    "TOKEN_USAGE_SUMMARY_SCHEMA_VERSION",
    "TokenUsageAccumulator",
    "TokenUsageSummaryError",
    "build_token_usage_summary",
    "make_provider_call_id",
    "read_telemetry_rows",
    "write_token_usage_summary",
]
