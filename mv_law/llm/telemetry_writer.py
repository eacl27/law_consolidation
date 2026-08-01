"""One ordered append descriptor with bounded observational durability lag."""

from __future__ import annotations

import json
import os
import queue
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

OBSERVATIONAL_SYNC_INTERVAL_SECONDS = 2.0
CRITICAL_GROUP_COMMIT_SECONDS = 0.01
WRITER_ACK_TIMEOUT_SECONDS = 120.0
WRITER_QUEUE_MAX_ROWS = 8_192
_LATENCY_WINDOW = 2_048


class TelemetryWriterError(RuntimeError):
    """Raised when ordered telemetry cannot be appended and made durable."""


@dataclass
class _WriterItem:
    kind: str
    sequence: int | None = None
    encoded: bytes | None = None
    critical: bool = False
    acknowledgement: threading.Event | None = None
    errors: list[BaseException] = field(default_factory=list)


class OrderedTelemetryWriter:
    """Serialize rows and batch observational fsync without dropping events."""

    def __init__(
        self,
        *,
        path: Path,
        initial_durable_sequence: int,
        sync_interval_seconds: float = OBSERVATIONAL_SYNC_INTERVAL_SECONDS,
        queue_max_rows: int = WRITER_QUEUE_MAX_ROWS,
    ) -> None:
        if initial_durable_sequence < 0:
            raise ValueError("initial durable sequence cannot be negative")
        if sync_interval_seconds <= 0 or sync_interval_seconds > 2.0:
            raise ValueError("telemetry sync interval must be in (0, 2] seconds")
        if queue_max_rows < 1:
            raise ValueError("telemetry writer queue must be positive")
        self.path = path
        self.health_path = path.with_name(f"{path.stem}.health.json")
        self.sync_interval_seconds = sync_interval_seconds
        self._queue: queue.Queue[_WriterItem] = queue.Queue(
            maxsize=queue_max_rows
        )
        self._lock = threading.Lock()
        self._last_enqueued_sequence = initial_durable_sequence
        self._last_appended_sequence = initial_durable_sequence
        self._last_durable_sequence = initial_durable_sequence
        self._max_backlog = 0
        self._backpressure_count = 0
        self._append_count = 0
        self._sync_count = 0
        self._append_latencies = deque(maxlen=_LATENCY_WINDOW)
        self._sync_latencies = deque(maxlen=_LATENCY_WINDOW)
        self._writer_error: str | None = None
        self._started_utc = datetime.now(UTC).isoformat()
        self._closed = False
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or self.health_path.is_symlink():
            raise TelemetryWriterError("telemetry writer path is a symlink")
        self._thread = threading.Thread(
            target=self._run,
            name=f"mv-law-telemetry-{os.getpid()}",
            daemon=True,
        )
        self._thread.start()

    def append(
        self,
        *,
        sequence: int,
        encoded: bytes,
        critical: bool,
    ) -> None:
        if not encoded.endswith(b"\n"):
            raise ValueError("telemetry row must end in a newline")
        item = self.enqueue(
            sequence=sequence,
            encoded=encoded,
            critical=critical,
        )
        if item.acknowledgement is not None:
            self.wait(item)

    def enqueue(
        self,
        *,
        sequence: int,
        encoded: bytes,
        critical: bool,
    ) -> _WriterItem:
        if not encoded.endswith(b"\n"):
            raise ValueError("telemetry row must end in a newline")
        acknowledgement = threading.Event() if critical else None
        item = _WriterItem(
            kind="row",
            sequence=sequence,
            encoded=encoded,
            critical=critical,
            acknowledgement=acknowledgement,
        )
        with self._lock:
            self._raise_if_unavailable_locked()
            if sequence != self._last_enqueued_sequence + 1:
                raise TelemetryWriterError(
                    "telemetry writer sequence is not contiguous"
                )
            self._last_enqueued_sequence = sequence
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._backpressure_count += 1
            self._queue.put(item)
        with self._lock:
            self._max_backlog = max(self._max_backlog, self._queue.qsize())
        return item

    def wait(self, item: _WriterItem) -> None:
        if item.acknowledgement is None:
            return
        self._wait_for_acknowledgement(item)

    def drain(self) -> None:
        item = _WriterItem(
            kind="drain",
            acknowledgement=threading.Event(),
        )
        with self._lock:
            self._raise_if_unavailable_locked()
        self._put_command(item)
        self._wait_for_acknowledgement(item)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._raise_if_unavailable_locked()
        item = _WriterItem(
            kind="close",
            acknowledgement=threading.Event(),
        )
        self._put_command(item)
        self._wait_for_acknowledgement(item)
        self._thread.join(timeout=WRITER_ACK_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            raise TelemetryWriterError("telemetry writer did not stop")
        with self._lock:
            self._closed = True
        try:
            self._persist_health()
        except Exception as exc:
            raise TelemetryWriterError(
                "could not persist closed telemetry writer health"
            ) from exc

    def health_snapshot(self) -> dict[str, Any]:
        with self._lock:
            append_values = list(self._append_latencies)
            sync_values = list(self._sync_latencies)
            return {
                "schema_version": "mv_law_ordered_telemetry_writer_health_v1",
                "status": (
                    "error"
                    if self._writer_error is not None
                    else "closed"
                    if self._closed
                    else "ok"
                ),
                "started_utc": self._started_utc,
                "observed_utc": datetime.now(UTC).isoformat(),
                "path": str(self.path),
                "sync_interval_seconds": self.sync_interval_seconds,
                "backlog": self._queue.qsize(),
                "max_backlog": self._max_backlog,
                "backpressure_count": self._backpressure_count,
                "last_enqueued_sequence": self._last_enqueued_sequence,
                "last_appended_sequence": self._last_appended_sequence,
                "last_durable_sequence": self._last_durable_sequence,
                "append_latency_ms": _latency_summary(append_values),
                "sync_latency_ms": _latency_summary(sync_values),
                "append_count": self._append_count,
                "sync_count": self._sync_count,
                "writer_error": self._writer_error,
                "dropped_critical_events": 0,
            }

    def _run(self) -> None:
        descriptor: int | None = None
        pending_critical: list[_WriterItem] = []
        try:
            descriptor = os.open(
                self.path,
                os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
            )
            next_sync = time.monotonic() + self.sync_interval_seconds
            while True:
                timeout = max(0.0, next_sync - time.monotonic())
                try:
                    item = self._queue.get(timeout=timeout)
                except queue.Empty:
                    if self._needs_sync():
                        self._sync(descriptor, pending_critical)
                    next_sync = time.monotonic() + self.sync_interval_seconds
                    continue
                if item.kind == "row":
                    self._append_row(descriptor, item)
                    if item.critical:
                        pending_critical.append(item)
                        group_deadline = (
                            time.monotonic() + CRITICAL_GROUP_COMMIT_SECONDS
                        )
                        deferred_command: _WriterItem | None = None
                        while time.monotonic() < group_deadline:
                            try:
                                following = self._queue.get(
                                    timeout=max(
                                        0.0,
                                        group_deadline - time.monotonic(),
                                    )
                                )
                            except queue.Empty:
                                break
                            if following.kind != "row":
                                deferred_command = following
                                break
                            self._append_row(descriptor, following)
                            if following.critical:
                                pending_critical.append(following)
                        self._sync(descriptor, pending_critical)
                        if deferred_command is not None:
                            self._sync(descriptor, pending_critical)
                            self._acknowledge(deferred_command)
                            if deferred_command.kind == "close":
                                break
                        next_sync = time.monotonic() + self.sync_interval_seconds
                    elif time.monotonic() >= next_sync:
                        self._sync(descriptor, pending_critical)
                        next_sync = time.monotonic() + self.sync_interval_seconds
                    continue
                if item.kind in {"drain", "close"}:
                    self._sync(descriptor, pending_critical)
                    self._acknowledge(item)
                    if item.kind == "close":
                        break
                    next_sync = time.monotonic() + self.sync_interval_seconds
                    continue
                raise TelemetryWriterError(
                    f"unknown telemetry writer command: {item.kind}"
                )
        except BaseException as exc:  # noqa: BLE001 - wake every durability waiter
            with self._lock:
                self._writer_error = f"{type(exc).__name__}: {exc}"
            for item in pending_critical:
                self._acknowledge(item, error=exc)
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._acknowledge(item, error=exc)
            try:
                self._persist_health()
            except BaseException:
                pass
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def _append_row(self, descriptor: int, item: _WriterItem) -> None:
        assert item.sequence is not None
        assert item.encoded is not None
        before = time.perf_counter()
        written = os.write(descriptor, item.encoded)
        elapsed = time.perf_counter() - before
        if written != len(item.encoded):
            raise OSError("short append while writing telemetry")
        with self._lock:
            self._last_appended_sequence = item.sequence
            self._append_count += 1
            self._append_latencies.append(elapsed)

    def _needs_sync(self) -> bool:
        with self._lock:
            return self._last_appended_sequence > self._last_durable_sequence

    def _sync(
        self,
        descriptor: int,
        pending_critical: list[_WriterItem],
    ) -> None:
        needs_sync = self._needs_sync()
        if needs_sync:
            before = time.perf_counter()
            os.fsync(descriptor)
            elapsed = time.perf_counter() - before
            with self._lock:
                self._last_durable_sequence = self._last_appended_sequence
                self._sync_count += 1
                self._sync_latencies.append(elapsed)
        self._persist_health()
        for item in pending_critical:
            self._acknowledge(item)
        pending_critical.clear()

    def _persist_health(self) -> None:
        payload = self.health_snapshot()
        encoded = (
            json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        temporary = self.health_path.with_name(
            f".{self.health_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            descriptor = os.open(
                temporary,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
            )
            try:
                if os.write(descriptor, encoded) != len(encoded):
                    raise OSError(
                        "short write while recording telemetry writer health"
                    )
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            os.replace(temporary, self.health_path)
            directory_descriptor = os.open(self.health_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        finally:
            temporary.unlink(missing_ok=True)

    def _put_command(self, item: _WriterItem) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._backpressure_count += 1
            self._queue.put(item)

    def _wait_for_acknowledgement(self, item: _WriterItem) -> None:
        assert item.acknowledgement is not None
        if not item.acknowledgement.wait(timeout=WRITER_ACK_TIMEOUT_SECONDS):
            raise TelemetryWriterError(
                "telemetry durability acknowledgement timed out"
            )
        if item.errors:
            raise TelemetryWriterError(
                f"telemetry writer failed: {type(item.errors[0]).__name__}: "
                f"{item.errors[0]}"
            ) from item.errors[0]
        with self._lock:
            self._raise_if_unavailable_locked()

    def _acknowledge(
        self,
        item: _WriterItem,
        *,
        error: BaseException | None = None,
    ) -> None:
        if error is not None:
            item.errors.append(error)
        if item.acknowledgement is not None:
            item.acknowledgement.set()

    def _raise_if_unavailable_locked(self) -> None:
        if self._writer_error is not None:
            raise TelemetryWriterError(self._writer_error)
        if self._closed:
            raise TelemetryWriterError("telemetry writer is closed")


def _latency_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "latest": 0.0,
            "mean": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "latest": round(values[-1] * 1000, 6),
        "mean": round(statistics.fmean(values) * 1000, 6),
        "max": round(max(values) * 1000, 6),
    }


__all__ = [
    "OBSERVATIONAL_SYNC_INTERVAL_SECONDS",
    "OrderedTelemetryWriter",
    "TelemetryWriterError",
]
