from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from mv_law.llm import StructuredLLM, output_schema_sha256

TModel = TypeVar("TModel", bound=BaseModel)
_JOURNAL_SCHEMA = "mv_law_structured_response_journal_v1"


class JournalingStructuredLLM:
    """Content-addressed, contract-bound replay for accepted structured calls.

    The journal is operational state in an ignored run directory. It never
    crosses model, prompt, input, or protocol contracts, and an entry is made
    durable only after the response validates against the requested schema.
    """

    def __init__(
        self,
        *,
        runner: StructuredLLM,
        journal_dir: Path,
        contract_sha256: str,
        model_alias: str,
    ) -> None:
        self._runner = runner
        self._journal_dir = journal_dir.resolve()
        self._contract_sha256 = _require_sha256(contract_sha256)
        self._model_alias = _require_nonblank(model_alias, "model_alias")
        self._locks: dict[str, asyncio.Lock] = {}
        self._locks_guard = asyncio.Lock()

    async def run_structured_messages(
        self,
        *,
        role: str,
        extractor_name: str | None = None,
        step_name: str | None = None,
        prompt_name: str,
        prompt_version: str,
        messages: list[dict[str, str]],
        output_type: type[TModel],
        timeout_override_seconds: float | None = None,
        logical_request_id: str | None = None,
    ) -> TModel:
        request = {
            "contract_sha256": self._contract_sha256,
            "model_alias": self._model_alias,
            "role": role,
            "extractor_name": extractor_name,
            "step_name": step_name,
            "prompt_name": prompt_name,
            "prompt_version": prompt_version,
            "messages": messages,
            "output_schema_sha256": output_schema_sha256(output_type),
            "logical_request_id": logical_request_id,
        }
        request_sha256 = _canonical_sha256(request)
        lock = await self._lock_for(request_sha256)
        async with lock:
            entry_path = self._entry_path(request_sha256)
            if entry_path.exists():
                return self._load_entry(
                    entry_path=entry_path,
                    request=request,
                    request_sha256=request_sha256,
                    output_type=output_type,
                )

            response = await self._runner.run_structured_messages(
                role=role,
                extractor_name=extractor_name,
                step_name=step_name,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
                messages=messages,
                output_type=output_type,
                timeout_override_seconds=timeout_override_seconds,
                logical_request_id=logical_request_id,
            )
            validated = (
                response
                if isinstance(response, output_type)
                else output_type.model_validate(response)
            )
            payload = {
                "schema_version": _JOURNAL_SCHEMA,
                "request_sha256": request_sha256,
                "request": request,
                "response": validated.model_dump(mode="json"),
                "response_sha256": _canonical_sha256(
                    validated.model_dump(mode="json")
                ),
            }
            _atomic_write_json(entry_path, payload)
            return validated

    async def _lock_for(self, key: str) -> asyncio.Lock:
        async with self._locks_guard:
            return self._locks.setdefault(key, asyncio.Lock())

    def _entry_path(self, request_sha256: str) -> Path:
        return self._journal_dir / request_sha256[:2] / f"{request_sha256}.json"

    def _load_entry(
        self,
        *,
        entry_path: Path,
        request: dict[str, Any],
        request_sha256: str,
        output_type: type[TModel],
    ) -> TModel:
        if entry_path.is_symlink() or not entry_path.is_file():
            raise RuntimeError(
                f"unsafe structured-response journal entry: {entry_path}"
            )
        try:
            payload = json.loads(entry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"invalid structured-response journal entry: {entry_path}"
            ) from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != _JOURNAL_SCHEMA
            or payload.get("request_sha256") != request_sha256
            or payload.get("request") != request
            or not isinstance(payload.get("response"), dict)
            or payload.get("response_sha256")
            != _canonical_sha256(payload["response"])
        ):
            raise RuntimeError(
                f"structured-response journal entry changed: {entry_path}"
            )
        return output_type.model_validate(payload["response"])


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError("contract_sha256 must be a lowercase SHA-256 digest")
    return value


def _require_nonblank(value: str, label: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{label} must not be blank")
    return normalized


__all__ = ["JournalingStructuredLLM"]
