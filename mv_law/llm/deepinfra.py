"""DeepInfra model pinning and credential-free provider lock records.

The inference credential is read only from an injected environment mapping.  It
is never stored on either the model specification or the resulting lock record.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEEPINFRA_OPENAI_API_BASE = "https://api.deepinfra.com/v1/openai"
DEEPINFRA_MODELS_API_BASE = "https://api.deepinfra.com/models"
DEEPINFRA_DEFAULT_API_KEY_ENV = "DEEPINFRA_TOKEN"
DEEPINFRA_LOCK_SCHEMA_VERSION = "mv_law_deepinfra_provider_lock_v1"


class DeepInfraModelVerificationError(RuntimeError):
    """The configured model pin no longer matches DeepInfra metadata."""


class DeepInfraModelSpec(BaseModel):
    """Expected, reviewer-controlled properties of one DeepInfra model pin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    version: str = Field(min_length=1)
    context_window: int = Field(gt=0)
    # Provider-advertised capability. The reviewer request cap is the separate
    # LLMProviderProfile.max_output_tokens and remains fixed at 16,384.
    max_output_tokens: int = Field(gt=0)
    quantization: str | None = Field(default=None, min_length=1)
    required_tags: tuple[str, ...] = ()
    required_openai_input_fields: tuple[str, ...] = (
        "max_tokens",
        "messages",
        "model",
        "reasoning_effort",
        "response_format",
        "seed",
        "stream",
        "stream_options",
        "temperature",
        "top_k",
        "top_p",
    )
    allow_deprecated: bool = False

    @field_validator("model", "version")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("model identifiers must not be blank")
        if ":" in normalized:
            raise ValueError(
                "model and version must be separate fields; ':' is reserved for "
                "the exact DeepInfra request identifier"
            )
        return normalized

    @field_validator("required_tags", "required_openai_input_fields")
    @classmethod
    def validate_unique_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(value.strip() for value in values)
        if any(not value for value in normalized):
            raise ValueError("required capability names must not be blank")
        if len(set(normalized)) != len(normalized):
            raise ValueError("required capability names must be unique")
        return normalized

    @property
    def request_model(self) -> str:
        """Exact model identifier sent to DeepInfra for every generation."""

        return f"{self.model}:{self.version}"


class DeepInfraProviderLock(BaseModel):
    """Serializable proof that a configured DeepInfra model pin was checked."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_deepinfra_provider_lock_v1"] = (
        DEEPINFRA_LOCK_SCHEMA_VERSION
    )
    provider: Literal["deepinfra"] = "deepinfra"
    api_base: Literal["https://api.deepinfra.com/v1/openai"] = DEEPINFRA_OPENAI_API_BASE
    model: str
    version: str
    request_model: str
    default_version_at_verification: str
    available_versions: tuple[str, ...]
    context_window: int
    max_output_tokens: int
    quantization: str | None
    deprecated: bool | str | None
    replaced_by: str | None
    tags: tuple[str, ...]
    openai_input_fields: tuple[str, ...]
    model_metadata_url: str
    versions_url: str
    openai_schema_url: str
    model_metadata_sha256: str
    versions_sha256: str
    openai_schema_sha256: str
    verified_at_utc: datetime


def verify_deepinfra_model(
    spec: DeepInfraModelSpec,
    *,
    environ: Mapping[str, str] | None = None,
    api_key_env: str = DEEPINFRA_DEFAULT_API_KEY_ENV,
    timeout_seconds: float = 20.0,
    urlopen: Callable[..., Any] | None = None,
) -> DeepInfraProviderLock:
    """Fetch current public metadata and fail closed on a model-pin mismatch.

    The API key is optional for the public metadata endpoints.  When present it
    is taken from ``environ`` and used only as an Authorization header; it is
    deliberately absent from errors, model objects, and the returned lock.
    """

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    environment = os.environ if environ is None else environ
    token = environment.get(api_key_env)
    opener = urllib.request.urlopen if urlopen is None else urlopen
    escaped_model = urllib.parse.quote(spec.model, safe="")
    metadata_url = f"{DEEPINFRA_MODELS_API_BASE}/{escaped_model}"
    versions_url = f"{metadata_url}/versions"
    schema_url = f"{metadata_url}/schema/openai-chat-completions"

    metadata, metadata_bytes = _fetch_json(
        metadata_url,
        token=token,
        timeout_seconds=timeout_seconds,
        urlopen=opener,
    )
    versions, versions_bytes = _fetch_json(
        versions_url,
        token=token,
        timeout_seconds=timeout_seconds,
        urlopen=opener,
    )
    openai_schema, schema_bytes = _fetch_json(
        schema_url,
        token=token,
        timeout_seconds=timeout_seconds,
        urlopen=opener,
    )
    if not isinstance(metadata, Mapping):
        raise DeepInfraModelVerificationError(
            "DeepInfra model metadata was not a JSON object"
        )
    if not isinstance(versions, Sequence) or isinstance(versions, (str, bytes)):
        raise DeepInfraModelVerificationError(
            "DeepInfra model versions metadata was not a JSON array"
        )
    if not isinstance(openai_schema, Mapping):
        raise DeepInfraModelVerificationError(
            "DeepInfra OpenAI schema metadata was not a JSON object"
        )

    observed_model = metadata.get("model_name")
    if observed_model != spec.model:
        raise _mismatch("model", spec.model, observed_model)
    default_version = metadata.get("version")
    if not isinstance(default_version, str) or not default_version:
        raise DeepInfraModelVerificationError(
            "DeepInfra model metadata omitted the default version"
        )
    available_versions = tuple(
        version
        for item in versions
        if isinstance(item, Mapping)
        and isinstance((version := item.get("version")), str)
        and version
    )
    if spec.version not in available_versions:
        raise DeepInfraModelVerificationError(
            f"configured DeepInfra version is unavailable: {spec.version!r}"
        )

    observed_context = metadata.get("max_tokens")
    if observed_context != spec.context_window:
        raise _mismatch("context_window", spec.context_window, observed_context)
    observed_output = metadata.get("max_output_tokens")
    if observed_output != spec.max_output_tokens:
        raise _mismatch("max_output_tokens", spec.max_output_tokens, observed_output)
    observed_quantization = metadata.get("quantization")
    if spec.quantization is not None and observed_quantization != spec.quantization:
        raise _mismatch("quantization", spec.quantization, observed_quantization)

    deprecated = metadata.get("deprecated")
    replaced_by = metadata.get("replaced_by")
    if not spec.allow_deprecated and deprecated not in (None, False, ""):
        raise DeepInfraModelVerificationError(
            f"configured DeepInfra model is deprecated: {deprecated!r}"
        )
    if not spec.allow_deprecated and replaced_by not in (None, ""):
        raise DeepInfraModelVerificationError(
            f"configured DeepInfra model has replacement {replaced_by!r}"
        )

    tags = _string_tuple(metadata.get("tags"), field="tags")
    missing_tags = sorted(set(spec.required_tags).difference(tags))
    if missing_tags:
        raise DeepInfraModelVerificationError(
            "DeepInfra model metadata is missing required tags: "
            + ", ".join(missing_tags)
        )
    fields_in = openai_schema.get("fields_in")
    if not isinstance(fields_in, Sequence) or isinstance(fields_in, (str, bytes)):
        raise DeepInfraModelVerificationError(
            "DeepInfra OpenAI schema omitted fields_in"
        )
    input_fields = tuple(
        name
        for item in fields_in
        if isinstance(item, Mapping)
        and isinstance((name := item.get("name")), str)
        and name
    )
    missing_fields = sorted(
        set(spec.required_openai_input_fields).difference(input_fields)
    )
    if missing_fields:
        raise DeepInfraModelVerificationError(
            "DeepInfra OpenAI schema is missing required input fields: "
            + ", ".join(missing_fields)
        )

    return DeepInfraProviderLock(
        model=spec.model,
        version=spec.version,
        request_model=spec.request_model,
        default_version_at_verification=default_version,
        available_versions=available_versions,
        context_window=spec.context_window,
        max_output_tokens=spec.max_output_tokens,
        quantization=(
            observed_quantization if isinstance(observed_quantization, str) else None
        ),
        deprecated=deprecated if isinstance(deprecated, (bool, str)) else None,
        replaced_by=replaced_by if isinstance(replaced_by, str) else None,
        tags=tags,
        openai_input_fields=input_fields,
        model_metadata_url=metadata_url,
        versions_url=versions_url,
        openai_schema_url=schema_url,
        model_metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
        versions_sha256=hashlib.sha256(versions_bytes).hexdigest(),
        openai_schema_sha256=hashlib.sha256(schema_bytes).hexdigest(),
        verified_at_utc=datetime.now(UTC),
    )


def write_deepinfra_provider_lock(
    lock: DeepInfraProviderLock,
    path: Path | str,
) -> None:
    """Atomically write a provider lock without any credential material."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    payload = lock.model_dump_json(indent=2) + "\n"
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_deepinfra_provider_lock(path: Path | str) -> DeepInfraProviderLock:
    """Load and strictly validate a previously written provider lock."""

    return DeepInfraProviderLock.model_validate_json(
        Path(path).read_text(encoding="utf-8")
    )


def _fetch_json(
    url: str,
    *,
    token: str | None,
    timeout_seconds: float,
    urlopen: Callable[..., Any],
) -> tuple[Any, bytes]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "mv-law-reviewer/1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise DeepInfraModelVerificationError(
            f"DeepInfra metadata request failed with HTTP {exc.code}: {url}"
        ) from None
    except (OSError, urllib.error.URLError) as exc:
        raise DeepInfraModelVerificationError(
            f"DeepInfra metadata request failed: {url}: {type(exc).__name__}"
        ) from None
    try:
        return json.loads(raw.decode("utf-8")), raw
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise DeepInfraModelVerificationError(
            f"DeepInfra metadata response was not valid UTF-8 JSON: {url}"
        ) from None


def _string_tuple(value: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise DeepInfraModelVerificationError(
            f"DeepInfra model metadata field {field!r} was not an array"
        )
    if any(not isinstance(item, str) or not item for item in value):
        raise DeepInfraModelVerificationError(
            f"DeepInfra model metadata field {field!r} contained invalid values"
        )
    return tuple(value)


def _mismatch(
    field: str, expected: Any, observed: Any
) -> DeepInfraModelVerificationError:
    return DeepInfraModelVerificationError(
        f"DeepInfra {field} mismatch: expected={expected!r} observed={observed!r}"
    )


__all__ = [
    "DEEPINFRA_DEFAULT_API_KEY_ENV",
    "DEEPINFRA_LOCK_SCHEMA_VERSION",
    "DEEPINFRA_MODELS_API_BASE",
    "DEEPINFRA_OPENAI_API_BASE",
    "DeepInfraModelSpec",
    "DeepInfraModelVerificationError",
    "DeepInfraProviderLock",
    "load_deepinfra_provider_lock",
    "verify_deepinfra_model",
    "write_deepinfra_provider_lock",
]
