from __future__ import annotations

import asyncio
import hashlib
import inspect
import io
import json
import math
import os
import threading
import time
import urllib.error
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mv_law.llm.deepinfra import (
    DEEPINFRA_OPENAI_API_BASE,
    DeepInfraModelSpec,
)
from mv_law.llm.telemetry_writer import (
    OrderedTelemetryWriter,
    TelemetryWriterError,
)
from mv_law.llm.token_usage import (
    DurableTokenUsageTracker,
    TokenUsageSummaryError,
    make_provider_call_id,
)

ProviderKind = Literal["openai_compatible", "deepinfra", "openai", "anthropic"]
StructuredOutputMode = Literal["json_schema"]
RoutingPolicy = Literal["stable_hash_v1", "available_sticky_v1"]
TModel = TypeVar("TModel", bound=BaseModel)
CompletionCallable = Callable[..., Awaitable[Any]]
GenerationAdmissionHook = Callable[[str, str], Awaitable[None]]
StreamChunkBuilderCallable = Callable[..., Any]
RetrySleepCallable = Callable[[float], Awaitable[None]]

DEFAULT_PROVIDER_PROFILES_PATH = Path(__file__).with_name("provider_profiles.yaml")
PROFILE_ENV_VAR = "MV_LAW_LLM_PROFILE"
ADMISSION_PROGRESS_INTERVAL_SECONDS = 15.0
GENERATION_CONNECT_TIMEOUT_SECONDS = 120.0
ASYNC_STREAM_CLOSE_TIMEOUT_SECONDS = 2.0
UTF8_PREFLIGHT_BASE_OVERHEAD = 1024
UTF8_PREFLIGHT_PER_MESSAGE_OVERHEAD = 128

_REQUEST_PARAMETER_ALLOWLIST: dict[ProviderKind, frozenset[str]] = {
    "openai_compatible": frozenset(
        {"temperature", "top_p", "max_tokens", "seed", "extra_body"}
    ),
    "deepinfra": frozenset(
        {"temperature", "top_p", "max_tokens", "seed", "extra_body"}
    ),
    "openai": frozenset({"reasoning_effort", "max_completion_tokens"}),
    "anthropic": frozenset({"max_tokens"}),
}


class LLMProviderError(RuntimeError):
    """Base error for the provider-neutral structured LLM layer."""


class LLMProviderConfigurationError(LLMProviderError):
    """Raised when a selected provider cannot be called as configured."""


class LLMProviderCallError(LLMProviderError):
    """Raised when the assigned deployment cannot complete a call."""


class LLMStructuredResponseError(LLMProviderError):
    """A received model response remained invalid after fixed schema repairs."""


class LLMContextBudgetError(LLMProviderError):
    """Raised before generation when a request cannot fit without truncation."""


class LLMDeadlineBudgetError(LLMProviderCallError):
    """Raised before a provider call when its full timeout no longer fits."""


class LLMDeploymentConfig(BaseModel):
    """One concrete endpoint for a provider profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    api_base: str | None = None
    max_parallel_requests: int | None = Field(default=None, gt=0)
    routing_weight: int = Field(default=1, gt=0)
    runtime_condition: str = Field(default="unspecified", min_length=1)

    @field_validator("api_base")
    @classmethod
    def validate_api_base(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("api_base must be an HTTP(S) URL")
        return normalized

    @field_validator("runtime_condition")
    @classmethod
    def validate_runtime_condition(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("runtime_condition must not be blank")
        return normalized


class LLMStreamingProgressConfig(BaseModel):
    """Opt-in streaming and durable, content-free progress observations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    progress_interval_seconds: float = Field(default=15.0, gt=0)
    stale_after_seconds: float = Field(default=120.0, gt=0)

    @model_validator(mode="after")
    def validate_progress_cadence(self) -> LLMStreamingProgressConfig:
        if self.stale_after_seconds < self.progress_interval_seconds:
            raise ValueError(
                "stale_after_seconds cannot be below progress_interval_seconds"
            )
        return self


class LLMProviderProfile(BaseModel):
    """Provider-specific model, request parameters, and same-provider endpoints."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    provider: ProviderKind
    model: str = Field(min_length=1)
    revision: str | None = Field(default=None, min_length=1)
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int = Field(gt=0)
    stage_max_output_tokens: dict[str, int] = Field(default_factory=dict)
    stage_output_token_ceilings: dict[str, int] = Field(
        default_factory=dict,
        exclude_if=lambda ceilings: not ceilings,
    )
    stage_service_timeout_seconds: dict[str, float] = Field(
        default_factory=dict,
        exclude_if=lambda timeouts: not timeouts,
    )
    context_safety_margin: int = Field(default=1024, ge=0)
    timeout_seconds: float | None = Field(gt=0)
    max_parallel_requests: int = Field(gt=0)
    max_structured_repair_retries: int = Field(default=2, ge=0, le=5)
    max_transport_retries: int = Field(default=1, ge=0, le=3)
    retry_timeouts: bool = True
    allow_deployment_failover: bool = False
    routing_policy: RoutingPolicy = "stable_hash_v1"
    routing_identity: str | None = Field(default=None, min_length=1)
    context_clamp_output_tokens: bool = Field(
        default=False,
        exclude_if=lambda enabled: not enabled,
    )
    streaming_progress: LLMStreamingProgressConfig | None = Field(
        default=None,
        exclude_if=lambda config: config is None,
    )
    api_key_env: str | None = Field(default=None, min_length=1)
    deepinfra_model_spec: DeepInfraModelSpec | None = Field(default=None)
    structured_output: StructuredOutputMode = "json_schema"
    # Where the length bounds of answer strings are enforced. "in_schema" sends
    # them to the server inside the response schema. "validated_after_parsing"
    # leaves them out of the schema that the server enforces and checks them
    # when the answer is parsed. The second form exists because a server may
    # enforce a length-bounded string with a grammar that has no escape
    # sequences: the model then cannot write a double quote, a backslash or a
    # line break inside the string, and an attempt to do so ends the string and
    # can run into endless whitespace (observed with vLLM 0.19.0).
    schema_string_bounds: Literal["in_schema", "validated_after_parsing"] = Field(
        default="in_schema",
        exclude_if=lambda value: value == "in_schema",
    )
    request_params: dict[str, Any]
    deployments: tuple[LLMDeploymentConfig, ...] = Field(min_length=1)

    @field_validator("routing_identity")
    @classmethod
    def validate_routing_identity(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("routing_identity must not be blank")
        return value

    @model_validator(mode="after")
    def validate_provider_contract(self) -> LLMProviderProfile:
        allowed = _REQUEST_PARAMETER_ALLOWLIST[self.provider]
        unsupported = sorted(set(self.request_params).difference(allowed))
        if unsupported:
            raise ValueError(
                f"unsupported request parameters for {self.provider}: "
                + ", ".join(unsupported)
            )

        token_parameter = (
            "max_completion_tokens" if self.provider == "openai" else "max_tokens"
        )
        if self.request_params.get(token_parameter) != self.max_output_tokens:
            raise ValueError(
                f"{token_parameter} must equal max_output_tokens "
                f"({self.max_output_tokens})"
            )

        invalid_stage_limits = sorted(
            stage
            for stage, tokens in self.stage_max_output_tokens.items()
            if tokens <= 0
        )
        if invalid_stage_limits:
            raise ValueError(
                "stage output reserves must be positive: "
                + ", ".join(invalid_stage_limits)
            )
        invalid_stage_ceilings = sorted(
            stage
            for stage, tokens in self.stage_output_token_ceilings.items()
            if tokens <= 0
        )
        if invalid_stage_ceilings:
            raise ValueError(
                "stage output ceilings must be positive: "
                + ", ".join(invalid_stage_ceilings)
            )
        unknown_ceiling_stages = sorted(
            set(self.stage_output_token_ceilings).difference(
                self.stage_max_output_tokens
            )
        )
        if unknown_ceiling_stages:
            raise ValueError(
                "stage output ceilings require stage initial limits: "
                + ", ".join(unknown_ceiling_stages)
            )
        invalid_stage_service_timeouts = sorted(
            stage
            for stage, seconds in self.stage_service_timeout_seconds.items()
            if not math.isfinite(seconds) or seconds <= 0
        )
        if invalid_stage_service_timeouts:
            raise ValueError(
                "stage service timeouts must be finite and positive: "
                + ", ".join(invalid_stage_service_timeouts)
            )
        unknown_timeout_stages = sorted(
            set(self.stage_service_timeout_seconds).difference(
                self.stage_max_output_tokens
            )
        )
        if unknown_timeout_stages:
            raise ValueError(
                "stage service timeouts require stage initial limits: "
                + ", ".join(unknown_timeout_stages)
            )
        ceilings_below_initial = sorted(
            stage
            for stage, ceiling in self.stage_output_token_ceilings.items()
            if ceiling < self.stage_max_output_tokens[stage]
        )
        if ceilings_below_initial:
            raise ValueError(
                "stage output ceilings cannot be below stage initial limits: "
                + ", ".join(ceilings_below_initial)
            )
        ceilings_above_profile_max = sorted(
            stage
            for stage, ceiling in self.stage_output_token_ceilings.items()
            if ceiling > self.max_output_tokens
        )
        if ceilings_above_profile_max:
            raise ValueError(
                "stage output ceilings cannot exceed max_output_tokens: "
                + ", ".join(ceilings_above_profile_max)
            )

        if self.context_window is not None:
            if self.max_output_tokens > self.context_window:
                raise ValueError("max_output_tokens cannot exceed context_window")
            oversized_stages = sorted(
                stage
                for stage, tokens in self.stage_max_output_tokens.items()
                if tokens + self.context_safety_margin > self.context_window
            )
            if oversized_stages:
                raise ValueError(
                    "stage output reserve exceeds context window: "
                    + ", ".join(oversized_stages)
                )
            oversized_ceilings = sorted(
                stage
                for stage, tokens in self.stage_output_token_ceilings.items()
                if tokens + self.context_safety_margin > self.context_window
            )
            if oversized_ceilings:
                raise ValueError(
                    "stage output ceiling exceeds context window: "
                    + ", ".join(oversized_ceilings)
                )
        if self.context_clamp_output_tokens:
            if self.provider != "openai_compatible" or self.context_window is None:
                raise ValueError(
                    "context_clamp_output_tokens requires an openai_compatible "
                    "profile with context_window"
                )
            if self.stage_output_token_ceilings:
                raise ValueError(
                    "context_clamp_output_tokens is a one-shot policy and cannot "
                    "be combined with stage_output_token_ceilings"
                )
        if self.streaming_progress is not None and self.provider not in {
            "openai_compatible",
            "deepinfra",
        }:
            raise ValueError(
                "streaming_progress is supported only for OpenAI-compatible "
                "streaming profiles"
            )

        names = [deployment.name for deployment in self.deployments]
        if len(names) != len(set(names)):
            raise ValueError("deployment names must be unique within a profile")
        if self.allow_deployment_failover:
            raise ValueError(
                "allow_deployment_failover must be false; retries stay on the "
                "assigned deployment"
            )

        if self.provider == "openai_compatible":
            missing_bases = [
                deployment.name
                for deployment in self.deployments
                if deployment.api_base is None
            ]
            if missing_bases:
                raise ValueError(
                    "openai_compatible deployments require api_base: "
                    + ", ".join(missing_bases)
                )
            bases = [deployment.api_base for deployment in self.deployments]
            if len(bases) != len(set(bases)):
                raise ValueError("deployment api_base values must be unique")
            if self.api_key_env is None:
                raise ValueError(
                    "openai_compatible profiles require api_key_env; credentials "
                    "must be injected and are never replaced with a built-in dummy"
                )
            if self.deepinfra_model_spec is not None:
                raise ValueError(
                    "deepinfra_model_spec requires provider='deepinfra'"
                )
        elif self.provider == "deepinfra":
            if self.api_key_env is None:
                raise ValueError("deepinfra profiles require api_key_env")
            configured_bases = [
                deployment.name
                for deployment in self.deployments
                if deployment.api_base is not None
            ]
            if configured_bases:
                raise ValueError(
                    "deepinfra uses the fixed HTTPS provider endpoint; api_base "
                    "must not be configured on deployments"
                )
            spec = self.deepinfra_model_spec
            if spec is None:
                raise ValueError("deepinfra profiles require deepinfra_model_spec")
            profile_pin = (
                self.model,
                self.revision,
                self.context_window,
            )
            spec_pin = (
                spec.model,
                spec.version,
                spec.context_window,
            )
            if profile_pin != spec_pin:
                raise ValueError(
                    "deepinfra profile model/revision/context fields must "
                    "exactly match deepinfra_model_spec"
                )
            if spec.max_output_tokens < self.max_output_tokens:
                raise ValueError(
                    "DeepInfra's advertised model output capability is below "
                    "the fixed 16,384-token reviewer request cap"
                )
            runtime_input_fields = {
                "max_tokens",
                "messages",
                "model",
                "response_format",
            }
            for parameter, value in self.request_params.items():
                if parameter == "extra_body":
                    if isinstance(value, Mapping):
                        runtime_input_fields.update(value)
                else:
                    runtime_input_fields.add(parameter)
            if self.streaming_progress is not None:
                runtime_input_fields.update({"stream", "stream_options"})
            undeclared_runtime_fields = sorted(
                runtime_input_fields.difference(
                    spec.required_openai_input_fields
                )
            )
            if undeclared_runtime_fields:
                raise ValueError(
                    "deepinfra_model_spec.required_openai_input_fields must "
                    "cover every field sent at runtime: "
                    + ", ".join(undeclared_runtime_fields)
                )
            required_stage_caps = {
                "step1_plan": 16_384,
                "canonical_apply_rewrite": 16_384,
                "canonical_apply_rewrite_reflect": 4_096,
            }
            mismatched_caps = {
                stage: self.stage_max_output_tokens.get(stage)
                for stage, required in required_stage_caps.items()
                if self.stage_max_output_tokens.get(stage) != required
            }
            if self.max_output_tokens != 16_384 or mismatched_caps:
                raise ValueError(
                    "deepinfra profiles require fixed single-response caps: "
                    "step1_plan=16384, canonical_apply_rewrite=16384, "
                    "canonical_apply_rewrite_reflect=4096"
                )
            if self.stage_output_token_ceilings:
                raise ValueError(
                    "deepinfra profiles forbid output-cap escalation and "
                    "continuation"
                )
            if self.context_clamp_output_tokens:
                raise ValueError(
                    "deepinfra profiles use fixed stage caps and cannot clamp or "
                    "increase output limits"
                )
            extra_body = self.request_params.get("extra_body")
            if extra_body is not None and (
                not isinstance(extra_body, Mapping)
                or (
                    "reasoning_effort" in extra_body
                    and extra_body.get("reasoning_effort") != "none"
                )
            ):
                raise ValueError(
                    "when configured, DeepInfra reasoning_effort must be 'none'"
                )
        else:
            if self.api_key_env is None:
                raise ValueError(f"{self.provider} profiles require api_key_env")
            if self.deepinfra_model_spec is not None:
                raise ValueError(
                    "deepinfra_model_spec requires provider='deepinfra'"
                )
            configured_bases = [
                deployment.name
                for deployment in self.deployments
                if deployment.api_base is not None
            ]
            if configured_bases:
                raise ValueError(
                    f"{self.provider} deployments must use the provider API; "
                    "api_base is not allowed"
                )

        return self


class LLMProviderProfiles(BaseModel):
    """Named profiles and the profile used when no override is supplied."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_profile: str = Field(min_length=1)
    profiles: dict[str, LLMProviderProfile]

    @model_validator(mode="after")
    def validate_profile_names(self) -> LLMProviderProfiles:
        if self.default_profile not in self.profiles:
            raise ValueError(f"default profile {self.default_profile!r} is not defined")
        mismatches = sorted(
            key for key, profile in self.profiles.items() if key != profile.name
        )
        if mismatches:
            raise ValueError(
                "profile mapping keys must match profile names: "
                + ", ".join(mismatches)
            )
        return self


class FreeTextReply(BaseModel):
    """The text of a reply to a request that has no response schema.

    A request whose output type is this model, or a subclass of it, is sent
    without ``response_format``: the server does not constrain the reply, and
    the assistant's text is kept unchanged in ``text``. There is no JSON
    parsing and no structured repair; a reply without text is an error of the
    structured kind, like an unparseable structured reply. Every other request
    is sent exactly as before.
    """

    model_config = ConfigDict(extra="forbid")

    text: str


def is_free_text_output(output_type: type[BaseModel]) -> bool:
    """Whether a request with this output type is sent without a response schema."""

    return isinstance(output_type, type) and issubclass(output_type, FreeTextReply)


class StructuredLLM(Protocol):
    """Small structured-completion contract used by application steps."""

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
    ) -> TModel: ...


@dataclass(frozen=True)
class _RequestTelemetryContext:
    fingerprint: str
    request_id: str
    invocation_id: str
    role: str
    stage: str


@dataclass
class _LogicalRequestRoute:
    """Deterministic home plus the endpoint assigned for physical generation."""

    home: LLMDeploymentConfig
    candidates: tuple[LLMDeploymentConfig, ...]
    assigned: LLMDeploymentConfig | None

    @property
    def preflight_deployment(self) -> LLMDeploymentConfig:
        return self.assigned or self.home


@dataclass(frozen=True)
class _ProviderCallResult:
    """One physical response plus the token limits proven for that call."""

    response: Any
    prompt_tokens: int | None
    requested_output_tokens: int


@dataclass
class _LogicalRequestUsage:
    """Aggregate calls and provider-reported usage for one logical request."""

    provider_call_count: int = 0
    usage_reported_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    structured_repair_count: int = 0
    transport_retry_count: int = 0
    output_cap_retry_count: int = 0

    def register_call(self) -> None:
        self.provider_call_count += 1

    def add_response(self, response: Any) -> dict[str, int | bool | None]:
        counts = _response_token_counts(response)
        if counts is not None:
            self.usage_reported_call_count += 1
            self.input_tokens += counts["input_tokens"]
            self.output_tokens += counts["output_tokens"]
            self.total_tokens += counts["total_tokens"]
        return {
            "provider_call_count": 1,
            "usage_reported_call_count": int(counts is not None),
            "complete": counts is not None,
            "input_tokens": None if counts is None else counts["input_tokens"],
            "output_tokens": None if counts is None else counts["output_tokens"],
            "total_tokens": None if counts is None else counts["total_tokens"],
        }

    def as_payload(self) -> dict[str, int | bool]:
        return {
            "provider_call_count": self.provider_call_count,
            "usage_reported_call_count": self.usage_reported_call_count,
            "complete": (self.provider_call_count == self.usage_reported_call_count),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "structured_repair_count": self.structured_repair_count,
            "transport_retry_count": self.transport_retry_count,
            "output_cap_retry_count": self.output_cap_retry_count,
        }


@dataclass
class _LogicalRequestServiceBudget:
    """Generation-service budget shared by every call in one logical stage."""

    limit_seconds: float
    consumed_seconds: float = 0.0

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.limit_seconds - self.consumed_seconds)

    def record_service(self, seconds: float) -> None:
        self.consumed_seconds = min(
            self.limit_seconds,
            self.consumed_seconds + max(0.0, seconds),
        )


def load_provider_profiles(
    path: Path | str | None = None,
) -> LLMProviderProfiles:
    """Load and strictly validate the provider profile file."""

    resolved_path = Path(path) if path is not None else DEFAULT_PROVIDER_PROFILES_PATH
    if not resolved_path.exists():
        raise FileNotFoundError(resolved_path)
    raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at top level of {resolved_path}")
    return LLMProviderProfiles.model_validate(raw)


def load_provider_profile(
    profile_name: str | None = None,
    *,
    path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> LLMProviderProfile:
    """Resolve an explicit, environment-selected, or default profile."""

    profiles = load_provider_profiles(path)
    environment = os.environ if environ is None else environ
    selected_name = (
        profile_name or environment.get(PROFILE_ENV_VAR) or profiles.default_profile
    )
    try:
        return profiles.profiles[selected_name]
    except KeyError as exc:
        available = ", ".join(sorted(profiles.profiles))
        raise LLMProviderConfigurationError(
            f"Unknown LLM profile {selected_name!r}; available: {available}"
        ) from exc


def response_format_without_string_bounds(
    output_type: type[BaseModel],
) -> dict[str, Any]:
    """Response format of a model class, without ``minLength``/``maxLength``.

    The schema is the strict JSON schema that the client library derives from
    the class; only the two string-length keywords are removed. The parsed
    answer is still validated against the class, so the bounds keep holding.
    """

    # Each request owns its dict. Client libraries may modify a response format.
    return json.loads(
        _strict_response_format_json(output_type, output_type.__pydantic_validator__)
    )


@lru_cache(maxsize=32)
def _strict_response_format_json(output_type: type[BaseModel], validator: Any) -> str:
    from openai.lib import _pydantic

    return json.dumps(
        {
            "type": "json_schema",
            "json_schema": {
                "schema": _without_string_bounds(
                    _pydantic.to_strict_json_schema(output_type)
                ),
                "name": output_type.__name__,
                "strict": True,
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


@lru_cache(maxsize=32)
def _output_schema(output_type: type[BaseModel], validator: Any) -> dict[str, Any]:
    # Pydantic installs a new validator when a model's schema is rebuilt.
    return output_type.model_json_schema()


_SCHEMA_MAPS = frozenset({"properties", "$defs", "definitions", "patternProperties"})


def _without_string_bounds(node: Any) -> Any:
    if isinstance(node, list):
        return [_without_string_bounds(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in {"minLength", "maxLength"}:
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            # Keys of these maps are names, not schema keywords.
            cleaned[key] = {
                name: _without_string_bounds(schema) for name, schema in value.items()
            }
        else:
            cleaned[key] = _without_string_bounds(value)
    return cleaned


def output_schema_sha256(output_type: type[BaseModel]) -> str:
    """Return a stable checksum for a Pydantic output schema."""

    schema = _output_schema(output_type, output_type.__pydantic_validator__)
    encoded = _canonical_json(schema).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def structured_request_fingerprint(
    *,
    role: str,
    extractor_name: str | None,
    step_name: str | None,
    prompt_name: str,
    prompt_version: str,
    messages: Sequence[Mapping[str, Any]],
    output_type: type[BaseModel],
) -> str:
    """Fingerprint the logical request independently of scheduling and endpoint."""

    payload = {
        "role": role,
        "extractor_name": extractor_name,
        "step_name": step_name,
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
        "messages": [dict(message) for message in messages],
        "output_schema": _output_schema(
            output_type, output_type.__pydantic_validator__
        ),
    }
    encoded = _canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_deployment(
    profile: LLMProviderProfile,
    logical_request_id: str,
    *,
    routing_identity: str | None = None,
) -> LLMDeploymentConfig:
    """Select one endpoint with a stable capacity-weighted hash bucket."""

    if not logical_request_id:
        raise ValueError("logical_request_id must not be empty")
    if routing_identity is not None and not routing_identity.strip():
        raise ValueError("routing_identity must not be blank")
    effective_routing_identity = (
        routing_identity or profile.routing_identity or profile.name
    )
    digest = hashlib.sha256(
        f"{effective_routing_identity}\0{logical_request_id}".encode()
    ).digest()
    total_weight = sum(deployment.routing_weight for deployment in profile.deployments)
    bucket = int.from_bytes(digest[:8], byteorder="big") % total_weight
    for deployment in profile.deployments:
        if bucket < deployment.routing_weight:
            return deployment
        bucket -= deployment.routing_weight
    raise AssertionError("weighted deployment selection exhausted its bucket")


def deployment_attempt_order(
    profile: LLMProviderProfile,
    logical_request_id: str,
    *,
    routing_identity: str | None = None,
) -> tuple[LLMDeploymentConfig, ...]:
    """Return a deterministic candidate order; retries never fail over."""

    selected = select_deployment(
        profile,
        logical_request_id,
        routing_identity=routing_identity,
    )
    selected_index = profile.deployments.index(selected)
    return tuple(
        profile.deployments[(selected_index + offset) % len(profile.deployments)]
        for offset in range(len(profile.deployments))
    )


def _deployment_parallel_limit(
    profile: LLMProviderProfile,
    deployment: LLMDeploymentConfig,
) -> int:
    return deployment.max_parallel_requests or profile.max_parallel_requests


@dataclass(frozen=True)
class _AdmissionWaiter:
    sequence: int
    candidates: tuple[LLMDeploymentConfig, ...]
    sticky: bool


@dataclass
class _AdmissionLease:
    pool: _AvailableStickyAdmission
    deployment: LLMDeploymentConfig
    wait_seconds: float
    released: bool = False

    async def release(self) -> None:
        await self.pool.release(self)


class _AvailableStickyAdmission:
    """Atomically assign free capacity, then keep retries endpoint-sticky."""

    def __init__(self, profile: LLMProviderProfile) -> None:
        self._global_limit = profile.max_parallel_requests
        self._endpoint_limits = {
            deployment.name: _deployment_parallel_limit(profile, deployment)
            for deployment in profile.deployments
        }
        self._global_in_use = 0
        self._endpoint_in_use = {
            deployment.name: 0 for deployment in profile.deployments
        }
        self._condition = asyncio.Condition()
        self._waiters: list[_AdmissionWaiter] = []
        self._next_sequence = 0

    async def acquire_initial(
        self,
        candidates: tuple[LLMDeploymentConfig, ...],
        *,
        on_queued: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> _AdmissionLease:
        if not candidates:
            raise LLMProviderConfigurationError(
                "available-sticky admission requires at least one deployment"
            )
        if set(deployment.name for deployment in candidates) != set(
            self._endpoint_limits
        ):
            raise LLMProviderConfigurationError(
                "available-sticky candidate order does not cover the profile"
            )
        return await self._acquire(
            candidates,
            sticky=False,
            on_queued=on_queued,
        )

    async def acquire_sticky(
        self,
        deployment: LLMDeploymentConfig,
        *,
        on_queued: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> _AdmissionLease:
        if deployment.name not in self._endpoint_limits:
            raise LLMProviderConfigurationError(
                "sticky deployment is outside the provider profile: "
                f"{deployment.name!r}"
            )
        return await self._acquire(
            (deployment,),
            sticky=True,
            on_queued=on_queued,
        )

    async def _acquire(
        self,
        candidates: tuple[LLMDeploymentConfig, ...],
        *,
        sticky: bool,
        on_queued: Callable[[Mapping[str, Any]], None] | None,
    ) -> _AdmissionLease:
        started = time.monotonic()
        async with self._condition:
            waiter = _AdmissionWaiter(
                sequence=self._next_sequence,
                candidates=candidates,
                sticky=sticky,
            )
            self._next_sequence += 1
            self._waiters.append(waiter)
            last_queue_observation: float | None = None
            try:
                while True:
                    selected = self._eligible_deployment(waiter)
                    if (
                        selected is not None
                        and self._oldest_eligible_waiter() is waiter
                    ):
                        self._global_in_use += 1
                        self._endpoint_in_use[selected.name] += 1
                        return _AdmissionLease(
                            pool=self,
                            deployment=selected,
                            wait_seconds=time.monotonic() - started,
                        )
                    now = time.monotonic()
                    if on_queued is not None and (
                        last_queue_observation is None
                        or now - last_queue_observation
                        >= ADMISSION_PROGRESS_INTERVAL_SECONDS
                    ):
                        on_queued(
                            self._waiter_observation(
                                waiter,
                                wait_seconds=now - started,
                            )
                        )
                        last_queue_observation = now
                    try:
                        async with asyncio.timeout(ADMISSION_PROGRESS_INTERVAL_SECONDS):
                            await self._condition.wait()
                    except TimeoutError:
                        # Observation heartbeat only. Never cancel a queued call.
                        pass
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
                    self._condition.notify_all()

    def _waiter_observation(
        self,
        waiter: _AdmissionWaiter,
        *,
        wait_seconds: float,
    ) -> dict[str, Any]:
        try:
            index = self._waiters.index(waiter)
        except ValueError as exc:
            raise AssertionError("admission waiter disappeared") from exc
        older = self._waiters[:index]
        return {
            "classification": "fresh",
            "state": "queued",
            "observation_only": True,
            "auto_cancelled": False,
            "fresh_for_seconds": ADMISSION_PROGRESS_INTERVAL_SECONDS * 2,
            "classify_as_after_freshness_window": "stale",
            "wait_seconds": _rounded_duration(wait_seconds),
            "waiter_sequence": waiter.sequence,
            "queue_scope": "admission_waiter_arrival_order",
            "queue_position": index + 1,
            "queue_position_exact_at_observation": True,
            "older_waiter_count": len(older),
            "older_eligible_waiter_count": sum(
                self._eligible_deployment(candidate) is not None for candidate in older
            ),
            "older_eligible_waiter_count_exact_at_observation": True,
            "sticky": waiter.sticky,
            "candidate_endpoints": [
                deployment.name for deployment in waiter.candidates
            ],
        }

    def _oldest_eligible_waiter(self) -> _AdmissionWaiter | None:
        return next(
            (
                waiter
                for waiter in self._waiters
                if self._eligible_deployment(waiter) is not None
            ),
            None,
        )

    def _eligible_deployment(
        self,
        waiter: _AdmissionWaiter,
    ) -> LLMDeploymentConfig | None:
        if self._global_in_use >= self._global_limit:
            return None
        return next(
            (
                deployment
                for deployment in waiter.candidates
                if self._endpoint_in_use[deployment.name]
                < self._endpoint_limits[deployment.name]
            ),
            None,
        )

    async def release(self, lease: _AdmissionLease) -> None:
        async with self._condition:
            if lease.released:
                return
            endpoint_in_use = self._endpoint_in_use[lease.deployment.name]
            if self._global_in_use < 1 or endpoint_in_use < 1:
                raise AssertionError("available-sticky admission counter underflow")
            self._global_in_use -= 1
            self._endpoint_in_use[lease.deployment.name] -= 1
            lease.released = True
            self._condition.notify_all()

    def snapshot(self) -> dict[str, Any]:
        """Return loop-local admission state for telemetry."""

        return {
            "global_in_use": self._global_in_use,
            "global_limit": self._global_limit,
            "waiting_initial": sum(not waiter.sticky for waiter in self._waiters),
            "waiting_sticky": sum(waiter.sticky for waiter in self._waiters),
            "oldest_waiter_sequence": (
                None if not self._waiters else self._waiters[0].sequence
            ),
            "endpoints": {
                name: {
                    "in_use": self._endpoint_in_use[name],
                    "limit": self._endpoint_limits[name],
                }
                for name in sorted(self._endpoint_limits)
            },
        }


class ProviderStructuredLLM:
    """Structured client with sticky retries, bounded calls, and durable telemetry."""

    def __init__(
        self,
        *,
        profile: LLMProviderProfile | None = None,
        profile_name: str | None = None,
        profiles_path: Path | str | None = None,
        completion_callable: CompletionCallable | None = None,
        environ: Mapping[str, str] | None = None,
        telemetry_path: Path | str | None = None,
        telemetry_worker_attempt: str | None = None,
        telemetry_runtime_attempt: str | None = None,
        telemetry_session_id: str | None = None,
        telemetry_execution_epoch_id_supplier: (Callable[[], str | None] | None) = None,
        routing_identity: str | None = None,
        service_deadline_monotonic: float | None = None,
        generation_admission_hook: GenerationAdmissionHook | None = None,
        retry_sleep: RetrySleepCallable | None = None,
    ) -> None:
        if profile is not None and profile_name is not None:
            raise ValueError("pass profile or profile_name, not both")
        self.profile = profile or load_provider_profile(
            profile_name,
            path=profiles_path,
            environ=environ,
        )
        if self.profile.allow_deployment_failover:
            raise LLMProviderConfigurationError(
                "deployment failover is disabled; a logical request must remain "
                "on its assigned endpoint"
            )
        if routing_identity is not None and not routing_identity.strip():
            raise ValueError("routing_identity must not be blank")
        self.routing_identity = (
            self.profile.routing_identity
            if routing_identity is None
            else routing_identity
        )
        if service_deadline_monotonic is not None and (
            isinstance(service_deadline_monotonic, bool)
            or not isinstance(service_deadline_monotonic, (int, float))
            or not math.isfinite(service_deadline_monotonic)
        ):
            raise ValueError("service_deadline_monotonic must be finite")
        self.service_deadline_monotonic = (
            None
            if service_deadline_monotonic is None
            else float(service_deadline_monotonic)
        )
        self._completion_callable = completion_callable
        self._generation_admission_hook = generation_admission_hook
        self._retry_sleep = asyncio.sleep if retry_sleep is None else retry_sleep
        self._environ = os.environ if environ is None else environ
        self._call_semaphore = asyncio.Semaphore(self.profile.max_parallel_requests)
        self._deployment_semaphores = {
            deployment.name: asyncio.Semaphore(
                _deployment_parallel_limit(self.profile, deployment)
            )
            for deployment in self.profile.deployments
        }
        self._available_sticky_admission = (
            _AvailableStickyAdmission(self.profile)
            if self.profile.routing_policy == "available_sticky_v1"
            else None
        )
        context_preflight_global_limit = sum(
            _deployment_parallel_limit(self.profile, deployment)
            for deployment in self.profile.deployments
        )
        self._context_preflight_semaphore = asyncio.Semaphore(
            context_preflight_global_limit
        )
        self._deployment_context_preflight_semaphores = {
            deployment.name: asyncio.Semaphore(
                _deployment_parallel_limit(self.profile, deployment)
            )
            for deployment in self.profile.deployments
        }
        self._telemetry_path = None if telemetry_path is None else Path(telemetry_path)
        self._telemetry_lock = threading.Lock()
        self._token_summary_flush_count = 0
        self._telemetry_worker_attempt = _optional_telemetry_dimension(
            telemetry_worker_attempt,
            name="telemetry_worker_attempt",
        )
        self._telemetry_runtime_attempt = _optional_telemetry_dimension(
            telemetry_runtime_attempt,
            name="telemetry_runtime_attempt",
        )
        self._telemetry_session_id = (
            _optional_telemetry_dimension(
                telemetry_session_id,
                name="telemetry_session_id",
            )
            or uuid.uuid4().hex
        )
        if telemetry_execution_epoch_id_supplier is not None and not callable(
            telemetry_execution_epoch_id_supplier
        ):
            raise ValueError("telemetry_execution_epoch_id_supplier must be callable")
        self._telemetry_execution_epoch_id_supplier = (
            telemetry_execution_epoch_id_supplier
        )
        self._token_usage_tracker: DurableTokenUsageTracker | None = None
        self._telemetry_writer: OrderedTelemetryWriter | None = None
        if self._telemetry_path is None:
            self._telemetry_sequence = 0
        else:
            try:
                self._token_usage_tracker = DurableTokenUsageTracker(
                    telemetry_path=self._telemetry_path,
                    summary_path=self._telemetry_path.with_name(
                        f"{self._telemetry_path.stem}.token_usage.json"
                    ),
                )
            except TokenUsageSummaryError as exc:
                raise LLMProviderConfigurationError(
                    "unable to initialize durable token accounting: "
                    f"{self._telemetry_path}"
                ) from exc
            self._telemetry_sequence = (
                self._token_usage_tracker.accumulator.source_last_sequence
            )
            self._telemetry_writer = OrderedTelemetryWriter(
                path=self._telemetry_path,
                initial_durable_sequence=self._telemetry_sequence,
            )
        self._metrics_lock = threading.Lock()
        self._in_flight = 0
        self._peak_in_flight = 0
        self._endpoint_metrics = {
            deployment.name: {
                "routed_call_count": 0,
                "started_call_count": 0,
                "successful_call_count": 0,
                "failed_call_count": 0,
                "in_flight": 0,
                "peak_in_flight": 0,
                "usage_reported_call_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
            for deployment in self.profile.deployments
        }


    def flush_token_usage_summary(
        self,
        *,
        run_status: str | None = None,
    ) -> dict[str, Any] | None:
        """Flush an exact token summary without racing telemetry appends."""

        if self._telemetry_path is None:
            return None
        try:
            with self._telemetry_lock:
                assert self._token_usage_tracker is not None
                if self._telemetry_writer is not None:
                    self._telemetry_writer.drain()
                summary = self._token_usage_tracker.flush(run_status=run_status)
                self._token_summary_flush_count += 1
                return summary
        except TokenUsageSummaryError as exc:
            raise LLMProviderConfigurationError(
                f"unable to flush provider token summary: {self._telemetry_path}"
            ) from exc

    def close_telemetry_writer(self) -> None:
        """Drain and close the ordered writer after the final provider event."""

        if self._telemetry_writer is None:
            return
        try:
            with self._telemetry_lock:
                writer = self._telemetry_writer
                if writer is None:
                    return
                writer.close()
                self._telemetry_writer = None
        except TelemetryWriterError as exc:
            raise LLMProviderConfigurationError(
                f"unable to close provider telemetry: {self._telemetry_path}"
            ) from exc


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
        """Assign one endpoint, keep retries sticky, and validate the response."""

        fingerprint = structured_request_fingerprint(
            role=role,
            extractor_name=extractor_name,
            step_name=step_name,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            messages=messages,
            output_type=output_type,
        )
        if logical_request_id is not None and not logical_request_id:
            raise ValueError("logical_request_id must not be empty")
        request_id = logical_request_id or f"llmreq-{fingerprint}"
        telemetry = _RequestTelemetryContext(
            fingerprint=fingerprint,
            request_id=request_id,
            invocation_id=uuid.uuid4().hex,
            role=role,
            stage=step_name or role,
        )
        home_deployment = select_deployment(
            self.profile,
            request_id,
            routing_identity=self.routing_identity,
        )
        route = _LogicalRequestRoute(
            home=home_deployment,
            candidates=deployment_attempt_order(
                self.profile,
                request_id,
                routing_identity=self.routing_identity,
            ),
            assigned=(
                home_deployment
                if self.profile.routing_policy == "stable_hash_v1"
                else None
            ),
        )
        timeout = (
            timeout_override_seconds
            if timeout_override_seconds is not None
            else self.profile.timeout_seconds
        )
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout_override_seconds must be greater than zero")
        usage = _LogicalRequestUsage()
        stage_service_timeout = self.profile.stage_service_timeout_seconds.get(
            telemetry.stage
        )
        service_budget = (
            None
            if stage_service_timeout is None
            else _LogicalRequestServiceBudget(stage_service_timeout)
        )

        try:
            completion = self._completion_callable or _load_litellm_acompletion()
            response = await self._call_deployment_with_adaptive_output_cap(
                completion=completion,
                route=route,
                messages=messages,
                output_type=output_type,
                timeout=timeout,
                step_name=step_name,
                telemetry=telemetry,
                usage=usage,
                call_kind="initial",
                service_budget=service_budget,
            )
            result = await self._validate_with_repairs(
                completion=completion,
                route=route,
                initial_response=response,
                original_messages=messages,
                output_type=output_type,
                timeout=timeout,
                step_name=step_name,
                telemetry=telemetry,
                usage=usage,
                service_budget=service_budget,
            )
        except asyncio.CancelledError as exc:
            await self._emit_terminal_telemetry(
                context=telemetry,
                deployment=route.assigned,
                usage=usage,
                outcome="cancelled",
                error=exc,
            )
            raise
        except LLMProviderError as exc:
            await self._emit_terminal_telemetry(
                context=telemetry,
                deployment=route.assigned,
                usage=usage,
                outcome="error",
                error=exc,
            )
            raise
        except Exception as exc:  # noqa: BLE001 - provider SDK boundary
            error = LLMProviderCallError(
                "Selected deployment failed in profile "
                f"{self.profile.name!r}: "
                f"{(route.assigned or route.home).name!r}"
            )
            await self._emit_terminal_telemetry(
                context=telemetry,
                deployment=route.assigned,
                usage=usage,
                outcome="error",
                error=exc,
            )
            raise error from exc

        await self._emit_terminal_telemetry(
            context=telemetry,
            deployment=route.assigned,
            usage=usage,
            outcome="success",
        )
        return result

    async def _call_deployment_with_adaptive_output_cap(
        self,
        *,
        completion: CompletionCallable,
        route: _LogicalRequestRoute,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        timeout: float | None,
        step_name: str | None,
        telemetry: _RequestTelemetryContext,
        usage: _LogicalRequestUsage,
        call_kind: str,
        service_budget: _LogicalRequestServiceBudget | None,
    ) -> Any:
        stage = step_name or ""
        output_tokens = self.profile.stage_max_output_tokens.get(
            stage,
            self.profile.max_output_tokens,
        )
        output_token_ceiling = self.profile.stage_output_token_ceilings.get(stage)
        output_cap_attempt = 0

        while True:
            event_kind = (
                call_kind
                if output_cap_attempt == 0
                else f"{call_kind}_output_cap_retry"
            )
            call_result = await self._call_deployment_with_retry(
                completion=completion,
                route=route,
                messages=messages,
                output_type=output_type,
                timeout=timeout,
                telemetry=telemetry,
                usage=usage,
                call_kind=event_kind,
                output_tokens=output_tokens,
                service_budget=service_budget,
            )
            response = call_result.response
            reached_output_cap = _response_reached_output_cap(
                response,
                requested_output_tokens=call_result.requested_output_tokens,
            )
            if not reached_output_cap:
                return response
            if output_token_ceiling is None:
                raise LLMStructuredResponseError(
                    "structured response reached its effective one-shot "
                    "output-token cap: "
                    f"profile={self.profile.name!r} "
                    f"stage={telemetry.stage!r} "
                    f"endpoint={(route.assigned or route.home).name!r} "
                    f"configured_output_tokens={output_tokens} "
                    "effective_requested_output_tokens="
                    f"{call_result.requested_output_tokens}"
                )
            if output_tokens >= output_token_ceiling:
                raise LLMStructuredResponseError(
                    "structured response reached its configured output-token "
                    "ceiling: "
                    f"profile={self.profile.name!r} "
                    f"stage={telemetry.stage!r} "
                    f"endpoint={(route.assigned or route.home).name!r} "
                    f"requested_output_tokens={output_tokens}"
                )

            context_safe_ceiling = self._context_safe_output_token_ceiling(
                prompt_tokens=call_result.prompt_tokens,
                configured_ceiling=output_token_ceiling,
                current_output_tokens=output_tokens,
                telemetry=telemetry,
                deployment=route.assigned or route.home,
            )
            next_output_tokens = min(
                output_tokens * 2,
                output_token_ceiling,
                context_safe_ceiling,
            )
            if next_output_tokens <= output_tokens:
                raise LLMStructuredResponseError(
                    "structured response reached its context-safe output-token "
                    "ceiling: "
                    f"profile={self.profile.name!r} "
                    f"stage={telemetry.stage!r} "
                    f"endpoint={(route.assigned or route.home).name!r} "
                    f"current={output_tokens} "
                    f"configured_ceiling={output_token_ceiling} "
                    f"context_safe_ceiling={context_safe_ceiling}"
                )
            output_tokens = next_output_tokens
            output_cap_attempt += 1
            usage.output_cap_retry_count += 1

    async def _call_deployment_with_retry(
        self,
        *,
        completion: CompletionCallable,
        route: _LogicalRequestRoute,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        timeout: float | None,
        telemetry: _RequestTelemetryContext,
        usage: _LogicalRequestUsage,
        call_kind: str,
        output_tokens: int,
        service_budget: _LogicalRequestServiceBudget | None,
    ) -> _ProviderCallResult:
        transport_attempt = 0
        while True:
            event_kind = (
                call_kind if transport_attempt == 0 else f"{call_kind}_transport_retry"
            )
            call_index = usage.provider_call_count
            retry_available = (
                usage.transport_retry_count < self.profile.max_transport_retries
            )
            try:
                return await self._call_deployment(
                    completion=completion,
                    route=route,
                    messages=messages,
                    output_type=output_type,
                    timeout=timeout,
                    telemetry=telemetry,
                    usage=usage,
                    call_kind=event_kind,
                    call_index=call_index,
                    retry_available=retry_available,
                    output_tokens=output_tokens,
                    service_budget=service_budget,
                )
            except asyncio.CancelledError:
                raise
            except (
                LLMContextBudgetError,
                LLMDeadlineBudgetError,
                LLMProviderConfigurationError,
                LLMStructuredResponseError,
            ):
                raise
            except Exception as exc:  # noqa: BLE001 - provider SDK boundary
                if retry_available and _is_retryable_no_response_error(
                    exc,
                    retry_timeouts=self.profile.retry_timeouts,
                ):
                    usage.transport_retry_count += 1
                    transport_attempt += 1
                    retry_delay = _retry_after_seconds(exc)
                    if retry_delay is not None and retry_delay > 0:
                        await self._retry_sleep(retry_delay)
                    continue
                raise LLMProviderCallError(
                    "Selected deployment failed without failover: "
                    f"profile={self.profile.name!r} "
                    f"endpoint={(route.assigned or route.home).name!r}"
                ) from exc

    async def _call_deployment(
        self,
        *,
        completion: CompletionCallable,
        route: _LogicalRequestRoute,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        timeout: float | None,
        telemetry: _RequestTelemetryContext,
        usage: _LogicalRequestUsage,
        call_kind: str,
        call_index: int,
        retry_available: bool,
        output_tokens: int,
        service_budget: _LogicalRequestServiceBudget | None,
    ) -> _ProviderCallResult:
        configured_output_tokens = output_tokens
        queue_started: float | None = None
        queue_duration: float | None = None
        service_started: float | None = None
        context_preflight_queue_duration: float | None = None
        context_preflight_service_duration: float | None = None
        preflight_prompt_tokens: int | None = None
        call_started = False
        call_finished = False
        provider_call_id = make_provider_call_id(
            telemetry_session_id=self._telemetry_session_id,
            request_id=telemetry.request_id,
            invocation_id=telemetry.invocation_id,
            call_index=call_index,
        )
        deployment = route.assigned
        route_emitted = deployment is not None
        preflight_deployment = route.preflight_deployment
        if deployment is not None:
            self._register_routed_call(deployment.name)
            self._emit_request_telemetry(
                event="route",
                context=telemetry,
                deployment=deployment,
                call_kind=call_kind,
                call_index=call_index,
                provider_call_id=provider_call_id,
                route_assigned=True,
                preflight_endpoint=preflight_deployment.name,
            )
        try:
            if self.profile.context_window is not None:
                self._require_full_service_timeout_budget(timeout)
                preflight_queue_started = time.monotonic()
                async with self._deployment_context_preflight_semaphores[
                    preflight_deployment.name
                ]:
                    async with self._context_preflight_semaphore:
                        context_preflight_queue_duration = (
                            time.monotonic() - preflight_queue_started
                        )
                        preflight_service_started = time.monotonic()
                        preflight_prompt_tokens = self._preflight_context(
                            messages=messages,
                            output_type=output_type,
                            output_tokens=output_tokens,
                        )
                        context_preflight_service_duration = (
                            time.monotonic() - preflight_service_started
                        )
                if self.profile.context_clamp_output_tokens:
                    output_tokens = self._context_clamped_initial_output_tokens(
                        configured_output_tokens=configured_output_tokens,
                        prompt_tokens=preflight_prompt_tokens,
                        telemetry=telemetry,
                        deployment=preflight_deployment,
                    )

            queue_started = time.monotonic()
            on_admission_queued: Callable[[Mapping[str, Any]], None] | None = None
            if self.profile.routing_policy == "available_sticky_v1":

                def emit_admission_queued(
                    admission_progress: Mapping[str, Any],
                ) -> None:
                    self._emit_request_telemetry(
                        event="admission_queued",
                        context=telemetry,
                        deployment=route.assigned,
                        call_kind=call_kind,
                        call_index=call_index,
                        provider_call_id=provider_call_id,
                        context_preflight_queue_duration_seconds=(
                            context_preflight_queue_duration
                        ),
                        context_preflight_service_duration_seconds=(
                            context_preflight_service_duration
                        ),
                        route_assigned=route.assigned is not None,
                        preflight_endpoint=preflight_deployment.name,
                        concurrency=self._concurrency_snapshot(),
                        admission_progress=admission_progress,
                    )

                on_admission_queued = emit_admission_queued
            async with self._generation_capacity(
                route=route,
                queue_started=queue_started,
                on_admission_queued=on_admission_queued,
            ) as admitted:
                deployment, queue_duration = admitted
                if not route_emitted:
                    self._register_routed_call(deployment.name)
                    self._emit_request_telemetry(
                        event="route",
                        context=telemetry,
                        deployment=deployment,
                        call_kind=call_kind,
                        call_index=call_index,
                        provider_call_id=provider_call_id,
                        queue_duration_seconds=queue_duration,
                        context_preflight_queue_duration_seconds=(
                            context_preflight_queue_duration
                        ),
                        context_preflight_service_duration_seconds=(
                            context_preflight_service_duration
                        ),
                        route_assigned=True,
                        preflight_endpoint=preflight_deployment.name,
                    )
                    route_emitted = True
                request_kwargs = {
                    **self._common_request_kwargs(
                        messages=messages,
                        output_type=output_type,
                        timeout=timeout,
                        output_tokens=output_tokens,
                    ),
                    **self._deployment_connection_kwargs(deployment),
                }
                self._require_full_service_timeout_budget(timeout)
                if service_budget is not None and service_budget.remaining_seconds <= 0:
                    raise self._stage_service_timeout_error(
                        telemetry=telemetry,
                        route=route,
                        service_budget=service_budget,
                    )
                concurrency = self._register_call_started(deployment.name)
                call_started = True
                self._emit_request_telemetry(
                    event="start",
                    context=telemetry,
                    deployment=deployment,
                    call_kind=call_kind,
                    call_index=call_index,
                    provider_call_id=provider_call_id,
                    queue_duration_seconds=queue_duration,
                    context_preflight_queue_duration_seconds=(
                        context_preflight_queue_duration
                    ),
                    context_preflight_service_duration_seconds=(
                        context_preflight_service_duration
                    ),
                    concurrency=concurrency,
                    route_assigned=True,
                    preflight_endpoint=preflight_deployment.name,
                )
                usage.register_call()
                await self._emit_durable_request_telemetry(
                    event="provider_call",
                    context=telemetry,
                    deployment=deployment,
                    call_kind=call_kind,
                    call_index=call_index,
                    provider_call_id=provider_call_id,
                    queue_duration_seconds=queue_duration,
                    context_preflight_queue_duration_seconds=(
                        context_preflight_queue_duration
                    ),
                    context_preflight_service_duration_seconds=(
                        context_preflight_service_duration
                    ),
                    concurrency=concurrency,
                    requested_output_tokens=output_tokens,
                    configured_output_tokens=configured_output_tokens,
                    verified_prompt_tokens=preflight_prompt_tokens,
                    timeout_seconds=timeout,
                    route_assigned=True,
                    preflight_endpoint=preflight_deployment.name,
                )
                if self._generation_admission_hook is not None:
                    await self._generation_admission_hook(
                        telemetry.request_id,
                        deployment.name,
                    )
                service_started = time.monotonic()
                service_timeout_seconds = (
                    None if service_budget is None else service_budget.remaining_seconds
                )
                service_timeout = asyncio.timeout(service_timeout_seconds)
                try:
                    try:
                        async with service_timeout:
                            completion_result = await completion(**request_kwargs)
                            if self.profile.streaming_progress is None:
                                response = completion_result
                            else:
                                response = await self._consume_streaming_response(
                                    stream=completion_result,
                                    messages=messages,
                                    context=telemetry,
                                    deployment=deployment,
                                    call_kind=call_kind,
                                    call_index=call_index,
                                    provider_call_id=provider_call_id,
                                    service_started=service_started,
                                    queue_duration=queue_duration,
                                    configured_output_tokens=configured_output_tokens,
                                    requested_output_tokens=output_tokens,
                                    verified_prompt_tokens=preflight_prompt_tokens,
                                    preflight_endpoint=preflight_deployment.name,
                                    timeout=timeout,
                                )
                    finally:
                        if service_budget is not None:
                            service_budget.record_service(
                                time.monotonic() - service_started
                            )
                except TimeoutError as exc:
                    if not service_timeout.expired():
                        raise
                    assert service_budget is not None
                    raise self._stage_service_timeout_error(
                        telemetry=telemetry,
                        route=route,
                        service_budget=service_budget,
                    ) from exc
                service_duration = time.monotonic() - service_started
                _validate_provider_response_model(self.profile, response)
                token_counts = usage.add_response(response)
                prompt_tokens = _conservative_prompt_token_count(
                    preflight_prompt_tokens,
                    token_counts["input_tokens"],
                )
                response_metadata = _response_telemetry_metadata(response)
                concurrency = self._register_call_finished(
                    deployment.name,
                    success=True,
                    response=response,
                )
                call_finished = True
                await self._emit_durable_request_telemetry(
                    event="success",
                    context=telemetry,
                    deployment=deployment,
                    call_kind=call_kind,
                    call_index=call_index,
                    provider_call_id=provider_call_id,
                    queue_duration_seconds=queue_duration,
                    service_duration_seconds=service_duration,
                    context_preflight_queue_duration_seconds=(
                        context_preflight_queue_duration
                    ),
                    context_preflight_service_duration_seconds=(
                        context_preflight_service_duration
                    ),
                    token_counts=token_counts,
                    concurrency=concurrency,
                    requested_output_tokens=output_tokens,
                    configured_output_tokens=configured_output_tokens,
                    verified_prompt_tokens=preflight_prompt_tokens,
                    timeout_seconds=timeout,
                    response_metadata=response_metadata,
                    route_assigned=True,
                    preflight_endpoint=preflight_deployment.name,
                )
                return _ProviderCallResult(
                    response=response,
                    prompt_tokens=prompt_tokens,
                    requested_output_tokens=output_tokens,
                )
        except asyncio.CancelledError as exc:
            event_deployment = route.assigned
            concurrency = (
                self._register_call_finished(
                    event_deployment.name,
                    success=False,
                    response=None,
                )
                if (call_started and not call_finished and event_deployment is not None)
                else self._concurrency_snapshot()
            )
            await self._emit_durable_request_telemetry(
                event="error",
                context=telemetry,
                deployment=event_deployment,
                call_kind=call_kind,
                call_index=call_index,
                provider_call_id=provider_call_id,
                queue_duration_seconds=(
                    (
                        None
                        if queue_started is None
                        else time.monotonic() - queue_started
                    )
                    if queue_duration is None
                    else queue_duration
                ),
                service_duration_seconds=(
                    None
                    if service_started is None
                    else time.monotonic() - service_started
                ),
                context_preflight_queue_duration_seconds=(
                    context_preflight_queue_duration
                ),
                context_preflight_service_duration_seconds=(
                    context_preflight_service_duration
                ),
                error=exc,
                will_retry=False,
                token_counts=usage.as_payload(),
                concurrency=concurrency,
                requested_output_tokens=output_tokens,
                configured_output_tokens=configured_output_tokens,
                verified_prompt_tokens=preflight_prompt_tokens,
                timeout_seconds=timeout,
                route_assigned=event_deployment is not None,
                preflight_endpoint=preflight_deployment.name,
            )
            raise
        except Exception as exc:
            event_deployment = route.assigned
            concurrency = (
                self._register_call_finished(
                    event_deployment.name,
                    success=False,
                    response=None,
                )
                if (call_started and not call_finished and event_deployment is not None)
                else self._concurrency_snapshot()
            )
            await self._emit_durable_request_telemetry(
                event="error",
                context=telemetry,
                deployment=event_deployment,
                call_kind=call_kind,
                call_index=call_index,
                provider_call_id=provider_call_id,
                queue_duration_seconds=(
                    (
                        None
                        if queue_started is None
                        else time.monotonic() - queue_started
                    )
                    if queue_duration is None
                    else queue_duration
                ),
                service_duration_seconds=(
                    None
                    if service_started is None
                    else time.monotonic() - service_started
                ),
                context_preflight_queue_duration_seconds=(
                    context_preflight_queue_duration
                ),
                context_preflight_service_duration_seconds=(
                    context_preflight_service_duration
                ),
                error=exc,
                will_retry=(
                    retry_available
                    and _is_retryable_no_response_error(
                        exc,
                        retry_timeouts=self.profile.retry_timeouts,
                    )
                ),
                token_counts=usage.as_payload(),
                concurrency=concurrency,
                requested_output_tokens=output_tokens,
                configured_output_tokens=configured_output_tokens,
                verified_prompt_tokens=preflight_prompt_tokens,
                timeout_seconds=timeout,
                route_assigned=event_deployment is not None,
                preflight_endpoint=preflight_deployment.name,
            )
            raise

    def _stage_service_timeout_error(
        self,
        *,
        telemetry: _RequestTelemetryContext,
        route: _LogicalRequestRoute,
        service_budget: _LogicalRequestServiceBudget,
    ) -> LLMStructuredResponseError:
        return LLMStructuredResponseError(
            "structured generation reached its configured total stage "
            "service-time limit: "
            f"profile={self.profile.name!r} "
            f"stage={telemetry.stage!r} "
            f"endpoint={(route.assigned or route.home).name!r} "
            f"limit_seconds={service_budget.limit_seconds:g} "
            f"consumed_seconds={service_budget.consumed_seconds:.6f}; "
            "the limit is shared by the initial call, transport retries, "
            "output-cap retries, and structured repairs, and is handled as "
            "a structured-response failure"
        )

    async def _consume_streaming_response(
        self,
        *,
        stream: Any,
        messages: list[dict[str, str]],
        context: _RequestTelemetryContext,
        deployment: LLMDeploymentConfig,
        call_kind: str,
        call_index: int,
        provider_call_id: str,
        service_started: float,
        queue_duration: float | None,
        configured_output_tokens: int,
        requested_output_tokens: int,
        verified_prompt_tokens: int | None,
        preflight_endpoint: str,
        timeout: float | None,
    ) -> Any:
        config = self.profile.streaming_progress
        if config is None:
            raise AssertionError("stream consumer requires streaming_progress")
        latest_counts: dict[str, int] | None = None
        last_progress_monotonic: float | None = None
        last_progress_utc: datetime | None = None
        last_emitted_monotonic: float | None = None
        observed_chunk_count = 0
        observed_content_characters = 0

        def emit_progress(now: float) -> None:
            nonlocal last_emitted_monotonic
            age = (
                None
                if last_progress_monotonic is None
                else max(0.0, now - last_progress_monotonic)
            )
            if latest_counts is None:
                classification = "unknown"
                cumulative_counts: dict[str, int | bool | None] = {
                    "complete": False,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                }
            else:
                classification = (
                    "stale"
                    if age is not None and age >= config.stale_after_seconds
                    else "fresh"
                )
                cumulative_counts = {
                    "complete": True,
                    **latest_counts,
                }
            self._emit_request_telemetry(
                event="progress",
                context=context,
                deployment=deployment,
                call_kind=call_kind,
                call_index=call_index,
                provider_call_id=provider_call_id,
                queue_duration_seconds=queue_duration,
                service_duration_seconds=now - service_started,
                token_counts=None,
                concurrency=self._concurrency_snapshot(),
                requested_output_tokens=requested_output_tokens,
                configured_output_tokens=configured_output_tokens,
                verified_prompt_tokens=verified_prompt_tokens,
                timeout_seconds=timeout,
                stream_progress={
                    "classification": classification,
                    "cumulative_token_counts": cumulative_counts,
                    "elapsed_seconds": _rounded_duration(now - service_started),
                    "last_progress_timestamp_utc": (
                        last_progress_utc.isoformat() if last_progress_utc else None
                    ),
                    "last_progress_elapsed_seconds": (
                        None
                        if last_progress_monotonic is None
                        else _rounded_duration(
                            last_progress_monotonic - service_started
                        )
                    ),
                    "seconds_since_last_progress": _rounded_duration(age),
                    "stale_after_seconds": config.stale_after_seconds,
                    "observed_chunk_count": observed_chunk_count,
                    "observed_content_characters": observed_content_characters,
                    "observation_only": True,
                    "auto_cancelled": False,
                },
                route_assigned=True,
                preflight_endpoint=preflight_endpoint,
            )
            last_emitted_monotonic = now

        async def read_chunks() -> dict[str, Any]:
            nonlocal latest_counts, last_progress_monotonic, last_progress_utc
            nonlocal observed_chunk_count, observed_content_characters
            content_buffer = io.StringIO()
            latest_finish_reason: str | None = None
            response_id: str | None = None
            response_model: str | None = None
            response_created: int | None = None
            try:
                iterator = stream.__aiter__()
            except AttributeError as exc:
                raise LLMProviderConfigurationError(
                    "streaming profile received a non-async provider response"
                ) from exc
            while True:
                try:
                    next_chunk = anext(iterator)
                except TypeError as exc:
                    raise LLMProviderConfigurationError(
                        "streaming profile received an invalid async iterator"
                    ) from exc
                try:
                    chunk = await next_chunk
                except StopAsyncIteration:
                    break
                now = time.monotonic()
                observed_chunk_count += 1
                last_progress_monotonic = now
                last_progress_utc = datetime.now(UTC)
                if response_id is None:
                    candidate_id = _get_value(chunk, "id")
                    response_id = (
                        candidate_id if isinstance(candidate_id, str) else None
                    )
                if response_model is None:
                    candidate_model = _get_value(chunk, "model")
                    response_model = (
                        candidate_model if isinstance(candidate_model, str) else None
                    )
                if response_created is None:
                    candidate_created = _get_value(chunk, "created")
                    response_created = (
                        candidate_created
                        if isinstance(candidate_created, int)
                        and not isinstance(candidate_created, bool)
                        else None
                    )
                content = _stream_chunk_content(chunk)
                if content:
                    content_buffer.write(content)
                    observed_content_characters += len(content)
                finish_reason = _stream_chunk_finish_reason(chunk)
                if finish_reason is not None:
                    latest_finish_reason = finish_reason
                counts = _response_token_counts(chunk)
                if counts is not None:
                    first_exact_counts = latest_counts is None
                    if latest_counts is not None and any(
                        counts[field] < latest_counts[field]
                        for field in ("input_tokens", "output_tokens", "total_tokens")
                    ):
                        raise LLMProviderConfigurationError(
                            "continuous streaming usage regressed; exact cumulative "
                            "progress cannot be guaranteed"
                        )
                    if counts != latest_counts:
                        latest_counts = counts
                    if (
                        first_exact_counts
                        or last_emitted_monotonic is None
                        or now - last_emitted_monotonic
                        >= config.progress_interval_seconds
                    ):
                        emit_progress(now)
                elif now - service_started >= config.progress_interval_seconds and (
                    last_emitted_monotonic is None
                    or now - last_emitted_monotonic >= config.progress_interval_seconds
                ):
                    emit_progress(now)
                # A buffered transport can yield many chunks without any I/O wait.
                if observed_chunk_count % 128 == 0:
                    await asyncio.sleep(0)

            content = content_buffer.getvalue()
            if latest_counts is None and not content:
                raise LLMProviderConfigurationError(
                    "streaming provider returned no chunks"
                )
            if latest_counts is None:
                raise LLMProviderConfigurationError(
                    "streaming response did not provide exact cumulative usage"
                )
            response = {
                "id": response_id,
                "model": response_model,
                "created": response_created,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": latest_finish_reason,
                        "message": {
                            "role": "assistant",
                            "content": content,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": latest_counts["input_tokens"],
                    "completion_tokens": latest_counts["output_tokens"],
                    "total_tokens": latest_counts["total_tokens"],
                },
            }
            return response

        # A slow read still needs progress observations. Keep one reader for the
        # request so a long generation does not create a task and timer per token.
        reader = asyncio.create_task(read_chunks())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {reader}, timeout=config.progress_interval_seconds
                )
                if done:
                    response = reader.result()
                    break
                now = time.monotonic()
                if (
                    last_emitted_monotonic is None
                    or now - last_emitted_monotonic >= config.progress_interval_seconds
                ):
                    emit_progress(now)
        except BaseException as error:
            reader.cancel()
            try:
                await _close_async_stream(stream)
            except Exception as close_error:
                error.add_note(
                    f"Stream cleanup also failed: {type(close_error).__name__}"
                )
            finally:
                await _wait_for_stream_cleanup(
                    asyncio.gather(reader, return_exceptions=True)
                )
            raise
        await _close_async_stream(stream)
        return response

    @asynccontextmanager
    async def _generation_capacity(
        self,
        *,
        route: _LogicalRequestRoute,
        queue_started: float,
        on_admission_queued: (Callable[[Mapping[str, Any]], None] | None),
    ) -> AsyncIterator[tuple[LLMDeploymentConfig, float]]:
        if self.profile.routing_policy == "stable_hash_v1":
            deployment = route.assigned
            if deployment is None:
                raise LLMProviderConfigurationError(
                    "stable-hash routing has no assigned deployment"
                )
            async with self._deployment_semaphores[deployment.name]:
                async with self._call_semaphore:
                    yield deployment, time.monotonic() - queue_started
            return

        assert self._available_sticky_admission is not None
        if route.assigned is None:
            lease = await self._available_sticky_admission.acquire_initial(
                route.candidates,
                on_queued=on_admission_queued,
            )
            route.assigned = lease.deployment
        else:
            lease = await self._available_sticky_admission.acquire_sticky(
                route.assigned,
                on_queued=on_admission_queued,
            )
        deployment = route.assigned
        assert deployment is not None
        try:
            if lease.deployment.name != deployment.name:
                raise LLMProviderConfigurationError(
                    "available-sticky lease disagrees with the logical route: "
                    f"lease={lease.deployment.name!r} route={deployment.name!r}"
                )
            yield deployment, lease.wait_seconds
        finally:
            await self._release_admission_lease(lease)

    @staticmethod
    async def _release_admission_lease(lease: _AdmissionLease) -> None:
        release_task = asyncio.create_task(lease.release())
        try:
            await asyncio.shield(release_task)
        except asyncio.CancelledError:
            await asyncio.gather(release_task, return_exceptions=True)
            raise

    def _require_full_service_timeout_budget(
        self,
        timeout: float | None,
    ) -> None:
        if timeout is None:
            return
        deadline = self.service_deadline_monotonic
        if deadline is None:
            return
        remaining = deadline - time.monotonic()
        if remaining < timeout:
            raise LLMDeadlineBudgetError(
                "provider call cannot start without its full timeout budget: "
                f"timeout_seconds={timeout:g} remaining_seconds={remaining:.6f}"
            )

    async def _validate_with_repairs(
        self,
        *,
        completion: CompletionCallable,
        route: _LogicalRequestRoute,
        initial_response: Any,
        original_messages: list[dict[str, str]],
        output_type: type[TModel],
        timeout: float | None,
        step_name: str | None,
        telemetry: _RequestTelemetryContext,
        usage: _LogicalRequestUsage,
        service_budget: _LogicalRequestServiceBudget | None,
    ) -> TModel:
        deployment = route.assigned
        if deployment is None:
            raise LLMProviderConfigurationError(
                "structured validation requires an assigned deployment"
            )
        response = initial_response
        current_messages = [dict(message) for message in original_messages]
        for repair_attempt in range(self.profile.max_structured_repair_retries + 1):
            try:
                return _extract_structured_output(response, output_type)
            except LLMStructuredResponseError as exc:
                invalid_content = _assistant_content_for_repair(response)
                will_repair = (
                    repair_attempt < self.profile.max_structured_repair_retries
                    and invalid_content is not None
                    and not is_free_text_output(output_type)
                )
                await self._emit_durable_request_telemetry(
                    event="error",
                    context=telemetry,
                    deployment=deployment,
                    call_kind="structured_validation",
                    call_index=repair_attempt,
                    error=exc,
                    will_retry=will_repair,
                    token_counts=usage.as_payload(),
                    concurrency=self._concurrency_snapshot(),
                )
                if not will_repair:
                    raise
                assert invalid_content is not None
                usage.structured_repair_count += 1
                current_messages = _structured_repair_messages(
                    messages=current_messages,
                    invalid_content=invalid_content,
                    error=exc,
                )
                try:
                    response = await self._call_deployment_with_adaptive_output_cap(
                        completion=completion,
                        route=route,
                        messages=current_messages,
                        output_type=output_type,
                        timeout=timeout,
                        step_name=step_name,
                        telemetry=telemetry,
                        usage=usage,
                        call_kind="structured_repair",
                        service_budget=service_budget,
                    )
                except LLMContextBudgetError as budget_error:
                    # The invalid reply is too long to be sent back for a repair
                    # within the context window (possible only when a reply may
                    # use most of the window). The request ends with the invalid
                    # reply, as when no repair is left: an observed model outcome.
                    raise exc from budget_error
        raise AssertionError("unreachable structured repair loop")

    def _common_request_kwargs(
        self,
        *,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        timeout: float | None,
        output_tokens: int,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": _litellm_model_name(self.profile),
            "messages": [dict(message) for message in messages],
            "response_format": (
                output_type
                if self.profile.schema_string_bounds == "in_schema"
                else response_format_without_string_bounds(output_type)
            ),
            "timeout": _litellm_request_timeout(timeout),
            "num_retries": 0,
            "drop_params": False,
        }
        if is_free_text_output(output_type):
            # The server receives no schema and answers in free text.
            del kwargs["response_format"]
        request_params = dict(self.profile.request_params)
        token_parameter = (
            "max_completion_tokens"
            if self.profile.provider == "openai"
            else "max_tokens"
        )
        request_params[token_parameter] = output_tokens
        kwargs.update(request_params)
        if self.profile.streaming_progress is not None:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def _preflight_context(
        self,
        *,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        output_tokens: int,
    ) -> int:
        assert self.profile.context_window is not None
        count = conservative_utf8_prompt_token_bound(
            messages,
            output_schema=None
            if is_free_text_output(output_type)
            else _output_schema(output_type, output_type.__pydantic_validator__),
        )
        if not self.profile.context_clamp_output_tokens:
            total = count + output_tokens + self.profile.context_safety_margin
            if total > self.profile.context_window:
                raise LLMContextBudgetError(
                    "request would require truncation under the conservative "
                    "UTF-8 context bound: "
                    f"prompt_upper_bound={count} output_reserve={output_tokens} "
                    f"safety_margin={self.profile.context_safety_margin} "
                    f"context={self.profile.context_window}"
                )
        return count

    def _context_clamped_initial_output_tokens(
        self,
        *,
        configured_output_tokens: int,
        prompt_tokens: int | None,
        telemetry: _RequestTelemetryContext,
        deployment: LLMDeploymentConfig,
    ) -> int:
        context_window = self.profile.context_window
        if context_window is None or prompt_tokens is None:
            raise LLMContextBudgetError(
                "cannot issue one-shot context-clamped generation without a "
                "verified prompt-token count: "
                f"profile={self.profile.name!r} "
                f"stage={telemetry.stage!r} "
                f"endpoint={deployment.name!r}"
            )
        available = context_window - prompt_tokens - self.profile.context_safety_margin
        if available <= 0:
            raise LLMContextBudgetError(
                "one-shot request has no context-safe output budget: "
                f"profile={self.profile.name!r} "
                f"stage={telemetry.stage!r} "
                f"endpoint={deployment.name!r} "
                f"prompt={prompt_tokens} "
                f"safety_margin={self.profile.context_safety_margin} "
                f"context={context_window}"
            )
        return min(
            configured_output_tokens,
            self.profile.max_output_tokens,
            available,
        )

    def _context_safe_output_token_ceiling(
        self,
        *,
        prompt_tokens: int | None,
        configured_ceiling: int,
        current_output_tokens: int,
        telemetry: _RequestTelemetryContext,
        deployment: LLMDeploymentConfig,
    ) -> int:
        context_window = self.profile.context_window
        if context_window is None:
            return configured_ceiling
        if prompt_tokens is None:
            raise LLMStructuredResponseError(
                "cannot safely increase an output-token cap without a verified "
                "prompt-token count: "
                f"profile={self.profile.name!r} "
                f"stage={telemetry.stage!r} "
                f"endpoint={deployment.name!r} "
                f"current={current_output_tokens}"
            )
        context_safe_ceiling = (
            context_window - prompt_tokens - self.profile.context_safety_margin
        )
        return min(
            configured_ceiling,
            self.profile.max_output_tokens,
            context_safe_ceiling,
        )

    def _deployment_connection_kwargs(
        self,
        deployment: LLMDeploymentConfig,
    ) -> dict[str, Any]:
        if self.profile.provider == "openai_compatible":
            assert deployment.api_base is not None
            api_base = deployment.api_base
        elif self.profile.provider == "deepinfra":
            api_base = DEEPINFRA_OPENAI_API_BASE
        else:
            api_base = None

        assert self.profile.api_key_env is not None
        api_key = self._environ.get(self.profile.api_key_env)
        if not api_key:
            raise LLMProviderConfigurationError(
                f"Profile {self.profile.name!r} requires {self.profile.api_key_env}"
            )
        kwargs = {"api_key": api_key}
        if api_base is not None:
            kwargs["base_url"] = api_base
        return kwargs

    def _register_routed_call(self, deployment_name: str) -> None:
        with self._metrics_lock:
            self._endpoint_metrics[deployment_name]["routed_call_count"] += 1

    def _register_call_started(self, deployment_name: str) -> dict[str, Any]:
        with self._metrics_lock:
            endpoint = self._endpoint_metrics[deployment_name]
            self._in_flight += 1
            self._peak_in_flight = max(self._peak_in_flight, self._in_flight)
            endpoint["started_call_count"] += 1
            endpoint["in_flight"] += 1
            endpoint["peak_in_flight"] = max(
                endpoint["peak_in_flight"],
                endpoint["in_flight"],
            )
            return self._concurrency_snapshot_locked()

    def _register_call_finished(
        self,
        deployment_name: str,
        *,
        success: bool,
        response: Any | None,
    ) -> dict[str, Any]:
        with self._metrics_lock:
            endpoint = self._endpoint_metrics[deployment_name]
            if self._in_flight < 1 or endpoint["in_flight"] < 1:
                raise AssertionError("provider telemetry in-flight counter underflow")
            self._in_flight -= 1
            endpoint["in_flight"] -= 1
            endpoint["successful_call_count" if success else "failed_call_count"] += 1
            counts = None if response is None else _response_token_counts(response)
            if counts is not None:
                endpoint["usage_reported_call_count"] += 1
                for field in ("input_tokens", "output_tokens", "total_tokens"):
                    endpoint[field] += counts[field]
            return self._concurrency_snapshot_locked()

    def _concurrency_snapshot(self) -> dict[str, Any]:
        with self._metrics_lock:
            return self._concurrency_snapshot_locked()

    def _concurrency_snapshot_locked(self) -> dict[str, Any]:
        deployments = {item.name: item for item in self.profile.deployments}
        snapshot = {
            "global": {
                "in_flight": self._in_flight,
                "peak_in_flight": self._peak_in_flight,
                "max_parallel_requests": self.profile.max_parallel_requests,
            },
            "endpoints": {
                name: {
                    **dict(metrics),
                    "max_parallel_requests": _deployment_parallel_limit(
                        self.profile,
                        deployments[name],
                    ),
                }
                for name, metrics in sorted(self._endpoint_metrics.items())
            },
        }
        if self._available_sticky_admission is not None:
            snapshot["admission"] = self._available_sticky_admission.snapshot()
        return snapshot

    async def _emit_terminal_telemetry(
        self,
        *,
        context: _RequestTelemetryContext,
        deployment: LLMDeploymentConfig | None,
        usage: _LogicalRequestUsage,
        outcome: Literal["success", "error", "cancelled"],
        error: BaseException | None = None,
    ) -> None:
        await self._emit_durable_request_telemetry(
            event="terminal",
            context=context,
            deployment=deployment,
            call_kind="logical_request",
            call_index=usage.provider_call_count,
            error=error,
            will_retry=False,
            logical_outcome=outcome,
            token_counts=usage.as_payload(),
            concurrency=self._concurrency_snapshot(),
            route_assigned=deployment is not None,
        )

    async def _emit_durable_request_telemetry(
        self,
        **kwargs: Any,
    ) -> None:
        event = kwargs.get("event")
        if event not in {"provider_call", "success", "error", "terminal"}:
            raise AssertionError(
                "durable telemetry helper received a non-critical event"
            )
        task = asyncio.create_task(
            asyncio.to_thread(self._emit_request_telemetry, **kwargs)
        )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.gather(task, return_exceptions=False)
            raise

    def _emit_request_telemetry(
        self,
        *,
        event: Literal[
            "admission_queued",
            "route",
            "start",
            "provider_call",
            "progress",
            "success",
            "error",
            "terminal",
        ],
        context: _RequestTelemetryContext,
        deployment: LLMDeploymentConfig | None,
        call_kind: str,
        call_index: int,
        provider_call_id: str | None = None,
        queue_duration_seconds: float | None = None,
        service_duration_seconds: float | None = None,
        context_preflight_queue_duration_seconds: float | None = None,
        context_preflight_service_duration_seconds: float | None = None,
        error: BaseException | None = None,
        will_retry: bool | None = None,
        logical_outcome: Literal["success", "error", "cancelled"] | None = None,
        token_counts: Mapping[str, int | bool | None] | None = None,
        concurrency: Mapping[str, Any] | None = None,
        requested_output_tokens: int | None = None,
        configured_output_tokens: int | None = None,
        verified_prompt_tokens: int | None = None,
        timeout_seconds: float | None = None,
        response_metadata: Mapping[str, Any] | None = None,
        stream_progress: Mapping[str, Any] | None = None,
        admission_progress: Mapping[str, Any] | None = None,
        route_assigned: bool | None = None,
        preflight_endpoint: str | None = None,
    ) -> None:
        if self._telemetry_path is None:
            return
        home_endpoint = select_deployment(
            self.profile,
            context.request_id,
            routing_identity=self.routing_identity,
        ).name
        assigned = deployment is not None if route_assigned is None else route_assigned
        if assigned != (deployment is not None):
            raise LLMProviderConfigurationError(
                "telemetry route assignment disagrees with endpoint presence"
            )
        payload = {
            "schema_version": "mv_law_llm_request_telemetry_v1",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "event": event,
            "profile": self.profile.name,
            "model": self.profile.model,
            "revision": self.profile.revision,
            "request_id": context.request_id,
            "invocation_id": context.invocation_id,
            "fingerprint": context.fingerprint,
            "role": context.role,
            "stage": context.stage,
            "endpoint": None if deployment is None else deployment.name,
            "home_endpoint": home_endpoint,
            "routing_policy": self.profile.routing_policy,
            "routing_identity": self.routing_identity or self.profile.name,
            "route_assigned": assigned,
            "capacity_bypass": (
                None if deployment is None else deployment.name != home_endpoint
            ),
            "runtime_condition": (
                None if deployment is None else deployment.runtime_condition
            ),
            "preflight_endpoint": preflight_endpoint,
            "call_kind": call_kind,
            "call_index": call_index,
            "provider_call_id": provider_call_id,
            "telemetry_session_id": self._telemetry_session_id,
            "worker_attempt": self._telemetry_worker_attempt,
            "runtime_attempt": self._telemetry_runtime_attempt,
            "execution_epoch_id": (
                None
                if self._telemetry_execution_epoch_id_supplier is None
                else _optional_telemetry_dimension(
                    self._telemetry_execution_epoch_id_supplier(),
                    name="telemetry_execution_epoch_id",
                )
            ),
            "queue_duration_seconds": _rounded_duration(queue_duration_seconds),
            "service_duration_seconds": _rounded_duration(service_duration_seconds),
            "context_preflight_queue_duration_seconds": _rounded_duration(
                context_preflight_queue_duration_seconds
            ),
            "context_preflight_service_duration_seconds": _rounded_duration(
                context_preflight_service_duration_seconds
            ),
            "error_classification": (
                None if error is None else _classify_request_error(error)
            ),
            "error_type": None if error is None else type(error).__name__,
            "will_retry": will_retry,
            "logical_outcome": logical_outcome,
            "token_counts": None if token_counts is None else dict(token_counts),
            "concurrency": None if concurrency is None else dict(concurrency),
            "requested_output_tokens": requested_output_tokens,
            "configured_output_tokens": configured_output_tokens,
            "verified_prompt_tokens": verified_prompt_tokens,
            "timeout_seconds": timeout_seconds,
            "stage_service_timeout_seconds": (
                self.profile.stage_service_timeout_seconds.get(context.stage)
            ),
            "response_metadata": (
                None if response_metadata is None else dict(response_metadata)
            ),
            "stream_progress": (
                None if stream_progress is None else dict(stream_progress)
            ),
            "admission_progress": (
                None if admission_progress is None else dict(admission_progress)
            ),
        }
        writer_item = None
        try:
            with self._telemetry_lock:
                sequence = self._telemetry_sequence + 1
                payload["sequence"] = sequence
                encoded = (
                    json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
                assert self._telemetry_writer is not None
                writer_item = self._telemetry_writer.enqueue(
                    sequence=sequence,
                    encoded=encoded,
                    critical=event
                    in {
                        "provider_call",
                        "success",
                        "error",
                        "terminal",
                    },
                )
                self._telemetry_sequence = sequence
                assert self._token_usage_tracker is not None
                self._token_usage_tracker.add_row(payload)
            if writer_item is not None and writer_item.acknowledgement is not None:
                assert self._telemetry_writer is not None
                self._telemetry_writer.wait(writer_item)
        except (OSError, TelemetryWriterError, TokenUsageSummaryError) as exc:
            raise LLMProviderConfigurationError(
                "unable to write provider telemetry or token summary: "
                f"{self._telemetry_path}"
            ) from exc


def _response_token_counts(response: Any) -> dict[str, int] | None:
    usage = _get_value(response, "usage")
    if usage is None:
        return None
    input_tokens = _first_non_bool_int(
        _get_value(usage, "prompt_tokens"),
        _get_value(usage, "input_tokens"),
    )
    output_tokens = _first_non_bool_int(
        _get_value(usage, "completion_tokens"),
        _get_value(usage, "output_tokens"),
    )
    total_tokens = _first_non_bool_int(_get_value(usage, "total_tokens"))
    if input_tokens is None or output_tokens is None:
        return None
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens
    if min(input_tokens, output_tokens, total_tokens) < 0:
        return None
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _stream_chunk_content(chunk: Any) -> str:
    """Return only incremental assistant text from one SDK stream chunk."""

    choices = _get_value(chunk, "choices")
    if (
        not isinstance(choices, Sequence)
        or isinstance(choices, (str, bytes))
        or not choices
    ):
        return ""
    choice = choices[0]
    delta = _get_value(choice, "delta")
    message = _get_value(choice, "message")
    content = _get_value(delta, "content")
    if content is None:
        content = _get_value(message, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            text = _get_value(item, "text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _stream_chunk_finish_reason(chunk: Any) -> str | None:
    choices = _get_value(chunk, "choices")
    if (
        not isinstance(choices, Sequence)
        or isinstance(choices, (str, bytes))
        or not choices
    ):
        return None
    value = _get_value(choices[0], "finish_reason")
    return value if isinstance(value, str) and value.strip() else None


def _conservative_prompt_token_count(*values: Any) -> int | None:
    counts = [
        value
        for value in values
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
    ]
    return max(counts) if counts else None


def _response_telemetry_metadata(response: Any) -> dict[str, Any]:
    choices = _get_value(response, "choices")
    first_choice = (
        choices[0]
        if isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes))
        and choices
        else None
    )
    message = _get_value(first_choice, "message")
    content = _get_value(message, "content")
    encoded = content.encode("utf-8") if isinstance(content, str) else None
    return {
        "finish_reason": _get_value(first_choice, "finish_reason"),
        "content_sha256": (
            None if encoded is None else hashlib.sha256(encoded).hexdigest()
        ),
        "content_bytes": None if encoded is None else len(encoded),
        "content_characters": (None if not isinstance(content, str) else len(content)),
        "parsed_present": _get_value(message, "parsed") is not None,
    }


def _normalized_finish_reason(response: Any) -> str | None:
    choices = _get_value(response, "choices")
    first_choice = (
        choices[0]
        if isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes))
        and choices
        else None
    )
    finish_reason = _get_value(first_choice, "finish_reason")
    if not isinstance(finish_reason, str):
        return None
    normalized = finish_reason.strip().lower()
    return normalized or None


def _response_reached_output_cap(
    response: Any,
    *,
    requested_output_tokens: int,
) -> bool:
    if _normalized_finish_reason(response) in {
        "length",
        "max_tokens",
        "max_output_tokens",
    }:
        return True
    counts = _response_token_counts(response)
    return counts is not None and counts["output_tokens"] >= requested_output_tokens


def _first_non_bool_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _optional_telemetry_dimension(
    value: str | None,
    *,
    name: str,
) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} must not be blank")
    return normalized


def _rounded_duration(value: float | None) -> float | None:
    if value is None:
        return None
    return round(max(0.0, value), 6)


def _classify_request_error(error: BaseException) -> str:
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if isinstance(error, LLMProviderCallError) and error.__cause__ is not None:
        return _classify_request_error(error.__cause__)
    if isinstance(error, LLMStructuredResponseError):
        return "structured_response"
    if isinstance(error, LLMContextBudgetError):
        return "context_budget"
    if isinstance(error, LLMProviderConfigurationError):
        return "configuration"

    normalized = f"{type(error).__name__}: {error}".lower()
    if any(
        marker in normalized
        for marker in ("out of memory", "outofmemory", "cuda oom", "cudaoom")
    ):
        return "oom"
    if any(
        marker in normalized
        for marker in ("context window", "context length", "token limit")
    ):
        return "context_budget"

    status_code = _error_status_code(error)
    if status_code in {401, 403}:
        return "configuration"
    if status_code == 429:
        return "capacity"
    if status_code is not None and 500 <= status_code <= 599:
        return "server"
    if status_code is not None:
        # An SDK exception name such as APIConnectionError must never turn a
        # definite non-retryable HTTP 4xx response into a transport retry.
        return "provider"
    chain = tuple(_exception_chain(error))
    if any(
        isinstance(
            item,
            (
                ConnectionError,
                TimeoutError,
                OSError,
                urllib.error.URLError,
            ),
        )
        for item in chain
    ):
        return "transport"

    error_names = tuple(type(item).__name__.lower() for item in chain)
    if any("rate" in name and "limit" in name for name in error_names):
        return "capacity"
    if any(
        token in name
        for name in error_names
        for token in ("connection", "network", "timeout")
    ):
        return "transport"
    if any(
        token in name
        for name in error_names
        for token in ("authentication", "permission")
    ):
        return "configuration"
    if any(
        token in name
        for name in error_names
        for token in ("internalserver", "serviceunavailable")
    ):
        return "server"
    return "provider"


def _is_retryable_no_response_error(
    error: BaseException,
    *,
    retry_timeouts: bool = True,
) -> bool:
    """Retry only transport/capacity/server failures, never model/config failures."""

    return _classify_request_error(error) in {"transport", "capacity", "server"} and (
        retry_timeouts or not _is_timeout_error(error)
    )


def _retry_after_seconds(error: BaseException) -> float | None:
    """Return a non-negative Retry-After delay from an SDK exception chain."""

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        for headers in (
            getattr(current, "headers", None),
            None if response is None else getattr(response, "headers", None),
        ):
            value = _header_value(headers, "retry-after")
            if value is None:
                continue
            normalized = value.strip()
            if normalized.isdigit():
                return float(normalized)
            try:
                retry_at = parsedate_to_datetime(normalized)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=UTC)
            except (TypeError, ValueError, OverflowError):
                return None
            return max(
                0.0,
                (retry_at - datetime.now(UTC)).total_seconds(),
            )
        current = current.__cause__ or current.__context__
    return None


def _header_value(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        for candidate in (name, name.title(), name.upper()):
            value = getter(candidate)
            if isinstance(value, str):
                return value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return str(value)
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == name and isinstance(value, (str, int, float)):
                return str(value)
    return None


def _is_timeout_error(error: BaseException) -> bool:
    for current in _exception_chain(error):
        normalized = f"{type(current).__name__}: {current}".lower()
        if (
            isinstance(current, TimeoutError)
            or "timeout" in type(current).__name__.lower()
            or "timed out" in normalized
        ):
            return True
    return False


def _error_status_code(error: BaseException) -> int | None:
    for current in _exception_chain(error):
        candidates = [
            getattr(current, "status_code", None),
            getattr(current, "status", None),
            getattr(current, "code", None),
        ]
        response = getattr(current, "response", None)
        if response is not None:
            candidates.extend(
                [
                    getattr(response, "status_code", None),
                    getattr(response, "status", None),
                ]
            )
        for value in candidates:
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
    return None


def _exception_chain(error: BaseException) -> Sequence[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _load_litellm_acompletion() -> CompletionCallable:
    try:
        from litellm import acompletion
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise LLMProviderConfigurationError(
            "Live LLM execution requires the optional litellm dependency"
        ) from exc
    return acompletion


def _litellm_request_timeout(timeout: float | None) -> Any:
    if timeout is not None:
        return timeout
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - LiteLLM depends on httpx
        raise LLMProviderConfigurationError(
            "No-generation-timeout profiles require httpx timeout controls"
        ) from exc
    return httpx.Timeout(
        connect=GENERATION_CONNECT_TIMEOUT_SECONDS,
        read=None,
        write=GENERATION_CONNECT_TIMEOUT_SECONDS,
        pool=GENERATION_CONNECT_TIMEOUT_SECONDS,
    )


async def _close_async_stream(stream: Any) -> None:
    """Close a provider stream without letting cleanup hang the request.

    HTTP stream cleanup should normally be immediate.  It is nevertheless
    third-party async code, so give it only a short grace period after the
    generation budget cancels the stream.  The primary cancellation or
    structured-timeout outcome remains authoritative if cleanup is stubborn.
    """

    # LiteLLM's OpenAI-compatible wrapper owns an OpenAI AsyncStream.
    # Its async close() releases this response while leaving the client reusable.
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if not callable(close):
        transport = getattr(stream, "completion_stream", None)
        close = getattr(transport, "aclose", None) or getattr(transport, "close", None)
    if not callable(close):
        return
    result = close()
    if not inspect.isawaitable(result):
        return
    await _wait_for_stream_cleanup(asyncio.ensure_future(result))


async def _wait_for_stream_cleanup(cleanup: asyncio.Future[Any]) -> None:
    def consume_close_result(task: asyncio.Future[Any]) -> None:
        try:
            task.exception()
        except asyncio.CancelledError:
            pass

    try:
        done, _ = await asyncio.wait(
            {cleanup},
            timeout=ASYNC_STREAM_CLOSE_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        cleanup.cancel()
        cleanup.add_done_callback(consume_close_result)
        raise
    if done:
        cleanup.result()
        return
    cleanup.cancel()
    cleanup.add_done_callback(consume_close_result)


def conservative_utf8_prompt_token_bound(
    messages: Sequence[Mapping[str, Any]],
    *,
    output_schema: Mapping[str, Any] | None = None,
) -> int:
    """Return a tokenizer-free upper bound suitable for remote preflight.

    UTF-8 byte length bounds the number of byte-fallback tokens for ordinary
    text.  The fixed and per-message reserves cover chat-template delimiters;
    the complete JSON schema is counted byte-for-byte as well.  This
    intentionally rejects some requests that might fit instead of relying on a
    provider-specific tokenizer endpoint or silently truncating input.
    """

    total = UTF8_PREFLIGHT_BASE_OVERHEAD
    for message in messages:
        total += UTF8_PREFLIGHT_PER_MESSAGE_OVERHEAD
        for key in ("role", "name", "content"):
            value = message.get(key)
            if value is None:
                continue
            if not isinstance(value, str):
                value = _canonical_json(value)
            total += len(value.encode("utf-8"))
    if output_schema is not None:
        total += len(_canonical_json(output_schema).encode("utf-8"))
    return total


def _litellm_model_name(profile: LLMProviderProfile) -> str:
    prefix = {
        "openai_compatible": "openai",
        "deepinfra": "openai",
        "openai": "openai",
        "anthropic": "anthropic",
    }[profile.provider]
    model = profile.model
    if profile.provider == "deepinfra":
        assert profile.deepinfra_model_spec is not None
        model = profile.deepinfra_model_spec.request_model
    return f"{prefix}/{model}"


def _validate_provider_response_model(
    profile: LLMProviderProfile,
    response: Any,
) -> None:
    """Reject a DeepInfra response attributed to an unexpected base model.

    DeepInfra accepts an exact ``model:version`` request but may report either
    the base catalog name or that exact identifier in the response. LiteLLM may
    preserve its OpenAI routing prefix. Current public metadata revalidation is
    still required to prove that the requested version remains available.
    """

    if profile.provider != "deepinfra":
        return
    spec = profile.deepinfra_model_spec
    if spec is None:  # pragma: no cover - rejected by profile validation
        raise LLMProviderConfigurationError("DeepInfra model specification is missing")
    observed = _get_value(response, "model")
    allowed = {
        spec.model,
        spec.request_model,
        f"openai/{spec.model}",
        f"openai/{spec.request_model}",
    }
    if not isinstance(observed, str) or observed not in allowed:
        raise LLMProviderConfigurationError(
            "DeepInfra response model did not match the configured exact-model "
            f"request: observed={observed!r} expected_base={spec.model!r}"
        )


def _extract_structured_output[TStructured: BaseModel](
    response: Any,
    output_type: type[TStructured],
) -> TStructured:
    choices = _get_value(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        raise LLMStructuredResponseError("Provider response has no choices")
    if not choices:
        raise LLMStructuredResponseError("Provider response choices are empty")
    message = _get_value(choices[0], "message")
    if message is None:
        raise LLMStructuredResponseError("Provider response has no message")

    if is_free_text_output(output_type):
        content = _get_value(message, "content")
        if not isinstance(content, str) or not content.strip():
            raise LLMStructuredResponseError("Provider response has no text")
        return output_type(text=content)

    parsed = _get_value(message, "parsed")
    if parsed is not None:
        return _validate_structured_payload(parsed, output_type)
    content = _get_value(message, "content")
    return _validate_structured_payload(content, output_type)


def _assistant_content_for_repair(response: Any) -> str | None:
    choices = _get_value(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        return None
    if not choices:
        return None
    message = _get_value(choices[0], "message")
    if message is None:
        return None
    parsed = _get_value(message, "parsed")
    content = _get_value(message, "content")
    for value in (parsed, content):
        if value is None:
            continue
        if isinstance(value, str):
            return value
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        try:
            return _canonical_json(value)
        except (TypeError, ValueError):
            return str(value)
    return None


def _structured_repair_messages(
    *,
    messages: list[dict[str, str]],
    invalid_content: str,
    error: LLMStructuredResponseError,
) -> list[dict[str, str]]:
    error_text = str(error)
    if error.__cause__ is not None and str(error.__cause__):
        error_text = f"{error_text}: {error.__cause__}"
    return [
        *[dict(message) for message in messages],
        {"role": "assistant", "content": invalid_content},
        {
            "role": "user",
            "content": (
                "The preceding response was invalid for the required JSON schema. "
                f"Validation error: {error_text}\n"
                "Return the same substantive answer again as exactly one valid JSON "
                "value matching the required response schema. Do not use Markdown, "
                "commentary, or additional fields."
            ),
        },
    ]


def _validate_structured_payload[TStructured: BaseModel](
    payload: Any,
    output_type: type[TStructured],
) -> TStructured:
    if isinstance(payload, output_type):
        return payload
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="python")
    if isinstance(payload, str):
        last_error: Exception | None = None
        for candidate in _structured_json_candidates(payload):
            try:
                return output_type.model_validate_json(candidate)
            except Exception as exc:  # noqa: BLE001 - try normalized candidates
                last_error = exc
        raise LLMStructuredResponseError(
            f"Response did not validate as {output_type.__name__}"
        ) from last_error
    try:
        return output_type.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - normalize Pydantic failures
        raise LLMStructuredResponseError(
            f"Response did not validate as {output_type.__name__}"
        ) from exc


def _structured_json_candidates(content: str) -> tuple[str, ...]:
    text = content.strip()
    candidates = [text]
    if text.startswith("```") and text.endswith("```"):
        body = text[3:-3].strip()
        if body.lower().startswith("json"):
            body = body[4:].lstrip()
        if body not in candidates:
            candidates.append(body)
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if 0 <= first_brace < last_brace:
        object_candidate = text[first_brace : last_brace + 1]
        if object_candidate not in candidates:
            candidates.append(object_candidate)
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if 0 <= first_bracket < last_bracket:
        array_candidate = text[first_bracket : last_bracket + 1]
        if array_candidate not in candidates:
            candidates.append(array_candidate)
    return tuple(candidates)


def _get_value(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
