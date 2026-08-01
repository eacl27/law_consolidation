"""Reviewer-safe DeepInfra credential, lock, runner, and doctor helpers."""

from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from mv_law.llm import (
    DEEPINFRA_DEFAULT_API_KEY_ENV,
    DEEPINFRA_OPENAI_API_BASE,
    DeepInfraProviderLock,
    LLMProviderProfile,
    ProviderStructuredLLM,
    load_deepinfra_provider_lock,
    load_provider_profile,
    verify_deepinfra_model,
    write_deepinfra_provider_lock,
)
from mv_law.llm.provider import (
    CompletionCallable,
    GenerationAdmissionHook,
    RetrySleepCallable,
)

HiddenPromptCallable = Callable[[str], str]


class DeepInfraRuntimeError(RuntimeError):
    """Reviewer provider setup failed before the scientific run began."""


class DeepInfraCredential(BaseModel):
    """Opaque in-memory credential returned only by the approved acquisition path."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    env_name: str = Field(min_length=1)
    source: Literal["hidden_prompt", "environment"]
    secret: SecretStr = Field(exclude=True, repr=False)

    def _isolated_environ(self) -> dict[str, str]:
        return {self.env_name: self.secret.get_secret_value()}


class DeepInfraDoctorResponse(BaseModel):
    """Intentionally tiny strict schema used by the paid provider doctor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"]


class DeepInfraDoctorReport(BaseModel):
    """Non-secret proof returned after one successful paid doctor request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_deepinfra_doctor_v1"] = (
        "mv_law_deepinfra_doctor_v1"
    )
    provider: Literal["deepinfra"] = "deepinfra"
    profile: str
    request_model: str
    strict_schema_validated: Literal[True] = True
    requested_output_tokens: Literal[64] = 64
    completed_at_utc: datetime


def acquire_deepinfra_credential(
    *,
    environ: Mapping[str, str] | None = None,
    api_key_env: str = DEEPINFRA_DEFAULT_API_KEY_ENV,
    interactive: bool | None = None,
    hidden_prompt: HiddenPromptCallable | None = None,
) -> DeepInfraCredential:
    """Acquire a token without accepting it as a CLI argument or file path.

    An interactive terminal uses ``getpass`` so the value is not echoed or
    placed in shell history.  A non-interactive process (or an empty prompt)
    falls back to the named environment variable.
    """

    if not api_key_env.strip():
        raise ValueError("api_key_env must not be blank")
    environment = os.environ if environ is None else environ
    is_interactive = sys.stdin.isatty() if interactive is None else interactive
    if is_interactive:
        prompt = getpass.getpass if hidden_prompt is None else hidden_prompt
        try:
            entered = prompt("DeepInfra API token (input hidden): ")
        except EOFError:
            entered = ""
        if entered and entered.strip():
            return DeepInfraCredential(
                env_name=api_key_env,
                source="hidden_prompt",
                secret=entered,
            )

    fallback = environment.get(api_key_env)
    if fallback and fallback.strip():
        return DeepInfraCredential(
            env_name=api_key_env,
            source="environment",
            secret=fallback,
        )
    raise DeepInfraRuntimeError(
        f"DeepInfra credential unavailable: use the hidden prompt or set {api_key_env}"
    )


def load_deepinfra_runtime_profile(
    *,
    profiles_path: Path | str,
    profile_name: str,
) -> LLMProviderProfile:
    """Load one profile and reject non-DeepInfra or unpinned configurations."""

    profile = load_provider_profile(
        profile_name,
        path=profiles_path,
        environ={},
    )
    if profile.provider != "deepinfra" or profile.deepinfra_model_spec is None:
        raise DeepInfraRuntimeError(
            f"reviewer profile {profile_name!r} is not an exact DeepInfra model pin"
        )
    if profile.api_key_env != DEEPINFRA_DEFAULT_API_KEY_ENV:
        raise DeepInfraRuntimeError(
            "reviewer DeepInfra profiles must acquire DEEPINFRA_TOKEN"
        )
    return profile


def verify_and_write_deepinfra_lock(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: DeepInfraCredential,
    lock_path: Path | str,
    timeout_seconds: float = 20.0,
    urlopen: Callable[..., Any] | None = None,
) -> DeepInfraProviderLock:
    """Verify a configured pin against live metadata and atomically lock it."""

    profile = load_deepinfra_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
    )
    _validate_credential_for_profile(credential, profile)
    assert profile.deepinfra_model_spec is not None
    lock = verify_deepinfra_model(
        profile.deepinfra_model_spec,
        environ=credential._isolated_environ(),
        api_key_env=profile.api_key_env,
        timeout_seconds=timeout_seconds,
        urlopen=urlopen,
    )
    write_deepinfra_provider_lock(lock, lock_path)
    return lock


def load_matching_deepinfra_lock(
    *,
    profiles_path: Path | str,
    profile_name: str,
    lock_path: Path | str,
) -> DeepInfraProviderLock:
    """Load a lock and fail if it does not exactly match the selected profile."""

    profile = load_deepinfra_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
    )
    assert profile.deepinfra_model_spec is not None
    spec = profile.deepinfra_model_spec
    lock = load_deepinfra_provider_lock(lock_path)
    expected = {
        "provider": "deepinfra",
        "api_base": DEEPINFRA_OPENAI_API_BASE,
        "model": spec.model,
        "version": spec.version,
        "request_model": spec.request_model,
        "context_window": spec.context_window,
        "max_output_tokens": spec.max_output_tokens,
        "quantization": spec.quantization,
    }
    observed = {key: getattr(lock, key) for key in expected}
    if observed != expected:
        raise DeepInfraRuntimeError(
            f"provider lock does not match DeepInfra profile {profile_name!r}"
        )
    if spec.version not in lock.available_versions:
        raise DeepInfraRuntimeError(
            "provider lock does not prove availability of the configured version"
        )
    if not spec.allow_deprecated and (
        lock.deprecated not in (None, False, "")
        or lock.replaced_by not in (None, "")
    ):
        raise DeepInfraRuntimeError(
            "provider lock records a deprecated or replaced model"
        )
    missing_tags = sorted(set(spec.required_tags).difference(lock.tags))
    missing_fields = sorted(
        set(spec.required_openai_input_fields).difference(lock.openai_input_fields)
    )
    if missing_tags or missing_fields:
        raise DeepInfraRuntimeError(
            "provider lock does not prove all configured model capabilities"
        )
    return lock


def build_deepinfra_runner(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: DeepInfraCredential,
    max_parallel_requests: int | None = None,
    completion_callable: CompletionCallable | None = None,
    telemetry_path: Path | str | None = None,
    telemetry_worker_attempt: str | None = None,
    telemetry_runtime_attempt: str | None = None,
    telemetry_session_id: str | None = None,
    telemetry_execution_epoch_id_supplier: Callable[[], str | None] | None = None,
    routing_identity: str | None = None,
    service_deadline_monotonic: float | None = None,
    generation_admission_hook: GenerationAdmissionHook | None = None,
    retry_sleep: RetrySleepCallable | None = None,
) -> ProviderStructuredLLM:
    """Build a runner whose environment contains only its DeepInfra secret."""

    profile = load_deepinfra_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
    )
    _validate_credential_for_profile(credential, profile)
    if max_parallel_requests is not None:
        if (
            isinstance(max_parallel_requests, bool)
            or not isinstance(max_parallel_requests, int)
            or max_parallel_requests <= 0
        ):
            raise ValueError("max_parallel_requests must be a positive integer")
        profile = profile.model_copy(
            update={"max_parallel_requests": max_parallel_requests}
        )
    return ProviderStructuredLLM(
        profile=profile,
        completion_callable=completion_callable,
        environ=credential._isolated_environ(),
        telemetry_path=telemetry_path,
        telemetry_worker_attempt=telemetry_worker_attempt,
        telemetry_runtime_attempt=telemetry_runtime_attempt,
        telemetry_session_id=telemetry_session_id,
        telemetry_execution_epoch_id_supplier=(
            telemetry_execution_epoch_id_supplier
        ),
        routing_identity=routing_identity,
        service_deadline_monotonic=service_deadline_monotonic,
        generation_admission_hook=generation_admission_hook,
        retry_sleep=retry_sleep,
    )


async def run_paid_deepinfra_doctor(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: DeepInfraCredential,
    completion_callable: CompletionCallable | None = None,
) -> DeepInfraDoctorReport:
    """Make exactly one tiny paid call and validate its strict JSON schema.

    This is never invoked implicitly.  Transport retries and schema repairs are
    both disabled so an explicit doctor request creates at most one paid
    provider attempt.
    """

    profile = load_deepinfra_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
    )
    _validate_credential_for_profile(credential, profile)
    doctor_profile = _doctor_profile(profile)
    runner = ProviderStructuredLLM(
        profile=doctor_profile,
        completion_callable=completion_callable,
        environ=credential._isolated_environ(),
    )
    response = await runner.run_structured_messages(
        role="provider_doctor",
        step_name="provider_doctor",
        prompt_name="deepinfra_strict_schema_doctor",
        prompt_version="v1",
        messages=[
            {
                "role": "system",
                "content": (
                    "Return only the JSON object required by the response schema."
                ),
            },
            {
                "role": "user",
                "content": 'Return {"status":"ok"}.',
            },
        ],
        output_type=DeepInfraDoctorResponse,
        timeout_override_seconds=60,
        logical_request_id="deepinfra-provider-doctor-v1",
    )
    if response.status != "ok":  # pragma: no cover - enforced by Literal
        raise DeepInfraRuntimeError("DeepInfra doctor returned an invalid status")
    assert doctor_profile.deepinfra_model_spec is not None
    return DeepInfraDoctorReport(
        profile=profile.name,
        request_model=doctor_profile.deepinfra_model_spec.request_model,
        completed_at_utc=datetime.now(UTC),
    )


def _doctor_profile(profile: LLMProviderProfile) -> LLMProviderProfile:
    raw = profile.model_dump(mode="python")
    raw["name"] = f"{profile.name}-doctor"
    raw["max_structured_repair_retries"] = 0
    raw["max_transport_retries"] = 0
    raw["streaming_progress"] = None
    stage_caps = dict(raw["stage_max_output_tokens"])
    stage_caps["provider_doctor"] = 64
    raw["stage_max_output_tokens"] = stage_caps
    stage_timeouts = dict(raw["stage_service_timeout_seconds"])
    stage_timeouts["provider_doctor"] = 60
    raw["stage_service_timeout_seconds"] = stage_timeouts
    return LLMProviderProfile.model_validate(raw)


def _validate_credential_for_profile(
    credential: DeepInfraCredential,
    profile: LLMProviderProfile,
) -> None:
    if credential.env_name != profile.api_key_env:
        raise DeepInfraRuntimeError(
            "credential environment name does not match the selected profile"
        )


__all__ = [
    "DeepInfraCredential",
    "DeepInfraDoctorReport",
    "DeepInfraDoctorResponse",
    "DeepInfraRuntimeError",
    "acquire_deepinfra_credential",
    "build_deepinfra_runner",
    "load_deepinfra_runtime_profile",
    "load_matching_deepinfra_lock",
    "run_paid_deepinfra_doctor",
    "verify_and_write_deepinfra_lock",
]
