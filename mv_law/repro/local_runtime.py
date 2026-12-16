"""Credential, endpoint lock, runner and doctor for self-hosted endpoints.

The hosted route (``provider_runtime``) pins a model version in the provider's
registry. A self-hosted OpenAI-compatible server, for example vLLM, has no such
registry. This module therefore records what the servers report about
themselves in an endpoint lock that the run contract binds: the served model,
the server version and the context length. The weights revision is the one the
profile declares; a server cannot prove it, and the lock says so.

Endpoint addresses are never written into the repository. The profile carries a
placeholder deployment, and the real endpoints come from a JSON file whose path
is given in the environment variable ``MV_LAW_LOCAL_ENDPOINTS_FILE``::

    {
      "schema_version": "mv_law_local_endpoints_v1",
      "endpoints": [
        {"name": "gpu-a", "api_base": "http://HOST:PORT/v1",
         "max_parallel_requests": 2, "runtime_condition": "a40_w8a16"}
      ]
    }

The set of endpoints is an operational fact, not part of the protocol: a run
may resume with another set as long as every endpoint serves the locked model
with the locked server version. Each start that generates text appends what it
observed to ``endpoint_observations.jsonl`` in the application folder.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from mv_law.llm import (
    LLMDeploymentConfig,
    LLMProviderProfile,
    ProviderStructuredLLM,
    load_provider_profile,
)
from mv_law.llm.provider import (
    CompletionCallable,
    GenerationAdmissionHook,
    RetrySleepCallable,
)

LOCAL_API_KEY_ENV = "MV_LAW_LOCAL_API_KEY"
LOCAL_ENDPOINTS_FILE_ENV = "MV_LAW_LOCAL_ENDPOINTS_FILE"
LOCAL_ENDPOINTS_SCHEMA_VERSION = "mv_law_local_endpoints_v1"
LOCAL_LOCK_SCHEMA_VERSION = "mv_law_local_endpoint_lock_v1"
LOCAL_OBSERVATION_SCHEMA_VERSION = "mv_law_local_endpoint_observation_v1"


class LocalEndpointRuntimeError(RuntimeError):
    """Self-hosted endpoint setup failed before the scientific run began."""


class LocalEndpointCredential(BaseModel):
    """Opaque in-memory key for the self-hosted endpoints."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    env_name: str = Field(min_length=1)
    source: Literal["environment"] = "environment"
    secret: SecretStr = Field(exclude=True, repr=False)

    def _isolated_environ(self) -> dict[str, str]:
        return {self.env_name: self.secret.get_secret_value()}


class LocalEndpoint(BaseModel):
    """One self-hosted endpoint as the operator declares it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    api_base: str = Field(min_length=1)
    max_parallel_requests: int = Field(gt=0)
    routing_weight: int = Field(default=1, gt=0)
    runtime_condition: str = Field(min_length=1)


class LocalEndpointSet(BaseModel):
    """The endpoints file named by ``MV_LAW_LOCAL_ENDPOINTS_FILE``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_local_endpoints_v1"]
    endpoints: tuple[LocalEndpoint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_endpoints(self) -> LocalEndpointSet:
        names = [endpoint.name for endpoint in self.endpoints]
        bases = [endpoint.api_base.rstrip("/") for endpoint in self.endpoints]
        if len(names) != len(set(names)):
            raise ValueError("endpoint names must be unique")
        if len(bases) != len(set(bases)):
            raise ValueError("endpoint api_base values must be unique")
        return self


class LocalEndpointLock(BaseModel):
    """What the run contract binds for a self-hosted model.

    ``model``, ``revision`` and ``context_window`` repeat the profile.
    ``served_max_model_len`` and ``server_version`` are what the servers
    reported when the lock was written. The lock holds no address.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["mv_law_local_endpoint_lock_v1"] = (
        LOCAL_LOCK_SCHEMA_VERSION
    )
    provider: Literal["openai_compatible"] = "openai_compatible"
    profile: str
    model: str
    request_model: str
    revision: str
    revision_evidence: Literal["declared_in_profile_not_verified_by_server"] = (
        "declared_in_profile_not_verified_by_server"
    )
    context_window: int = Field(gt=0)
    served_max_model_len: int | None
    server_version: str | None
    endpoint_count_at_lock: int = Field(gt=0)
    runtime_conditions_at_lock: tuple[str, ...]
    verified_at_utc: datetime


class LocalDoctorResponse(BaseModel):
    """Tiny strict schema for the endpoint doctor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"]


def is_local_profile(*, profiles_path: Path | str, profile_name: str) -> bool:
    """Say whether a profile uses self-hosted OpenAI-compatible endpoints."""

    profile = load_provider_profile(profile_name, path=profiles_path, environ={})
    return profile.provider == "openai_compatible"


def acquire_local_credential(
    *,
    environ: Mapping[str, str] | None = None,
    api_key_env: str = LOCAL_API_KEY_ENV,
) -> LocalEndpointCredential:
    """Read the endpoint key from the environment; it is never an argument."""

    environment = os.environ if environ is None else environ
    value = environment.get(api_key_env)
    if not value or not value.strip():
        raise LocalEndpointRuntimeError(
            f"self-hosted endpoint key unavailable: set {api_key_env} "
            "(any non-empty value if the servers were started without a key)"
        )
    return LocalEndpointCredential(env_name=api_key_env, secret=value)


def load_local_endpoints(
    *,
    environ: Mapping[str, str] | None = None,
) -> LocalEndpointSet:
    """Load the operator's endpoints file."""

    environment = os.environ if environ is None else environ
    raw_path = environment.get(LOCAL_ENDPOINTS_FILE_ENV)
    if not raw_path or not raw_path.strip():
        raise LocalEndpointRuntimeError(
            f"set {LOCAL_ENDPOINTS_FILE_ENV} to the JSON file that lists the "
            "self-hosted endpoints"
        )
    path = Path(raw_path)
    if path.is_symlink() or not path.is_file():
        raise LocalEndpointRuntimeError(f"endpoints file not found: {path}")
    try:
        return LocalEndpointSet.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LocalEndpointRuntimeError(f"endpoints file is invalid: {path}") from exc


def load_local_runtime_profile(
    *,
    profiles_path: Path | str,
    profile_name: str,
    endpoints: LocalEndpointSet | None = None,
    max_parallel_requests: int | None = None,
) -> LLMProviderProfile:
    """Load a self-hosted profile; with ``endpoints``, bind it to real servers.

    Without ``endpoints`` the profile keeps its placeholder deployment. That
    form identifies the model and the limits and must never make a call.
    """

    profile = load_provider_profile(profile_name, path=profiles_path, environ={})
    if profile.provider != "openai_compatible":
        raise LocalEndpointRuntimeError(
            f"profile {profile_name!r} is not a self-hosted OpenAI-compatible profile"
        )
    if profile.api_key_env != LOCAL_API_KEY_ENV:
        raise LocalEndpointRuntimeError(
            f"self-hosted profiles must acquire {LOCAL_API_KEY_ENV}"
        )
    if profile.revision is None or profile.context_window is None:
        raise LocalEndpointRuntimeError(
            "self-hosted profiles must declare the weights revision and the "
            "context window"
        )
    if endpoints is None:
        return profile
    raw = profile.model_dump(mode="python")
    raw["deployments"] = [
        LLMDeploymentConfig(
            name=endpoint.name,
            api_base=endpoint.api_base,
            max_parallel_requests=endpoint.max_parallel_requests,
            routing_weight=endpoint.routing_weight,
            runtime_condition=endpoint.runtime_condition,
        ).model_dump(mode="python")
        for endpoint in endpoints.endpoints
    ]
    capacity = sum(endpoint.max_parallel_requests for endpoint in endpoints.endpoints)
    if max_parallel_requests is not None:
        if (
            isinstance(max_parallel_requests, bool)
            or not isinstance(max_parallel_requests, int)
            or max_parallel_requests <= 0
        ):
            raise ValueError("max_parallel_requests must be a positive integer")
        capacity = min(capacity, max_parallel_requests)
    raw["max_parallel_requests"] = capacity
    return LLMProviderProfile.model_validate(raw)


def observe_local_endpoints(
    *,
    profile: LLMProviderProfile,
    endpoints: LocalEndpointSet,
    credential: LocalEndpointCredential,
    timeout_seconds: float = 20.0,
    urlopen: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Ask every endpoint which model and server version it runs.

    Every endpoint must serve the profile's model. If the servers report a
    context length, it must cover the profile's context window. All servers
    must report the same version (or none must report one).
    """

    opener = urllib.request.urlopen if urlopen is None else urlopen
    token = credential.secret.get_secret_value()
    lengths: list[int] = []
    versions: set[str | None] = set()
    for endpoint in endpoints.endpoints:
        base = endpoint.api_base.rstrip("/")
        listing = _fetch_json(
            f"{base}/models",
            token=token,
            timeout_seconds=timeout_seconds,
            urlopen=opener,
            endpoint=endpoint.name,
        )
        entries = listing.get("data") if isinstance(listing, Mapping) else None
        served = [
            entry
            for entry in entries or []
            if isinstance(entry, Mapping) and entry.get("id") == profile.model
        ]
        if not served:
            raise LocalEndpointRuntimeError(
                f"endpoint {endpoint.name!r} does not serve {profile.model!r}"
            )
        length = served[0].get("max_model_len")
        if isinstance(length, int) and not isinstance(length, bool):
            lengths.append(length)
        root = base[: -len("/v1")] if base.endswith("/v1") else base
        try:
            version_payload = _fetch_json(
                f"{root}/version",
                token=token,
                timeout_seconds=timeout_seconds,
                urlopen=opener,
                endpoint=endpoint.name,
            )
        except LocalEndpointRuntimeError:
            versions.add(None)
        else:
            version = (
                version_payload.get("version")
                if isinstance(version_payload, Mapping)
                else None
            )
            versions.add(version if isinstance(version, str) and version else None)
    if len(versions) != 1:
        raise LocalEndpointRuntimeError(
            "the endpoints report different server versions: "
            + ", ".join(sorted(str(version) for version in versions))
        )
    assert profile.context_window is not None
    served_length = min(lengths) if lengths else None
    if served_length is not None and served_length < profile.context_window:
        raise LocalEndpointRuntimeError(
            f"an endpoint serves a context of {served_length} tokens, below the "
            f"profile's context window of {profile.context_window}"
        )
    return {
        "served_max_model_len": served_length,
        "server_version": next(iter(versions)),
        "endpoint_count": len(endpoints.endpoints),
        "runtime_conditions": sorted(
            {endpoint.runtime_condition for endpoint in endpoints.endpoints}
        ),
    }


def verify_and_write_local_lock(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: LocalEndpointCredential,
    lock_path: Path | str,
    environ: Mapping[str, str] | None = None,
    timeout_seconds: float = 20.0,
    urlopen: Callable[..., Any] | None = None,
) -> LocalEndpointLock:
    """Observe the endpoints and write the lock that the run contract binds."""

    endpoints = load_local_endpoints(environ=environ)
    profile = load_local_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
        endpoints=endpoints,
    )
    _validate_credential_for_profile(credential, profile)
    observed = observe_local_endpoints(
        profile=profile,
        endpoints=endpoints,
        credential=credential,
        timeout_seconds=timeout_seconds,
        urlopen=urlopen,
    )
    assert profile.revision is not None and profile.context_window is not None
    lock = LocalEndpointLock(
        profile=profile.name,
        model=profile.model,
        request_model=profile.model,
        revision=profile.revision,
        context_window=profile.context_window,
        served_max_model_len=observed["served_max_model_len"],
        server_version=observed["server_version"],
        endpoint_count_at_lock=observed["endpoint_count"],
        runtime_conditions_at_lock=tuple(observed["runtime_conditions"]),
        verified_at_utc=datetime.now(UTC),
    )
    _atomic_write_text(Path(lock_path), lock.model_dump_json(indent=2) + "\n")
    return lock


def load_matching_local_lock(
    *,
    profiles_path: Path | str,
    profile_name: str,
    lock_path: Path | str,
) -> LocalEndpointLock:
    """Load a lock and fail if it does not match the selected profile."""

    profile = load_local_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
    )
    lock = LocalEndpointLock.model_validate_json(
        Path(lock_path).read_text(encoding="utf-8")
    )
    expected = {
        "profile": profile.name,
        "model": profile.model,
        "request_model": profile.model,
        "revision": profile.revision,
        "context_window": profile.context_window,
    }
    observed = {key: getattr(lock, key) for key in expected}
    if observed != expected:
        raise LocalEndpointRuntimeError(
            f"endpoint lock does not match self-hosted profile {profile_name!r}"
        )
    return lock


def verify_current_local_endpoints(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: LocalEndpointCredential,
    lock: LocalEndpointLock,
    observation_log: Path | None = None,
    environ: Mapping[str, str] | None = None,
    timeout_seconds: float = 20.0,
    urlopen: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Recheck the endpoints before unfinished generation.

    The endpoint set may differ from the one at lock time. The served model,
    the server version and a sufficient context length may not.
    """

    endpoints = load_local_endpoints(environ=environ)
    profile = load_local_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
        endpoints=endpoints,
    )
    _validate_credential_for_profile(credential, profile)
    observed = observe_local_endpoints(
        profile=profile,
        endpoints=endpoints,
        credential=credential,
        timeout_seconds=timeout_seconds,
        urlopen=urlopen,
    )
    if observed["server_version"] != lock.server_version:
        raise LocalEndpointRuntimeError(
            "the endpoints run server version "
            f"{observed['server_version']!r}; the run is locked to "
            f"{lock.server_version!r}"
        )
    if observation_log is not None:
        record = {
            "schema_version": LOCAL_OBSERVATION_SCHEMA_VERSION,
            "profile": profile.name,
            "observed_at_utc": datetime.now(UTC).isoformat(),
            "endpoints": [
                {
                    "name": endpoint.name,
                    "max_parallel_requests": endpoint.max_parallel_requests,
                    "routing_weight": endpoint.routing_weight,
                    "runtime_condition": endpoint.runtime_condition,
                }
                for endpoint in endpoints.endpoints
            ],
            **observed,
        }
        observation_log.parent.mkdir(parents=True, exist_ok=True)
        with observation_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    return observed


def build_local_runner(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: LocalEndpointCredential,
    environ: Mapping[str, str] | None = None,
    max_parallel_requests: int | None = None,
    completion_callable: CompletionCallable | None = None,
    telemetry_path: Path | str | None = None,
    telemetry_session_id: str | None = None,
    routing_identity: str | None = None,
    generation_admission_hook: GenerationAdmissionHook | None = None,
    retry_sleep: RetrySleepCallable | None = None,
) -> ProviderStructuredLLM:
    """Build a runner whose environment contains only the endpoint key."""

    profile = load_local_runtime_profile(
        profiles_path=profiles_path,
        profile_name=profile_name,
        endpoints=load_local_endpoints(environ=environ),
        max_parallel_requests=max_parallel_requests,
    )
    _validate_credential_for_profile(credential, profile)
    return ProviderStructuredLLM(
        profile=profile,
        completion_callable=completion_callable,
        environ=credential._isolated_environ(),
        telemetry_path=telemetry_path,
        telemetry_session_id=telemetry_session_id,
        routing_identity=routing_identity,
        generation_admission_hook=generation_admission_hook,
        retry_sleep=retry_sleep,
    )


async def run_local_doctor(
    *,
    profiles_path: Path | str,
    profile_name: str,
    credential: LocalEndpointCredential,
    environ: Mapping[str, str] | None = None,
    completion_callable: CompletionCallable | None = None,
) -> dict[str, Any]:
    """Make one tiny strict-schema call per endpoint.

    Schema repairs and transport retries are off, so a server that does not
    enforce the response schema fails here and not in the middle of a run.
    """

    endpoints = load_local_endpoints(environ=environ)
    results = []
    for endpoint in endpoints.endpoints:
        single = LocalEndpointSet(
            schema_version=LOCAL_ENDPOINTS_SCHEMA_VERSION,
            endpoints=(endpoint,),
        )
        profile = load_local_runtime_profile(
            profiles_path=profiles_path,
            profile_name=profile_name,
            endpoints=single,
        )
        _validate_credential_for_profile(credential, profile)
        raw = profile.model_dump(mode="python")
        raw["name"] = f"{profile.name}-doctor"
        raw["max_structured_repair_retries"] = 0
        raw["max_transport_retries"] = 0
        raw["streaming_progress"] = None
        stage_caps = dict(raw["stage_max_output_tokens"])
        stage_caps["provider_doctor"] = 64
        raw["stage_max_output_tokens"] = stage_caps
        stage_timeouts = dict(raw.get("stage_service_timeout_seconds") or {})
        stage_timeouts["provider_doctor"] = 120
        raw["stage_service_timeout_seconds"] = stage_timeouts
        runner = ProviderStructuredLLM(
            profile=LLMProviderProfile.model_validate(raw),
            completion_callable=completion_callable,
            environ=credential._isolated_environ(),
        )
        response = await runner.run_structured_messages(
            role="provider_doctor",
            step_name="provider_doctor",
            prompt_name="local_strict_schema_doctor",
            prompt_version="v1",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return only the JSON object required by the response schema."
                    ),
                },
                {"role": "user", "content": 'Return {"status":"ok"}.'},
            ],
            output_type=LocalDoctorResponse,
            timeout_override_seconds=120,
            logical_request_id=f"local-endpoint-doctor-v1-{endpoint.name}",
        )
        results.append(
            {
                "endpoint": endpoint.name,
                "strict_schema_validated": response.status == "ok",
            }
        )
    return {
        "schema_version": "mv_law_local_doctor_v1",
        "provider": "openai_compatible",
        "profile": profile_name,
        "endpoints": results,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }


def _validate_credential_for_profile(
    credential: LocalEndpointCredential,
    profile: LLMProviderProfile,
) -> None:
    if credential.env_name != profile.api_key_env:
        raise LocalEndpointRuntimeError(
            "credential environment name does not match the selected profile"
        )


def _fetch_json(
    url: str,
    *,
    token: str,
    timeout_seconds: float,
    urlopen: Callable[..., Any],
    endpoint: str,
) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "mv-law-reviewer/1",
        },
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        # The address stays out of the message: it is private infrastructure.
        raise LocalEndpointRuntimeError(
            f"endpoint {endpoint!r} did not answer: {type(exc).__name__}"
        ) from exc
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LocalEndpointRuntimeError(
            f"endpoint {endpoint!r} returned no valid JSON"
        ) from exc


def _atomic_write_text(destination: Path, payload: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "LOCAL_API_KEY_ENV",
    "LOCAL_ENDPOINTS_FILE_ENV",
    "LocalDoctorResponse",
    "LocalEndpoint",
    "LocalEndpointCredential",
    "LocalEndpointLock",
    "LocalEndpointRuntimeError",
    "LocalEndpointSet",
    "acquire_local_credential",
    "build_local_runner",
    "is_local_profile",
    "load_local_endpoints",
    "load_local_runtime_profile",
    "load_matching_local_lock",
    "observe_local_endpoints",
    "run_local_doctor",
    "verify_and_write_local_lock",
    "verify_current_local_endpoints",
]
