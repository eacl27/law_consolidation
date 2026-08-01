from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from mv_law.llm import (
    DEEPINFRA_OPENAI_API_BASE,
    DeepInfraModelVerificationError,
    LLMContextBudgetError,
    LLMProviderCallError,
    LLMProviderConfigurationError,
    LLMProviderProfile,
    LLMStructuredResponseError,
    ProviderStructuredLLM,
    conservative_utf8_prompt_token_bound,
    load_provider_profile,
    verify_deepinfra_model,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "deepinfra.yaml"


class OutputModel(BaseModel):
    value: int


def _profile(**updates: Any) -> LLMProviderProfile:
    raw = load_provider_profile(
        "deepinfra_qwen_parallel_4",
        path=CONFIG_PATH,
        environ={},
    ).model_dump(mode="python")
    raw.update(
        {
            "name": "deepinfra-test",
            "streaming_progress": None,
            "stage_service_timeout_seconds": {},
            "max_structured_repair_retries": 0,
            **updates,
        }
    )
    return LLMProviderProfile.model_validate(raw)


def _request() -> dict[str, Any]:
    return {
        "role": "application",
        "step_name": "canonical_apply_rewrite",
        "prompt_name": "test",
        "prompt_version": "v1",
        "messages": [{"role": "user", "content": "Return the value."}],
        "output_type": OutputModel,
        "logical_request_id": "window-0001/op-1",
    }


def _success(value: int = 7) -> dict[str, Any]:
    return {
        "model": "Qwen/Qwen3.6-35B-A3B",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps({"value": value})},
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "total_tokens": 25,
        },
    }


def test_shipped_profiles_pin_model_caps_sampling_and_parallel_options() -> None:
    serial = load_provider_profile(
        "deepinfra_qwen_serial", path=CONFIG_PATH, environ={}
    )
    parallel_4 = load_provider_profile(
        "deepinfra_qwen_parallel_4", path=CONFIG_PATH, environ={}
    )
    parallel_8 = load_provider_profile(
        "deepinfra_qwen_parallel_8", path=CONFIG_PATH, environ={}
    )

    assert [
        serial.max_parallel_requests,
        parallel_4.max_parallel_requests,
        parallel_8.max_parallel_requests,
    ] == [1, 4, 8]
    assert parallel_4.deepinfra_model_spec is not None
    assert parallel_4.deepinfra_model_spec.request_model == (
        "Qwen/Qwen3.6-35B-A3B:61a5771f218894aaacf97551e24a25b866750fc2"
    )
    assert parallel_4.stage_max_output_tokens == {
        "step1_plan": 16_384,
        "canonical_apply_rewrite": 16_384,
        "canonical_apply_rewrite_reflect": 4_096,
    }
    assert parallel_4.stage_output_token_ceilings == {}
    assert parallel_4.request_params == {
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 16_384,
        "seed": 0,
        "extra_body": {"top_k": 20, "reasoning_effort": "none"},
    }
    assert all(deployment.api_base is None for deployment in parallel_4.deployments)


def test_custom_model_may_advertise_a_larger_cap_and_fewer_optional_fields() -> None:
    raw = _profile().model_dump(mode="python")
    raw["deepinfra_model_spec"]["max_output_tokens"] = 32_768
    raw["deepinfra_model_spec"]["required_openai_input_fields"] = (
        "max_tokens",
        "messages",
        "model",
        "response_format",
        "seed",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
    )
    raw["request_params"].pop("extra_body")

    profile = LLMProviderProfile.model_validate(raw)

    assert profile.max_output_tokens == 16_384
    assert profile.deepinfra_model_spec is not None
    assert profile.deepinfra_model_spec.max_output_tokens == 32_768
    assert "extra_body" not in profile.request_params


def test_custom_model_must_declare_every_runtime_request_capability() -> None:
    raw = _profile().model_dump(mode="python")
    raw["deepinfra_model_spec"]["required_openai_input_fields"] = (
        "max_tokens",
        "messages",
        "model",
        "response_format",
        "stream",
        "stream_options",
    )

    with pytest.raises(ValueError, match="every field sent at runtime"):
        LLMProviderProfile.model_validate(raw)


def test_custom_model_capability_cannot_be_below_reviewer_request_cap() -> None:
    raw = _profile().model_dump(mode="python")
    raw["deepinfra_model_spec"]["max_output_tokens"] = 8_192

    with pytest.raises(ValueError, match="advertised model output capability"):
        LLMProviderProfile.model_validate(raw)


def test_request_uses_fixed_https_endpoint_exact_pin_and_injected_secret() -> None:
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _success()

    secret = "hidden-deepinfra-token"
    client = ProviderStructuredLLM(
        profile=_profile(),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": secret},
    )
    result = asyncio.run(client.run_structured_messages(**_request()))

    assert result == OutputModel(value=7)
    assert len(calls) == 1
    assert calls[0]["base_url"] == DEEPINFRA_OPENAI_API_BASE
    assert calls[0]["model"] == (
        "openai/Qwen/Qwen3.6-35B-A3B:61a5771f218894aaacf97551e24a25b866750fc2"
    )
    assert calls[0]["api_key"] == secret
    assert calls[0]["max_tokens"] == 16_384
    assert calls[0]["extra_body"] == {
        "top_k": 20,
        "reasoning_effort": "none",
    }
    assert secret not in repr(client.profile)


def test_missing_credential_fails_before_generation_without_dummy_auth() -> None:
    calls = 0

    async def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _success()

    client = ProviderStructuredLLM(
        profile=_profile(),
        completion_callable=completion,
        environ={},
    )
    with pytest.raises(LLMProviderConfigurationError, match="DEEPINFRA_TOKEN"):
        asyncio.run(client.run_structured_messages(**_request()))
    assert calls == 0


def test_utf8_preflight_is_local_conservative_and_fail_closed() -> None:
    ascii_bound = conservative_utf8_prompt_token_bound(
        [{"role": "user", "content": "a"}], output_schema={"type": "object"}
    )
    unicode_bound = conservative_utf8_prompt_token_bound(
        [{"role": "user", "content": "ä"}], output_schema={"type": "object"}
    )
    assert unicode_bound == ascii_bound + 1

    calls = 0

    async def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _success()

    client = ProviderStructuredLLM(
        profile=_profile(),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "secret"},
    )
    request = _request()
    request["messages"] = [{"role": "user", "content": "x" * 260_000}]
    with pytest.raises(LLMContextBudgetError, match="UTF-8 context bound"):
        asyncio.run(client.run_structured_messages(**request))
    assert calls == 0


def test_output_cap_is_one_shot_and_never_escalated_or_continued() -> None:
    calls = 0

    async def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "model": "Qwen/Qwen3.6-35B-A3B",
            "choices": [{"finish_reason": "length", "message": {"content": "{}"}}],
            "usage": {
                "prompt_tokens": 20,
                "completion_tokens": 16_384,
                "total_tokens": 16_404,
            },
        }

    client = ProviderStructuredLLM(
        profile=_profile(),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "secret"},
    )
    with pytest.raises(LLMStructuredResponseError, match="one-shot"):
        asyncio.run(client.run_structured_messages(**_request()))
    assert calls == 1


def test_response_from_a_different_model_is_rejected() -> None:
    async def completion(**_kwargs: Any) -> dict[str, Any]:
        response = _success()
        response["model"] = "Vendor/Unexpected-Model"
        return response

    client = ProviderStructuredLLM(
        profile=_profile(),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "secret"},
    )
    with pytest.raises(LLMProviderConfigurationError, match="response model"):
        asyncio.run(client.run_structured_messages(**_request()))


def test_retries_only_retryable_status_and_honors_retry_after() -> None:
    class RateLimitError(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"Retry-After": "7"})

    calls = 0
    sleeps: list[float] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RateLimitError("slow down")
        return _success(11)

    async def retry_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    client = ProviderStructuredLLM(
        profile=_profile(max_transport_retries=1),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "secret"},
        retry_sleep=retry_sleep,
    )
    result = asyncio.run(client.run_structured_messages(**_request()))
    assert result == OutputModel(value=11)
    assert calls == 2
    assert sleeps == [7.0]


def test_http_400_is_not_retried_even_if_sdk_error_name_says_connection() -> None:
    class BadRequestError(Exception):
        status_code = 400

    class APIConnectionError(Exception):
        pass

    calls = 0

    async def completion(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        try:
            raise BadRequestError("bad request")
        except BadRequestError as exc:
            raise APIConnectionError("SDK wrapper") from exc

    client = ProviderStructuredLLM(
        profile=_profile(max_transport_retries=2),
        completion_callable=completion,
        environ={"DEEPINFRA_TOKEN": "secret"},
    )
    with pytest.raises(LLMProviderCallError):
        asyncio.run(client.run_structured_messages(**_request()))
    assert calls == 1


class _BytesResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, sort_keys=True).encode("utf-8")

    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


def _metadata_opener(
    spec: Any,
    *,
    deprecated: Any = None,
    replaced_by: str | None = None,
    captured_authorization: list[str | None] | None = None,
):
    metadata = {
        "model_name": spec.model,
        "version": spec.version,
        "max_tokens": spec.context_window,
        "max_output_tokens": spec.max_output_tokens,
        "quantization": spec.quantization,
        "deprecated": deprecated,
        "replaced_by": replaced_by,
        "tags": list(spec.required_tags),
    }
    versions = [{"model_name": spec.model, "version": spec.version}]
    schema = {
        "fields_in": [{"name": name} for name in spec.required_openai_input_fields]
    }

    def opener(request: Any, *, timeout: float) -> _BytesResponse:
        assert timeout == 3
        if captured_authorization is not None:
            captured_authorization.append(request.get_header("Authorization"))
        if request.full_url.endswith("/versions"):
            return _BytesResponse(versions)
        if request.full_url.endswith("/schema/openai-chat-completions"):
            return _BytesResponse(schema)
        return _BytesResponse(metadata)

    return opener


def test_metadata_lock_checks_version_capabilities_and_never_serializes_token() -> None:
    profile = _profile()
    assert profile.deepinfra_model_spec is not None
    spec = profile.deepinfra_model_spec
    authorization: list[str | None] = []
    secret = "metadata-secret"

    lock = verify_deepinfra_model(
        spec,
        environ={"CUSTOM_DEEPINFRA_KEY": secret},
        api_key_env="CUSTOM_DEEPINFRA_KEY",
        timeout_seconds=3,
        urlopen=_metadata_opener(
            spec,
            captured_authorization=authorization,
        ),
    )

    assert authorization == [f"Bearer {secret}"] * 3
    assert lock.request_model == spec.request_model
    assert lock.version in lock.available_versions
    assert lock.deprecated is None
    assert lock.replaced_by is None
    assert secret not in lock.model_dump_json()
    assert len(lock.model_metadata_sha256) == 64


def test_metadata_lock_rejects_deprecation_or_replacement() -> None:
    profile = _profile()
    assert profile.deepinfra_model_spec is not None
    spec = profile.deepinfra_model_spec

    with pytest.raises(DeepInfraModelVerificationError, match="deprecated"):
        verify_deepinfra_model(
            spec,
            environ={},
            timeout_seconds=3,
            urlopen=_metadata_opener(spec, deprecated="2026-09-01"),
        )
    with pytest.raises(DeepInfraModelVerificationError, match="replacement"):
        verify_deepinfra_model(
            spec,
            environ={},
            timeout_seconds=3,
            urlopen=_metadata_opener(spec, replaced_by="Vendor/NewModel"),
        )


def test_streaming_requests_need_only_final_usage_not_vllm_continuous_stats() -> None:
    profile = load_provider_profile(
        "deepinfra_qwen_parallel_4", path=CONFIG_PATH, environ={}
    )
    client = ProviderStructuredLLM(
        profile=profile,
        completion_callable=lambda **_kwargs: None,  # type: ignore[arg-type]
        environ={"DEEPINFRA_TOKEN": "secret"},
    )
    kwargs = client._common_request_kwargs(  # noqa: SLF001 - focused contract test
        messages=[{"role": "user", "content": "test"}],
        output_type=OutputModel,
        timeout=10,
        output_tokens=4_096,
    )
    assert kwargs["stream_options"] == {"include_usage": True}


def test_source_contains_no_local_tokenizer_or_dummy_credential() -> None:
    source = (Path(__file__).parents[1] / "mv_law" / "llm" / "provider.py").read_text(
        encoding="utf-8"
    )
    assert '"/tokenize"' not in source
    assert '"EMPTY"' not in source


def test_deepinfra_profile_rejects_cap_escalation_and_reasoning() -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["profiles"][
        "deepinfra_qwen_parallel_4"
    ]
    with_escalation = copy.deepcopy(raw)
    with_escalation["stage_output_token_ceilings"] = {"step1_plan": 16_384}
    with pytest.raises(ValueError, match="forbid output-cap escalation"):
        LLMProviderProfile.model_validate(with_escalation)

    with_reasoning = copy.deepcopy(raw)
    with_reasoning["request_params"]["extra_body"]["reasoning_effort"] = "high"
    with pytest.raises(ValueError, match="reasoning_effort"):
        LLMProviderProfile.model_validate(with_reasoning)
