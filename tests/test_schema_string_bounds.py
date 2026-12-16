"""Length bounds of answer strings: out of the enforced schema, still validated."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from mv_law.application.canonical.materializer import (
    CanonicalMaterializationReflectReview,
)
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.contracts import Step1WirePlan
from mv_law.llm import (
    LLMStructuredResponseError,
    ProviderStructuredLLM,
    load_provider_profile,
)
from mv_law.llm.provider import (
    output_schema_sha256,
    response_format_without_string_bounds,
)
from mv_law.repro.local_runtime import (
    LOCAL_API_KEY_ENV,
    LocalEndpoint,
    LocalEndpointSet,
    load_local_runtime_profile,
)

CONFIG_DIR = Path(__file__).parents[1] / "configs"
LOCAL_PROFILE = "local_qwen36_fp8_bounded_tokens"


class _Probe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # A property that is named like a schema keyword must survive.
    maxLength: str = Field(max_length=8)
    note: str | None = Field(default=None, min_length=1, max_length=12)
    parts: list[str] = Field(default_factory=list, max_length=3)


def _count(schema: Any, keyword: str) -> int:
    return json.dumps(schema).count(f'"{keyword}":')


@pytest.mark.parametrize(
    "model",
    [
        CanonicalMaterializationResponse,
        CanonicalMaterializationReflectReview,
        Step1WirePlan,
    ],
)
def test_sent_schema_has_no_string_length_bound_and_keeps_the_rest(model) -> None:
    from openai.lib import _pydantic

    strict = _pydantic.to_strict_json_schema(model)
    sent = response_format_without_string_bounds(model)

    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["name"] == model.__name__
    assert sent["json_schema"]["strict"] is True
    schema = sent["json_schema"]["schema"]
    assert _count(strict, "maxLength") > 0
    assert _count(schema, "maxLength") == 0 and _count(schema, "minLength") == 0
    for keyword in ("maxItems", "enum", "required", "additionalProperties"):
        assert _count(schema, keyword) == _count(strict, keyword)


def test_a_property_named_like_the_keyword_is_kept() -> None:
    schema = response_format_without_string_bounds(_Probe)["json_schema"]["schema"]

    assert set(schema["properties"]) == {"maxLength", "note", "parts"}
    assert "maxLength" not in schema["properties"]["maxLength"]
    assert schema["properties"]["parts"]["maxItems"] == 3
    assert _count(schema["properties"]["note"], "minLength") == 0


def test_response_formats_are_isolated_and_schema_rebuild_changes_the_hash():
    class Rebuildable(BaseModel):
        value: int

    first = response_format_without_string_bounds(Rebuildable)
    first["json_schema"]["schema"]["properties"].clear()
    fresh_schema = response_format_without_string_bounds(Rebuildable)["json_schema"]
    assert "value" in fresh_schema["schema"]["properties"]
    before = output_schema_sha256(Rebuildable)
    Rebuildable.model_config["title"] = "Rebuilt"
    Rebuildable.model_rebuild(force=True)
    assert output_schema_sha256(Rebuildable) != before
    rebuilt = response_format_without_string_bounds(Rebuildable)["json_schema"]
    assert rebuilt["schema"]["title"] == "Rebuilt"


def _runner(profile, completion) -> ProviderStructuredLLM:
    return ProviderStructuredLLM(
        profile=profile.model_copy(update={"streaming_progress": None}),
        completion_callable=completion,
        environ={profile.api_key_env: "test-only"},
    )


def _answer(payload: dict[str, Any], *, model: str = "probe") -> dict[str, Any]:
    return {
        "model": model,
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def _local_profile():
    endpoints = LocalEndpointSet(
        schema_version="mv_law_local_endpoints_v1",
        endpoints=(
            LocalEndpoint(
                name="card-0",
                api_base="http://endpoint-a.test/v1",
                max_parallel_requests=1,
                runtime_condition="test",
            ),
        ),
    )
    profile = load_local_runtime_profile(
        profiles_path=CONFIG_DIR / "local_endpoint.yaml",
        profile_name=LOCAL_PROFILE,
        endpoints=endpoints,
    )
    assert profile.api_key_env == LOCAL_API_KEY_ENV
    return profile


def _ask(runner: ProviderStructuredLLM, model: type[BaseModel]) -> Any:
    return asyncio.run(
        runner.run_structured_messages(
            role="step",
            step_name="canonical_apply_rewrite",
            prompt_name="fixture",
            prompt_version="v1",
            messages=[{"role": "user", "content": "fixture"}],
            output_type=model,
            logical_request_id="fixture:1",
        )
    )


def test_self_hosted_profile_sends_the_unbounded_schema_and_parses_quotes() -> None:
    seen: list[Any] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["response_format"])
        return _answer(
            {
                "decision": "apply",
                "rewrite_root_ref": None,
                "xml": '<num id="1"><text>a "b" c</text></num>',
                "actions": [],
                "reason": "",
            }
        )

    profile = _local_profile()
    assert profile.schema_string_bounds == "validated_after_parsing"
    response = _ask(_runner(profile, completion), CanonicalMaterializationResponse)

    assert response.xml == '<num id="1"><text>a "b" c</text></num>'
    assert isinstance(seen[0], dict)
    assert _count(seen[0], "maxLength") == 0


def test_hosted_profile_still_sends_the_model_class() -> None:
    seen: list[Any] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["response_format"])
        return _answer(
            {"decision": "needs_review", "rewrite_root_ref": None, "xml": None,
             "actions": [], "reason": ""},
            model="Qwen/Qwen3.6-35B-A3B",
        )

    profile = load_provider_profile(
        "deepinfra_qwen_parallel_4",
        path=CONFIG_DIR / "deepinfra.yaml",
        environ={},
    )
    assert profile.schema_string_bounds == "in_schema"
    assert "schema_string_bounds" not in profile.model_dump(mode="json")
    _ask(_runner(profile, completion), CanonicalMaterializationResponse)

    assert seen[0] is CanonicalMaterializationResponse


def test_an_answer_above_the_bound_is_still_rejected_after_parsing() -> None:
    calls = 0

    async def completion(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return _answer(
            {"decision": "apply", "rewrite_root_ref": None, "xml": "x" * 24_001,
             "actions": [], "reason": ""}
        )

    profile = _local_profile()
    with pytest.raises(LLMStructuredResponseError):
        _ask(_runner(profile, completion), CanonicalMaterializationResponse)
    # The first answer and every repair attempt of the profile were refused.
    assert calls == 1 + profile.max_structured_repair_retries
