"""A reply that is too long to be sent back for a structured repair ends the request as an invalid reply."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.llm import LLMStructuredResponseError, ProviderStructuredLLM
from mv_law.llm.provider import LLMContextBudgetError
from mv_law.repro.local_runtime import (
    LocalEndpoint,
    LocalEndpointSet,
    load_local_runtime_profile,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _runner(completion) -> ProviderStructuredLLM:
    endpoints = LocalEndpointSet(
        schema_version="mv_law_local_endpoints_v1",
        endpoints=(
            LocalEndpoint(name="card-0", api_base="http://endpoint-a.test/v1", max_parallel_requests=1, runtime_condition="test"),
        ),
    )
    profile = load_local_runtime_profile(
        profiles_path=CONFIGS / "limits_max_endpoint.yaml", profile_name="limits_max", endpoints=endpoints
    ).model_copy(update={"max_transport_retries": 0, "streaming_progress": None})
    return ProviderStructuredLLM(profile=profile, completion_callable=completion, environ={profile.api_key_env: "test-only"})


def _ask(runner: ProviderStructuredLLM) -> Any:
    return asyncio.run(
        runner.run_structured_messages(
            role="step",
            step_name="canonical_apply_rewrite",
            prompt_name="fixture",
            prompt_version="1",
            messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            output_type=CanonicalMaterializationResponse,
            logical_request_id="fixture:1",
        )
    )


def _answer(content: str) -> dict[str, Any]:
    return {
        "model": "Qwen/Qwen3.6-35B-A3B-FP8",
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def test_an_invalid_reply_too_long_to_send_back_ends_the_request_as_an_invalid_reply() -> None:
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _answer("x" * 300_000)  # complete, not JSON; its repair request would exceed the context window

    with pytest.raises(LLMStructuredResponseError) as raised:
        _ask(_runner(completion))
    assert not isinstance(raised.value, LLMContextBudgetError)
    assert isinstance(raised.value.__cause__, LLMContextBudgetError)
    assert len(calls) == 1  # the repair request was not sent


def test_a_short_invalid_reply_is_still_repaired() -> None:
    valid = CanonicalMaterializationResponse(decision="needs_review", xml=None, actions=[], reason="r").model_dump_json()
    replies = ["not json", valid]
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _answer(replies[len(calls) - 1])

    answer = _ask(_runner(completion))
    assert isinstance(answer, CanonicalMaterializationResponse) and answer.decision == "needs_review"
    assert len(calls) == 2 and calls[1]["messages"][-2] == {"role": "assistant", "content": "not json"}
