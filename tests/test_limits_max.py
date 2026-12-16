"""The configuration with the largest output cap that the context window allows (configs/limits_max.toml)."""

from __future__ import annotations

import asyncio
import tomllib
from pathlib import Path
from typing import Any

import yaml

from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.llm import ProviderStructuredLLM
from mv_law.llm.provider import _output_schema, conservative_utf8_prompt_token_bound
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.local_runtime import (
    LocalEndpoint,
    LocalEndpointSet,
    load_local_runtime_profile,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WINDOW, MARGIN, CAP = 262_144, 4_096, 258_048


def _settings(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def test_the_configuration_is_the_one_of_the_cap_of_131072_tokens_with_another_profile() -> None:
    swap = {
        'provider_profiles = "limits_endpoint.yaml"': 'provider_profiles = "limits_max_endpoint.yaml"',
        'profile = "limits_131072"': 'profile = "limits_max"',
    }
    assert _settings(CONFIGS / "limits_max.toml") == [swap.get(x, x) for x in _settings(CONFIGS / "limits_131072.toml")]
    shipped = ReviewerRunConfig.model_validate(tomllib.loads((CONFIGS / "limits_max.toml").read_text(encoding="utf-8")))
    assert shipped.executor == "staged_llm" and shipped.dependency_planner is True
    assert [model.profile for model in shipped.models] == ["limits_max"]


def test_the_profile_differs_from_the_cap_of_131072_tokens_only_in_name_and_cap() -> None:
    ours = yaml.safe_load((CONFIGS / "limits_max_endpoint.yaml").read_text(encoding="utf-8"))
    theirs = yaml.safe_load((CONFIGS / "limits_endpoint.yaml").read_text(encoding="utf-8"))
    assert ours["default_profile"] == "limits_max" and list(ours["profiles"]) == ["limits_max"]
    profile, reference = ours["profiles"]["limits_max"], theirs["profiles"]["limits_131072"]
    capped = {"name", "max_output_tokens", "stage_max_output_tokens", "request_params"}
    assert {k: v for k, v in profile.items() if k not in capped} == {k: v for k, v in reference.items() if k not in capped}
    assert {k: v for k, v in profile["request_params"].items() if k != "max_tokens"} == {
        k: v for k, v in reference["request_params"].items() if k != "max_tokens"
    }
    # The cap is the whole context window less the safety margin, for every step, and it is reduced per request.
    assert profile["context_window"] == WINDOW and profile["context_safety_margin"] == MARGIN
    assert profile["max_output_tokens"] == profile["request_params"]["max_tokens"] == CAP == WINDOW - MARGIN
    assert set(profile["stage_max_output_tokens"].values()) == {CAP}
    assert set(profile["stage_max_output_tokens"]) == set(reference["stage_max_output_tokens"])
    assert profile["context_clamp_output_tokens"] is True and profile["timeout_seconds"] is None
    assert profile["stage_service_timeout_seconds"] == {}


def test_a_request_may_use_what_the_context_window_leaves_after_its_prompt() -> None:
    endpoints = LocalEndpointSet(
        schema_version="mv_law_local_endpoints_v1",
        endpoints=(
            LocalEndpoint(name="card-0", api_base="http://endpoint-a.test/v1", max_parallel_requests=1, runtime_condition="test"),
        ),
    )
    profile = load_local_runtime_profile(
        profiles_path=CONFIGS / "limits_max_endpoint.yaml", profile_name="limits_max", endpoints=endpoints
    ).model_copy(update={"max_transport_retries": 0, "streaming_progress": None})
    seen: list[dict[str, Any]] = []
    reply = CanonicalMaterializationResponse(decision="needs_review", xml=None, actions=[], reason="r").model_dump_json()

    async def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {
            "model": "Qwen/Qwen3.6-35B-A3B-FP8",
            "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    runner = ProviderStructuredLLM(profile=profile, completion_callable=completion, environ={profile.api_key_env: "test-only"})
    for size in (1, 50_000, 200_000):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * size}]
        asyncio.run(
            runner.run_structured_messages(
                role="step",
                step_name="canonical_apply_rewrite",
                prompt_name="fixture",
                prompt_version="1",
                messages=messages,
                output_type=CanonicalMaterializationResponse,
                logical_request_id=f"fixture:{size}",
            )
        )
        bound = conservative_utf8_prompt_token_bound(
            messages,
            output_schema=_output_schema(
                CanonicalMaterializationResponse, CanonicalMaterializationResponse.__pydantic_validator__
            ),
        )
        assert seen[-1]["max_tokens"] == WINDOW - MARGIN - bound
        assert bound > size and seen[-1]["max_tokens"] + bound + MARGIN == WINDOW
