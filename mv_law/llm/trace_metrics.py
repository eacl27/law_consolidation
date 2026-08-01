"""Minimal token/cost report models retained for application artifacts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TokenCostSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    cost_input: float = 0.0
    cost_output: float = 0.0
    cost_cached_input: float = 0.0
    cost_total: float = 0.0
    cost_litellm_cache_saved: float = 0.0
    provider_actual_cost_total: float = 0.0
    litellm_cache_hit_count: int = 0


class TokenCostAggregate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    totals: TokenCostSummary = Field(default_factory=TokenCostSummary)
    by_role: dict[str, TokenCostSummary] = Field(default_factory=dict)
    by_step: dict[str, TokenCostSummary] = Field(default_factory=dict)
    by_step_and_role: dict[str, dict[str, TokenCostSummary]] = Field(
        default_factory=dict
    )


__all__ = ["TokenCostAggregate", "TokenCostSummary"]
