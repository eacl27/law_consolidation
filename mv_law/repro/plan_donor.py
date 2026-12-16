"""Reuse the plans of a sealed run in another run of the same inputs.

An ablation that changes what happens after planning should not also change
the plans. A run configured with a plan donor asks no model for a plan: every
planning request is answered from the response journal of a sealed donor run.

The donor answer is used only if the request is the same request: same step,
prompt name and version, messages and response schema. A unit whose plan the
donor's model failed to produce (a journaled structured-response error) fails
in the same way here. A request the donor never answered is an error; the run
stops instead of asking a model.

The donor is identified by the SHA-256 of its ``run_seal.json``. That value
stands in the run configuration, which the run contract binds; the donor's
folder is given in the environment variable ``MV_LAW_PLAN_DONOR_DIR``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mv_law.llm import LLMStructuredResponseError, output_schema_sha256
from mv_law.repro.checkpoint import verify_application_seal
from mv_law.repro.io import sha256_file

PLAN_DONOR_DIR_ENV = "MV_LAW_PLAN_DONOR_DIR"
_PLAN_STEP = "step1_plan"
_JOURNAL_SCHEMA = "mv_law_structured_response_journal_v2"


class PlanDonorError(RuntimeError):
    """The donor run cannot answer a planning request of this run."""


class PlanDonor:
    """Planning outcomes of a sealed run, indexed by logical request."""

    def __init__(
        self,
        *,
        seal_sha256: str,
        outcomes: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.seal_sha256 = seal_sha256
        self._outcomes = dict(outcomes)
        self.replayed = 0
        self.replayed_errors = 0

    def __len__(self) -> int:
        return len(self._outcomes)

    @classmethod
    def load(
        cls,
        *,
        expected_seal_sha256: str,
        environ: Mapping[str, str] | None = None,
    ) -> PlanDonor:
        environment = os.environ if environ is None else environ
        raw = environment.get(PLAN_DONOR_DIR_ENV)
        if not raw or not raw.strip():
            raise PlanDonorError(
                f"set {PLAN_DONOR_DIR_ENV} to the application folder of the "
                "sealed donor run"
            )
        application_dir = Path(raw).resolve()
        seal_path = application_dir / "run_seal.json"
        if seal_path.is_symlink() or not seal_path.is_file():
            raise PlanDonorError("the plan donor is not a sealed application run")
        observed = sha256_file(seal_path)
        if observed != expected_seal_sha256:
            raise PlanDonorError(
                "the plan donor's seal differs from the one in the run configuration"
            )
        verify_application_seal(application_dir)
        outcomes: dict[str, dict[str, Any]] = {}
        responses = application_dir / "responses"
        for entry_path in sorted(responses.rglob("*.json")):
            if entry_path.is_symlink():
                raise PlanDonorError("unsafe journal entry in the plan donor")
            payload = json.loads(entry_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != _JOURNAL_SCHEMA:
                raise PlanDonorError("unknown journal format in the plan donor")
            request = payload["request"]
            if request.get("step_name") != _PLAN_STEP:
                continue
            request_id = request.get("logical_request_id")
            if not request_id or request_id in outcomes:
                raise PlanDonorError(
                    "the plan donor holds a planning request without a unique id"
                )
            outcomes[request_id] = {
                "request": request,
                "outcome": payload["outcome"],
                "response": payload.get("response"),
                "error": payload.get("error"),
            }
        if not outcomes:
            raise PlanDonorError("the plan donor holds no planning outcome")
        return cls(seal_sha256=observed, outcomes=outcomes)

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": "mv_law_plan_donor_use_v1",
            "donor_seal_sha256": self.seal_sha256,
            "donor_planning_outcomes": len(self._outcomes),
            "replayed": self.replayed,
            "replayed_structured_errors": self.replayed_errors,
        }

    def answer(
        self,
        *,
        step_name: str | None,
        prompt_name: str,
        prompt_version: str,
        messages: list[dict[str, str]],
        output_type: type,
        logical_request_id: str | None,
    ) -> Any:
        if step_name != _PLAN_STEP:
            raise PlanDonorError("a plan donor answers planning requests only")
        entry = self._outcomes.get(logical_request_id or "")
        if entry is None:
            raise PlanDonorError(
                f"the plan donor has no outcome for request {logical_request_id!r}"
            )
        request = entry["request"]
        same = (
            request.get("prompt_name") == prompt_name
            and request.get("prompt_version") == prompt_version
            and request.get("messages") == messages
            and request.get("output_schema_sha256") == output_schema_sha256(output_type)
        )
        if not same:
            raise PlanDonorError(
                "the planning request differs from the donor's request "
                f"{logical_request_id!r} (prompt, input or schema changed)"
            )
        self.replayed += 1
        if entry["outcome"] == "structured_error":
            self.replayed_errors += 1
            raise LLMStructuredResponseError(str((entry["error"] or {}).get("message")))
        if entry["outcome"] != "response":
            raise PlanDonorError("unknown outcome in the plan donor")
        return output_type.model_validate(entry["response"])


class DonorPlanRunner:
    """Stands where the model runner is expected in the planner."""

    def __init__(self, donor: PlanDonor) -> None:
        self._donor = donor

    async def run_structured_messages(
        self,
        *,
        role: str,
        extractor_name: str | None = None,
        step_name: str | None = None,
        prompt_name: str,
        prompt_version: str,
        messages: list[dict[str, str]],
        output_type: type,
        timeout_override_seconds: float | None = None,
        logical_request_id: str | None = None,
    ) -> Any:
        del role, extractor_name, timeout_override_seconds
        return self._donor.answer(
            step_name=step_name,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            messages=messages,
            output_type=output_type,
            logical_request_id=logical_request_id,
        )


__all__ = ["PLAN_DONOR_DIR_ENV", "DonorPlanRunner", "PlanDonor", "PlanDonorError"]
