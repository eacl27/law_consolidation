from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Literal, Protocol

from lxml import etree
from pydantic import BaseModel, ConfigDict, Field

from mv_law.application.canonical.context import CanonicalContextSelector
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.models import CanonicalLawDocument
from mv_law.application.canonical.mutator import CanonicalMutationResult
from mv_law.application.canonical.payload import (
    CanonicalMaterializationResponse,
    CanonicalPayloadApplyResult,
    CanonicalPayloadValidationIssue,
    CanonicalPayloadApplier,
    CanonicalRewriteSafetyPolicy,
    CanonicalXmlInsertApplier,
    CanonicalXmlRewriteApplier,
)
from mv_law.application.canonical.prompts import CanonicalApplyRewritePromptRenderer
from mv_law.application.canonical.tasks import (
    CanonicalLLMTask,
    CanonicalLLMTaskKind,
    canonical_llm_task_for_kind,
    derive_canonical_llm_task,
)
from mv_law.application.canonical.transactions import CanonicalTransactionKind
from mv_law.application.contracts import CleanStep1Op, NormalizationAction


class CanonicalStructuredRunner(Protocol):
    async def run_structured_messages(
        self,
        *,
        role: str,
        extractor_name: str,
        step_name: str,
        prompt_name: str,
        prompt_version: str,
        messages: list[dict[str, str]],
        output_type: type[BaseModel],
        logical_request_id: str | None = None,
    ) -> BaseModel: ...


class CanonicalReflectIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=1,
        max_length=64,
        description="Kurzer maschinenlesbarer Issue-Code.",
    )
    message: str = Field(
        min_length=1,
        max_length=640,
        description="Konkrete Beschreibung des Problems.",
    )
    kind: Literal[
        "candidate_wrong",
        "task_contract_too_narrow",
        "target_context_ambiguous",
        "unsafe_broader_action_requested",
    ] = Field(default="candidate_wrong", description="Klassifikation des Problems, nicht die Reroute-Entscheidung.")
    evidence: str | None = Field(
        default=None,
        max_length=640,
        description="Konkreter Beleg für die Klassifikation.",
    )


class CanonicalMaterializationReflectReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool = Field(
        description="True genau dann, wenn die kanonische XML-Antwort fachlich passt und unveränderte Inhalte erhält."
    )
    issues: list[CanonicalReflectIssue] = Field(
        default_factory=list,
        max_length=12,
        description="Konkrete Probleme; [] wenn passed true ist.",
    )
    explanation: str = Field(
        default="",
        max_length=1_000,
        description="Kurze Begründung der Bewertung.",
    )


@dataclass(frozen=True)
class CanonicalMaterializationOutcome:
    op_id: str
    result: CanonicalMutationResult
    selected_keys: tuple[str, ...] = ()
    missing_keys: tuple[str, ...] = ()
    ambiguous_target_keys: tuple[str, ...] = ()
    lifted_targets: tuple[dict[str, object], ...] = ()
    decision: str | None = None
    reason: str = ""
    changed_keys: list[str] = field(default_factory=list)
    debug: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalRerouteDecision:
    action: Literal["retry_same_task", "reroute_task", "manual_review", "accept_with_warning"]
    reason: str
    rerouted_task_kind: str | None = None

    def to_debug(self) -> dict[str, object]:
        return {
            "action": self.action,
            "reason": self.reason,
            "rerouted_task_kind": self.rerouted_task_kind,
        }


class CanonicalLLMMaterializer:
    def __init__(
        self,
        *,
        runner: CanonicalStructuredRunner,
        prompt_renderer: CanonicalApplyRewritePromptRenderer | None = None,
        context_selector: CanonicalContextSelector | None = None,
        max_reflect: int = 2,
        request_namespace: str | None = None,
    ) -> None:
        if max_reflect < 0:
            raise ValueError("max_reflect must be >= 0")
        self._runner = runner
        self._prompt_renderer = prompt_renderer or CanonicalApplyRewritePromptRenderer()
        self._context_selector = context_selector or CanonicalContextSelector()
        self._max_reflect = max_reflect
        self._request_namespace = request_namespace or "canonical"

    async def materialize(
        self,
        *,
        document: CanonicalLawDocument,
        op: CleanStep1Op,
        amendment_text: str,
        preferred_target_keys: list[str] | None = None,
        rewrite_root_key_override: str | None = None,
        task_hint_override: str | None = None,
        transaction_kind: CanonicalTransactionKind | None = None,
        request_scope: str | None = None,
        outside_given_targets: Callable[[CanonicalLawDocument, CanonicalLawDocument], list[str]]
        | None = None,
    ) -> CanonicalMaterializationOutcome:
        index = CanonicalIndex(document)
        selection = self._context_selector.select(
            document=document,
            index=index,
            op=op,
            preferred_target_keys=preferred_target_keys or [],
            rewrite_root_key_override=rewrite_root_key_override,
        )
        if selection.ambiguous_target_keys:
            return self._outcome(
                op,
                status="needs_review",
                code="canonical_target_ambiguous",
                message=(
                    "The flattened Step1 target has more than one canonical "
                    "projection; no rewrite was attempted."
                ),
                selected_keys=selection.selected_keys,
                missing_keys=selection.missing_keys,
                ambiguous_target_keys=selection.ambiguous_target_keys,
                lifted_targets=_dump_lifted_targets(selection.lifted_targets),
            )
        if not selection.view.ref_to_key:
            return self._outcome(
                op,
                status="needs_review",
                code="canonical_context_empty",
                message="No canonical prompt context could be selected.",
                selected_keys=selection.selected_keys,
                missing_keys=selection.missing_keys,
                ambiguous_target_keys=selection.ambiguous_target_keys,
                lifted_targets=_dump_lifted_targets(selection.lifted_targets),
            )

        insert_rewrite = _insert_rewrite_target(
            index=index,
            op=op,
            preferred_target_keys=preferred_target_keys or [],
            qualification_hint=selection.rewrite_root_key,
        )
        task_hint = task_hint_override or _task_hint(op, selection=selection)
        target_root_key = insert_rewrite.target_key if insert_rewrite is not None else selection.rewrite_root_key
        rewrite_safety_policy = _rewrite_safety_policy(
            index=index,
            op=op,
            target_root_key=target_root_key,
        )
        # The index is valid only for the document before this operation.
        del index
        safety_instruction = _rewrite_safety_apply_instruction(rewrite_safety_policy)
        reflect_safety_instruction = _rewrite_safety_reflect_instruction(rewrite_safety_policy)
        llm_task = _llm_task_for_root(
            op=op,
            root_key=target_root_key,
            transaction_kind=transaction_kind,
        )
        active_llm_task = llm_task
        task_instruction, debug_base, base_messages = self._prompt_state(
            op=op,
            amendment_text=amendment_text,
            canonical_xml=selection.view.xml,
            ref_to_key=selection.view.ref_to_key,
            task_hint=task_hint,
            safety_instruction=safety_instruction,
            rewrite_root_key=target_root_key,
            llm_task=active_llm_task,
            rewrite_safety_policy=rewrite_safety_policy,
        )
        expected_target_keys = _expected_target_keys(op=op, preferred_target_keys=preferred_target_keys or [])
        attempts: list[dict[str, object]] = []
        retry_feedback: list[_MaterializationFeedback] = []
        reroute_used = False
        reroute_decisions: list[dict[str, object]] = []
        final_response: CanonicalMaterializationResponse | None = None
        final_trial: CanonicalPayloadApplyResult | None = None
        final_response_debug: dict[str, object] | None = None
        final_reflect_review: CanonicalMaterializationReflectReview | None = None
        final_document: CanonicalLawDocument | None = None

        for attempt_index in range(1, self._max_reflect + 2):
            response = await self._run_materialization_attempt(
                messages=_messages_with_retry_feedback(base_messages, retry_feedback),
                op_id=op.op_id,
                attempt_index=attempt_index,
                request_scope=request_scope,
            )
            response_debug = _response_debug(
                response=response,
                ref_to_key=selection.view.ref_to_key,
                default_rewrite_root_key=insert_rewrite.target_key
                if insert_rewrite is not None
                else selection.rewrite_root_key,
            )

            if response.decision != "apply":
                return self._outcome(
                    op,
                    status=response.decision,
                    code=f"canonical_apply_rewrite_{response.decision}",
                    message=response.reason or response.decision,
                    selected_keys=selection.selected_keys,
                    missing_keys=selection.missing_keys,
                    ambiguous_target_keys=selection.ambiguous_target_keys,
                    lifted_targets=_dump_lifted_targets(selection.lifted_targets),
                    decision=response.decision,
                    reason=response.reason,
                    debug={
                        **debug_base,
                        **response_debug,
                        "attempts": attempts,
                        "accepted_attempt_index": None,
                        "reroute_decisions": reroute_decisions,
                        "final_llm_task": None if active_llm_task is None else active_llm_task.to_debug(),
                    },
                )

            trial_document = document.copy_deep()
            trial = self._apply_response(
                document=trial_document,
                op=op,
                response=response,
                selection=selection,
                insert_rewrite=insert_rewrite,
                expected_target_keys=expected_target_keys,
                llm_task_kind=None if active_llm_task is None else active_llm_task.kind.value,
                rewrite_safety_policy=rewrite_safety_policy,
            )
            if trial.status == "applied" and outside_given_targets is not None:
                # Supplied-targets condition with enforcement: a rewrite that
                # changes a node outside the reviewed targets fails like any
                # other deterministic validation, with feedback and a retry.
                outside = outside_given_targets(document, trial_document)
                if outside:
                    trial = CanonicalPayloadApplyResult(
                        status="needs_review",
                        issues=[
                            CanonicalPayloadValidationIssue(
                                code=GIVEN_TARGETS_CODE,
                                message=given_targets_message(outside),
                            )
                        ],
                        repairs=trial.repairs,
                    )
            attempt_record = _attempt_debug(
                attempt_index=attempt_index,
                response_debug=response_debug,
                applied=trial,
                trigger="initial" if attempt_index == 1 else retry_feedback[-1].trigger,
                llm_task=active_llm_task,
            )
            attempts.append(attempt_record)
            if trial.status != "applied":
                if attempt_index <= self._max_reflect:
                    retry_feedback.append(
                        _MaterializationFeedback(
                            trigger="deterministic_validation",
                            issues=[_dump_validation_issue(issue) for issue in trial.issues],
                            repairs=trial.repairs,
                            response_xml=response.xml or "",
                        )
                    )
                    continue
                return self._failed_outcome(
                    op=op,
                    selected_keys=selection.selected_keys,
                    missing_keys=selection.missing_keys,
                    ambiguous_target_keys=selection.ambiguous_target_keys,
                    lifted_targets=_dump_lifted_targets(selection.lifted_targets),
                    decision=response.decision,
                    reason=response.reason,
                    debug={
                        **debug_base,
                        **response_debug,
                        "attempts": attempts,
                        "accepted_attempt_index": None,
                        "repairs": trial.repairs,
                        "validation_issues": [_dump_validation_issue(issue) for issue in trial.issues],
                        "reroute_decisions": reroute_decisions,
                        "final_llm_task": None if active_llm_task is None else active_llm_task.to_debug(),
                    },
                    errors=[_dump_validation_issue(issue) for issue in trial.issues],
                )

            reflect_review = await self._reflect_response(
                amendment_text=amendment_text,
                canonical_xml=selection.view.xml,
                task_hint=task_hint,
                task_title=None if active_llm_task is None else active_llm_task.title,
                task_instruction=task_instruction,
                reflect_instruction=None if active_llm_task is None else active_llm_task.reflect_instruction,
                reflect_safety_instruction=reflect_safety_instruction,
                response=response,
                op_id=op.op_id,
                attempt_index=attempt_index,
                request_scope=request_scope,
            )
            attempts[-1]["reflect_review"] = reflect_review.model_dump(mode="json")
            if reflect_review.passed:
                final_response = response
                final_trial = trial
                final_response_debug = response_debug
                final_reflect_review = reflect_review
                final_document = trial_document
                break
            reroute_decision = _canonical_reroute_decision(
                review=reflect_review,
                current_task=active_llm_task,
                op=op,
                reroute_used=reroute_used,
            )
            reroute_debug = {
                **reroute_decision.to_debug(),
                "attempt_index": attempt_index,
                "current_task_kind": None if active_llm_task is None else active_llm_task.kind.value,
                "issue_kinds": [issue.kind for issue in reflect_review.issues],
            }
            attempts[-1]["reroute_decision"] = reroute_debug
            reroute_decisions.append(reroute_debug)
            if reroute_decision.action == "manual_review":
                return self._outcome(
                    op,
                    status="needs_review",
                    code="canonical_reflect_manual_review",
                    message=reroute_decision.reason,
                    selected_keys=selection.selected_keys,
                    missing_keys=selection.missing_keys,
                    ambiguous_target_keys=selection.ambiguous_target_keys,
                    lifted_targets=_dump_lifted_targets(selection.lifted_targets),
                    decision="needs_review",
                    reason=reroute_decision.reason,
                    debug={
                        **debug_base,
                        **response_debug,
                        "attempts": attempts,
                        "accepted_attempt_index": None,
                        "reroute_decisions": reroute_decisions,
                        "final_llm_task": None if active_llm_task is None else active_llm_task.to_debug(),
                    },
                )
            if (
                reroute_decision.action == "reroute_task"
                and reroute_decision.rerouted_task_kind is not None
                and attempt_index <= self._max_reflect
            ):
                active_llm_task = _rerouted_task(active_llm_task, reroute_decision.rerouted_task_kind)
                task_instruction, debug_base, base_messages = self._prompt_state(
                    op=op,
                    amendment_text=amendment_text,
                    canonical_xml=selection.view.xml,
                    ref_to_key=selection.view.ref_to_key,
                    task_hint=task_hint,
                    safety_instruction=safety_instruction,
                    rewrite_root_key=target_root_key,
                    llm_task=active_llm_task,
                    rewrite_safety_policy=rewrite_safety_policy,
                )
                reroute_used = True
                retry_feedback.append(
                    _MaterializationFeedback(
                        trigger="llm_reflect_reroute",
                        issues=[issue.model_dump(mode="json") for issue in reflect_review.issues],
                        repairs=trial.repairs,
                        response_xml=response.xml or "",
                        explanation=reroute_decision.reason,
                    )
                )
                continue
            if attempt_index <= self._max_reflect:
                retry_feedback.append(
                    _MaterializationFeedback(
                        trigger="llm_reflect",
                        issues=[issue.model_dump(mode="json") for issue in reflect_review.issues],
                        repairs=trial.repairs,
                        response_xml=response.xml or "",
                        explanation=reflect_review.explanation,
                    )
                )
                continue
            final_response = response
            final_trial = trial
            final_response_debug = response_debug
            final_reflect_review = reflect_review
            final_document = trial_document
            break

        assert final_response is not None
        assert final_trial is not None
        assert final_response_debug is not None
        assert final_document is not None
        # The response was applied and deterministically validated on this
        # shadow already.  Commit the shadow itself; replaying model actions on
        # the live tree would reintroduce a partial-apply failure boundary.
        document.nodes = final_document.nodes
        applied = final_trial

        reflect_warning = final_reflect_review is not None and not final_reflect_review.passed
        reflect_warning_errors = _reflect_warning_errors(
            review=final_reflect_review,
            rewrite_safety_policy=rewrite_safety_policy,
        )
        status = (
            "applied_with_reflect_warnings"
            if reflect_warning and applied.changed_keys
            else "applied_verified"
            if applied.changed_keys
            else "applied_no_effect"
        )
        return CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status=status,
                transaction_type=op.action.value,
                changed_keys=applied.changed_keys,
                errors=reflect_warning_errors,
            ),
            selected_keys=selection.selected_keys,
            missing_keys=selection.missing_keys,
            ambiguous_target_keys=selection.ambiguous_target_keys,
            lifted_targets=_dump_lifted_targets(selection.lifted_targets),
            decision=final_response.decision,
            reason=final_response.reason,
            changed_keys=applied.changed_keys,
            debug={
                **debug_base,
                **final_response_debug,
                "attempts": attempts,
                "accepted_attempt_index": _accepted_attempt_index(attempts),
                "repairs": applied.repairs,
                "reflect_review": final_reflect_review.model_dump(mode="json")
                if final_reflect_review is not None
                else None,
                "reflect_exhausted_warning": reflect_warning,
                "reflect_required_exhausted": reflect_warning and rewrite_safety_policy.require_reflect_pass,
                "accepted_probably_wrong": bool(reflect_warning_errors),
                "reroute_decisions": reroute_decisions,
                "final_llm_task": None if active_llm_task is None else active_llm_task.to_debug(),
                "atomic_shadow": {
                    "committed": True,
                    "partial_apply_allowed": False,
                },
            },
        )

    def _prompt_state(
        self,
        *,
        op: CleanStep1Op,
        amendment_text: str,
        canonical_xml: str,
        ref_to_key: dict[str, str],
        task_hint: str,
        safety_instruction: str | None,
        rewrite_root_key: str | None,
        llm_task: CanonicalLLMTask | None,
        rewrite_safety_policy: CanonicalRewriteSafetyPolicy,
    ) -> tuple[str, dict[str, object], list[dict[str, str]]]:
        task_instruction = _task_instruction(llm_task)
        messages = self._prompt_renderer.render(
            amendment_text=amendment_text,
            canonical_xml=canonical_xml,
            task_hint=task_hint,
            task_title=None if llm_task is None else llm_task.title,
            task_instruction=task_instruction,
            safety_instruction=safety_instruction,
        )
        debug_base = _debug_base(
            op=op,
            context_xml=canonical_xml,
            ref_to_key=ref_to_key,
            task_hint=task_hint,
            safety_instruction=safety_instruction,
            task_instruction=task_instruction,
            rewrite_root_key=rewrite_root_key,
            llm_task=llm_task,
            rewrite_safety_policy=rewrite_safety_policy,
        )
        return (
            task_instruction,
            debug_base,
            [
                {"role": "system", "content": messages.system},
                {"role": "user", "content": messages.user},
            ],
        )

    async def _run_materialization_attempt(
        self,
        *,
        messages: list[dict[str, str]],
        op_id: str,
        attempt_index: int,
        request_scope: str | None = None,
    ) -> CanonicalMaterializationResponse:
        response = await self._runner.run_structured_messages(
            role="step",
            extractor_name="application_canonical_tx",
            step_name="canonical_apply_rewrite",
            prompt_name="canonical_apply_rewrite",
            prompt_version="v2",
            messages=messages,
            output_type=CanonicalMaterializationResponse,
            logical_request_id=self._logical_request_id(
                request_scope=request_scope,
                op_id=op_id,
                stage="materialize",
                attempt_index=attempt_index,
            ),
        )
        if not isinstance(response, CanonicalMaterializationResponse):
            response = CanonicalMaterializationResponse.model_validate(response)
        return response

    async def _reflect_response(
        self,
        *,
        amendment_text: str,
        canonical_xml: str,
        task_hint: str,
        task_title: str | None,
        task_instruction: str,
        reflect_instruction: str | None,
        reflect_safety_instruction: str | None,
        response: CanonicalMaterializationResponse,
        op_id: str,
        attempt_index: int,
        request_scope: str | None = None,
    ) -> CanonicalMaterializationReflectReview:
        messages = self._prompt_renderer.render_reflect(
            amendment_text=amendment_text,
            canonical_xml=canonical_xml,
            task_hint=task_hint,
            task_title=task_title,
            task_instruction=task_instruction,
            reflect_instruction=reflect_instruction,
            reflect_safety_instruction=reflect_safety_instruction,
            response_json=response.model_dump_json(indent=2),
        )
        review = await self._runner.run_structured_messages(
            role="reflect",
            extractor_name="application_canonical_tx",
            step_name="canonical_apply_rewrite_reflect",
            prompt_name="canonical_apply_rewrite_reflect",
            prompt_version="v2",
            messages=[
                {"role": "system", "content": messages.system},
                {"role": "user", "content": messages.user},
            ],
            output_type=CanonicalMaterializationReflectReview,
            logical_request_id=self._logical_request_id(
                request_scope=request_scope,
                op_id=op_id,
                stage="reflect",
                attempt_index=attempt_index,
            ),
        )
        if not isinstance(review, CanonicalMaterializationReflectReview):
            review = CanonicalMaterializationReflectReview.model_validate(review)
        return review

    def _logical_request_id(
        self,
        *,
        request_scope: str | None,
        op_id: str,
        stage: Literal["materialize", "reflect"],
        attempt_index: int,
    ) -> str:
        parts = [self._request_namespace]
        if request_scope is not None:
            normalized_scope = request_scope.strip()
            if not normalized_scope:
                raise ValueError("request_scope must not be blank")
            parts.append(normalized_scope)
        parts.extend((op_id, stage, str(attempt_index)))
        return ":".join(parts)

    def _apply_response(
        self,
        *,
        document: CanonicalLawDocument,
        op: CleanStep1Op,
        response: CanonicalMaterializationResponse,
        selection,
        insert_rewrite: "_InsertRewriteTarget | None",
        expected_target_keys: set[str],
        llm_task_kind: str | None = None,
        rewrite_safety_policy: CanonicalRewriteSafetyPolicy | None = None,
    ) -> CanonicalPayloadApplyResult:
        if response.has_rewrite():
            if insert_rewrite is not None:
                return CanonicalXmlInsertApplier(document=document).apply(
                    target_key=insert_rewrite.target_key,
                    parent_key=insert_rewrite.parent_key,
                    anchor_key=insert_rewrite.anchor_key,
                    relation=insert_rewrite.relation,
                    xml=response.xml or "",
                    expected_target_keys=expected_target_keys,
                    llm_task_kind=llm_task_kind,
                )
            rewrite_ref_to_key = dict(selection.view.ref_to_key)
            root_ref = response.rewrite_root_ref or "__rewrite_root__"
            if selection.rewrite_root_key is not None:
                rewrite_ref_to_key["__rewrite_root__"] = selection.rewrite_root_key
            return CanonicalXmlRewriteApplier(
                document=document,
                ref_to_key=rewrite_ref_to_key,
                operation_action=op.action.value,
                operation_scope=op.scope.value,
                expected_target_keys=expected_target_keys,
                preserve_existing_descendants=True,
                llm_task_kind=llm_task_kind,
                rewrite_safety_policy=rewrite_safety_policy,
            ).apply(
                root_ref=root_ref,
                xml=response.xml or "",
            )
        return CanonicalPayloadApplier(document=document, ref_to_key=selection.view.ref_to_key).apply(
            response.payload_actions()
        )

    def _failed_outcome(
        self,
        *,
        op: CleanStep1Op,
        selected_keys: tuple[str, ...],
        missing_keys: tuple[str, ...],
        ambiguous_target_keys: tuple[str, ...],
        lifted_targets: tuple[dict[str, object], ...],
        decision: str | None,
        reason: str,
        debug: dict[str, object],
        errors: list[dict[str, object]],
    ) -> CanonicalMaterializationOutcome:
        return CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status="needs_review",
                transaction_type=op.action.value,
                errors=errors,
            ),
            selected_keys=selected_keys,
            missing_keys=missing_keys,
            ambiguous_target_keys=ambiguous_target_keys,
            lifted_targets=lifted_targets,
            decision=decision,
            reason=reason,
            debug=debug,
        )

    def _outcome(
        self,
        op: CleanStep1Op,
        *,
        status: str,
        code: str,
        message: str,
        selected_keys: tuple[str, ...] = (),
        missing_keys: tuple[str, ...] = (),
        ambiguous_target_keys: tuple[str, ...] = (),
        lifted_targets: tuple[dict[str, object], ...] = (),
        decision: str | None = None,
        reason: str = "",
        debug: dict[str, object] | None = None,
    ) -> CanonicalMaterializationOutcome:
        return CanonicalMaterializationOutcome(
            op_id=op.op_id,
            result=CanonicalMutationResult(
                op_id=op.op_id,
                status=status,
                transaction_type="review",
                errors=[{"code": code, "message": message}],
            ),
            selected_keys=selected_keys,
            missing_keys=missing_keys,
            ambiguous_target_keys=ambiguous_target_keys,
            lifted_targets=lifted_targets,
            decision=decision,
            reason=reason,
            debug=debug or {},
        )


def _task_hint(op: CleanStep1Op, *, selection) -> str:
    parts = []
    if op.rationale:
        parts.append(f"Begründung aus der Planung: {op.rationale}")
    for path in op.affected_targets:
        parts.append(f"Betroffenes Ziel: {path.render()}")
    for path in op.result_targets:
        parts.append(f"Ergebnisziel: {path.render()}")
    for lift in selection.lifted_targets:
        parts.append(
            "Die ursprüngliche Zielangabe ist unterhalb des sichtbaren Kontexts "
            "nicht eindeutig. Bearbeite die fachlich passende Stelle im ausgewählten "
            "Kontext."
        )
    return "\n".join(parts)


def _rewrite_safety_apply_instruction(rewrite_safety_policy: CanonicalRewriteSafetyPolicy) -> str | None:
    if rewrite_safety_policy.reason != "satz_context_lift":
        return None
    return (
        "Die Zielangabe enthält eine Satzangabe. Die kanonische Application-Struktur "
        "enthält grundsätzlich keine <satz>-Knoten; Satzangaben sind juristischer "
        "Kontext für den nächstpassenden vorhandenen Knoten. Deshalb kann die XML-Wurzel "
        "größer sein als der eigentlich gemeinte Satz. Du darfst <num>, <buchstabe>, "
        "<doppelbuchstabe> und andere Unterelemente innerhalb des fachlich betroffenen "
        "Satzes ändern oder entfernen. Nicht betroffene Teile der XML-Wurzel müssen "
        "fachlich erhalten bleiben. Erzeuge niemals <satz>."
    )


def _rewrite_safety_reflect_instruction(rewrite_safety_policy: CanonicalRewriteSafetyPolicy) -> str | None:
    if rewrite_safety_policy.reason != "satz_context_lift":
        return None
    return (
        "Diese Antwort wurde für eine Satzangabe auf den nächstpassenden vorhandenen "
        "kanonischen Knoten gehoben. Die kanonische Application-Struktur enthält keine "
        "<satz>-Knoten. Prüfe besonders streng, ob Änderungen oder Löschungen an <num>, "
        "<buchstabe>, <doppelbuchstabe> oder anderen Unterelementen tatsächlich zur "
        "angegebenen Satzänderung gehören. Nicht betroffene Teile der XML-Wurzel müssen "
        "fachlich erhalten bleiben. Ein künstlicher <satz>-Knoten ist immer falsch."
    )


def _rewrite_safety_policy(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    target_root_key: str | None,
) -> CanonicalRewriteSafetyPolicy:
    if _is_satz_context_lift(index=index, op=op, target_root_key=target_root_key):
        return CanonicalRewriteSafetyPolicy(
            preserve_descendants=True,
            allow_descendant_changes=True,
            require_reflect_pass=True,
            reason="satz_context_lift",
        )
    return CanonicalRewriteSafetyPolicy()


def _reflect_warning_errors(
    *,
    review: CanonicalMaterializationReflectReview | None,
    rewrite_safety_policy: CanonicalRewriteSafetyPolicy,
) -> list[dict[str, object]]:
    if review is None or review.passed:
        return []
    code = (
        "canonical_reflect_required_exhausted_probably_wrong"
        if rewrite_safety_policy.require_reflect_pass
        else "canonical_reflect_exhausted_warning"
    )
    message = (
        "Reflector still rejected the final candidate after the correction budget; "
        "deterministic validation passed, so the rewrite was accepted as probably wrong."
        if rewrite_safety_policy.require_reflect_pass
        else "Reflector still rejected the final candidate after the correction budget; "
        "deterministic validation passed, so the rewrite was accepted with warnings."
    )
    return [
        {
            "code": code,
            "message": message,
            "reflect_explanation": review.explanation,
            "reflect_issues": [issue.model_dump(mode="json") for issue in review.issues],
        }
    ]


def _is_satz_context_lift(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    target_root_key: str | None,
) -> bool:
    if target_root_key is None:
        return False
    for path in [*op.affected_targets, *op.result_targets]:
        if not _has_satz_segment(path.key):
            continue
        resolved = index.resolve_key(path.key)
        if resolved.virtual_context and resolved.canonical_key == target_root_key:
            return True
        without_satz = _without_satz_segments(path.key)
        if without_satz != path.key and _same_or_suffix_base_key(target_root_key, without_satz):
            return True
    return False


def _has_satz_segment(key: str) -> bool:
    return any(part.startswith("Satz:") for part in key.split("/"))


def _without_satz_segments(key: str) -> str:
    return "/".join(part for part in key.split("/") if not part.startswith("Satz:"))


def _same_or_suffix_base_key(candidate: str, source: str) -> bool:
    candidate_base = _base_key(candidate)
    source_base = _base_key(source)
    return (
        candidate_base == source_base
        or candidate_base.endswith(f"/{source_base}")
        or source_base.startswith(f"{candidate_base}/")
    )


def _llm_task_for_root(
    *,
    op: CleanStep1Op,
    root_key: str | None,
    transaction_kind: CanonicalTransactionKind | None,
) -> CanonicalLLMTask | None:
    root = _root_element_hint_for_key(root_key) if root_key else None
    if root is None:
        return None
    return derive_canonical_llm_task(
        op=op,
        expected_root_opening=root.opening,
        expected_root_closing=root.closing,
        transaction_kind=transaction_kind,
    )


def _task_instruction(task: CanonicalLLMTask | None) -> str:
    if task is None:
        return ""
    return (
        f"{task.instruction}\n"
        f"Gib bei `decision: apply` im Feld `xml` genau das Element zurück, "
        f"das mit `{task.expected_root_opening}` beginnt und mit `{task.expected_root_closing}` endet. "
        "Gib keinen äußeren Elternknoten zurück. Das XML muss wohlgeformt sein. "
        "Setze `rewrite_root_ref` auf null."
    )


@dataclass(frozen=True)
class _InsertRewriteTarget:
    target_key: str
    parent_key: str
    anchor_key: str | None = None
    relation: str = "inside_end"


@dataclass(frozen=True)
class _MaterializationFeedback:
    trigger: str
    issues: list[dict[str, object]]
    repairs: list[dict[str, str | None]]
    response_xml: str
    explanation: str = ""


def _canonical_reroute_decision(
    *,
    review: CanonicalMaterializationReflectReview,
    current_task: CanonicalLLMTask | None,
    op: CleanStep1Op,
    reroute_used: bool,
) -> CanonicalRerouteDecision:
    if current_task is None:
        return CanonicalRerouteDecision(action="retry_same_task", reason="No current LLM task is available.")
    if reroute_used:
        return CanonicalRerouteDecision(action="retry_same_task", reason="Reroute budget already used.")
    if any(issue.kind == "target_context_ambiguous" for issue in review.issues):
        return CanonicalRerouteDecision(
            action="manual_review",
            reason="Reflector classified the target context as ambiguous.",
        )
    if any(issue.kind == "unsafe_broader_action_requested" for issue in review.issues):
        return CanonicalRerouteDecision(
            action="retry_same_task",
            reason="Reflector requested an unsafe broader action; policy rejects reroute.",
        )
    narrow_issues = [issue for issue in review.issues if issue.kind == "task_contract_too_narrow"]
    if not narrow_issues:
        return CanonicalRerouteDecision(action="retry_same_task", reason="Reflector reported candidate-level issues.")
    if current_task.kind in {CanonicalLLMTaskKind.UPDATE_TEXT, CanonicalLLMTaskKind.UPDATE_TITLE} and any(
        _has_title_body_evidence(issue) for issue in narrow_issues
    ):
        return CanonicalRerouteDecision(
            action="reroute_task",
            rerouted_task_kind=CanonicalLLMTaskKind.REPLACE_NODE.value,
            reason="Task is too narrow for a proven title/body change; rerouting to replace_node.",
        )
    if (
        current_task.kind == CanonicalLLMTaskKind.UPDATE_TOC_ENTRY
        and op.action == NormalizationAction.ADD
        and any(_has_toc_creation_evidence(issue) for issue in narrow_issues)
    ):
        return CanonicalRerouteDecision(
            action="reroute_task",
            rerouted_task_kind=CanonicalLLMTaskKind.CREATE_TOC_ENTRY.value,
            reason="TOC update task is too narrow for an add-like TOC entry operation.",
        )
    return CanonicalRerouteDecision(
        action="retry_same_task",
        reason="Task-contract issue is not in the safe reroute allowlist.",
    )


def _rerouted_task(current_task: CanonicalLLMTask | None, task_kind: str) -> CanonicalLLMTask | None:
    if current_task is None:
        return None
    return canonical_llm_task_for_kind(
        kind=task_kind,
        expected_root_opening=current_task.expected_root_opening,
        expected_root_closing=current_task.expected_root_closing,
        transaction_kind=current_task.transaction_kind,
    )


def _has_title_body_evidence(issue: CanonicalReflectIssue) -> bool:
    text = " ".join(part for part in [issue.code, issue.message, issue.evidence] if part).casefold()
    title_markers = ["title", "titel", "überschrift", "heading"]
    body_markers = ["body", "text", "wortlaut", "inhalt", "normtext"]
    return any(marker in text for marker in title_markers) and any(marker in text for marker in body_markers)


def _has_toc_creation_evidence(issue: CanonicalReflectIssue) -> bool:
    text = " ".join(part for part in [issue.code, issue.message, issue.evidence] if part).casefold()
    return any(marker in text for marker in ["new entry", "neuer eintrag", "einfügen", "eingefügt", "missing entry"])


def _insert_rewrite_target(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
    qualification_hint: str | None,
) -> _InsertRewriteTarget | None:
    if op.action.value != "add" or op.scope.value not in {"structure", "toc"}:
        return None
    if _op_has_satz_target(op):
        return None
    qualification_keys = [
        key
        for key in [qualification_hint, *preferred_target_keys]
        if key is not None
    ]
    for target_key in _ordered_insert_target_keys(op=op, preferred_target_keys=preferred_target_keys):
        target_key = (
            index.project_unique_key(target_key)
            or _qualified_insert_target_key(
                target_key,
                preferred_target_keys=qualification_keys,
            )
        )
        if _root_element_hint_for_key(target_key) is None:
            continue
        resolved = index.resolve_key(target_key)
        if resolved.canonical_key is not None or resolved.parent_key is None:
            continue
        anchor_key = None
        relation = "inside_end"
        if op.insert_anchor is not None:
            anchor = index.resolve_path(op.insert_anchor.target)
            if anchor is not None and anchor.canonical_key is not None:
                anchor_key = anchor.canonical_key
                relation = op.insert_anchor.relation
        return _InsertRewriteTarget(
            target_key=target_key,
            parent_key=resolved.parent_key,
            anchor_key=anchor_key,
            relation=relation,
        )
    return _anchor_parent_insert_target(index=index, op=op, preferred_target_keys=preferred_target_keys)


def _anchor_parent_insert_target(
    *,
    index: CanonicalIndex,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> _InsertRewriteTarget | None:
    """Place a new element beside its resolved insertion anchor, or inside it.

    Used only when no ordered target key could be qualified to an existing parent, for example a new norm planned as
    ``Paragraph:445c`` inside nested chapters while no preferred key names it. Without this placement the materializer
    fell back to the parent chapter as the rewrite root, so the request asked both for the new child only (task
    "Neues Kind-Element erstellen") and for the whole parent chapter, and refused the answer that followed the task.
    """
    if op.insert_anchor is None:
        return None
    anchor = index.resolve_path(op.insert_anchor.target)
    if anchor is None or anchor.canonical_key is None:
        return None
    relation = op.insert_anchor.relation
    sibling = relation in {"before", "after"}
    parent_key = index.parent_key(anchor.canonical_key) if sibling else anchor.canonical_key
    if parent_key is None:
        return None
    anchor_type = anchor.canonical_key.rsplit("/", 1)[-1].partition(":")[0]
    for target_key in _ordered_insert_target_keys(op=op, preferred_target_keys=preferred_target_keys):
        leaf = target_key.rsplit("/", 1)[-1]
        if sibling and leaf.partition(":")[0] != anchor_type:
            continue
        candidate = f"{parent_key}/{leaf}"
        if _root_element_hint_for_key(candidate) is None:
            continue
        resolved = index.resolve_key(candidate)
        if resolved.canonical_key is not None or resolved.parent_key != parent_key:
            continue
        return _InsertRewriteTarget(
            target_key=candidate,
            parent_key=parent_key,
            anchor_key=anchor.canonical_key,
            relation=relation,
        )
    return None


def _qualified_insert_target_key(target_key: str, *, preferred_target_keys: list[str]) -> str:
    target_base = _base_key(target_key)
    target_base_parts = target_base.split("/")
    target_parts = target_key.split("/")
    candidates: set[str] = set()
    for preferred in preferred_target_keys:
        preferred_base = _base_key(preferred)
        if preferred_base == target_base or not preferred_base.endswith(f"/{target_base}") and f"/{target_base}/" not in preferred_base:
            continue
        parts = preferred.split("/")
        base_parts = preferred_base.split("/")
        for index in range(0, len(base_parts) - len(target_parts) + 1):
            if "/".join(base_parts[index : index + len(target_parts)]) == target_base:
                candidates.add("/".join(parts[: index + len(target_parts)]))
    if len(candidates) == 1:
        return next(iter(candidates))
    if len(candidates) > 1:
        return target_key
    if len(target_base_parts) <= 1:
        return target_key
    target_parent_base = "/".join(target_base_parts[:-1])
    target_leaf = target_parts[-1]
    candidates = set()
    for preferred in preferred_target_keys:
        preferred_base = _base_key(preferred)
        base_parts = preferred_base.split("/")
        parts = preferred.split("/")
        for index in range(0, len(base_parts) - len(target_base_parts) + 2):
            if "/".join(base_parts[index : index + len(target_base_parts) - 1]) == target_parent_base:
                candidates.add(
                    "/".join(
                        [*parts[: index + len(target_base_parts) - 1], target_leaf]
                    )
                )
    return next(iter(candidates)) if len(candidates) == 1 else target_key


def _ordered_insert_target_keys(
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> list[str]:
    result_keys = [path.key for path in op.result_targets]
    if not result_keys:
        return list(preferred_target_keys)
    result_bases = {_base_key(key) for key in result_keys}
    exact_matching_preferred = [
        key
        for key in preferred_target_keys
        if any(_base_key(key) == base or _base_key(key).endswith(f"/{base}") for base in result_bases)
    ]
    qualified_result_keys = [
        _qualified_insert_target_key(key, preferred_target_keys=preferred_target_keys)
        for key in result_keys
    ]
    out: list[str] = []
    ordered = [*qualified_result_keys, *result_keys, *exact_matching_preferred]
    for key in ordered:
        if key not in out:
            out.append(key)
    return out


def _op_has_satz_target(op: CleanStep1Op) -> bool:
    return any(_has_satz_segment(path.key) for path in [*op.affected_targets, *op.result_targets])


def _expected_target_keys(
    *,
    op: CleanStep1Op,
    preferred_target_keys: list[str],
) -> set[str]:
    return {
        key
        for key in [
            *preferred_target_keys,
            *(path.key for path in op.affected_targets),
            *(path.key for path in op.result_targets),
        ]
        if key
    }


def _messages_with_retry_feedback(
    base_messages: list[dict[str, str]],
    retry_feedback: list[_MaterializationFeedback],
) -> list[dict[str, str]]:
    if not retry_feedback:
        return [dict(message) for message in base_messages]
    return [
        *[dict(message) for message in base_messages],
        {
            "role": "user",
            "content": _render_retry_feedback(retry_feedback),
        },
    ]


def _render_retry_feedback(feedback: list[_MaterializationFeedback]) -> str:
    lines = [
        "Die vorige Antwort wurde noch nicht angewendet.",
        "Korrigiere die XML-Antwort für die aktuell angegebene Aufgabe und gib wieder ausschließlich gültiges JSON zurück.",
        "",
        "Korrekturfeedback:",
    ]
    for index, item in enumerate(feedback, start=1):
        lines.append(f"\nVersuch {index}: trigger={item.trigger}")
        if item.explanation:
            lines.append(f"Erklärung: {item.explanation}")
        for issue in item.issues:
            lines.append(f"- {issue.get('code')}: {issue.get('message')}")
            if issue.get("kind") or issue.get("evidence"):
                lines.append(f"  kind={issue.get('kind') or 'unknown'} evidence={issue.get('evidence') or 'null'}")
        for repair in item.repairs:
            lines.append(f"- repair {repair.get('code')}: {repair}")
        if item.response_xml:
            lines.append("Vorherige XML-Antwort:")
            lines.append("```xml")
            lines.append(_truncate(item.response_xml, limit=12000))
            lines.append("```")
    return "\n".join(lines)


def _attempt_debug(
    *,
    attempt_index: int,
    response_debug: dict[str, object],
    applied: CanonicalPayloadApplyResult,
    trigger: str,
    llm_task: CanonicalLLMTask | None,
) -> dict[str, object]:
    return {
        "attempt_index": attempt_index,
        "trigger": trigger,
        "llm_task": None if llm_task is None else llm_task.to_debug(),
        "status": applied.status,
        "changed_key_count": len(applied.changed_keys),
        "repairs": applied.repairs,
        "validation_issues": [_dump_validation_issue(issue) for issue in applied.issues],
        **response_debug,
    }


def _accepted_attempt_index(attempts: list[dict[str, object]]) -> int | None:
    for attempt in attempts:
        review = attempt.get("reflect_review")
        if isinstance(review, dict) and review.get("passed") is True:
            index = attempt.get("attempt_index")
            return int(index) if isinstance(index, int) else None
    return None


def _base_key(key: str) -> str:
    return "/".join(_base_segment(part) for part in key.split("/"))


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def _dump_lifted_targets(lifted_targets) -> tuple[dict[str, object], ...]:
    return tuple(
        {
            "source_key": item.source_key,
            "lifted_to_key": item.lifted_to_key,
            "candidate_keys": list(item.candidate_keys),
        }
        for item in lifted_targets
    )


def _debug_base(
    *,
    op: CleanStep1Op,
    context_xml: str,
    ref_to_key: dict[str, str],
    task_hint: str,
    safety_instruction: str | None,
    task_instruction: str,
    rewrite_root_key: str | None,
    llm_task: CanonicalLLMTask | None,
    rewrite_safety_policy: CanonicalRewriteSafetyPolicy,
) -> dict[str, object]:
    return {
        "op": {
            "op_id": op.op_id,
            "action": op.action.value,
            "scope": op.scope.value,
            "source_quote": op.source_quote,
            "affected_targets": [path.render() for path in op.affected_targets],
            "result_targets": [path.render() for path in op.result_targets],
        },
        "prompt": {
            "context_xml": _truncate(context_xml, limit=20000),
            "context_xml_truncated": len(context_xml) > 20000,
            "task_hint": task_hint,
            "safety_instruction": safety_instruction,
            "task_instruction": task_instruction,
        },
        "llm_task": None if llm_task is None else llm_task.to_debug(),
        "rewrite_safety_policy": rewrite_safety_policy.to_debug(),
        "ref_to_key": dict(sorted(ref_to_key.items())),
        "rewrite_root_key": rewrite_root_key,
    }


@dataclass(frozen=True)
class _RootElementHint:
    opening: str
    closing: str


def _root_element_hint_for_key(key: str) -> _RootElementHint | None:
    segment = key.rsplit("/", 1)[-1]
    node_type, sep, identifier = segment.partition(":")
    if not sep:
        return None
    tag = _TAG_FOR_NODE_TYPE.get(node_type)
    if tag is None:
        return None
    identifier, occurrence = _split_occurrence(identifier)
    attrs = [f'id="{identifier}"']
    if occurrence is not None:
        attrs.append(f'occurrence="{occurrence}"')
    return _RootElementHint(
        opening=f"<{tag} {' '.join(attrs)}>",
        closing=f"</{tag}>",
    )


def _split_occurrence(identifier: str) -> tuple[str, str | None]:
    head, sep, suffix = identifier.rpartition("#")
    if sep and suffix.isdigit():
        return head, suffix
    return identifier, None


_TAG_FOR_NODE_TYPE = {
    "TOC": "toc",
    "TOCHeading": "heading",
    "TOCEntry": "entry",
    "Chapter": "section",
    "Paragraph": "norm",
    "Absatz": "absatz",
    "Nummer": "num",
    "Buchstabe": "buchstabe",
    "Doppelbuchstabe": "doppelbuchstabe",
    "Dreifachbuchstabe": "dreifachbuchstabe",
}


def _response_debug(
    *,
    response: CanonicalMaterializationResponse,
    ref_to_key: dict[str, str],
    default_rewrite_root_key: str | None = None,
) -> dict[str, object]:
    rewrite_root_ref = response.rewrite_root_ref
    response_xml = response.xml or ""
    return {
        "response": {
            "decision": response.decision,
            "reason": response.reason,
            "rewrite_root_ref": rewrite_root_ref,
            "rewrite_root_key": ref_to_key.get(rewrite_root_ref or "") or default_rewrite_root_key,
            "xml": _truncate(response_xml, limit=30000) if response_xml else None,
            "xml_truncated": len(response_xml) > 30000,
            "xml_root": _xml_root_debug(response_xml) if response_xml else None,
            "action_count": len(response.actions),
            "actions": [action.model_dump(mode="json") for action in response.actions],
            "used_rewrite": response.has_rewrite(),
        }
    }


def _xml_root_debug(xml: str) -> dict[str, str | None]:
    try:
        element = etree.fromstring(xml.encode("utf-8"))
    except etree.XMLSyntaxError as exc:
        return {"parse_error": str(exc), "tag": None, "id": None, "occurrence": None}
    return {
        "tag": etree.QName(element).localname,
        "id": element.get("id"),
        "occurrence": element.get("occurrence"),
    }


GIVEN_TARGETS_CODE = "changed_node_outside_given_targets"


def given_targets_message(outside: list[str], *, limit: int = 12) -> str:
    """What the model and the trace are told about nodes changed outside the reviewed targets."""

    shown = ", ".join(outside[:limit])
    more = "" if len(outside) <= limit else f" and {len(outside) - limit} more"
    return (
        "The change touches nodes that are no reviewed target of this amendment: "
        f"{shown}{more}. Change only the targets of the task and return every "
        "other node exactly as it was."
    )


def _dump_validation_issue(issue) -> dict[str, object]:
    return {
        "code": issue.code,
        "message": issue.message,
        "action_index": issue.action_index,
    }


def _truncate(value: str, *, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n...[truncated {len(value) - limit} chars]"


__all__ = [
    "CanonicalLLMMaterializer",
    "CanonicalMaterializationOutcome",
    "CanonicalStructuredRunner",
]
