"""Canonical XML-like application engine.

The canonical engine is the active thesis application path. It models GiI input
as a stable legal tree and applies Step1 operations on that tree without
rendering GiI XML.
"""

from mv_law.application.canonical.diff import build_canonical_prepared_diff
from mv_law.application.canonical.importer import canonical_document_from_application_document, from_xml_path
from mv_law.application.canonical.context import (
    CanonicalContextSelection,
    CanonicalContextSelector,
    CanonicalTargetLift,
)
from mv_law.application.canonical.materializer import (
    CanonicalLLMMaterializer,
    CanonicalMaterializationOutcome,
)
from mv_law.application.canonical.models import CanonicalContentPart, CanonicalLawDocument, CanonicalNode
from mv_law.application.canonical.mutator import CanonicalMutationResult
from mv_law.application.canonical.planner import plan_canonical_transactions
from mv_law.application.canonical.payload import (
    CanonicalPayloadAction,
    CanonicalPayloadApplier,
    CanonicalMaterializationResponse,
    CanonicalPayloadNode,
    CanonicalRewriteSafetyPolicy,
    CanonicalPayloadValidator,
)
from mv_law.application.canonical.prompts import CanonicalApplyRewriteMessages, CanonicalApplyRewritePromptRenderer
from mv_law.application.canonical.renderer import CanonicalPromptRenderer, CanonicalPromptView
from mv_law.application.canonical.scope_config import (
    CanonicalApplicationScopeConfig,
    load_canonical_application_scope_config,
)
from mv_law.application.canonical.tasks import CanonicalLLMTask, CanonicalLLMTaskKind, derive_canonical_llm_task
from mv_law.application.canonical.transactions import (
    CanonicalDependency,
    CanonicalOpRecord,
    CanonicalTransaction,
    CanonicalTransactionKind,
    CanonicalWriteSet,
)

__all__ = [
    "CanonicalContentPart",
    "CanonicalContextSelection",
    "CanonicalContextSelector",
    "CanonicalTargetLift",
    "CanonicalLawDocument",
    "CanonicalLLMTask",
    "CanonicalLLMTaskKind",
    "CanonicalLLMMaterializer",
    "CanonicalMutationResult",
    "CanonicalMaterializationOutcome",
    "CanonicalNode",
    "CanonicalApplicationScopeConfig",
    "CanonicalPayloadAction",
    "CanonicalPayloadApplier",
    "CanonicalMaterializationResponse",
    "CanonicalPayloadNode",
    "CanonicalRewriteSafetyPolicy",
    "CanonicalPayloadValidator",
    "CanonicalApplyRewriteMessages",
    "CanonicalApplyRewritePromptRenderer",
    "CanonicalDependency",
    "CanonicalOpRecord",
    "CanonicalPromptRenderer",
    "CanonicalPromptView",
    "CanonicalTransaction",
    "CanonicalTransactionKind",
    "CanonicalWriteSet",
    "build_canonical_prepared_diff",
    "canonical_document_from_application_document",
    "derive_canonical_llm_task",
    "from_xml_path",
    "load_canonical_application_scope_config",
    "plan_canonical_transactions",
]
