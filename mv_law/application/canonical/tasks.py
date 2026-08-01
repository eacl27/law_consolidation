from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from mv_law.application.canonical.transactions import CanonicalTransactionKind
from mv_law.application.contracts import CleanStep1Op, NormalizationAction, OperationScope, VisibleTargetSegmentType


class CanonicalLLMTaskKind(StrEnum):
    UPDATE_TEXT = "update_text"
    UPDATE_TITLE = "update_title"
    UPDATE_TOC_ENTRY = "update_toc_entry"
    REPLACE_NODE = "replace_node"
    CREATE_CHILD = "create_child"
    CREATE_TOC_ENTRY = "create_toc_entry"
    REPLACE_SUBTREE = "replace_subtree"


@dataclass(frozen=True)
class CanonicalLLMTask:
    kind: CanonicalLLMTaskKind
    title: str
    instruction: str
    reflect_instruction: str
    expected_root_opening: str
    expected_root_closing: str
    transaction_kind: str | None = None

    def to_debug(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "title": self.title,
            "reflect_instruction": self.reflect_instruction,
            "expected_root": {
                "opening": self.expected_root_opening,
                "closing": self.expected_root_closing,
            },
            "transaction_kind": self.transaction_kind,
        }


def derive_canonical_llm_task(
    *,
    op: CleanStep1Op,
    expected_root_opening: str,
    expected_root_closing: str,
    transaction_kind: CanonicalTransactionKind | None = None,
    task_kind_override: CanonicalLLMTaskKind | str | None = None,
) -> CanonicalLLMTask:
    kind = (
        CanonicalLLMTaskKind(task_kind_override)
        if task_kind_override is not None
        else _task_kind_for_op(op, transaction_kind=transaction_kind)
    )
    return CanonicalLLMTask(
        kind=kind,
        title=_TASK_TITLES[kind],
        instruction=_TASK_INSTRUCTIONS[kind],
        reflect_instruction=_REFLECT_INSTRUCTIONS[kind],
        expected_root_opening=expected_root_opening,
        expected_root_closing=expected_root_closing,
        transaction_kind=transaction_kind.value if transaction_kind is not None else None,
    )


def canonical_llm_task_for_kind(
    *,
    kind: CanonicalLLMTaskKind | str,
    expected_root_opening: str,
    expected_root_closing: str,
    transaction_kind: str | None = None,
) -> CanonicalLLMTask:
    task_kind = CanonicalLLMTaskKind(kind)
    return CanonicalLLMTask(
        kind=task_kind,
        title=_TASK_TITLES[task_kind],
        instruction=_TASK_INSTRUCTIONS[task_kind],
        reflect_instruction=_REFLECT_INSTRUCTIONS[task_kind],
        expected_root_opening=expected_root_opening,
        expected_root_closing=expected_root_closing,
        transaction_kind=transaction_kind,
    )


def _task_kind_for_op(
    op: CleanStep1Op,
    *,
    transaction_kind: CanonicalTransactionKind | None,
) -> CanonicalLLMTaskKind:
    if op.action == NormalizationAction.ADD and (
        transaction_kind == CanonicalTransactionKind.REPLACE_NODE or op.scope == OperationScope.CONTENT
    ):
        if op.scope == OperationScope.HEADING:
            return CanonicalLLMTaskKind.UPDATE_TITLE
        if op.scope == OperationScope.CONTENT:
            return CanonicalLLMTaskKind.UPDATE_TEXT
        return CanonicalLLMTaskKind.REPLACE_NODE
    if op.action == NormalizationAction.ADD:
        return CanonicalLLMTaskKind.CREATE_TOC_ENTRY if _is_toc_op(op) else CanonicalLLMTaskKind.CREATE_CHILD
    if op.action == NormalizationAction.RECAST or op.scope == OperationScope.CONTAINER:
        return CanonicalLLMTaskKind.REPLACE_SUBTREE
    if _is_toc_op(op):
        return CanonicalLLMTaskKind.UPDATE_TOC_ENTRY
    if op.action == NormalizationAction.RENAME or op.scope == OperationScope.HEADING:
        return CanonicalLLMTaskKind.UPDATE_TITLE
    if _mentions_heading_change(op) and op.scope != OperationScope.CONTENT:
        return CanonicalLLMTaskKind.UPDATE_TITLE
    if op.action == NormalizationAction.UPDATE and op.scope == OperationScope.CONTENT:
        return CanonicalLLMTaskKind.UPDATE_TEXT
    return CanonicalLLMTaskKind.REPLACE_NODE


def _is_toc_op(op: CleanStep1Op) -> bool:
    if op.scope == OperationScope.TOC:
        return True
    paths = [*op.affected_targets, *op.result_targets]
    return any(path.leaf.type in {VisibleTargetSegmentType.TOC_ENTRY, VisibleTargetSegmentType.TOC_HEADING} for path in paths)


def _mentions_heading_change(op: CleanStep1Op) -> bool:
    text = " ".join(part for part in [op.source_quote, op.rationale] if part).casefold()
    return any(marker in text for marker in ["überschrift", "titel", "heading"])


_TASK_TITLES = {
    CanonicalLLMTaskKind.UPDATE_TEXT: "Vorhandenen Wortlaut ändern",
    CanonicalLLMTaskKind.UPDATE_TITLE: "Überschrift oder Titel ändern",
    CanonicalLLMTaskKind.UPDATE_TOC_ENTRY: "Eintrag der Inhaltsübersicht ändern",
    CanonicalLLMTaskKind.REPLACE_NODE: "Vorhandenen Knoten ändern",
    CanonicalLLMTaskKind.CREATE_CHILD: "Neues Kind-Element erstellen",
    CanonicalLLMTaskKind.CREATE_TOC_ENTRY: "Eintrag der Inhaltsübersicht erstellen",
    CanonicalLLMTaskKind.REPLACE_SUBTREE: "Vollständigen Teilbaum ersetzen",
}


_TASK_INSTRUCTIONS = {
    CanonicalLLMTaskKind.UPDATE_TEXT: (
        "Ändere nur den fachlich betroffenen Wortlaut innerhalb des angegebenen vorhandenen Elements. "
        "Erhalte nicht betroffene Unterelemente, Listenpunkte, Überschriften und Texte unverändert."
    ),
    CanonicalLLMTaskKind.UPDATE_TITLE: (
        "Ändere nur die fachlich betroffene Überschrift oder den Titel des angegebenen vorhandenen Elements. "
        "Erhalte den übrigen Wortlaut und alle Unterelemente unverändert."
    ),
    CanonicalLLMTaskKind.UPDATE_TOC_ENTRY: (
        "Ändere nur den angegebenen vorhandenen Eintrag der Inhaltsübersicht. "
        "Erhalte andere Einträge und Überschriften unverändert."
    ),
    CanonicalLLMTaskKind.REPLACE_NODE: (
        "Ändere genau das angegebene vorhandene Element. "
        "Erhalte nicht betroffene Inhalte innerhalb dieses Elements unverändert."
    ),
    CanonicalLLMTaskKind.CREATE_CHILD: (
        "Erstelle nur das neu einzufügende Kind-Element. "
        "Gib keinen Elternknoten und keine unveränderten Geschwister zurück. "
        "Die Änderungseinheit ist die vollständige maßgebliche Textquelle; "
        "kurze Planungshinweise sind nur Orientierung und keine vollständige Textquelle. "
        "Wenn du eine vollständige Norm erstellst, erhalte Text vor Listen, "
        "zwischen Listenblöcken und nach Listen auf der richtigen Ebene."
    ),
    CanonicalLLMTaskKind.CREATE_TOC_ENTRY: (
        "Erstelle nur den neu einzufügenden Eintrag der Inhaltsübersicht. "
        "Gib keine Inhaltsübersichts-Überschrift, keinen Elternknoten und keine unveränderten Geschwister zurück."
    ),
    CanonicalLLMTaskKind.REPLACE_SUBTREE: (
        "Ersetze den angegebenen Teilbaum vollständig. "
        "Nutze die Änderungseinheit als vollständige maßgebliche Textquelle. "
        "Gib den vollständigen neuen Teilbaum mit allen fachlich enthaltenen Unterelementen zurück."
    ),
}


_REFLECT_INSTRUCTIONS = {
    CanonicalLLMTaskKind.UPDATE_TEXT: (
        "Prüfe nur, ob der finale Wortlaut im angegebenen vorhandenen Element die konkrete "
        "Wortlautänderung aus der Änderungseinheit umsetzt. Vollständig ausgeschriebener "
        "finaler Text ist korrekt. Lehne nur ab, wenn eine verlangte Wortlautänderung fehlt, "
        "an der falschen Stelle steht oder nicht betroffener Wortlaut fachlich verändert wurde."
    ),
    CanonicalLLMTaskKind.UPDATE_TITLE: (
        "Prüfe nur, ob die Überschrift oder der Titel des angegebenen vorhandenen Elements "
        "den verlangten finalen Wortlaut hat. Der Titel darf vollständig ausgeschrieben sein. "
        "Lehne nur ab, wenn der Titel falsch ist oder andere Inhalte fachlich verändert wurden."
    ),
    CanonicalLLMTaskKind.UPDATE_TOC_ENTRY: (
        "Prüfe nur den vorhandenen Eintrag der Inhaltsübersicht. Der Eintrag ist korrekt, wenn "
        "Paragraphbezug und finaler Titel/Text stimmen. Prüfe keine anderen TOC-Einträge."
    ),
    CanonicalLLMTaskKind.REPLACE_NODE: (
        "Prüfe nur das angegebene vorhandene Element als Ganzes. Es darf vollständig "
        "ausgeschrieben sein. Lehne nur bei konkret falschem finalem Wortlaut, falscher "
        "fachlicher Einordnung oder Verlust nicht betroffener Inhalte ab."
    ),
    CanonicalLLMTaskKind.CREATE_CHILD: (
        "Prüfe nur das neu erstellte Kind-Element. Es ist korrekt, wenn Elementtyp, id, "
        "Überschrift, Wortlaut und Unterstruktur zur Änderungseinheit passen. Verlange keinen "
        "Elternknoten und keinen Nachweis der Einfügeposition im XML-Wert."
    ),
    CanonicalLLMTaskKind.CREATE_TOC_ENTRY: (
        "Prüfe nur den neu erstellten isolierten <entry>-Eintrag. Er ist korrekt, wenn "
        "Paragraphbezug, title und Text zur Änderungseinheit passen. Verlange keinen "
        "TOC-Elternknoten und keinen Nachweis der Einfügeposition im XML-Wert."
    ),
    CanonicalLLMTaskKind.REPLACE_SUBTREE: (
        "Prüfe den vollständigen ersetzten Teilbaum. Er ist korrekt, wenn alle fachlich "
        "enthaltenen Unterelemente und Wortlaute der Änderungseinheit entsprechen und keine "
        "nicht betroffenen Teile innerhalb des verlangten Teilbaums verloren gehen."
    ),
}


__all__ = [
    "CanonicalLLMTask",
    "CanonicalLLMTaskKind",
    "canonical_llm_task_for_kind",
    "derive_canonical_llm_task",
]
