"""Memory control: direct editing without the amendment text.

Question: does the model reproduce the amended statute text from memory (the later versions of the statutes are public
and may be part of its training data), or does it need the amendment? The control is the direct-editing baseline
(mv_law/baselines/direct_edit.py) with one difference: the rewrite request does not contain the amendment unit. It
shows the same target element of the earlier snapshot, asks for the same answer format under the same bounds, and names
the amending act by its Gazette number only. Sections, model, decoding, seed, bounds and scorer are those of direct
editing, so the two runs differ only in whether the amendment text is shown; their units are paired.

Nothing of the unit's instruction text reaches the model: ``materialize`` replaces the amendment text by the act's
citation and removes the source quote and the rationale from the operation before any prompt is built; there is no
reflection request (as in direct editing). The sections come from the unit's path signals (the sections that the
instruction names), so the model learns where the act changed the statute, not how.

Reading of the result: a unit that the control matches was reproduced without its instruction. If the control
matches few units, the results of direct editing and of the pipeline do not rest on recalled later versions.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from mv_law.application.canonical.materializer import CanonicalLLMMaterializer
from mv_law.baselines.direct_edit import DirectMaterializer

CLOSED_BOOK_VERSION = "closed_book_v1"
CLOSED_BOOK_TASK_TITLE = "Element in der Fassung nach dem genannten Änderungsgesetz zurückgeben"
CLOSED_BOOK_TASK_INSTRUCTION = (
    "Das oben genannte Änderungsgesetz hat das angegebene Element geändert. Den Wortlaut dieser Änderung bekommst "
    "du nicht. Gib das vollständige Element in der Fassung nach der Änderung zurück, so wie du sie kennst, mit allen "
    "geänderten, neuen und unveränderten Unterelementen. Wenn du die Änderung nicht kennst, gib das Element "
    "unverändert zurück."
)
_SOURCE_HEADER = "Änderungseinheit (vollständiger maßgeblicher Quelltext):"
_CITATION_HEADER = "Änderungsgesetz (der Wortlaut der Änderung wird nicht gezeigt):"


def act_citation(document_id: str | None) -> str:
    """The amending act by its Gazette number only, e.g. ``2021/37/8`` -> Bundesgesetzblatt Teil I 2021 Nr. 37."""

    parts = (document_id or "").split("/")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        return f"Bundesgesetzblatt Teil I {parts[0]} Nr. {parts[1]}"
    return "Bundesgesetzblatt Teil I (Nummer nicht angegeben)"


class ClosedBookMaterializer(DirectMaterializer):
    """One rewrite request per operation without the amendment text; no reflection."""

    async def materialize(self, *, op: Any, amendment_text: str, **kwargs: Any):  # type: ignore[override]
        del amendment_text  # never shown to the model
        hidden = op.model_copy(update={"source_quote": None, "rationale": "", "evidence_line_refs": []})
        return await super().materialize(op=hidden, amendment_text=act_citation(op.document_id), **kwargs)

    def _prompt_state(self, *, llm_task, **kwargs):  # type: ignore[override]
        if llm_task is not None:
            llm_task = dataclasses.replace(
                llm_task,
                title=CLOSED_BOOK_TASK_TITLE,
                instruction=CLOSED_BOOK_TASK_INSTRUCTION,
            )
        # Skip D's task text; build the prompt with the closed-book task.
        task_instruction, debug_base, messages = CanonicalLLMMaterializer._prompt_state(self, llm_task=llm_task, **kwargs)
        messages = [
            {**message, "content": message["content"].replace(_SOURCE_HEADER, _CITATION_HEADER)}
            if message["role"] == "user"
            else message
            for message in messages
        ]
        return task_instruction, debug_base, messages
