from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mv_law.consolidated.structure import LawElement, LawStructureType
from mv_law.consolidated.target_resolution import resolve_deepest_path


# ---------
# XML sanitization helpers (LLM output)
# ---------

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_NUL_HEX_BYTE_RE = re.compile(r"\x00([0-9a-fA-F]{2})")


# ---------
# Pydantic models (engine-level patch actions)
# ---------

PatchTargetType = Literal["Chapter", "TOC", "Block", "Paragraph", "Absatz", "Satz", "Nummer", "Buchstabe"]
DeleteMode = Literal["mark_weggefallen", "physical_renumber", "physical_preserve_numbers"]


class PatchTargetPathSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: PatchTargetType
    index: str

    def to_law_type(self) -> LawStructureType:
        return LawStructureType(self.type)


class PatchTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: list[PatchTargetPathSegment] = Field(..., min_length=1)


class UpdateAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["update"] = "update"
    target: PatchTarget
    xml: str = Field(..., description="Replacement XML. Must have exactly one top-level element.")


class DeleteAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["delete"] = "delete"
    target: PatchTarget
    mark_weggefallen: bool = Field(
        default=False,
        description="If True and target is an Absatz, replace content with '(N) (weggefallen)' instead of deleting. "
        "Use this when the Absatz should be marked as removed but subsequent Absätze keep their numbering.",
    )
    delete_mode: DeleteMode | None = Field(
        default=None,
        description=(
            "Optional deterministic Absatz-delete mode. When unset, mark_weggefallen preserves the old behavior: "
            "true marks the Absatz as weggefallen, false physically deletes and renumbers siblings."
        ),
    )


class AddAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["add"] = "add"
    insert_after: PatchTarget = Field(..., description="Insert as sibling after this target.")
    xml: str = Field(..., description="XML fragment to insert (may contain multiple top-level elements).")


class MoveAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["move"] = "move"
    target: PatchTarget = Field(..., description="The existing node to move (as a sibling).")
    insert_after: PatchTarget = Field(..., description="Insert the node as sibling after this target.")
    rename_to: str | None = Field(
        default=None,
        description=(
            "Optional new identifier for the moved node (move+rename). "
            "For Nummer/Buchstabe this updates the paired <DT> label."
        ),
    )


class RenameAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["rename"] = "rename"
    target: PatchTarget
    rename_to: str = Field(..., description="New identifier for the target (e.g. Paragraph number without §).")


PatchAction = UpdateAction | DeleteAction | AddAction | MoveAction | RenameAction


def resolve_deepest_target(structure, target: PatchTarget) -> tuple[LawElement | None, PatchTarget]:
    """
    Resolve `target.path` in the given structure tree, truncating silently to the deepest existing prefix.
    Returns (resolved_element_or_None, resolved_target).
    """
    path = list(target.path or [])
    if not path:
        return None, target
    el, resolved_path = resolve_deepest_path(structure, path, allow_toc_sentinel=True, chapter_match_mode="kennzahl_or_bez")
    return el, PatchTarget(path=list(resolved_path))


# Regex to match Absatz number prefix like "(1)", "(2)", "(1a)", etc.
# Groups: (1) = full prefix like "1" or "1a", (2) = number part, (3) = optional letter
_ABSATZ_PREFIX_RE = re.compile(r"^\((\d+)([a-z])?\)\s*")

# Regex to match only "(1)" prefix (spurious single-absatz numbering)
_SPURIOUS_ONE_PREFIX_RE = re.compile(r"^\(1\)\s*")


