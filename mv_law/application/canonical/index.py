from __future__ import annotations

from dataclasses import dataclass
import re

from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode
from mv_law.application.contracts.targets import VisibleTargetPath, VisibleTargetSegmentType


VIRTUAL_CONTEXT_TYPES = {VisibleTargetSegmentType.SATZ}


@dataclass(frozen=True)
class CanonicalResolvedTarget:
    path_key: str
    canonical_key: str | None
    parent_key: str | None = None
    status: str = "resolved"
    virtual_context: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()


class CanonicalIndex:
    def __init__(self, document: CanonicalLawDocument) -> None:
        self.document = document
        self.nodes = document.key_index()
        self.parents = document.parent_index()
        self.existing_keys = set(self.nodes)
        self._keys_by_base: dict[str, list[str]] = {}
        self._keys_by_suffix: dict[str, list[str]] = {}
        for key in self.nodes:
            base = _base_key(key)
            self._keys_by_base.setdefault(base, []).append(key)
            parts = base.split("/")
            for index in range(len(parts)):
                suffix = "/".join(parts[index:])
                self._keys_by_suffix.setdefault(suffix, []).append(key)

    def find(self, key: str) -> CanonicalNode | None:
        return self.nodes.get(key)

    def parent_key(self, key: str) -> str | None:
        return self.parents.get(key)

    def resolve_key(self, key: str) -> CanonicalResolvedTarget:
        if key in self.nodes:
            return CanonicalResolvedTarget(path_key=key, canonical_key=key, parent_key=self.parent_key(key))
        aliased = canonicalize_consolidated_letter_depth_key(key)
        if aliased != key and aliased in self.nodes:
            return CanonicalResolvedTarget(path_key=key, canonical_key=aliased, parent_key=self.parent_key(aliased))
        without_virtual, virtual = remove_virtual_satz_segments(aliased, existing_keys=self.existing_keys)
        if without_virtual in self.nodes:
            return CanonicalResolvedTarget(
                path_key=key,
                canonical_key=without_virtual,
                parent_key=self.parent_key(without_virtual),
                virtual_context=tuple(virtual),
            )
        candidates = tuple(self.resolve_candidates_by_base_or_suffix(key))
        if len(candidates) == 1:
            candidate = candidates[0]
            return CanonicalResolvedTarget(path_key=key, canonical_key=candidate, parent_key=self.parent_key(candidate), candidates=candidates)
        if candidates:
            return CanonicalResolvedTarget(path_key=key, canonical_key=None, status="ambiguous", candidates=candidates)
        projected = self.project_unique_key(key)
        parent = nearest_existing_parent(
            projected or key,
            existing_keys=self.existing_keys,
        )
        return CanonicalResolvedTarget(path_key=key, canonical_key=None, parent_key=parent, status="missing")

    def resolve_path(self, path: VisibleTargetPath | None) -> CanonicalResolvedTarget | None:
        if path is None:
            return None
        return self.resolve_key(path.key)

    def resolve_parent_key(self, key: str) -> str | None:
        if key in self.nodes:
            return self.parent_key(key)
        candidates = self.resolve_candidates_by_base_or_suffix(key)
        if len(candidates) == 1:
            return self.parent_key(candidates[0])
        projected = self.project_unique_key(key)
        return nearest_existing_parent(
            projected or key,
            existing_keys=self.existing_keys,
        )

    def resolve_candidates_by_base_or_suffix(self, key: str) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()
        base = _base_key(key)
        for candidate in self._keys_by_base.get(base, ()):
            if candidate not in seen:
                candidates.append(candidate)
                seen.add(candidate)
        for suffix in _candidate_suffixes(key):
            for candidate in self._keys_by_suffix.get(suffix, ()):
                if candidate not in seen:
                    candidates.append(candidate)
                    seen.add(candidate)
        return candidates

    def project_unique_key(self, key: str) -> str | None:
        """Qualify a flattened key only through one unique existing ancestor.

        Existing flattened targets already resolve through the suffix index.  For
        a missing child, this method projects the unresolved tail below the
        nearest uniquely matching ancestor (for example ``Paragraph:52`` below
        its sole chapter).  Ambiguous ancestors are never guessed.
        """

        aliased = canonicalize_consolidated_letter_depth_key(key)
        without_virtual, _virtual = remove_virtual_satz_segments(
            aliased,
            existing_keys=self.existing_keys,
        )
        if without_virtual in self.nodes:
            return without_virtual
        existing_candidates = self.resolve_candidates_by_base_or_suffix(
            without_virtual
        )
        if len(existing_candidates) == 1:
            return existing_candidates[0]
        if len(existing_candidates) > 1:
            return None

        parts = without_virtual.split("/")
        for length in range(len(parts) - 1, 0, -1):
            ancestor = "/".join(parts[:length])
            candidates = self.resolve_candidates_by_base_or_suffix(ancestor)
            if len(candidates) > 1:
                return None
            if len(candidates) == 1:
                return "/".join([candidates[0], *parts[length:]])
        return None


def remove_virtual_satz_segments(key: str, *, existing_keys: set[str]) -> tuple[str, list[str]]:
    _ = existing_keys
    parts = key.split("/")
    virtual = [part for part in parts if part.startswith("Satz:")]
    kept = [part for part in parts if not part.startswith("Satz:")]
    return "/".join(kept), virtual


def nearest_existing_parent(key: str, *, existing_keys: set[str]) -> str | None:
    parts = canonicalize_consolidated_letter_depth_key(key).split("/")
    for length in range(len(parts) - 1, 0, -1):
        candidate = "/".join(parts[:length])
        without_virtual, _virtual = remove_virtual_satz_segments(candidate, existing_keys=existing_keys)
        if candidate in existing_keys:
            return candidate
        if without_virtual in existing_keys:
            return without_virtual
    return None


def _candidate_suffixes(key: str) -> tuple[str, ...]:
    key_base = _base_key(key)
    suffixes = [key_base]
    semantic = _semantic_body_suffix(key_base)
    if semantic is not None and semantic != key_base:
        suffixes.append(semantic)
    return tuple(suffixes)


def _semantic_body_suffix(key: str) -> str | None:
    parts = key.split("/")
    for index, part in enumerate(parts):
        if part.startswith(("Paragraph:", "TOC:")):
            return "/".join(parts[index:])
    return None


def _base_key(key: str) -> str:
    return "/".join(_base_segment(_canonical_letter_depth_segment(part)) for part in key.split("/"))


def _base_segment(segment: str) -> str:
    head, sep, suffix = segment.rpartition("#")
    if sep and suffix.isdigit():
        return head
    return segment


def canonicalize_consolidated_letter_depth_key(key: str) -> str:
    """Map old consolidated multi-letter Buchstabe keys to canonical keys."""

    return "/".join(_canonical_letter_depth_segment(part) for part in key.split("/"))


def _canonical_letter_depth_segment(segment: str) -> str:
    node_type, sep, identifier = segment.partition(":")
    if not sep or node_type != "Buchstabe":
        return segment
    base_identifier, occurrence = _split_occurrence(identifier)
    if not re.fullmatch(r"[A-Za-z]+", base_identifier):
        return segment
    if len(base_identifier) == 2:
        return f"Doppelbuchstabe:{base_identifier}{occurrence}"
    if len(base_identifier) == 3:
        return f"Dreifachbuchstabe:{base_identifier}{occurrence}"
    return segment


def _split_occurrence(identifier: str) -> tuple[str, str]:
    head, sep, suffix = identifier.rpartition("#")
    if sep and suffix.isdigit():
        return head, f"#{suffix}"
    return identifier, ""
