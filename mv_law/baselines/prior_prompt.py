"""Direct editing with the published application prompts of the closest related work.

The closest related work of the paper ("Risks and Limits of Automatic
Consolidation of Statutes", NLLP 2025, Appendix B) applies an amendment to a
statute by one model request per section: the request shows the section's XML
as published by Laws on the Internet (LotI) and the amendment text, and the
model returns the complete modified XML. This module runs that step with our model and our inputs, so that
it can be compared with our direct-editing baseline and the staged pipeline on
the same units, references and scorer.

What is taken from the paper, unchanged:

* the system message and Prompt 1 ("Modifying Existing Legal Text") word for
  word, with their variables ``{JURABK}`` (the statute's abbreviation as LotI
  writes it, e.g. ``BGB``), ``{PARAGRAPH}`` (the section, as LotI labels it,
  e.g. ``§ 312``), ``{ORIGINAL_XML}`` (the current XML of the section, the
  ``norm`` element of the LotI file) and ``{CHANGE_CONTENT}`` (the amendment
  text);
* a free-text reply (the prompts ask for "the complete modified XML"; no
  response schema) and the temperature of 0.1 (configuration).

What cannot be or is not taken over (see ``docs/prior_prompt.md``): the model
(GPT-4.1-mini; we use the model of all other runs), the amendment text (theirs
was extracted from the Gazette PDFs by their own prompt; we send the reviewed
unit text that direct editing sends), the output cap (not published; the
largest that the context window allows) and their unpublished code. The printed prompts
wrap long lines; the line breaks here follow the printed logical lines.

Prompt 2 of the paper ("Creating New Legal Paragraphs", kept verbatim as
``PROMPT_CREATE``) is not sent. A new section needs a parent and a position in
the statute tree, and the unit's signals do not say whether a named section
that is missing from the earlier snapshot is a new section, the target of a
renumbering or a section of another act; the paper does not say how a new
paragraph is placed. A missing section is therefore skipped as in direct
editing (reason ``section_missing``), and a unit without any other section
abstains.

The run is direct editing in every other respect: the same sections are
targeted (``named_sections``), one request per amendment unit and section, each
operation its own transaction in unit order, no reflection, no second attempt,
and the same validation, transactions, traces and scorer. A reply is accepted
only if it contains one ``norm`` element of the requested section; it is read
with the same importer as the snapshots and handed to the shared rewrite
applier in the canonical form. A reply that cannot be read, or that is the XML
of another section, fails like any other invalid model output.

Inputs are the amendment unit, its path signals and the earlier snapshot. The
later snapshot and the reviewed links are never read.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lxml import etree

from mv_law.application.canonical import importer as canonical_importer
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.models import CanonicalLawDocument, CanonicalNode
from mv_law.application.canonical.payload import (
    CanonicalMaterializationResponse,
    _base_segment,
)
from mv_law.application.canonical.renderer import CanonicalPromptRenderer
from mv_law.baselines.direct_edit import (
    DirectBook,
    DirectMaterializer,
    DirectStep1Planner,
    NamedSection,
)
from mv_law.llm.provider import FreeTextReply, LLMStructuredResponseError

PRIOR_PROMPT_VERSION = "prior_prompt_v1"
PROMPT_NAME = "published_application_prompt"
PROMPT_VERSION = "nllp2025_appendix_b"

# NLLP 2025, Appendix B, "Prompt: Apply amendment to initial version".
SYSTEM_MESSAGE = (
    "You are a precise legal text processor for {JURABK}. Preserve all existing "
    "structure exactly while making only necessary changes."
)
PROMPT_MODIFY = (
    "You are a legal text processor. You need to apply the legal change description "
    "to the XML content for {PARAGRAPH}.\n"
    "Use the provided XML as your COMPLETE GUIDELINE and template. Preserve all existing "
    "structure exactly while making necessary changes.\n"
    "Original XML content (use as complete guideline):\n"
    "{ORIGINAL_XML}\n"
    "Legal change description:\n"
    "{CHANGE_CONTENT}\n"
    "CRITICAL REQUIREMENTS:\n"
    "1. **USE INITIAL FILE AS COMPLETE GUIDELINE**: Follow the exact structure, "
    "formatting, and style shown in the original XML above\n"
    "2. **PRESERVE ALL EXISTING ELEMENTS**: Keep all existing XML tags, attributes, "
    "indentation, and formatting exactly as they are\n"
    "3. **PRESERVE METADATA**: Keep builddate, doknr, jurabk, enbez, titel exactly as "
    "shown in the original\n"
    "4. **ALLOW NECESSARY ADDITIONS**: You may ADD new XML elements when required by "
    "the legal changes\n"
    "5. **MAINTAIN CONSISTENT STYLE**: Any new elements must match the indentation and "
    "formatting style\n"
    "Return the complete modified XML:"
)
# NLLP 2025, Appendix B, "Prompt: Creating New Legal Paragraphs".
# Kept for the record; this baseline does not send it (see the module docstring).
PROMPT_CREATE = (
    "You are a legal text processor. Create the complete XML content for NEW legal "
    "paragraph {PARAGRAPH}.\n"
    "Legal change description:\n"
    "{CHANGE_CONTENT}\n"
    "Use this template and follow the exact formatting:\n"
    "{XML_TEMPLATE}\n"
    "Return the complete XML with proper formatting and indentation:"
)

# Length of the section XML kept in a trace (as for the shared rewrite step).
_DEBUG_XML_LIMIT = 20_000

# Our canonical answer has to hold a whole section: their method sends and takes
# back the whole section, so the 24,000-character bound of our own rewrite
# answers does not apply. The token cap of the call and the context window of
# the model still hold.
PRIOR_RESPONSE_BOUND = 4_000_000

_NORM_OPEN = re.compile(r"<norm\b", re.S)
_NORM_CLOSE = "</norm>"
_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(.*?)```", re.S)


class PriorPromptReply(FreeTextReply):
    """The free-text reply to a request with the published prompts."""


class PriorReplyError(LLMStructuredResponseError):
    """A reply that holds no usable ``norm`` element of the requested section."""


class SectionXmlUnavailable(RuntimeError):
    """No LotI XML of the section matches its current state in the window."""


_PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")


def fill(template: str, **values: str) -> str:
    """Put the values into a template of the paper in one pass.

    Every placeholder of the template must get a value and every value must
    have a placeholder. A value is inserted as it is: braces inside the
    section's XML or the amendment text are never read as placeholders.
    """

    names = set(_PLACEHOLDER.findall(template))
    if names != set(values):
        raise ValueError(
            f"placeholders {sorted(names)} do not match the values {sorted(values)}"
        )
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def modify_messages(
    *, jurabk: str, paragraph: str, original_xml: str, change_content: str
) -> list[dict[str, str]]:
    """System message and Prompt 1 of the published prompts."""

    return [
        {"role": "system", "content": fill(SYSTEM_MESSAGE, JURABK=jurabk)},
        {
            "role": "user",
            "content": fill(
                PROMPT_MODIFY,
                PARAGRAPH=paragraph,
                ORIGINAL_XML=original_xml,
                CHANGE_CONTENT=change_content,
            ),
        },
    ]


def _norm_elements(text: str) -> list[str]:
    """Every span from ``<norm`` to the next ``</norm>``, in order."""

    found: list[str] = []
    start = 0
    while True:
        opening = _NORM_OPEN.search(text, start)
        if opening is None:
            return found
        end = text.find(_NORM_CLOSE, opening.start())
        if end < 0:
            return found
        found.append(text[opening.start() : end + len(_NORM_CLOSE)])
        start = end + len(_NORM_CLOSE)


def extract_norm_xml(reply: str) -> str:
    """The one ``norm`` element in a reply; code fences and surrounding text are dropped.

    Raises ``PriorReplyError`` if the reply holds no ``norm`` element, more than
    one, or XML that does not parse.
    """

    # Norm elements inside code fences count first; without any there, the whole reply is read.
    found = [
        xml
        for match in _FENCE.finditer(reply)
        for xml in _norm_elements(match.group(1))
    ]
    if not found:
        found = _norm_elements(reply)
    # The same element twice (for example once quoted, once returned) is one answer.
    found = list(dict.fromkeys(found))
    if not found:
        raise PriorReplyError("The reply holds no norm element.")
    if len(found) > 1:
        raise PriorReplyError(
            f"The reply holds {len(found)} different norm elements; one was requested."
        )
    xml = found[0]
    try:
        etree.fromstring(xml.encode("utf-8"))
    except etree.XMLSyntaxError as exc:
        raise PriorReplyError(
            f"The norm element of the reply is not well-formed XML: {exc}"
        ) from exc
    return xml


def section_node(norm_xml: str, *, key: str) -> CanonicalNode:
    """The canonical section that the snapshot importer makes of one ``norm`` element, keyed like ``key``."""

    norm = etree.fromstring(
        norm_xml.encode("utf-8"), parser=etree.XMLParser(remove_blank_text=True)
    )
    node = canonical_importer._parse_paragraph_norm(norm)
    parent = key.rsplit("/", 1)[0] if "/" in key else None
    canonical_importer._assign_stable_keys([node], parent_key=parent)
    canonical_importer._refresh_text_fields([node])
    return node


_RENDERER = CanonicalPromptRenderer(include_refs=False)


def canonical_element_xml(node: CanonicalNode, *, law: str | None) -> str:
    """The element as the rewrite step shows and takes it back (without refs)."""

    view = _RENDERER.render_subtree(node, law=law)
    element = etree.fromstring(view.xml.encode("utf-8"))[0]
    element.tail = None
    return etree.tostring(element, encoding="unicode")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class _Norm:
    xml: str
    jurabk: str
    enbez: str


@dataclass
class PriorXmlSource:
    """The current LotI XML of each section in one window.

    No writer from the canonical tree to LotI XML exists. The source therefore
    keeps the ``norm`` elements of the earlier snapshot, as the file has them,
    and every ``norm`` element that a reply returned for a section. For a
    request it hands out the newest of these whose import equals the section's
    current state in the working tree; a reply whose transaction was rolled
    back no longer equals it and is skipped.
    """

    snapshot_path: Path | None = None
    jurabk: str = ""
    _by_identifier: dict[str, list[_Norm]] = field(default_factory=dict)
    _returned: dict[str, list[str]] = field(default_factory=dict)
    loaded: bool = False

    def load(self, snapshot_path: Path) -> None:
        if self.loaded:
            if Path(snapshot_path) != self.snapshot_path:
                raise RuntimeError(
                    "one source serves one window and one earlier snapshot"
                )
            return
        tree = etree.parse(str(snapshot_path))
        # The norms that the snapshot importer reads as sections (``_parse_document_nodes``):
        # not a chapter heading, not a table of contents, with an ``enbez``.
        for norm in tree.xpath("/dokumente/norm"):
            if norm.find(".//metadaten/gliederungseinheit") is not None:
                continue
            if canonical_importer._is_toc_like_norm(norm):
                continue
            enbez = (norm.findtext(".//metadaten/enbez") or "").strip()
            if not enbez:
                continue
            identifier = canonical_importer._parse_paragraph_norm(norm).identifier
            jurabk = (norm.findtext(".//metadaten/jurabk") or "").strip()
            self._by_identifier.setdefault(identifier, []).append(
                _Norm(
                    xml=etree.tostring(norm, encoding="unicode", with_tail=False),
                    jurabk=jurabk,
                    enbez=enbez,
                )
            )
            if jurabk and not self.jurabk:
                self.jurabk = jurabk
        self.snapshot_path = Path(snapshot_path)
        self.loaded = True

    def current(self, document: CanonicalLawDocument, key: str) -> tuple[_Norm, str]:
        """The LotI XML of the section ``key`` as it now stands, and where it came from.

        Candidates are the replies for this section, newest first, then the
        sections of the earlier snapshot with the same identifier. The first
        candidate whose import renders like the current section is returned.
        """

        if not self.loaded:
            raise SectionXmlUnavailable("the earlier snapshot was not read")
        node = document.find(key)
        if node is None or node.node_type != "Paragraph":
            raise SectionXmlUnavailable(f"{key!r} is no section of the working tree")
        current = canonical_element_xml(node, law=document.law)
        candidates = [("reply", xml) for xml in reversed(self._returned.get(key, []))]
        candidates += [
            ("snapshot", norm.xml)
            for norm in self._by_identifier.get(node.identifier, [])
        ]
        for origin, xml in candidates:
            try:
                candidate = section_node(xml, key=key)
            except Exception:  # a stored reply that cannot be read is no candidate
                continue
            if canonical_element_xml(candidate, law=document.law) == current:
                enbez = (
                    etree.fromstring(xml.encode("utf-8")).findtext(".//metadaten/enbez")
                    or ""
                ).strip()
                return _Norm(xml=xml, jurabk=self.jurabk, enbez=enbez), origin
        raise SectionXmlUnavailable(f"no LotI XML of {key!r} matches its current state")

    def original_characters(self, identifier: str) -> int | None:
        """Characters of the snapshot's XML of a section; ``None`` if absent or not unique."""

        found = self._by_identifier.get(identifier, [])
        return len(found[0].xml) if len(found) == 1 else None

    def record(self, key: str, xml: str) -> None:
        self._returned.setdefault(key, []).append(xml)


class PriorPromptStep1Planner(DirectStep1Planner):
    """The sections of direct editing, each always as a whole; asks no model.

    The published method sends the whole section, so a section is never replaced by a
    smaller element inside it and has no size bound here; the context window
    and the token cap of the call still hold. The planner also reads the
    earlier snapshot's LotI XML for the materializer of the same window.
    """

    def __init__(self, *, book: DirectBook, source: PriorXmlSource) -> None:
        super().__init__(book=book, max_characters=PRIOR_RESPONSE_BOUND)
        self._source = source

    def _targets(  # type: ignore[override]
        self,
        section: NamedSection,
        *,
        document: CanonicalLawDocument,
        index: CanonicalIndex,
    ) -> tuple[list[dict[str, Any]], str | None]:
        resolved = index.resolve_key(section.key)
        if resolved.canonical_key is None:
            return [], f"section_{resolved.status}"
        node = document.find(resolved.canonical_key)
        return [
            {
                "target": section.key,
                "level": "section",
                "characters": self._size(document, resolved.canonical_key),
                "loti_characters": None
                if node is None
                else self._source.original_characters(node.identifier),
            }
        ], None

    async def plan(self, source_text: str, consolidated_law: Any, **kwargs: Any):  # type: ignore[override]
        xml_path = getattr(consolidated_law, "xml_path", None)
        if xml_path is None:
            raise RuntimeError("the earlier snapshot has no XML file")
        self._source.load(Path(xml_path))
        return await super().plan(source_text, consolidated_law, **kwargs)


class PriorPromptMaterializer(DirectMaterializer):
    """One request with the published prompts per operation; the answer goes through the shared applier."""

    def __init__(
        self,
        *,
        runner: Any,
        source: PriorXmlSource,
        request_namespace: str | None = None,
    ) -> None:
        super().__init__(
            runner=runner,
            request_namespace=request_namespace,
            max_characters=PRIOR_RESPONSE_BOUND,
        )
        self._source = source
        self._lock = asyncio.Lock()
        self._document: CanonicalLawDocument | None = None
        self._section: dict[str, str] | None = None

    async def materialize(self, *, document: CanonicalLawDocument, op, **kwargs):  # type: ignore[override]
        # Operations of a window run one after another; the lock makes this explicit.
        async with self._lock:
            self._document = document
            self._section = None
            try:
                return await super().materialize(document=document, op=op, **kwargs)
            except SectionXmlUnavailable as exc:
                return self._outcome(
                    op,
                    status="needs_review",
                    code="prior_prompt_section_xml_unavailable",
                    message=str(exc),
                )
            finally:
                self._document = None
                self._section = None

    def _prompt_state(
        self, *, amendment_text: str, rewrite_root_key: str | None, **kwargs
    ):  # type: ignore[override]
        task_instruction, debug_base, _messages = super()._prompt_state(
            amendment_text=amendment_text,
            rewrite_root_key=rewrite_root_key,
            **kwargs,
        )
        document = self._document
        if document is None or rewrite_root_key is None:
            raise SectionXmlUnavailable("no rewrite root")
        key = rewrite_root_key
        if document.find(key) is None:
            resolved = CanonicalIndex(document).resolve_key(key)
            if resolved.canonical_key is None:
                raise SectionXmlUnavailable(f"{key!r} is not in the working tree")
            key = resolved.canonical_key
        norm, origin = self._source.current(document, key)
        messages = modify_messages(
            jurabk=norm.jurabk,
            paragraph=norm.enbez,
            original_xml=norm.xml,
            change_content=amendment_text,
        )
        node = document.find(key)
        assert node is not None
        self._section = {"key": key, "segment": node.segment, "law": document.law or ""}
        # The trace describes the request that was sent, not the shared rewrite prompt.
        debug_base = {
            **debug_base,
            "prompt": {
                "context_xml": norm.xml[:_DEBUG_XML_LIMIT],
                "context_xml_truncated": len(norm.xml) > _DEBUG_XML_LIMIT,
                "task_hint": None,
                "safety_instruction": None,
                "task_instruction": None,
            },
            "prior_prompt": {
                "version": PRIOR_PROMPT_VERSION,
                "prompt": "modify",
                "jurabk": norm.jurabk,
                "paragraph": norm.enbez,
                "original_xml_origin": origin,
                "original_xml_characters": len(norm.xml),
                "original_xml_sha256": _sha256(norm.xml),
            },
        }
        return task_instruction, debug_base, messages

    async def _run_materialization_attempt(  # type: ignore[override]
        self,
        *,
        messages: list[dict[str, str]],
        op_id: str,
        attempt_index: int,
        request_scope: str | None = None,
    ) -> CanonicalMaterializationResponse:
        section = self._section
        if section is None:
            raise SectionXmlUnavailable("the request has no section")
        reply = await self._runner.run_structured_messages(
            role="step",
            extractor_name="application_canonical_tx",
            step_name="canonical_apply_rewrite",
            prompt_name=PROMPT_NAME,
            prompt_version=PROMPT_VERSION,
            messages=messages,
            output_type=PriorPromptReply,
            logical_request_id=self._logical_request_id(
                request_scope=request_scope,
                op_id=op_id,
                stage="materialize",
                attempt_index=attempt_index,
            ),
        )
        if not isinstance(reply, PriorPromptReply):
            reply = PriorPromptReply.model_validate(reply)
        norm_xml = extract_norm_xml(reply.text)
        try:
            node = section_node(norm_xml, key=section["key"])
        except (
            Exception
        ) as exc:  # any failure to read model output is an invalid model output
            raise PriorReplyError(
                f"The norm element of the reply cannot be read: {exc!r}"
            ) from exc
        if _base_segment(node.segment) != _base_segment(section["segment"]):
            raise PriorReplyError(
                f"The reply is the XML of {node.segment!r}; {section['segment']!r} was requested."
            )
        self._source.record(section["key"], norm_xml)
        return self._response_type(
            decision="apply",
            xml=canonical_element_xml(node, law=section["law"] or None),
            reason="Reply to the published prompt (NLLP 2025, Appendix B), read as LotI XML.",
        )
