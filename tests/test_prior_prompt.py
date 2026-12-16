"""Direct editing with the published prompts of the closest related work: prompts, replies, the XML source, a run."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from lxml import etree

from mv_law.application.canonical.importer import (
    canonical_document_from_application_document,
)
from mv_law.application.canonical.index import CanonicalIndex
from mv_law.application.canonical.models import CanonicalLawDocument
from mv_law.application.canonical.payload import CanonicalMaterializationResponse
from mv_law.application.canonical.transactions import CanonicalTransactionKind
from mv_law.application.contracts import (
    CleanStep1Op,
    NormalizationAction,
    OperationScope,
    VisibleTargetPath,
    VisibleTargetSegment,
    VisibleTargetSegmentType,
)
from mv_law.baselines.direct_edit import DirectBook, named_sections, response_xml_bound
from mv_law.baselines.prior_prompt import (
    PROMPT_CREATE,
    PROMPT_MODIFY,
    PROMPT_NAME,
    SYSTEM_MESSAGE,
    PriorPromptMaterializer,
    PriorPromptReply,
    PriorPromptStep1Planner,
    PriorReplyError,
    PriorXmlSource,
    canonical_element_xml,
    extract_norm_xml,
    fill,
    modify_messages,
)
from mv_law.consolidated.document import ConsolidatedLawDocument, ConsolidatedLawPaths
from mv_law.llm import (
    FreeTextReply,
    LLMStructuredResponseError,
    ProviderStructuredLLM,
    is_free_text_output,
)
from mv_law.llm.provider import (
    LLMStreamingProgressConfig,
    conservative_utf8_prompt_token_bound,
)
from mv_law.matcher_graph.application_provenance.canonical_tx_runner import (
    _exception_error,
)
from mv_law.repro.checkpoint import (
    run_checkpointed_application,
    verify_application_seal,
)
from mv_law.repro.config import ReviewerRunConfig
from mv_law.repro.contract import build_run_contract, initialize_or_verify_run_contract
from mv_law.repro.io import load_model, sha256_file
from mv_law.repro.local_runtime import (
    LocalEndpoint,
    LocalEndpointSet,
    load_local_runtime_profile,
)
from mv_law.repro.models import BlindApplicationManifest
from mv_law.repro.routing import (
    ModelRouteSpec,
    assign_windows,
    write_assignment_manifest,
)
from mv_law.repro.scoring import score_legacy_sealed_run

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CONFIG = REPOSITORY_ROOT / "configs" / "prior_prompt.toml"
PROFILES = REPOSITORY_ROOT / "configs" / "prior_prompt_endpoint.yaml"
PROFILE = "prior_prompt_qwen36_fp8"

# The text of Appendix B of the published prompts (NLLP 2025), typed here a second time so that
# an edit of the constants in the module cannot go unnoticed.
PUBLISHED_SYSTEM = (
    "You are a precise legal text processor for BGB. Preserve all existing structure exactly while making "
    "only necessary changes."
)
PUBLISHED_PROMPT_1 = """You are a legal text processor. You need to apply the legal change description to the XML content for § 7.
Use the provided XML as your COMPLETE GUIDELINE and template. Preserve all existing structure exactly while making necessary changes.
Original XML content (use as complete guideline):
<norm>X</norm>
Legal change description:
In § 7 wird ein Wort ersetzt.
CRITICAL REQUIREMENTS:
1. **USE INITIAL FILE AS COMPLETE GUIDELINE**: Follow the exact structure, formatting, and style shown in the original XML above
2. **PRESERVE ALL EXISTING ELEMENTS**: Keep all existing XML tags, attributes, indentation, and formatting exactly as they are
3. **PRESERVE METADATA**: Keep builddate, doknr, jurabk, enbez, titel exactly as shown in the original
4. **ALLOW NECESSARY ADDITIONS**: You may ADD new XML elements when required by the legal changes
5. **MAINTAIN CONSISTENT STYLE**: Any new elements must match the indentation and formatting style
Return the complete modified XML:"""
PUBLISHED_PROMPT_2 = """You are a legal text processor. Create the complete XML content for NEW legal paragraph {PARAGRAPH}.
Legal change description:
{CHANGE_CONTENT}
Use this template and follow the exact formatting:
{XML_TEMPLATE}
Return the complete XML with proper formatting and indentation:"""

SNAPSHOT = """<?xml version="1.0" encoding="UTF-8"?>
<dokumente builddate="20240101000000" doknr="BJNR000010000"><norm builddate="20240101000000" doknr="BJNR000010000"><metadaten><jurabk>BGB</jurabk><amtabk>BGB</amtabk><langue>Testgesetz</langue></metadaten><textdaten><text format="XML"><Content><P>Testgesetz</P></Content></text></textdaten></norm><norm builddate="20240101000000" doknr="BJNR000010000BJNE000100000"><metadaten><jurabk>BGB</jurabk><enbez>§ 1</enbez><titel format="parat">Anwendungsbereich</titel></metadaten><textdaten><text format="XML"><Content><P>(1) Dieses Gesetz gilt für alle Tests.</P><P>(2) Es gilt nicht für Proben.</P></Content></text><fussnoten/></textdaten></norm><norm builddate="20240101000000" doknr="BJNR000010000BJNE000200000"><metadaten><jurabk>BGB</jurabk><enbez>§ 2</enbez><titel format="parat">Begriffe</titel></metadaten><textdaten><text format="XML"><Content><P>Ein Test ist eine Prüfung.</P></Content></text><fussnoten/></textdaten></norm></dokumente>
"""


def _snapshot(
    tmp_path: Path,
) -> tuple[Path, ConsolidatedLawDocument, CanonicalLawDocument]:
    path = tmp_path / "bgb" / "2024-01-01.xml"
    path.parent.mkdir(parents=True)
    path.write_text(SNAPSHOT, encoding="utf-8")
    base = ConsolidatedLawDocument.from_xml_path(
        path, paths=ConsolidatedLawPaths(law_designation="bgb", date_str="2024-01-01")
    )
    return path, base, canonical_document_from_application_document(base)


def _file_norm(identifier: str) -> str:
    tree = etree.fromstring(SNAPSHOT.encode("utf-8"))
    for norm in tree.iter("norm"):
        if norm.findtext("./metadaten/enbez") == f"§ {identifier}":
            return etree.tostring(norm, encoding="unicode", with_tail=False)
    raise AssertionError(identifier)


def _key(document: CanonicalLawDocument, identifier: str) -> str:
    resolved = CanonicalIndex(document).resolve_key(f"Paragraph:{identifier}")
    assert resolved.canonical_key is not None
    return resolved.canonical_key


def _rendered(document: CanonicalLawDocument, identifier: str) -> str:
    return canonical_element_xml(
        document.find(_key(document, identifier)), law=document.law
    )


def _recast(identifier: str, op_id: str = "u1:op-1") -> CleanStep1Op:
    return CleanStep1Op(
        op_id=op_id,
        action=NormalizationAction.RECAST,
        scope=OperationScope.STRUCTURE,
        affected_targets=[
            VisibleTargetPath(
                segments=[
                    VisibleTargetSegment(
                        type=VisibleTargetSegmentType.PARAGRAPH, identifier=identifier
                    )
                ]
            )
        ],
    )


def _original_xml(user_message: str) -> str:
    head = "Original XML content (use as complete guideline):\n"
    start = user_message.index(head) + len(head)
    return user_message[
        start : user_message.index("\nLegal change description:\n", start)
    ]


class _EditingModel:
    """Returns the XML of the request with one replacement, in the shape a chat model may use."""

    def __init__(
        self, old: str = "", new: str = "", wrap: str = "```xml\n{xml}\n```"
    ) -> None:
        self.old, self.new, self.wrap = old, new, wrap
        self.calls: list[dict[str, Any]] = []
        self.replies: list[str] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        xml = _original_xml(kwargs["messages"][1]["content"])
        self.replies.append(
            self.wrap.format(xml=xml.replace(self.old, self.new) if self.old else xml)
        )
        return kwargs["output_type"](text=self.replies[-1])


class _FixedModel:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return kwargs["output_type"](text=self.text)


def _materialize(
    materializer: PriorPromptMaterializer,
    document: CanonicalLawDocument,
    identifier: str,
    op_id: str,
):
    return asyncio.run(
        materializer.materialize(
            document=document,
            op=_recast(identifier, op_id),
            amendment_text=f"In § {identifier} wird ein Wort ersetzt.",
            preferred_target_keys=[],
            transaction_kind=CanonicalTransactionKind.REPLACE_SUBTREE,
        )
    )


def _ready(
    tmp_path: Path, model: Any
) -> tuple[PriorPromptMaterializer, PriorXmlSource, CanonicalLawDocument]:
    path, _base, document = _snapshot(tmp_path)
    source = PriorXmlSource()
    source.load(path)
    return PriorPromptMaterializer(runner=model, source=source), source, document


# --- prompts -------------------------------------------------------------------------------------------------------


def test_the_prompts_are_the_published_text() -> None:
    messages = modify_messages(
        jurabk="BGB",
        paragraph="§ 7",
        original_xml="<norm>X</norm>",
        change_content="In § 7 wird ein Wort ersetzt.",
    )
    assert messages == [
        {"role": "system", "content": PUBLISHED_SYSTEM},
        {"role": "user", "content": PUBLISHED_PROMPT_1},
    ]
    assert PROMPT_CREATE == PUBLISHED_PROMPT_2
    # Digests of the three templates as published (Appendix B), for the run record.
    digests = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        for name, text in (
            ("system", SYSTEM_MESSAGE),
            ("modify", PROMPT_MODIFY),
            ("create", PROMPT_CREATE),
        )
    }
    assert digests == {
        "system": hashlib.sha256(
            PUBLISHED_SYSTEM.replace("BGB", "{JURABK}").encode()
        ).hexdigest()[:16],
        "modify": hashlib.sha256(
            PUBLISHED_PROMPT_1.replace("§ 7.", "{PARAGRAPH}.", 1)
            .replace("<norm>X</norm>", "{ORIGINAL_XML}")
            .replace("In § 7 wird ein Wort ersetzt.", "{CHANGE_CONTENT}")
            .encode()
        ).hexdigest()[:16],
        "create": hashlib.sha256(PUBLISHED_PROMPT_2.encode()).hexdigest()[:16],
    }


def test_values_are_inserted_once_and_every_placeholder_needs_one() -> None:
    assert fill("a {X} b {Y}", X="{Y}", Y="1") == "a {Y} b 1"
    text = modify_messages(
        jurabk="BGB",
        paragraph="§ 1",
        original_xml="<norm>{CHANGE_CONTENT}</norm>",
        change_content="{PARAGRAPH}",
    )[1]["content"]
    assert (
        "<norm>{CHANGE_CONTENT}</norm>" in text
        and "Legal change description:\n{PARAGRAPH}\n" in text
    )
    with pytest.raises(ValueError):
        fill("a {X} b {Y}", X="1")
    with pytest.raises(ValueError):
        fill("a {X}", X="1", Y="2")


def test_prompt_2_is_kept_for_the_record_and_never_sent() -> None:
    source = (REPOSITORY_ROOT / "mv_law" / "baselines" / "prior_prompt.py").read_text(
        encoding="utf-8"
    )
    assert source.count("PROMPT_CREATE") == 2  # the docstring and the definition
    assert "XML_TEMPLATE=" not in source


# --- replies -------------------------------------------------------------------------------------------------------

NORM = '<norm doknr="d"><metadaten><enbez>§ 1</enbez></metadaten></norm>'


@pytest.mark.parametrize(
    "reply",
    [
        NORM,
        f"```xml\n{NORM}\n```",
        f'Here is the complete modified XML:\n\n```xml\n<?xml version="1.0" encoding="UTF-8"?>\n{NORM}\n```\nI replaced one word.',
        f"```\n{NORM}\n```",
        f"<dokumente>{NORM}</dokumente>",
        f"Original:\n{NORM}\nModified:\n{NORM}",
        f"```text\nno XML here\n```\n{NORM}",
        f"```xml\n{NORM}",  # a fence that is not closed
    ],
)
def test_the_norm_element_is_taken_from_text_and_code_fences(reply: str) -> None:
    assert extract_norm_xml(reply) == NORM


@pytest.mark.parametrize(
    "reply, message",
    [
        ("I cannot apply this change.", "no norm element"),
        ("<norm><metadaten></norm>", "not well-formed"),
        (f"{NORM}\n{NORM.replace('§ 1', '§ 2')}", "2 different norm elements"),
        ("<norm><metadaten><enbez>§ 1</enbez>", "no norm element"),  # cut off
    ],
)
def test_a_reply_without_one_readable_norm_element_is_an_invalid_model_output(
    reply: str, message: str
) -> None:
    with pytest.raises(PriorReplyError, match=message) as caught:
        extract_norm_xml(reply)
    assert isinstance(caught.value, LLMStructuredResponseError)
    assert (
        _exception_error(caught.value)["code"]
        == "canonical_materialization_invalid_model_output"
    )


# --- the request and its application -------------------------------------------------------------------------------


def test_one_request_with_the_section_as_the_file_has_it_and_the_reply_is_applied(
    tmp_path: Path,
) -> None:
    model = _EditingModel("alle Tests", "alle Prüfungen")
    materializer, _source, document = _ready(tmp_path, model)
    outcome = _materialize(materializer, document, "1", "u1:op-1")

    assert len(model.calls) == 1
    call = model.calls[0]
    assert (call["step_name"], call["prompt_name"], call["output_type"]) == (
        "canonical_apply_rewrite",
        PROMPT_NAME,
        PriorPromptReply,
    )
    assert is_free_text_output(call["output_type"])
    assert call["logical_request_id"].endswith(":materialize:1")
    assert call["messages"] == modify_messages(
        jurabk="BGB",
        paragraph="§ 1",
        original_xml=_file_norm("1"),
        change_content="In § 1 wird ein Wort ersetzt.",
    )
    assert outcome.result.status == "applied_verified"
    assert outcome.debug["prompt"]["context_xml"] == _file_norm("1")
    assert outcome.debug["prior_prompt"]["original_xml_origin"] == "snapshot"
    assert "alle Prüfungen" in _rendered(
        document, "1"
    ) and "alle Tests" not in _rendered(document, "1")
    assert "Es gilt nicht für Proben." in _rendered(document, "1")


def test_an_unchanged_reply_changes_nothing(tmp_path: Path) -> None:
    materializer, _source, document = _ready(tmp_path, _EditingModel())
    before = {
        node.key: canonical_element_xml(node, law=document.law)
        for node in document.iter_nodes()
    }
    outcome = _materialize(materializer, document, "1", "u1:op-1")
    after = {
        node.key: canonical_element_xml(node, law=document.law)
        for node in document.iter_nodes()
    }
    assert outcome.result.status in {"applied_verified", "applied_no_effect"}
    assert after == before


@pytest.mark.parametrize(
    "text, message",
    [
        ("I am sorry, but I cannot do that.", "no norm element"),
        (
            "```xml\n<norm><metadaten><enbez>§ 1</enbez></metadaten>\n```",
            "no norm element",
        ),
        (f"```xml\n{_file_norm('2')}\n```", "XML of 'Paragraph:2'"),
    ],
)
def test_unreadable_or_wrong_section_replies_fail_and_change_nothing(
    tmp_path: Path, text: str, message: str
) -> None:
    materializer, source, document = _ready(tmp_path, _FixedModel(text))
    before = copy.deepcopy([node.model_dump() for node in document.nodes])
    with pytest.raises(PriorReplyError, match=message):
        _materialize(materializer, document, "1", "u1:op-1")
    assert [node.model_dump() for node in document.nodes] == before
    # Nothing of the reply is kept for later requests.
    assert source.current(document, _key(document, "1"))[1] == "snapshot"


def test_later_requests_see_the_committed_reply_and_not_a_rolled_back_one(
    tmp_path: Path,
) -> None:
    model = _EditingModel("alle Tests", "alle Prüfungen")
    materializer, source, document = _ready(tmp_path, model)
    key = _key(document, "1")
    snapshot_state = document.copy_deep()

    _materialize(materializer, document, "1", "u1:op-1")
    first_reply = extract_norm_xml(model.replies[0])
    assert "alle Prüfungen" in first_reply

    # Committed: the next unit sees the model's XML of the section.
    model.old, model.new = "nicht für Proben", "nicht für Muster"
    second = _materialize(materializer, document, "1", "u2:op-1")
    assert _original_xml(model.calls[1]["messages"][1]["content"]) == first_reply
    assert second.debug["prior_prompt"]["original_xml_origin"] == "reply"
    text = _rendered(document, "1")
    assert "alle Prüfungen" in text and "nicht für Muster" in text

    # Rolled back (as the transaction runner restores its snapshot): the source returns to the file's XML.
    document.nodes = snapshot_state.copy_deep().nodes
    model.old, model.new = "", ""
    third = _materialize(materializer, document, "1", "u3:op-1")
    assert _original_xml(model.calls[2]["messages"][1]["content"]) == _file_norm("1")
    assert third.debug["prior_prompt"]["original_xml_origin"] == "snapshot"
    # The unchanged reply of the third request is now the newest matching XML; it is the file's XML.
    assert source.current(document, key)[0].xml == _file_norm("1")


def test_a_section_without_matching_xml_is_not_sent(tmp_path: Path) -> None:
    model = _EditingModel()
    materializer, _source, document = _ready(tmp_path, model)
    # The working tree holds a state of § 1 that neither the file nor a reply has.
    node = document.find(_key(document, "1"))
    node.title = "Anderer Titel"
    outcome = _materialize(materializer, document, "1", "u1:op-1")
    assert model.calls == []
    assert outcome.result.status == "needs_review"
    assert outcome.result.errors[0]["code"] == "prior_prompt_section_xml_unavailable"


# --- planning ------------------------------------------------------------------------------------------------------


def _signal(identifier: str, roles: tuple[str, ...] = ("affected",)) -> dict:
    return {
        "role_hints": list(roles),
        "suppressed": False,
        "selector": {
            "shape": "single",
            "path": {"segments": [{"type": "Paragraph", "identifier": identifier}]},
        },
    }


def test_the_planner_takes_whole_sections_and_skips_missing_ones(
    tmp_path: Path,
) -> None:
    path, base, document = _snapshot(tmp_path)
    book, source = DirectBook(), PriorXmlSource()
    planner = PriorPromptStep1Planner(book=book, source=source)

    def plan(*signals: dict, unit: str):
        return asyncio.run(
            planner.plan(
                "",
                base,
                target_context={"path_signals": list(signals)},
                document_id="d",
                unit_id=unit,
                path_index=1,
            )
        )

    both = plan(_signal("1"), _signal("9"), unit="u1")
    assert source.loaded and source.snapshot_path == path
    assert [[target.key for target in op.affected_targets] for op in both.ops] == [
        ["Paragraph:1"]
    ]
    assert book.decisions[0]["skipped"] == [
        {"section": "Paragraph:9", "reason": "section_missing"}
    ]
    assert book.decisions[0]["targets"][0]["loti_characters"] == len(_file_norm("1"))

    # A new section (Prompt 2 of the paper) is not created: the unit abstains as in direct editing.
    new_only = plan(_signal("9"), unit="u2")
    assert new_only.ops == [] and book.decisions[1]["abstained"] == "no_usable_target"
    assert [
        section.key for section in named_sections([_signal("9", ("inserted",))])
    ] == []


def test_a_long_section_is_planned_whole(tmp_path: Path) -> None:
    long_snapshot = SNAPSHOT.replace(
        "Ein Test ist eine Prüfung.", "Ein Test ist eine Prüfung. " * 2000
    )
    path = tmp_path / "bgb" / "2024-01-01.xml"
    path.parent.mkdir(parents=True)
    path.write_text(long_snapshot, encoding="utf-8")
    base = ConsolidatedLawDocument.from_xml_path(
        path, paths=ConsolidatedLawPaths(law_designation="bgb", date_str="2024-01-01")
    )
    book = DirectBook()
    planner = PriorPromptStep1Planner(book=book, source=PriorXmlSource())
    asyncio.run(
        planner.plan(
            "",
            base,
            target_context={"path_signals": [_signal("2")]},
            document_id="d",
            unit_id="u",
            path_index=1,
        )
    )
    target = book.decisions[0]["targets"][0]
    assert (target["target"], target["level"]) == ("Paragraph:2", "section")
    assert target["characters"] > response_xml_bound()


# --- configuration and provider ------------------------------------------------------------------------------------


def test_configuration_and_sampling() -> None:
    base = {
        "schema_version": "mv_law_reviewer_config_v1",
        "executor": "prior_prompt",
        "models": [{"alias": "m", "profile": "p"}],
    }
    with pytest.raises(ValueError, match="dependency_planner = false"):
        ReviewerRunConfig.model_validate(base)
    with pytest.raises(ValueError):
        ReviewerRunConfig.model_validate(
            {**base, "dependency_planner": False, "direct_edit_max_characters": 120_000}
        )
    shipped = ReviewerRunConfig.model_validate(
        tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    )
    assert (
        shipped.executor,
        shipped.dependency_planner,
        shipped.paths.provider_profiles,
    ) == (
        "prior_prompt",
        False,
        "prior_prompt_endpoint.yaml",
    )
    assert [model.profile for model in shipped.models] == [PROFILE]
    profile = load_local_runtime_profile(profiles_path=PROFILES, profile_name=PROFILE)
    params = profile.request_params
    assert (
        params["temperature"],
        params["top_p"],
        params["seed"],
        params["max_tokens"],
    ) == (0.1, 1.0, 0, 258048)
    assert params["extra_body"]["top_k"] == -1
    assert params["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    # The largest cap that the context window allows: the window minus the safety margin, reduced per request.
    assert profile.stage_max_output_tokens["canonical_apply_rewrite"] == 258048
    assert profile.context_window - profile.context_safety_margin == 258048
    assert profile.context_clamp_output_tokens is True
    assert profile.model == "Qwen/Qwen3.6-35B-A3B-FP8"
    with pytest.raises(ValueError, match="without the dependency"):
        asyncio.run(
            run_checkpointed_application(
                manifest_path=DATA_DIR / "application.json",
                output_dir=Path("/nonexistent"),
                assignments=None,  # type: ignore[arg-type]
                runners={},
                contract_sha256="a" * 64,
                input_closure_sha256="b" * 64,
                jobs=1,
                plan_path_concurrency=1,
                lock_already_held=True,
                executor="prior_prompt",
                dependency_planner=True,
            )
        )


def _provider(completion, *, streaming: bool = False) -> ProviderStructuredLLM:
    endpoints = LocalEndpointSet(
        schema_version="mv_law_local_endpoints_v1",
        endpoints=(
            LocalEndpoint(
                name="card-0",
                api_base="http://endpoint-a.test/v1",
                max_parallel_requests=1,
                runtime_condition="test",
            ),
        ),
    )
    profile = load_local_runtime_profile(
        profiles_path=PROFILES, profile_name=PROFILE, endpoints=endpoints
    )
    profile = profile.model_copy(
        update={
            "max_transport_retries": 0,
            "streaming_progress": LLMStreamingProgressConfig(
                progress_interval_seconds=0.01, stale_after_seconds=5
            )
            if streaming
            else None,
        }
    )
    return ProviderStructuredLLM(
        profile=profile,
        completion_callable=completion,
        environ={profile.api_key_env: "test-only"},
    )


def _ask(runner: ProviderStructuredLLM, output_type) -> Any:
    return asyncio.run(
        runner.run_structured_messages(
            role="step",
            step_name="canonical_apply_rewrite",
            prompt_name=PROMPT_NAME,
            prompt_version="nllp2025_appendix_b",
            messages=[
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
            ],
            output_type=output_type,
            logical_request_id="fixture:1",
        )
    )


def _answer(content: str) -> dict[str, Any]:
    return {
        "model": "Qwen/Qwen3.6-35B-A3B-FP8",
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def test_a_free_text_request_has_no_schema_and_keeps_the_reply_as_it_is() -> None:
    seen: list[dict[str, Any]] = []
    reply = "```xml\n<norm/>\n```\nDone."

    async def completion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return _answer(reply)

    answer = _ask(_provider(completion), PriorPromptReply)
    assert isinstance(answer, PriorPromptReply) and answer.text == reply
    assert "response_format" not in seen[0]
    # The cap of the request is what the context window leaves after the bound of its prompt and the margin.
    prompt_bound = conservative_utf8_prompt_token_bound(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    )
    assert (
        seen[0]["temperature"],
        seen[0]["top_p"],
        seen[0]["seed"],
        seen[0]["max_tokens"],
    ) == (0.1, 1.0, 0, 262144 - 4096 - prompt_bound)
    assert seen[0]["extra_body"]["top_k"] == -1
    # A structured request of the same profile still sends its schema.
    assert not is_free_text_output(
        CanonicalMaterializationResponse
    ) and is_free_text_output(FreeTextReply)


def test_an_empty_free_text_reply_fails_without_a_repair_request() -> None:
    calls: list[dict[str, Any]] = []

    async def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _answer("   ")

    with pytest.raises(LLMStructuredResponseError, match="no text"):
        _ask(_provider(completion), PriorPromptReply)
    assert len(calls) == 1


def test_a_streamed_free_text_reply_is_joined() -> None:
    async def completion(**kwargs: Any):
        assert "response_format" not in kwargs

        async def chunks():
            for piece in ("```xml\n<norm>", "a b", "</norm>\n```"):
                yield {"choices": [{"delta": {"content": piece}}]}
            yield {
                "choices": [{"delta": {"content": ""}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 3,
                    "total_tokens": 6,
                },
            }

        return chunks()

    assert (
        _ask(_provider(completion, streaming=True), PriorPromptReply).text
        == "```xml\n<norm>a b</norm>\n```"
    )


# --- a run through the pipeline ------------------------------------------------------------------------------------


class _EchoModel:
    """Answers every request with the section's XML from the prompt, in a code fence."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        assert (
            kwargs["step_name"] == "canonical_apply_rewrite"
            and kwargs["output_type"] is PriorPromptReply
        )
        self.calls.append(kwargs)
        return PriorPromptReply(
            text="```xml\n" + _original_xml(kwargs["messages"][1]["content"]) + "\n```"
        )


@pytest.mark.slow
def test_a_run_through_the_pipeline_with_an_echo_changes_nothing(
    tmp_path: Path,
) -> None:
    manifest_path = DATA_DIR / "application.json"
    manifest = load_model(manifest_path, BlindApplicationManifest)
    windows = sorted(
        manifest.windows,
        key=lambda item: (len(item.source_units), item.law, item.from_date),
    )[:2]
    models = (ModelRouteSpec(alias="mock", profile="mock-profile"),)
    assignments = assign_windows(
        windows=windows,
        manifest_path=manifest_path,
        blind_manifest_sha256=sha256_file(manifest_path),
        models=models,
    )
    application = tmp_path / "run" / "application"
    application.mkdir(parents=True)
    assignment_path = application / "window_assignments.json"
    write_assignment_manifest(assignments, assignment_path)
    contract = build_run_contract(
        reviewer_config_path=CONFIG,
        provider_profiles_path=PROFILES,
        application_manifest_path=manifest_path,
        blind_input_closure_sha256="b" * 64,
        assignments=assignments,
        provider_locks={"mock": {"profile": "mock-profile"}},
        response_protocol="bounded_structured_16k_v1",
        scoring_protocol="legacy_v6_batch_attribution",
        jobs=1,
        plan_path_concurrency=1,
        information_condition="blind",
    )
    initialize_or_verify_run_contract(application_dir=application, contract=contract)
    model = _EchoModel()
    asyncio.run(
        run_checkpointed_application(
            manifest_path=manifest_path,
            output_dir=application,
            assignments=assignments,
            runners={"mock": model},
            contract_sha256=contract.contract_sha256,
            input_closure_sha256="b" * 64,
            jobs=1,
            plan_path_concurrency=1,
            executor="prior_prompt",
            dependency_planner=False,
        )
    )
    verify_application_seal(application)
    decisions = [
        unit
        for path in application.glob("*/windows/*/prior_prompt_decisions.json")
        for unit in json.loads(path.read_text("utf-8"))["units"]
    ]
    assert not list(application.glob("*/windows/*/direct_edit_decisions.json"))
    assert len(decisions) == sum(len(window.source_units) for window in windows)
    targets = sum(len(unit["targets"]) for unit in decisions if "abstained" not in unit)
    assert targets > 0 and len(model.calls) == targets
    assert all(
        call["logical_request_id"].endswith(":materialize:1") for call in model.calls
    )
    traces = [
        trace
        for path in application.glob("*/windows/*/application_provenance_report.json")
        for window in json.loads(path.read_text("utf-8"))["windows"]
        for trace in window["path_traces"]
    ]
    assert len(traces) == len(decisions)
    assert all(trace["status"] == "applied" for trace in traces)
    assert all(not trace["path_local_diff_counts"] for trace in traces)
    summary = score_legacy_sealed_run(
        application_run_dir=application,
        application_manifest_path=manifest_path,
        evaluation_manifest_path=DATA_DIR / "evaluation.json",
        assignment_manifest_path=assignment_path,
        output_dir=tmp_path / "run" / "score",
    )
    assert summary["unit_count"] == len(decisions)
