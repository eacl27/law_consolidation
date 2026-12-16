# Direct editing with the published prompts of the closest related work

`configs/prior_prompt.toml` runs the direct-editing baseline of Section 5.3 with the published application prompts of
the closest related work of Section 2.2 of the paper, "Risks and Limits of Automatic Consolidation of Statutes" (Natural Legal Language Processing Workshop 2025),
Appendix B. Code: `mv_law/baselines/prior_prompt.py`; tests: `tests/test_prior_prompt.py`.
Table 1 ('Direct editing (published prompt)') and Section 5.3 report this configuration (`results/units/prior_prompt.csv`).

## What the run does

For every amendment unit of a window, in order, and for every statute section that its signals name (the sections of
direct editing), one request:

- the system message and Prompt 1 of Appendix B, word for word, with
  - `{JURABK}`: the statute's abbreviation as the snapshot writes it (`BGB`, `EStG`, `HGB`, `StGB`);
  - `{PARAGRAPH}`: the section's label as the snapshot writes it (`enbez`, e.g. `§ 312`);
  - `{ORIGINAL_XML}`: the section's `norm` element exactly as the earlier snapshot's file has it; once an earlier unit
    of the same window changed the section and its transaction committed, the XML that the model returned for it;
  - `{CHANGE_CONTENT}`: the text of the amendment unit, the same text that direct editing sends;
- no response schema: the model answers in free text; temperature 0.1.

The reply must contain one `norm` element (code fences and text around it are dropped). It is read with the importer
of the snapshots, and the section it describes replaces the requested section through the same validation,
transaction, trace and scorer as every other condition. Each operation is its own transaction
(`dependency_planner = false`); there is no reflection and no second attempt.

A reply that holds no `norm` element, more than one different `norm` element, XML that does not parse, or the XML of
another section fails as an invalid model output and changes nothing. After a rollback, a later request for the
section shows the XML that matches the section's state again (the snapshot's, or an earlier reply's).

Trace: the record of each materialization carries a `prior_prompt` entry (prompt version, `JURABK`, `PARAGRAPH`,
whether `ORIGINAL_XML` came from the snapshot or from a reply, its length and SHA-256), and `prompt.context_xml` holds
the section XML that was sent. Each window writes `prior_prompt_decisions.json` (targets, skipped sections, abstentions;
`loti_characters` is the length of the section's snapshot XML).

## Where the run differs from the published method, and why

| Item | Published method | This run | Reason |
|---|---|---|---|
| Model | GPT-4.1-mini | Qwen3.6-35B-A3B FP8, the model of the other runs | model, inputs and scorer stay fixed; only the prompt and the format change |
| Sampling | temperature 0.1 | temperature 0.1; top-p 1, no top-k, no penalties (the defaults of the interface they used, set explicitly because the server would take the model's own defaults), seed 0, no reasoning | closest available setting |
| Output cap | not published | the largest that the context window of 262,144 tokens allows: per request the window minus the conservative size bound of its prompt (UTF-8 bytes of the messages) and a safety margin of 4,096 tokens, at most 258,048 | no reply is cut by a cap that the server could have lifted |
| Amendment text | extracted from the Gazette PDFs by their extraction prompt (Appendix A) | the reviewed amendment unit | the same input as every other condition |
| Sections sent | from their extraction | the sections named by the unit's signals, as in direct editing | the same targets as direct editing |
| Long sections | the whole section | the whole section, without the 24,000-character bound under which direct editing sends a smaller element | their method sends the whole section |
| New sections (Prompt 2) | Prompt 2 with an XML template | not sent: a named section missing from the earlier snapshot is skipped (`section_missing`), and a unit without another section abstains, as in direct editing | the signals do not tell a new section from the target of a renumbering or a section of another act, and a new section needs a parent and a position in the tree, which the paper does not describe |
| Line breaks of the prompts | printed wrapped in the PDF | one line per printed logical line | the PDF wraps long lines |
| Reading the reply | not published | the one `norm` element of the reply, read by the snapshot importer | |
| Acceptance | not published | the shared validation of all conditions; in addition, a reply for another section is refused | direct editing keeps such a reply under the requested key; here the reply names its section itself |

## Limits shared with direct editing

- The shared validation refuses every whole-section rewrite of a section whose numbered items carry letters. In the
  first snapshot of each statute these are 5 of 3,937 sections (BGB § 2006, HGB §§ 264c, 266, 327, StGB § 46); the
  same rewrite fails in direct editing.
- A reply that reaches the output cap of its request is cut and counts as stopped by the cap. The cap of a request is
  the context window of 262,144 tokens minus its conservative size bound (UTF-8 bytes of the messages) and the safety
  margin of 4,096 tokens; a request that leaves no room for a reply is refused before it is sent.

## Running it

As every other condition (`experiments/README.md`), with this configuration:

```bash
export MV_LAW_LOCAL_ENDPOINTS_FILE=experiments/endpoints.example.json MV_LAW_LOCAL_API_KEY=none
uv run --frozen mv-law apply --config configs/prior_prompt.toml --output runs/prior_prompt --confirm-full-run
uv run --frozen mv-law score --config configs/prior_prompt.toml --output runs/prior_prompt
python3 analysis/units/build_unit_table.py --app-dir runs/prior_prompt --score-dir runs/prior_prompt/score \
    --out-dir runs/units --prefix prior_prompt
```

The server needs no guided decoding for these requests; use the server of the other runs.
