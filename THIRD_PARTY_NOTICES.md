# Third-party and source notices

## German federal legal text

The XML snapshots contain German-language federal legal norms obtained from
the Federal Ministry of Justice and Federal Office of Justice service
*Gesetze im Internet*:

- https://www.gesetze-im-internet.de/
- https://www.gesetze-im-internet.de/hinweise.html

The service states that German-language legal norms in all offered formats are
available for free use and reuse. Its download guidance identifies XML as the
format intended for automated processing and publishes the DTD referenced by
the bundled XML files. That express reuse statement is the release basis for
the supplied XML format, including its documentary metadata. The snapshots
retain the service's metadata and DTD reference.

German Copyright Act (UrhG) section 5(1) states that laws, ordinances, official
decrees and notices, decisions, and officially authored headnotes do not enjoy
copyright protection:

- https://www.gesetze-im-internet.de/urhg/__5.html

The Markdown files under `data/amendment_trees/` contain verbatim passages,
sometimes extensive, and structural/line references derived from German
federal amendment acts published in the *Bundesgesetzblatt* (Federal Law
Gazette). `data/application.json` also embeds Gazette-derived source context in
`parent_context_text` and short source fragments in `path_signals[].raw_text`.
These materials cover acts published from 2018 through 2025 and are retained as
inputs needed to reproduce amendment application.

For issues through 2022, the federal service points to the freely accessible
archive of digital copies of the paper-only Gazette. Since 1 January 2023, the
federal promulgation platform supplies the official electronic Gazette:

- https://www.bgbl.de/xaver/bgbl/start.xav
- https://www.recht.bund.de/

For these Gazette-derived fields, the release relies on the status of laws and
ordinances under UrhG section 5(1). It does not apply CC BY 4.0 to, claim
ownership of, or purport to relicense that official text. The CC BY 4.0 grant
in `DATA_LICENSE.md` applies field-by-field only to the authors' original
selection, structuring, manifests, and annotations—not wholesale to every byte
of a JSON or Markdown file that also embeds official text.

This notice is deliberately limited to the German-language legal text bundled
here. It does not cover translations, website design, seals, private standards,
or third-party material merely referenced by a law. Reusers should retain this
provenance and reassess the rights position if they add or substitute source
material. Markdown image references inherited from source conversion are inert;
no referenced page images, seals, or translations are bundled. This notice
records the release basis; it is not legal advice.

## Remote model and inference service

Model inference is performed through DeepInfra. DeepInfra, Qwen, and other
configured model names are trademarks or identifiers of their respective
owners. Reviewer API use is governed by the reviewer's own provider account
and the provider's terms. No model weights or model-repository files are
included in this repository:

- https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- https://deepinfra.com/Qwen/Qwen3.6-35B-A3B
- https://deepinfra.com/terms
