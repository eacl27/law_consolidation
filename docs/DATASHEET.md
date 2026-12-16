# Datasheet: amendment units, snapshot windows, links and effective dates

Structure after Gebru et al., "Datasheets for Datasets". Numbers are counted from the files in `data/` of this
repository unless a source is named.

## Motivation

- **Purpose.** Two questions about German federal consolidated law: (1) when an amending act enters into force,
  does the non-official consolidated text of the portal *Gesetze im Internet* (GII) already contain the change;
  (2) how far an automatic system gets when it applies the amendment instructions of the Federal Law Gazette
  (*Bundesgesetzblatt*, BGBl.) to the earlier text of a statute.
- **Creators.** Anonymous Authors (named after the review period).
- **Funding.** Named after the review period.

## Composition

- **Instances.** An *amendment unit* is one instruction of an amending act that changes one of four statutes
  (for example "In § 41b Absatz 2 Satz 1 werden nach den Wörtern ... eingefügt."). The release holds 1,862 units
  from 130 Gazette documents (149 document–statute pairs), promulgated from 6 Dec 2018 to 22 Jul 2025.

  | Statute | Snapshot windows | Units |
  |---|---:|---:|
  | Bürgerliches Gesetzbuch (BGB) | 43 | 265 |
  | Einkommensteuergesetz (EStG) | 56 | 951 |
  | Handelsgesetzbuch (HGB) | 21 | 367 |
  | Strafgesetzbuch (StGB) | 29 | 279 |
  | **Total** | **149** | **1,862** |

- **Snapshot windows.** A window is a pair of consecutive archived XML versions of a statute on GII (178 distinct
  XML files; earliest window start 10 Jun 2019, latest window end 23 Jul 2025). Every unit belongs to the window in
  which its change first appears in the portal's text.
- **Files and fields.**
  - `data/application.json` (blind input): per window the statute, dates and earlier snapshot; per unit the Gazette
    document id, promulgation date (`published_at`), the amendment tree file, the parent context text of the
    instruction and path signals (references such as § and Absatz read from the instruction).
  - `data/amendment_trees/<law>/<doc>__<unit>.md`: the instruction text with the lines above it in the amending act.
  - `data/evaluation.json` (withheld from blind runs): per unit the reviewed *links*, i.e. the target keys of the
    statute positions the unit changed (5,492 links in all; every unit has at least one).
  - `data/lag.json`: per unit the reviewed effective date (`gold_date`), the promulgation date and the window; the
    classification rules of the earlier version of the paper (delayed, in window, early, retrospective).
  - `data/snapshots/<law>/<date>.xml`: the portal's XML downloads; `data/manifest.json` and `data/SHA256SUMS`: hashes.
- **Labels and how they were made (original release).** Links and effective dates were set by one author in a
  labelling tool that pre-filled the date proposed by an extraction pipeline; for 97.0 % of the units the stored date
  equals that proposal. No written guideline, reviewer id or timestamp was stored.
- **Double annotation.** Two legally trained co-authors rated 300 cases per task (1,800 individual ratings forming 900
  pairs) using separate accounts; we report paired judgments without third-party adjudication
  (`results/annotation/paired_ratings.csv`, `analysis/paper/annotation.py`).
- **Known issues.**
  - Effective dates: `data/lag.json` holds the dates as released in v1.0.0. The paper uses 55 verified Gazette
    effective-date corrections (`analysis/timing/inputs/date_corrections.json`; legacy column suffix `corrected37` in
    `results/timing/unit_timing.csv`, combining 37 initial corrections and 18 further Gazette commencement fixes).
  - Instruction texts: the Gazette PDFs were converted to Markdown with a PDF converter and then checked by one
    author. Of 7,402 text lines of the units, 7,389 occur in the text layer of the Gazette PDF, 3 nearly and 10 not;
    47 units contain an image placeholder (67 in all; each stands for the Gazette's page-footer logo at a page or
    column break); at 2 of them, both in one unit, the number of a new section is missing from the unit text
    (§ 1836 and § 1872 in BGB 2021/21/2 span-1-node-24; the headings follow the placeholder without their section
    number). Two
    StGB units (2019/23/3 span-1-node-10, 2021/10/6 span-1-node-18) contain a footnote of the Gazette inside the
    instruction. Two StGB units (2021/13/2 span-1-node-12, span-1-node-27) hold an instruction text that a later act
    of the same issue changed.
  - Snapshots: `data/snapshots/hgb/2019-07-18.xml` is a re-serialised copy of the archived file; it raises the count
    of observed changes without a linked unit (471 of 5,639 instead of 419 of 5,587 with the archived file).
  - The portal is not an official source; its text can itself deviate from the Gazette.

## Collection process

- **Gazette.** Amending acts of the Federal Law Gazette, Part I, 2018 to 2025, as PDF (for issues up to 2022 the
  archive of the paper Gazette, since 2023 the electronic Gazette at https://www.recht.bund.de/).
- **Portal snapshots.** XML downloads of GII as archived by the repository QuantLaw/gesetze-im-internet
  (https://github.com/QuantLaw/gesetze-im-internet, data branch). Its crawl log records weekly checks until
  29 Apr 2020 and daily checks from 6 May 2020, with gaps; every XML file carries the portal's build stamp.
  Its licence is in `analysis/timing/inputs/quantlaw`.
- **Selection.** 2,515 units were extracted from the acts amending the four statutes in the period; 536 took effect
  before the first snapshot, 88 showed no change up to the last snapshot, 16 had no possible window, 1,875 were linked
  to a window; five units spanning several windows and eight BGB units that change only the table of contents were
  removed, leaving 1,862.

## Preprocessing

- XML snapshots are parsed into a canonical tree of statute positions (paragraph, Absatz, Nummer, Buchstabe, ...);
  target keys name such positions. The diff of two snapshots gives the observed changes of a window.
- The scorer compares, per unit, the target set, the change kind and the own text of each changed position with the
  later snapshot (the *reference*, not a ground truth).

## Uses

- Intended: research on the timeliness of consolidated law and on automatic consolidation; evaluation of systems
  that apply amendment instructions.
- Not intended: legal advice or any use as an authoritative text. Outputs of systems evaluated on this data are drafts
  that need checking against the Gazette.

## Distribution and licence

- Software: Apache License 2.0 (`LICENSE`), as in the earlier release.
- Annotations, manifests and selection: CC BY 4.0 (`DATA_LICENSE.md`).
- Per-unit result tables of every reported run (`results/`): CC BY 4.0 (`DATA_LICENSE.md`).
- Official legal text (snapshots, instruction texts): not relicensed; reused under § 5(1) UrhG and the portal's reuse
  statement (`THIRD_PARTY_NOTICES.md`).

## Maintenance

- Updates or errata: released as tagged versions with a changelog.
