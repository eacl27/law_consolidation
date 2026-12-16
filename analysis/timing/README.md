# Timing table

`unit_timing.py` derives, for every amendment unit, when the portal first showed the change. Inputs:

| File | Source |
|---|---|
| `inputs/archive_builds.csv` | the 507 archived builds of the four statutes in the QuantLaw archive: commit, commit time (the check that retrieved the build), build stamp of the file, size, SHA-256 |
| `inputs/quantlaw/log.md` | the archive's crawl log, one line per check (fetched by `fetch_inputs.py`) |
| `inputs/date_corrections.json` | the 55 verified Gazette effective-date corrections (37 initial + 18 further commencement fixes; legacy column suffix `corrected37`, used in the paper) |
| `data/lag.json` | units, windows, publication dates and effective dates as released in v1.0.0 |
| `data/snapshots/` | statute snapshots (only the build stamp is read) |

The output equals `results/timing/unit_timing.csv`. `analysis/paper/timing_numbers.py` classifies the units by the end
of the effective day, as described in Section 5.1.
