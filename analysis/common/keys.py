"""Statutes and unit keys.

Two keys identify an amendment unit:
  unit_key    (law, window, document_id, unit_id): a row of a per-unit result table;
              window is "<from>__<to>".
  cohort_key  (law, document_id, unit_id): a unit of the cohort in data/lag.json,
              which has no window column.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

# The four statutes of the dataset, in the order of every table.
LAWS: tuple[str, ...] = ("bgb", "estg", "hgb", "stgb")

UnitKey = tuple[str, str, str, str]
CohortKey = tuple[str, str, str]


def unit_key(row: Mapping[str, str]) -> UnitKey:
    """(law, window, document_id, unit_id) of a per-unit table row."""
    return (row["law"], row["window"], row["document_id"], row["unit_id"])


def cohort_key(row: Mapping[str, str]) -> CohortKey:
    """(law, document_id, unit_id) of a cohort unit or a per-unit table row."""
    return (row["law"], row["document_id"], row["unit_id"])


def index_units(rows: Iterable[Mapping[str, str]]) -> dict[UnitKey, Mapping[str, str]]:
    """Rows of a per-unit table by unit key (a later row with the same key wins)."""
    return {unit_key(row): row for row in rows}
