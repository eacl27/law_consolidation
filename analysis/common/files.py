"""Read and write the CSV, JSON, JSONL and text files of the analysis scripts.

The outputs of the scripts differ in line ends (the csv module writes CRLF by default;
several scripts chose LF), JSON indentation, key order and escaping. The writers below
therefore take these options explicitly and default to the behaviour of the standard
library, so that a call states every deviation and an output keeps its bytes when a
script switches to this module. All files are UTF-8.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

StrPath = str | Path

# csv.DictWriter writes "\r\n" unless told otherwise.
CSV_CRLF = "\r\n"
CSV_LF = "\n"


def read_csv(path: StrPath) -> list[dict[str, str]]:
    """All rows of a CSV file with a header line, as dictionaries of strings."""
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(
    path: StrPath,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
    *,
    lineterminator: str = CSV_CRLF,
    extrasaction: str = "raise",
    none_as_empty: bool = False,
) -> None:
    """Write rows under a header line.

    fieldnames: column order; default: the keys of the first row.
    none_as_empty: rebuild every row from the columns, with an empty cell for a missing
    key or None; keys outside the columns are then dropped instead of raising (the
    convention of the timing tables).
    """
    rows = list(rows)
    columns = list(fieldnames) if fieldnames is not None else list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            lineterminator=lineterminator,
            extrasaction=extrasaction,
        )
        writer.writeheader()
        for row in rows:
            if none_as_empty:
                row = {k: ("" if row.get(k) is None else row.get(k)) for k in columns}
            writer.writerow(row)


def read_json(path: StrPath) -> Any:
    """The parsed content of a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dumps_json(
    value: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
) -> str:
    """json.dumps with the options the scripts use (standard-library defaults)."""
    return json.dumps(
        value, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii
    )


def write_json(
    path: StrPath,
    value: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    final_newline: bool = False,
) -> None:
    """Write one JSON value; final_newline appends "\\n" (json.dump does not)."""
    text = dumps_json(
        value, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii
    )
    Path(path).write_text(text + ("\n" if final_newline else ""), encoding="utf-8")


def read_jsonl(path: StrPath) -> list[Any]:
    """One parsed value per non-empty line."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(
    path: StrPath,
    values: Iterable[Any],
    *,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
) -> None:
    """One compact JSON value per line, each line ending in "\\n"."""
    with open(path, "w", encoding="utf-8") as handle:
        for value in values:
            handle.write(
                json.dumps(value, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
            )
            handle.write("\n")


def write_lines(path: StrPath, lines: Iterable[str]) -> None:
    """Join lines with "\\n" and end the file with one "\\n" (the Markdown reports)."""
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: StrPath, chunk_size: int = 1 << 20) -> str:
    """Hexadecimal SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()
