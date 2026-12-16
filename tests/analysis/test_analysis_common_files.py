"""Tests of analysis.common.files and analysis.common.keys."""

from __future__ import annotations

import json

import pytest

from analysis.common import files, keys


def test_write_csv_lf_and_none_as_empty(tmp_path):
    path = tmp_path / "t.csv"
    rows = [{"a": 1, "b": None, "extra": "dropped"}, {"a": 2}]
    files.write_csv(
        path, rows, ["a", "b"], lineterminator=files.CSV_LF, none_as_empty=True
    )
    assert path.read_bytes() == b"a,b\n1,\n2,\n"
    with pytest.raises(ValueError):
        files.write_csv(tmp_path / "u.csv", rows, ["a", "b"])


def test_write_json_defaults_match_json_dump(tmp_path):
    path = tmp_path / "d.json"
    value = {"z": "ä", "a": [1, 2]}
    files.write_json(path, value)
    assert path.read_text(encoding="utf-8") == json.dumps(value)


def test_jsonl_round_trip_and_lines(tmp_path):
    path = tmp_path / "x.jsonl"
    values = [{"b": 1, "a": "ü"}, [1, 2]]
    files.write_jsonl(path, values, ensure_ascii=False)
    assert path.read_text(encoding="utf-8") == '{"b": 1, "a": "ü"}\n[1, 2]\n'
    assert files.read_jsonl(path) == values
    text = tmp_path / "r.md"
    files.write_lines(text, ["# T", "", "x"])
    assert text.read_text(encoding="utf-8") == "# T\n\nx\n"


def test_sha256(tmp_path):
    path = tmp_path / "b.bin"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert files.sha256_file(path) == expected == files.sha256_bytes(b"abc")


def test_unit_keys():
    row = {
        "law": "bgb",
        "window": "2019-12-02__2020-01-10",
        "document_id": "2019/49/1",
        "unit_id": "span-1-node-2",
    }
    key = ("bgb", "2019-12-02__2020-01-10", "2019/49/1", "span-1-node-2")
    assert keys.unit_key(row) == key
    assert keys.cohort_key(row) == ("bgb", "2019/49/1", "span-1-node-2")
    assert keys.index_units([row]) == {key: row}
