from __future__ import annotations

import json
from pathlib import Path

import pytest

from mv_law.repro.cli import build_parser, main


def test_cli_exposes_no_token_or_credential_file_argument() -> None:
    parser = build_parser()
    help_text = parser.format_help()

    assert "--api-key" not in help_text
    assert "--token" not in help_text
    assert "--credential-file" not in help_text
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "smoke",
                "--output",
                "run",
                "--api-key",
                "forbidden",
            ]
        )


def test_full_reproduction_requires_explicit_confirmation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = main(
        [
            "reproduce",
            "--config",
            "configs/reviewer.toml",
            "--output",
            str(tmp_path / "run"),
        ]
    )

    assert result == 2
    assert "--confirm-full-run" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_status_is_machine_readable_before_a_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "not-started"

    assert main(["status", "--output", str(output)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["complete"] is False
    assert payload["application"]["assigned_windows"] == 0
    assert payload["application"]["state"] == "not_started"
    assert not output.exists()
