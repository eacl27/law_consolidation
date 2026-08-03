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
    assert payload["application"]["assignment_state"] == "not_started"
    assert payload["application"]["state"] == "not_started"
    assert not output.exists()


def test_status_reports_corrupt_assignment_as_invalid_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "interrupted"
    assignment = output / "application" / "window_assignments.json"
    assignment.parent.mkdir(parents=True)
    assignment.write_text('{"truncated":', encoding="utf-8")

    assert main(["status", "--output", str(output)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["complete"] is False
    assert payload["application"]["assignment_state"].startswith("invalid:")
    assert payload["application"]["assigned_windows"] == 0
    assert payload["application"]["completed_windows"] == 0


def test_explicit_lag_cannot_open_withheld_input_before_application_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lag_manifest = (Path(__file__).parents[1] / "data" / "lag.json").resolve()
    original_read_text = Path.read_text
    lag_opened = False

    def guarded_read_text(path: Path, *args, **kwargs):
        nonlocal lag_opened
        if path.resolve() == lag_manifest:
            lag_opened = True
            raise AssertionError("lag input opened before application seal")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    result = main(
        [
            "lag",
            "--config",
            "configs/reviewer.toml",
            "--output",
            str(tmp_path / "unsealed"),
        ]
    )

    assert result == 2
    assert lag_opened is False
    assert not (tmp_path / "unsealed" / "lag").exists()


def test_standalone_lag_reproduces_offline_reference_without_application(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "standalone"

    result = main(
        [
            "lag",
            "--standalone",
            "--config",
            "configs/reviewer.toml",
            "--output",
            str(output),
        ]
    )

    assert result == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["input_case_count"] == 1_862
    assert summary["comparable_case_count"] == 1_773
    assert summary["documentary_visibility_bins"]["all_laws"]["same_day"] == 977
    assert not (output / "application").exists()
    assert (output / "lag" / "lag_completion.json").is_file()

    assert main(["status", "--output", str(output)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["lag"]["state"] == "verified"
    assert status["complete"] is False
