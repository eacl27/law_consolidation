from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.release_audit import audit_repository


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def _repo(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    root = tmp_path / "release"
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "Anonymous")
    _git(root, "config", "user.email", "anonymous@example.invalid")
    initial_files = files or {"README.md": "Anonymous reviewer release\n"}
    for relative, content in initial_files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "Initial reviewer release")
    return root


def _codes(root: Path) -> set[str]:
    return {finding.code for finding in audit_repository(root)}


def test_permits_anonymous_author_and_source_data(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "AUTHORS.md": "Anonymous <anonymous@example.invalid>\n",
            "data/results/source.json": '{"kind":"curated source data"}\n',
        },
    )

    assert audit_repository(root) == []


def test_rejects_non_main_branch(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _git(root, "checkout", "-b", "experiment")

    assert "branch" in _codes(root)


def test_rejects_additional_local_branch(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _git(root, "branch", "experiment")

    assert "branch_set" in _codes(root)


def test_rejects_any_remote(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _git(root, "remote", "add", "origin", "https://example.invalid/reviewer.git")

    assert "remote" in _codes(root)


def test_content_only_mode_does_not_mask_content_findings(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"copied/application/run_seal.json": "{}\n"})
    _git(root, "remote", "add", "origin", "https://example.invalid/reviewer.git")

    findings = audit_repository(root, check_topology=False)

    assert {finding.code for finding in findings} == {"tracked_output"}


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("results/score.json", "tracked_output"),
        ("publication/score/score_summary.json", "tracked_output"),
        ("publication/lag/lag_cases.csv", "tracked_output"),
        ("publication/application/run_seal.json", "tracked_output"),
        ("publication/application/windows/x/completion.json", "tracked_output"),
        ("publication/telemetry/qwen.jsonl", "tracked_output"),
        (".pytest_cache/state", "tracked_cache"),
        (".env", "tracked_secret"),
        ("keys/reviewer.pem", "tracked_secret"),
    ],
)
def test_rejects_forbidden_tracked_paths(
    tmp_path: Path, relative: str, expected: str
) -> None:
    root = _repo(tmp_path, {relative: "tracked\n"})

    assert expected in _codes(root)


def test_rejects_private_identity_and_server_references(tmp_path: Path) -> None:
    private_name = "pri" + "oma"
    private_address = "192" + ".168.7.4"
    root = _repo(
        tmp_path,
        {"notes.txt": f"owner={private_name}\nendpoint=http://{private_address}:8000\n"},
    )

    assert "private_reference" in _codes(root)


def test_rejects_git_lfs_pointer(tmp_path: Path) -> None:
    header = "version https://git-" + "lfs.github.com/spec/v1"
    root = _repo(
        tmp_path,
        {"data.bin": f"{header}\noid sha256:{'a' * 64}\nsize 3\n"},
    )

    assert "git_lfs_pointer" in _codes(root)


def test_rejects_symlinks(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"target.txt": "target\n"})
    (root / "link.txt").symlink_to("target.txt")
    _git(root, "add", "link.txt")

    assert "symlink" in _codes(root)


@pytest.mark.parametrize(
    "content",
    [
        "OPENAI_API_KEY='" + "sk-" + "a" * 32 + "'\n",
        "AWS_ACCESS_KEY_ID=" + "AKIA" + "A" * 16 + "\n",
        "pass" + "word: " + "correct-horse-battery-staple\n",
        "-----BEGIN " + "PRIVATE KEY-----\nsecret\n",
    ],
)
def test_rejects_common_credential_patterns(tmp_path: Path, content: str) -> None:
    root = _repo(tmp_path, {"settings.txt": content})

    assert "credential" in _codes(root)


def test_allows_environment_variable_placeholders(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "config.yaml": (
                "api_key_env: DEEPINFRA_TOKEN\n"
                + "api_"
                + "key: ${DEEPINFRA_TOKEN}\n"
                + "pass"
                + "word: CHANGE_ME\n"
            )
        },
    )

    assert audit_repository(root) == []


def test_synthetic_secret_test_allowlist_still_rejects_recognizable_keys(
    tmp_path: Path,
) -> None:
    root = _repo(
        tmp_path,
        {
            "tests/test_deepinfra_provider.py": (
                "value = '" + "sk-" + "a" * 32 + "'\n"
            )
        },
    )

    assert "credential" in _codes(root)
