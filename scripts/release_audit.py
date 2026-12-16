#!/usr/bin/env python3
"""Fail-closed checks for the anonymous reviewer release repository."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_LFS_HEADER = ("version https://git-" + "lfs.github.com/spec/v1").encode()
_SOURCE_DATA_ROOT = "data"
# Result tables of the paper: released on purpose, but only as small text tables.
_RESULT_ROOT = "results"
_RESULT_SUFFIXES = frozenset({".csv", ".md"})
# Optional file with private terms (names, accounts, hosts), one per line. It is never
# tracked; without it the audit checks credentials, addresses and paths only.
_PRIVATE_TERMS_ENV = "MV_LAW_PRIVATE_TERMS_FILE"
_CACHE_COMPONENTS = frozenset(
    {
        ".cache",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
    }
)
_OUTPUT_COMPONENTS = frozenset(
    {
        "artifact",
        "artifacts",
        "build",
        "checkpoint",
        "checkpoints",
        "dist",
        "htmlcov",
        "log",
        "logs",
        "output",
        "outputs",
        "prediction",
        "predictions",
        "responses",
        "result",
        "results",
        "run",
        "runs",
        "score",
        "lag",
        "telemetry",
        "wandb",
    }
)
_RUNTIME_OUTPUT_NAMES = frozenset(
    {
        "application_provenance_report.json",
        "completion.json",
        "lag_cases.csv",
        "lag_completion.json",
        "lag_summary.json",
        "run_contract.json",
        "run_seal.json",
        "score_completion.json",
        "score_summary.json",
        "token_usage_summary.json",
        "window_assignments.json",
    }
)
_SECRET_NAMES = frozenset(
    {
        ".env",
        ".envrc",
        ".netrc",
        "credentials",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_rsa",
        "keys",
        "keys.txt",
        "secrets",
    }
)
_SECRET_COMPONENTS = frozenset({"credentials", "keys", "secrets"})
_SECRET_PREFIXES = (".env.", "credentials.", "secrets.")
_SECRET_SUFFIXES = frozenset(
    {".jks", ".kdbx", ".key", ".keystore", ".p12", ".pem", ".pfx", ".pk8", ".ppk"}
)
_SYNTHETIC_SECRET_TESTS = frozenset(
    {
        "tests/test_deepinfra_provider.py",
        "tests/test_provider_runtime.py",
        "tests/test_provider_streaming.py",
    }
)

# Source data is intentionally exempt from identity/private infrastructure matching; it
# is still checked for credentials and LFS files. Loopback addresses are not private.
_FP8_HOST_PREFIX = "fp8-" + "remote-"
_H200_HOST_PREFIX = "h" + "200-"
_A40_HOST_PREFIX = "a" + "40-"
_PRIVATE_INFRASTRUCTURE = re.compile(
    r"(?:"
    rf"\b(?:{re.escape(_FP8_HOST_PREFIX)}[a-z0-9.-]+|"
    rf"{re.escape(_H200_HOST_PREFIX)}[a-z0-9.-]+|"
    rf"{re.escape(_A40_HOST_PREFIX)}[a-z0-9.-]+)\b"
    r"|\b10(?:\.\d{1,3}){3}\b"
    r"|\b192\.168(?:\.\d{1,3}){2}\b"
    r"|\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b"
    r"|/(?:home|srv)/(?!app(?:/|\b)|anonymous(?:/|\b)|reviewer(?:/|\b))"
    r"[A-Za-z0-9._-]+"
    r")",
    re.IGNORECASE,
)

_CREDENTIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("OpenAI-style key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b")),
    (
        "literal bearer token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}", re.IGNORECASE),
    ),
)
_QUOTED_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)"
    r"\b\s*[:=]\s*(['\"])(?P<value>[^'\"\r\n]{8,})\1",
    re.IGNORECASE,
)
_PLAIN_SECRET_ASSIGNMENT = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)"
    r"\b\s*[:=]\s*(?P<value>[^\s,;#]{8,})",
    re.IGNORECASE,
)


@dataclass(frozen=True, order=True)
class Finding:
    """One deterministic release-audit failure."""

    code: str
    path: str
    message: str

    def render(self) -> str:
        return f"[{self.code}] {self.path}: {self.message}"


@dataclass(frozen=True)
class TrackedEntry:
    mode: str
    path: str


class GitAuditError(RuntimeError):
    """Raised when Git cannot provide a required audit fact."""


def _git(
    root: Path, *args: str, allow_failure: bool = False
) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        capture_output=True,
    )
    if result.returncode and not allow_failure:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        failure = detail or str(result.returncode)
        raise GitAuditError(f"git {' '.join(args)} failed: {failure}")
    return result


def _tracked_entries(root: Path) -> list[TrackedEntry]:
    raw = _git(root, "ls-files", "--stage", "-z").stdout
    entries: list[TrackedEntry] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        decoded = record.decode("utf-8", errors="surrogateescape")
        try:
            metadata, path = decoded.split("\t", 1)
            mode = metadata.split(" ", 1)[0]
        except ValueError as exc:
            raise GitAuditError("git ls-files returned an unparseable record") from exc
        entries.append(TrackedEntry(mode=mode, path=path))
    return sorted(entries, key=lambda entry: entry.path)


def _safe_repo_path(root: Path, relative: str) -> Path | None:
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts:
        return None
    return root.joinpath(*pure.parts)


def _path_findings(entry: TrackedEntry) -> Iterable[Finding]:
    pure = PurePosixPath(entry.path)
    lowered = tuple(part.casefold() for part in pure.parts)
    basename = lowered[-1] if lowered else ""

    if any(part in _CACHE_COMPONENTS for part in lowered):
        yield Finding("tracked_cache", entry.path, "cache content must not be released")

    is_source_data = bool(lowered) and lowered[0] == _SOURCE_DATA_ROOT
    is_result_table = (
        bool(lowered)
        and lowered[0] == _RESULT_ROOT
        and pure.suffix.casefold() in _RESULT_SUFFIXES
    )
    if (
        not is_source_data
        and not is_result_table
        and any(part in _OUTPUT_COMPONENTS for part in lowered)
    ):
        yield Finding(
            "tracked_output",
            entry.path,
            "generated output/result content must not be released",
        )
    if not is_source_data and (
        basename in _RUNTIME_OUTPUT_NAMES
        or basename.endswith(".doctor.json")
        or basename.endswith(".health.json")
        or basename.endswith(".token_usage.json")
    ):
        yield Finding(
            "tracked_output",
            entry.path,
            "generated MV-Law runtime artifact must not be released",
        )

    if (
        basename in _SECRET_NAMES
        or basename.startswith(_SECRET_PREFIXES)
        or any(part in _SECRET_COMPONENTS for part in lowered[:-1])
        or PurePosixPath(basename).suffix in _SECRET_SUFFIXES
    ):
        yield Finding(
            "tracked_secret", entry.path, "secret-bearing filename is tracked"
        )


def _placeholder(value: str) -> bool:
    value = value.strip().strip("'\"")
    lowered = value.casefold()
    if not value:
        return True
    if value.startswith(("${", "$", "<")):
        return True
    if re.fullmatch(r"[A-Z][A-Z0-9_]{2,}", value):
        return True
    return any(
        marker in lowered
        for marker in (
            "changeme",
            "dummy",
            "example",
            "placeholder",
            "redacted",
            "your_",
        )
    )


def _credential_kind(
    text: str, *, check_generic: bool = True, check_plain: bool = True
) -> str | None:
    for label, pattern in _CREDENTIAL_PATTERNS:
        if pattern.search(text):
            return label
    if not check_generic:
        return None
    patterns = [_QUOTED_SECRET_ASSIGNMENT]
    if check_plain:
        patterns.append(_PLAIN_SECRET_ASSIGNMENT)
    for pattern in patterns:
        for match in pattern.finditer(text):
            if not _placeholder(match.group("value")):
                return "literal secret assignment"
    return None


def private_terms_pattern(source: Path | None) -> re.Pattern[str] | None:
    """Pattern of the private terms listed in ``source``, or None without a list."""
    if source is None:
        return None
    lines = source.read_text(encoding="utf-8").splitlines()
    terms = [re.escape(line.strip()) for line in lines if line.strip()]
    if not terms:
        return None
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)


def _content_findings(
    path: Path, entry: TrackedEntry, private_terms: re.Pattern[str] | None
) -> Iterable[Finding]:
    try:
        with path.open("rb") as handle:
            head = handle.read(8192)
            if head.startswith(_LFS_HEADER):
                yield Finding(
                    "git_lfs_pointer",
                    entry.path,
                    "Git LFS pointer found; release must contain the real file",
                )
                return
            if b"\0" in head:
                return
            chunks = [head, *iter(lambda: handle.read(1024 * 1024), b"")]
    except OSError as exc:
        yield Finding("unreadable_file", entry.path, f"cannot read tracked file: {exc}")
        return

    carry = ""
    credential_reported = False
    private_reported = False
    is_source_data = PurePosixPath(entry.path).parts[:1] == (_SOURCE_DATA_ROOT,)
    is_python = PurePosixPath(entry.path).suffix.casefold() == ".py"
    check_generic = entry.path not in _SYNTHETIC_SECRET_TESTS
    for raw in chunks:
        text = carry + raw.decode("utf-8", errors="replace")
        carry = text[-512:]

        kind = _credential_kind(
            text,
            check_generic=check_generic,
            check_plain=not is_python,
        )
        if not credential_reported and kind:
            credential_reported = True
            yield Finding(
                "credential", entry.path, f"possible {kind} in tracked content"
            )

        if not is_source_data and not private_reported:
            identity = private_terms is not None and private_terms.search(text)
            if identity or _PRIVATE_INFRASTRUCTURE.search(text):
                private_reported = True
                yield Finding(
                    "private_reference",
                    entry.path,
                    "private identity, filesystem path, host, or address is present",
                )


def audit_repository(
    root: Path,
    *,
    check_topology: bool = True,
    private_terms: re.Pattern[str] | None = None,
) -> list[Finding]:
    """Return every detected release-policy violation, sorted deterministically."""

    root = root.resolve()
    findings: list[Finding] = []
    try:
        if check_topology:
            branch_result = _git(
                root,
                "symbolic-ref",
                "--quiet",
                "--short",
                "HEAD",
                allow_failure=True,
            )
            if branch_result.returncode:
                findings.append(
                    Finding(
                        "branch",
                        ".",
                        "HEAD is detached; release branch must be main",
                    )
                )
            else:
                branch = branch_result.stdout.decode("utf-8", errors="replace").strip()
                if branch != "main":
                    findings.append(
                        Finding(
                            "branch",
                            ".",
                            f"release branch must be main, found {branch!r}",
                        )
                    )

            local_branches = (
                _git(root, "for-each-ref", "--format=%(refname:short)", "refs/heads")
                .stdout.decode("utf-8", errors="replace")
                .splitlines()
            )
            if sorted(local_branches) != ["main"]:
                findings.append(
                    Finding(
                        "branch_set",
                        ".git/refs/heads",
                        "release checkout must contain exactly one local branch "
                        f"named 'main', found {sorted(local_branches)!r}",
                    )
                )

            remotes = (
                _git(root, "remote")
                .stdout.decode("utf-8", errors="replace")
                .split()
            )
            for remote in sorted(remotes):
                findings.append(
                    Finding(
                        "remote",
                        ".git/config",
                        f"Git remote {remote!r} must be removed",
                    )
                )

        entries = _tracked_entries(root)
    except (GitAuditError, OSError) as exc:
        return [Finding("git_error", ".", str(exc))]

    for entry in entries:
        findings.extend(_path_findings(entry))
        path = _safe_repo_path(root, entry.path)
        if path is None:
            findings.append(
                Finding(
                    "unsafe_path", entry.path, "tracked path escapes the repository"
                )
            )
            continue
        if entry.mode == "120000" or path.is_symlink():
            findings.append(
                Finding(
                    "symlink",
                    entry.path,
                    "symbolic links are forbidden in the release",
                )
            )
            continue
        if not path.is_file():
            findings.append(
                Finding("missing_file", entry.path, "tracked regular file is absent")
            )
            continue
        findings.extend(_content_findings(path, entry, private_terms))

    return sorted(set(findings))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of scripts/)",
    )
    parser.add_argument(
        "--content-only",
        action="store_true",
        help="skip branch/remote topology checks (for detached CI checkouts)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    listed = os.environ.get(_PRIVATE_TERMS_ENV)
    terms = private_terms_pattern(Path(listed) if listed else None)
    findings = audit_repository(
        args.root, check_topology=not args.content_only, private_terms=terms
    )
    if findings:
        print(f"release audit failed with {len(findings)} finding(s):")
        for finding in findings:
            print(f"  {finding.render()}")
        return 1
    scope = (
        "tracked release content is safe"
        if args.content_only
        else "only main branch, no remotes, and tracked release content is safe"
    )
    print(f"release audit passed: {scope}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
