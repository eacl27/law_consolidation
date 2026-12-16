#!/usr/bin/env python3
r"""Fetch and pin the QuantLaw archive files that the timing analysis uses.

The only step that needs the network; the pinned copies are committed under
analysis/timing/inputs/quantlaw. The crawl log holds every check of the archive.

Command line (run once; the script never overwrites a pinned file):
    python3 analysis/timing/fetch_inputs.py --out-dir analysis/timing/inputs/quantlaw

Inputs (network, the only requests this analysis makes; REPO is
https://raw.githubusercontent.com/QuantLaw/gesetze-im-internet):
    REPO/data/data/log.md          crawl log
    REPO/data/data/not_found.txt   statute files a crawl did not find
    README and LICENSE files of the repository QuantLaw/gesetze-im-internet (default
    branch and branch "data")

Outputs (in --out-dir):
    log.md, not_found.txt, README_<ref>.md, LICENSE_<ref>[...]   byte-exact copies
    FETCH_MANIFEST.json   per file: url, HTTP status, sha256, size in bytes, fetch time
                          (UTC), ETag and Last-Modified headers; per failed request:
                          url and error

The crawl log grows by one line per day, so every later step reads the pinned copy and
never the network. A file that already exists in --out-dir is not requested again.
Standard library only. No project or user information is sent (default urllib user
agent).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = "https://raw.githubusercontent.com/QuantLaw/gesetze-im-internet"

# (local name, url, required)
TARGETS = [
    ("log.md", f"{REPO}/data/data/log.md", True),
    ("not_found.txt", f"{REPO}/data/data/not_found.txt", True),
    ("README_default-branch.md", f"{REPO}/HEAD/README.md", False),
    ("LICENSE_default-branch", f"{REPO}/HEAD/LICENSE", False),
    ("LICENSE_default-branch.md", f"{REPO}/HEAD/LICENSE.md", False),
    ("LICENSE_default-branch.txt", f"{REPO}/HEAD/LICENSE.txt", False),
    ("README_data-branch.md", f"{REPO}/data/README.md", False),
    ("LICENSE_data-branch", f"{REPO}/data/LICENSE", False),
    ("LICENSE_data-branch.md", f"{REPO}/data/LICENSE.md", False),
    ("LICENSE_data-branch.txt", f"{REPO}/data/LICENSE.txt", False),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "inputs" / "quantlaw"),
        help="directory for the pinned copies and FETCH_MANIFEST.json",
    )
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "FETCH_MANIFEST.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"files": {}, "failed": {}}
    )
    failed_required = False
    for name, url, required in TARGETS:
        target = out / name
        if target.exists():
            print(f"kept (already pinned): {target}")
            continue
        if name in manifest.get("failed", {}):
            print(f"not requested again (recorded failure): {url}")
            continue
        started = dt.datetime.now(dt.timezone.utc)  # noqa: UP017 (runs under /usr/bin/python3 3.10)
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
                status = resp.status
                headers = {k.lower(): v for k, v in resp.headers.items()}
        except urllib.error.HTTPError as exc:
            manifest["failed"][name] = {
                "url": url,
                "error": f"HTTP {exc.code}",
                "requested_at_utc": started.isoformat(timespec="seconds"),
            }
            print(f"not available: {url} (HTTP {exc.code})")
            failed_required = failed_required or required
            continue
        except Exception as exc:  # network error: record and go on, do not retry
            manifest["failed"][name] = {
                "url": url,
                "error": repr(exc),
                "requested_at_utc": started.isoformat(timespec="seconds"),
            }
            print(f"failed: {url} ({exc!r})")
            failed_required = failed_required or required
            continue
        target.write_bytes(data)
        manifest["files"][name] = {
            "url": url,
            "http_status": status,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "fetched_at_utc": started.isoformat(timespec="seconds"),
            "etag": headers.get("etag"),
            "last_modified": headers.get("last-modified"),
            "source_date_header": headers.get("date"),
        }
        print(
            f"pinned: {target} ({len(data)} bytes, sha256 "
            f"{manifest['files'][name]['sha256']})"
        )
    manifest_path.write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"manifest: {manifest_path}")
    return 1 if failed_required else 0


if __name__ == "__main__":
    sys.exit(main())
