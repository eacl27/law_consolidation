from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel


def load_model[TModel: BaseModel](
    path: Path,
    model_type: type[TModel],
) -> TModel:
    payload = path.read_text(encoding="utf-8")
    return model_type.model_validate_json(payload)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_manifest_path(manifest_path: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"manifest path must stay bundle-relative: {raw_path!r}")
    bundle_dir = manifest_path.resolve().parent
    resolved = (bundle_dir / path).resolve()
    if not resolved.is_relative_to(bundle_dir):
        raise ValueError(f"manifest path escapes bundle: {raw_path!r}")
    return resolved


__all__ = ["load_model", "resolve_manifest_path", "sha256_file"]
