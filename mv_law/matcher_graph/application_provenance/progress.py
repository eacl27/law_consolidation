from __future__ import annotations

from typing import Any


def progress(iterable, *, enabled: bool, **kwargs):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm
    except Exception:
        return iterable
    return tqdm(iterable, **kwargs)


def progress_set_postfix(progress_obj, **kwargs: Any) -> None:
    set_postfix = getattr(progress_obj, "set_postfix", None)
    if callable(set_postfix):
        set_postfix(kwargs)


__all__ = ["progress", "progress_set_postfix"]
