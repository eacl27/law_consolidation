from __future__ import annotations

from mv_law.consolidated.structure import LawElement


def cutout_anchor_el(el_by_hex: dict[str, LawElement], key: str | None) -> LawElement | None:
    """
    Best-effort map an LLM-provided hex key to an element in `el_by_hex`.

    - Accepts exact keys ("0", "a", "10", ...)
    - Accepts parseable hex values and clamps to nearest existing numeric key
    """
    raw = (key or "").strip().lower()
    if not raw:
        return None
    if raw in el_by_hex:
        return el_by_hex.get(raw)

    # Parse hex and clamp to nearest existing numeric key
    try:
        want = int(raw, 16)
    except Exception:
        return None

    items: list[tuple[int, LawElement]] = []
    for k, el in (el_by_hex or {}).items():
        try:
            i = int(str(k).strip().lower(), 16)
        except Exception:
            continue
        items.append((i, el))
    if not items:
        return None

    items.sort(key=lambda t: t[0])
    min_i = items[0][0]
    max_i = items[-1][0]
    want = max(min_i, min(want, max_i))

    # Find closest (by absolute distance); ties resolved to the lower index.
    best_i, best_el = min(items, key=lambda t: (abs(t[0] - want), t[0]))
    _ = best_i
    return best_el
