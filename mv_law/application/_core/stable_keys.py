from __future__ import annotations


from mv_law.consolidated.structure_view import iter_keyed_elements


def stable_key_for_element(doc, element) -> str | None:
    expected_xpath = getattr(element, "xpath", None)
    expected_type = getattr(element, "type", None)
    expected_identifier = str(getattr(element, "identifier", ""))
    for keyed in iter_keyed_elements(doc.structure):
        if getattr(keyed.element, "xpath", None) != expected_xpath:
            continue
        if getattr(keyed.element, "type", None) != expected_type:
            continue
        if str(getattr(keyed.element, "identifier", "")) != expected_identifier:
            continue
        return keyed.key
    return None


__all__ = [
    "stable_key_for_element",
]
