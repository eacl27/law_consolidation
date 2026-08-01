from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CanonicalMutationResult:
    op_id: str
    status: str
    transaction_type: str
    changed_keys: list[str] = field(default_factory=list)
    target_key: str | None = None
    errors: list[dict[str, object]] = field(default_factory=list)
