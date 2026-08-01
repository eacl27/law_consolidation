from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

HEXPATTERN = r"^[0-9a-f]+$"
HexPosition = Annotated[str, Field(pattern=HEXPATTERN)]


class RelativeHexPosition(BaseModel):
    """Position inside a hex-keyed XML cutout, not a source-document line reference."""

    model_config = ConfigDict(extra="forbid")

    before: str | None = Field(default=None, pattern=HEXPATTERN)
    after: str | None = Field(default=None, pattern=HEXPATTERN)

    @model_validator(mode="after")
    def validate_before_after(self) -> "RelativeHexPosition":
        before_set = bool(self.before)
        after_set = bool(self.after)
        if before_set and after_set:
            self.after = None
            return self
        if not before_set and not after_set:
            raise ValueError("either before or after must be set")
        return self


__all__ = ["HEXPATTERN", "HexPosition", "RelativeHexPosition"]
