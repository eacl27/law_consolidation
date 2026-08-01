from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mv_law.application._core.jinja_prompt_builder import JinjaPromptBuilder


PROMPT_DIR = Path(__file__).with_name("prompts")


@dataclass(frozen=True)
class CanonicalApplyRewriteMessages:
    system: str
    user: str


@dataclass(frozen=True)
class CanonicalApplyRewriteReflectMessages:
    system: str
    user: str


class CanonicalApplyRewritePromptRenderer:
    """Render German prompts for canonical apply/rewrite calls."""

    def __init__(self, *, prompt_dir: Path = PROMPT_DIR) -> None:
        self._prompts = JinjaPromptBuilder(prompts_dir=prompt_dir)

    def render(
        self,
        *,
        amendment_text: str,
        canonical_xml: str,
        task_hint: str | None = None,
        task_title: str | None = None,
        task_instruction: str | None = None,
        safety_instruction: str | None = None,
    ) -> CanonicalApplyRewriteMessages:
        return CanonicalApplyRewriteMessages(
            system=self._prompts.render("system_apply_rewrite.de.j2"),
            user=self._prompts.render(
                "user_apply_rewrite.de.j2",
                amendment_text=amendment_text,
                canonical_xml=canonical_xml,
                task_hint=task_hint,
                task_title=task_title,
                task_instruction=task_instruction,
                safety_instruction=safety_instruction,
            ),
        )

    def render_reflect(
        self,
        *,
        amendment_text: str,
        canonical_xml: str,
        response_json: str,
        task_hint: str | None = None,
        task_title: str | None = None,
        task_instruction: str | None = None,
        reflect_instruction: str | None = None,
        reflect_safety_instruction: str | None = None,
    ) -> CanonicalApplyRewriteReflectMessages:
        return CanonicalApplyRewriteReflectMessages(
            system=self._prompts.render("system_apply_rewrite_reflect.de.j2"),
            user=self._prompts.render(
                "user_apply_rewrite_reflect.de.j2",
                amendment_text=amendment_text,
                canonical_xml=canonical_xml,
                task_hint=task_hint,
                task_title=task_title,
                task_instruction=task_instruction,
                reflect_instruction=reflect_instruction,
                reflect_safety_instruction=reflect_safety_instruction,
                response_json=response_json,
            ),
        )


__all__ = [
    "CanonicalApplyRewriteMessages",
    "CanonicalApplyRewriteReflectMessages",
    "CanonicalApplyRewritePromptRenderer",
]
