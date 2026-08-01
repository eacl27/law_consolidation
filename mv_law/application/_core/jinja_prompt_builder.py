from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader


class JinjaPromptBuilder:
    """
    Small shared wrapper around a Jinja2 Environment rooted at a processor's prompts directory.

    Processors can build their own message shapes on top of this (some use Pydantic InputMessages,
    others render a JSON payload template).
    """

    def __init__(self, *, prompts_dir: Path):
        self._env = Environment(loader=FileSystemLoader(prompts_dir))
        # Make Jinja's `tojson` output actual Unicode characters (e.g. "ä", "§") instead of
        # ASCII-escaped `\u00e4` / `\u00a7`. This keeps prompts more readable and avoids the model
        # copying escape sequences into XML output.
        #
        # (We previously tried passing ensure_ascii to the filter directly, but that is not
        # supported by Jinja's `tojson` filter signature; policies are the intended mechanism.)
        try:
            kwargs = dict(getattr(self._env, "policies", {}).get("json.dumps_kwargs", {}) or {})
            kwargs.setdefault("ensure_ascii", False)
            self._env.policies["json.dumps_kwargs"] = kwargs
        except Exception:
            # Best-effort only; prompts still work with default behavior.
            pass

    def render(self, template_name: str, **kwargs) -> str:
        return self._env.get_template(template_name).render(**kwargs)
