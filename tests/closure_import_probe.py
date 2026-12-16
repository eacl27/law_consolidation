"""Run the real ``mv-law smoke`` entry path offline and report what it imports.

``tests/test_hash_closures.py`` starts this file in a fresh interpreter: which
package modules the application stage loads can only be observed in a process
that has imported nothing else. The script imports ``mv_law.repro.cli`` and
nothing more from the package, so every other loaded module was pulled in by
the entry path itself.

The provider is replaced at its two boundaries. Metadata requests are answered
from the configured model pin, and generation returns an empty plan for every
unit. Both fakes repeat the ones of the existing tests (``_metadata_opener`` in
``tests/test_provider_runtime.py`` and ``_EmptyPlanRunner`` in
``tests/test_reviewer_end_to_end.py``), because importing a test module would
load package modules on behalf of the test and not of the entry path. Sockets
are disabled before the package is imported, so a replacement that goes missing
fails here instead of reaching a provider.

The report lists the package files loaded at the moment the application stage
has sealed (the score stage has not started) and at the end of the pipeline.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def _refuse_network(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("the closure probe must not open a network connection")


class _JsonResponse:
    def __init__(self, payload: Any) -> None:
        self._raw = json.dumps(payload, sort_keys=True).encode("utf-8")

    def __enter__(self) -> _JsonResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._raw


class _EmptyPlanRunner:
    """Answer every planning request with an empty plan."""

    def __init__(self) -> None:
        self.calls = 0

    async def run_structured_messages(self, **kwargs: Any) -> Any:
        self.calls += 1
        return kwargs["output_type"](ops=[])


def _loaded_package_files(package_root: Path) -> list[str]:
    loaded: set[str] = set()
    for name, module in list(sys.modules.items()):
        if name != "mv_law" and not name.startswith("mv_law."):
            continue
        source = getattr(module, "__file__", None)
        if source:
            loaded.add(Path(source).resolve().relative_to(package_root).as_posix())
    return sorted(loaded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    socket.socket.connect = _refuse_network  # type: ignore[method-assign]
    socket.create_connection = _refuse_network  # type: ignore[assignment]
    socket.getaddrinfo = _refuse_network  # type: ignore[assignment]

    import mv_law.repro.cli as cli

    package_root = Path(cli.__file__).resolve().parents[1]
    resolved = cli._load_and_validate_config(args.config)

    # Public metadata exactly as the configured pin expects it.
    answers: dict[str, dict[str, Any]] = {}
    for route in resolved.config.models:
        spec = cli.load_deepinfra_runtime_profile(
            profiles_path=resolved.provider_profiles,
            profile_name=route.profile,
        ).deepinfra_model_spec
        assert spec is not None
        answers[urllib.parse.quote(spec.model, safe="")] = {
            "": {
                "model_name": spec.model,
                "version": spec.version,
                "max_tokens": spec.context_window,
                "max_output_tokens": spec.max_output_tokens,
                "quantization": spec.quantization,
                "deprecated": None,
                "replaced_by": None,
                "tags": list(spec.required_tags),
            },
            "versions": [{"model_name": spec.model, "version": spec.version}],
            "schema/openai-chat-completions": {
                "fields_in": [
                    {"name": name} for name in spec.required_openai_input_fields
                ]
            },
        }

    def offline_urlopen(request: Any, *, timeout: float) -> _JsonResponse:
        del timeout
        _base, _separator, tail = request.full_url.partition("/models/")
        model, _separator, endpoint = tail.partition("/")
        return _JsonResponse(answers[model][endpoint])

    urllib.request.urlopen = offline_urlopen  # type: ignore[assignment]

    runner = _EmptyPlanRunner()
    cli.build_deepinfra_runner = lambda **_kwargs: runner  # type: ignore[assignment]

    # ``_run_pipeline`` enters the score stage right after the application
    # stage returns, so this is the first moment after the seal.
    at_seal: dict[str, Any] = {}
    run_score = cli._run_score

    def run_score_after_snapshot(**kwargs: Any) -> dict[str, Any]:
        at_seal["sealed"] = (args.output / "application" / "run_seal.json").is_file()
        at_seal["loaded"] = _loaded_package_files(package_root)
        return run_score(**kwargs)

    cli._run_score = run_score_after_snapshot

    exit_code = cli.main(
        ["smoke", "--config", str(args.config), "--output", str(args.output)]
    )
    report = {
        "exit_code": exit_code,
        "provider_calls": runner.calls,
        "sealed_at_snapshot": at_seal.get("sealed", False),
        "loaded_at_seal": at_seal.get("loaded", []),
        "loaded_at_exit": _loaded_package_files(package_root),
    }
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if exit_code == 0 and at_seal else 1


if __name__ == "__main__":
    raise SystemExit(main())
