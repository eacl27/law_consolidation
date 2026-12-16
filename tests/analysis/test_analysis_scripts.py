"""Static checks of the analysis scripts: they compile and say what they are for.

The scripts run as files under Python 3.10 or later and are compiled here under the
test interpreter. The shell scripts of experiments/ must parse. Nothing is executed and
no input is read.
"""

from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(
    p for p in (ROOT / "analysis").rglob("*.py") if "__pycache__" not in p.parts
)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_script_compiles_and_has_a_docstring(path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    compile(tree, str(path), "exec")
    docstring = ast.get_docstring(tree)
    assert docstring, f"{path.relative_to(ROOT)} has no module docstring"
    assert docstring.splitlines()[0].strip(), "the first docstring line is empty"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
@pytest.mark.parametrize(
    "script", ["experiments/serve_qwen.sh", "experiments/serve_gemma.sh"]
)
def test_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", str(ROOT / script)], check=True)
