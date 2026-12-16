"""Put the repository root first on sys.path.

``analysis.common`` is then imported from this checkout, also when an editable install
of the package points at another checkout.
"""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if sys.path[:1] != [ROOT]:
    sys.path.insert(0, ROOT)
