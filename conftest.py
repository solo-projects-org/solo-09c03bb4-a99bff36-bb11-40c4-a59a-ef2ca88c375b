"""Pytest bootstrap: make the repository root importable regardless of how
pytest is invoked (``pytest`` console script vs ``python -m pytest``)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
