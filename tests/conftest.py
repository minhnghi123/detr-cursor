"""tests/conftest.py — Shared test fixtures."""

import sys
from pathlib import Path

# Ensure src/vsl is importable in tests
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
