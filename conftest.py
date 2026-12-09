"""Pytest bootstrap for the src-layout package.

The project is a zero-dependency src-layout library and is normally exercised with
``PYTHONPATH=src`` (see Makefile / RUNNING.md).  This conftest keeps ``pytest`` working
when invoked directly from the repository root without that environment variable.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
