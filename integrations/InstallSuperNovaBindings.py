#!/usr/bin/env python3
"""Compatibility entry point for the native binding installer."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "install-files"))
    from supernova_install.bindings import entry_point

    raise SystemExit(entry_point())
