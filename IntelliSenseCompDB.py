#!/usr/bin/env python3
"""Compatibility entry point for the editor compilation database."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    entry = Path(__file__).resolve().parent / "install-files" / "build-IntelliSenseCompDB.py"
    raise SystemExit(subprocess.call([sys.executable, str(entry), *sys.argv[1:]]))
