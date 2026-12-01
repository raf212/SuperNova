#!/usr/bin/env python3
"""Generate the local editor database; use --configure for a new build."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    entry = Path(__file__).resolve().parent / "install-files" / "IntelliSenseCompDB.py"
    raise SystemExit(subprocess.call([sys.executable, str(entry), *sys.argv[1:]]))
