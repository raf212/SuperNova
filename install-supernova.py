#!/usr/bin/env python3
"""Run the SuperNova installer from a source checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "install-files"))
    from supernova_install.cli import main

    raise SystemExit(main())
