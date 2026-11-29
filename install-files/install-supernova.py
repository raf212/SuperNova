#!/usr/bin/env python3
"""The installer entry point. All build logic lives in supernova_install."""

from supernova_install.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
