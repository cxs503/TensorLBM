#!/usr/bin/env python3
"""Compatibility entry point for the published m31820 command."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "development/verification/m31820/gen_figs.py"), run_name="__main__")
