#!/usr/bin/env python3
"""Compatibility entry point for the archived m17855 board-audit probe."""

from __future__ import annotations

import runpy
from pathlib import Path

TARGET = (
    Path(__file__).resolve().parents[1]
    / "development"
    / "audit"
    / "m17855"
    / "audit_m17855_probe.py"
)

if __name__ == "__main__":
    runpy.run_path(TARGET, run_name="__main__")
