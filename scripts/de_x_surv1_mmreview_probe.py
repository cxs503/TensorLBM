#!/usr/bin/env python3
"""Compatibility command for the published m26963 survey probe."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "development/audit/drop_entry/BB/m26963/de_x_surv1_mmreview_probe.py"

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(PROBE), *sys.argv[1:]])
