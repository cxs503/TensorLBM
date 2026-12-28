#!/usr/bin/env python3
"""Compatibility command for the historical P233W2-N06 campaign."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = (
    ROOT / "development/verification/p233w2_n06_curved_wall_force/run_spherical_force_campaign.py"
)

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, str(RUNNER), *sys.argv[1:]])
