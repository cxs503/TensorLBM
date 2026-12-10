#!/usr/bin/env python3
"""Forward the published icebow report command."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    archive = Path(__file__).resolve().parents[1] / "development/verification/icebow_report_tools"
    os.execv(sys.executable, [sys.executable, str(archive / Path(__file__).name), *sys.argv[1:]])
