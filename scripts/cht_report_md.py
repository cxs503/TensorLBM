#!/usr/bin/env python3
"""Keep the report command published in the CHT verification ladder."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    renderer = Path(__file__).resolve().parents[1] / "development/audit/m5759/cht_report_md.py"
    run_path(str(renderer), run_name="__main__")
