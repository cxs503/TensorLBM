"""Keep the published m16921 cavity stability audit command."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    driver = (
        Path(__file__).resolve().parents[1]
        / "development/audit/m16921/m16921_cavity_stability_anchor_audit.py"
    )
    run_path(str(driver), run_name="__main__")
