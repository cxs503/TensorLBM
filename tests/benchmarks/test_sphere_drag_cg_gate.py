"""The sphere comparison must never certify an empty runner output."""

import json
import subprocess
import sys
from pathlib import Path

CASE = Path(__file__).resolve().parents[2] / "benchmarks" / "LBM-SPHERE-DRAG-CG"


def test_empty_sweep_is_incomplete_in_verdict_and_report(tmp_path):
    result = tmp_path / "results.json"
    subprocess.run(
        [sys.executable, str(CASE / "run.py"), "--Re", "", "--out", str(result)],
        check=True,
    )
    for consumer in ("make_verdict.py", "make_report.py"):
        subprocess.run([sys.executable, str(CASE / consumer), str(result)], check=True)

    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert verdict["verdict"] == "INCOMPLETE"
    assert verdict["max_abs_err_pct"] is None
    assert "`INCOMPLETE`" in (tmp_path / "REPORT.md").read_text()
