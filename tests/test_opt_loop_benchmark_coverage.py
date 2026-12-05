import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks/LBM-OPTLOOP-TAU-RE"


def test_archived_inverse_case_does_not_pass_incomplete_full_gate(tmp_path):
    original = CASE / "verdict.json"
    archived = json.loads(original.read_text(encoding="utf-8"))
    out = tmp_path / "results.json"
    result = subprocess.run(
        [
            sys.executable,
            str(CASE / "run.py"),
            "--payload",
            str(ROOT / "docs/m30021/artifacts/opt_loop_tau_recovery.json"),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    verdict = json.loads(out.read_text(encoding="utf-8"))
    assert verdict["scope"] == "full"
    assert verdict["pass"] is False
    assert verdict["full_acceptance_pass"] is False
    assert verdict["gated_runs"] == archived["gated_runs"] == 12
    assert verdict["expected_gated_runs"] == 15
    assert verdict["missing_gated_pairs"] == [["analytic32", seed] for seed in range(3)]
    assert verdict["items"] == archived["items"]
    assert json.loads(original.read_text(encoding="utf-8")) == archived
