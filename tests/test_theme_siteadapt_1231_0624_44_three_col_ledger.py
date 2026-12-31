"""Three-column ledger (utilization / effective_efficiency / waste) of the
single-node SUBOFF fast-path benchmark ``benchmarks/suboff_fast_cpu_node.py``.

The board's performance-claimaccounting requires every performance claim to
carry the three-column ledger (utilization / effective_efficiency / waste).
The benchmark harness previously reported only ``cpu_util`` and ``mean_cores``;
this task adds the two missing columns to the per-repeat record and the summary:

* ``utilization``          = (solver wall_s - setup_s) / solver wall_s
  -- fraction of the solver's own wall time spent on stepping (not setup);
* ``effective_efficiency`` = ``cpu_util`` (already reported) -- fraction of the
  requested core-time that was actually used by the child process tree;
* ``waste``                = 1 - effective_efficiency.

These tests re-derive the three columns from the raw per-repeat fields
(``wall_external_s``, ``cpu_total_s``, ``n_cpus_allowed``, ``sres.wall_s``,
``sres.setup_s_max``) and assert the closing identities on every successful
repeat of a tiny L=20/P=2 run, plus the presence of the columns in the summary.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"


def _run_harness(tmp_path: Path, repeats: int = 2) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "bench.json"
    cmd = [
        sys.executable,
        "-u",
        str(HARNESS),
        "--L",
        "20",
        "--P",
        "2",
        "--steps",
        "20",
        "--warm",
        "5",
        "--log-every",
        "10",
        "--repeats",
        str(repeats),
        "--node-label",
        "node-test",
        "--tag",
        "smoke",
        "--out",
        str(out),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=300)
    return proc, out


def _ok_repeats(record: dict) -> list[dict]:
    return [r for r in record.get("repeats", []) if "sres" in r and "error" not in r]


def test_three_col_ledger_columns_present(tmp_path: Path) -> None:
    """Every successful repeat carries the three columns and the summary aggregates them."""
    proc, out = _run_harness(tmp_path)
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    ok = _ok_repeats(record)
    assert len(ok) >= 1, "no successful repeat"
    for r in ok:
        for col in ("utilization", "effective_efficiency", "waste"):
            assert col in r, f"repeat {r['repeat']} missing {col}"
            assert isinstance(r[col], (int, float)), f"{col} not numeric"
    summary = record.get("summary", {})
    for col in ("utilization", "effective_efficiency", "waste"):
        assert col in summary, f"summary missing {col}"
        assert "mean" in summary[col], f"summary[{col}] missing mean"


def test_three_col_ledger_closure(tmp_path: Path) -> None:
    """waste = 1 - effective_efficiency and 0 <= eff <= 1 on every successful repeat."""
    proc, out = _run_harness(tmp_path)
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    ok = _ok_repeats(record)
    assert len(ok) >= 1
    for r in ok:
        eff = float(r["effective_efficiency"])
        waste = float(r["waste"])
        assert 0.0 <= eff <= 1.0 + 1e-9, f"eff={eff} out of [0,1]"
        assert 0.0 <= waste <= 1.0 + 1e-9, f"waste={waste} out of [0,1]"
        # closing identity within the 4-decimal rounding of the stored values
        assert abs((eff + waste) - 1.0) <= 2e-4, f"eff+waste={eff + waste} != 1"


def test_three_col_ledger_utilization_derivation(tmp_path: Path) -> None:
    """utilization is re-derived from sres.wall_s / sres.setup_s_max within rounding."""
    proc, out = _run_harness(tmp_path)
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    ok = _ok_repeats(record)
    assert len(ok) >= 1
    for r in ok:
        wall = float(r["sres"]["wall_s"])
        setup = float(r["sres"]["setup_s_max"])
        expected = (wall - setup) / wall if wall > 0 else 0.0
        got = float(r["utilization"])
        assert abs(got - expected) <= 2e-4, f"utilization {got} != derived {expected}"
        assert 0.0 <= got <= 1.0 + 1e-9, f"utilization={got} out of [0,1]"


def test_three_col_ledger_eff_is_cpu_util(tmp_path: Path) -> None:
    """effective_efficiency is exactly the already-reported cpu_util."""
    proc, out = _run_harness(tmp_path)
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    record = json.loads(out.read_text(encoding="utf-8"))
    ok = _ok_repeats(record)
    assert len(ok) >= 1
    for r in ok:
        assert float(r["effective_efficiency"]) == float(r["cpu_util"])
