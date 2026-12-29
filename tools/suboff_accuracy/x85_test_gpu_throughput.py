"""Tests for the X85 single-GPU SUBOFF throughput ledger tool."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[2]
for _p in (str(REPO / "src"), str(REPO / "examples"), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import x85_gpu_throughput as x85  # noqa: E402


def test_grid_for_L():
    assert x85.grid_for_L(120) == (240, 90, 90)
    assert x85.grid_for_L(240) == (480, 180, 180)
    # aspect: nx = 2L, ny = nz = 0.75L
    nx, ny, nz = x85.grid_for_L(200)
    assert nx == 400
    assert ny == nz == 150


def test_ledger_keys_present():
    for key in ("lane", "run_id", "hull_cells_L", "cells_total", "Re", "Ma",
                "collision", "wall_treatment", "steps", "flow_through", "C_T",
                "C_T_ref", "rel_err", "stationary", "batch", "hardware",
                "procs", "s_per_step", "wall_s", "job_id", "prereg_before_run",
                "date", "note"):
        assert key in x85.LEDGER_KEYS, f"ledger key {key} missing"


def test_smoke_cpu(tmp_path):
    """Tiny CPU smoke: L=10, 5 steps — the record must be finite and well-formed."""
    out = tmp_path / "x85_smoke.json"
    rec = x85.measure_one(
        L=10, steps=5, warmup=2, device="cpu", lattice="d3q19",
        re=1000.0, u_in=0.06, out_path=tmp_path / "x85_L10_solver.json",
    )
    assert rec["L"] == 10
    assert rec["nx"] == 20 and rec["ny"] == rec["nz"] == 8
    assert rec["cells_total"] == 20 * 8 * 8
    assert rec["s_per_step"] > 0
    assert rec["wall_s"] > 0
    assert rec["finite"] is True
    assert rec["flow_through"] == pytest.approx(20 / 0.06)
    # the note must state this is a throughput diagnostic, not a C_T claim
    assert "throughput diagnostic" in rec["note"]
    # the solver's own JSON must exist
    assert (tmp_path / "x85_L10_solver.json").exists()
    solver = json.loads((tmp_path / "x85_L10_solver.json").read_text())
    assert "ms_per_step" in solver and "Ct_total" in solver


def test_main_writes_ledger(tmp_path):
    """main() must write a ledger JSON with the runs array."""
    out = tmp_path / "x85_ledger.json"
    rc = x85.main([
        "--L", "10", "--steps", "5", "--warmup", "2",
        "--device", "cpu", "--out", str(out),
    ])
    assert rc == 0
    doc = json.loads(out.read_text())
    assert doc["schema"] == "suboff-accuracy/x85-gpu-throughput/v1"
    assert len(doc["runs"]) == 1
    assert doc["runs"][0]["L"] == 10
    assert doc["prereg_before_run"] is True
