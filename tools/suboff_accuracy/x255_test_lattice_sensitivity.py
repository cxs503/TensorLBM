#!/usr/bin/env python3
"""Tests for the X255 D3Q19-vs-D3Q27 lattice sensitivity runner and comparator.

Covers: (1) the lattice descriptors expose the correct population count and a
uniform API; (2) the comparator computes the relative D3Q27-vs-D3Q19 difference
correctly from run JSONs (zero hand-copy); (3) a tiny end-to-end runner smoke
produces a finite C_T for each lattice.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tools"))

from suboff_accuracy.x255_lattice_sensitivity import get_lattice, run_case  # noqa: E402
import suboff_accuracy.x255_compare as x255_compare  # noqa: E402


def test_lattice_descriptors() -> None:
    dev = torch.device("cpu")
    lat19 = get_lattice("d3q19", dev)
    lat27 = get_lattice("d3q27", dev)
    assert lat19["Q"] == 19
    assert lat27["Q"] == 27
    assert lat19["name"] == "D3Q19"
    assert lat27["name"] == "D3Q27"
    # uniform API: both expose eq/macro/C/OPPOSITE of matching population count
    for lat in (lat19, lat27):
        assert lat["C"].shape[0] == lat["Q"]
        assert lat["OPPOSITE"].numel() == lat["Q"]
        assert callable(lat["eq"])
        assert callable(lat["macro"])
    with pytest.raises(ValueError):
        get_lattice("d3q15", dev)


def _write_run(path: Path, lattice: str, L: float, steps: int, ct: float) -> None:
    # filename uses the lowercase lattice slug to match the runner's real output
    path = path.with_name(f"L{int(L)}_{lattice.lower()}.json")
    path.write_text(json.dumps({
        "run_id": f"synth_{lattice}_L{int(L)}",
        "parameters": {
            "lattice": lattice, "L_lat": L, "completed_steps": steps,
            "nx": int(round(6 * L)), "ny": 65, "nz": 65,
            "cells_total": int(round(6 * L)) * 65 * 65,
            "D_lat": 2.0 * (1.0 / (2.0 * 8.57)) * L,
            "tau": 0.503, "u_in_lat": 0.03464, "Re": 1000.0, "Ma": 0.06,
        },
        "result": {
            "ct_mean": ct, "ct_first_half_mean": ct, "ct_second_half_mean": ct,
            "ct_min": ct * 0.5, "ct_max": ct * 1.5, "stationary": False,
            "s_per_step": 0.1, "wall_s": float(steps) * 0.1,
        },
    }))


def test_compare_via_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_run(tmp_path / "L30_D3Q19.json", "D3Q19", 30.0, 200, 0.100)
    _write_run(tmp_path / "L30_D3Q27.json", "D3Q27", 30.0, 200, 0.105)
    _write_run(tmp_path / "L40_D3Q19.json", "D3Q19", 40.0, 80, 0.130)
    _write_run(tmp_path / "L40_D3Q27.json", "D3Q27", 40.0, 80, 0.120)
    out = tmp_path / "compare.json"
    monkeypatch.setattr(sys, "argv", [
        "x255_compare.py", "--runs-dir", str(tmp_path), "--out", str(out),
    ])
    rc = x255_compare.main()
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["n_comparisons"] == 2
    by_L = {c["L_lat"]: c for c in data["comparisons"]}
    # L=30: (0.105-0.100)/0.100 = +5%
    assert math.isclose(by_L[30.0]["rel_diff_d3q27_vs_d3q19"], 0.05, rel_tol=1e-9)
    # L=40: (0.120-0.130)/0.130 = -7.6923%
    assert math.isclose(
        by_L[40.0]["rel_diff_d3q27_vs_d3q19"], (0.120 - 0.130) / 0.130, rel_tol=1e-9
    )
    # sign flips across the two resolutions
    assert data["sign_flip_across_resolutions"] is True


def test_compare_skips_mismatched_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_run(tmp_path / "L30_D3Q19.json", "D3Q19", 30.0, 200, 0.100)
    _write_run(tmp_path / "L30_D3Q27.json", "D3Q27", 30.0, 100, 0.105)  # mismatched
    out = tmp_path / "compare.json"
    monkeypatch.setattr(sys, "argv", [
        "x255_compare.py", "--runs-dir", str(tmp_path), "--out", str(out),
    ])
    assert x255_compare.main() == 0
    data = json.loads(out.read_text())
    assert data["n_comparisons"] == 0


@pytest.mark.parametrize("lattice", ["d3q19", "d3q27"])
def test_runner_smoke_finite_ct(tmp_path: Path, lattice: str) -> None:
    """Tiny end-to-end run: finite C_T and a well-formed result block."""
    out = tmp_path / f"smoke_{lattice}.json"
    import argparse
    args = argparse.Namespace(
        lattice=lattice, L=12.0, re=1000.0, ma=0.06, steps=15,
        warmup_frac=0.25, sample_interval=3, domain_x_l=6.0, domain_y_l=2.1,
        threads=4, run_id=f"x255_smoke_{lattice}", out=str(out),
    )
    result = run_case(args)
    assert result["status"] == "ok"
    assert result["parameters"]["lattice"] == ("D3Q19" if lattice == "d3q19" else "D3Q27")
    ct = result["result"]["ct_mean"]
    assert ct is not None and math.isfinite(ct)
    assert result["result"]["n_samples"] >= 1
    # stationarity must be honestly reported (a 15-step run cannot be stationary)
    assert result["result"]["stationary"] is False
