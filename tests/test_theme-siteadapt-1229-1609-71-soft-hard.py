"""Contract tests for the soft/hard SUBOFF comparison harness."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-1229-1609-71-soft-hard.py"
SPEC = importlib.util.spec_from_file_location("theme71_soft_hard", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def test_soft_weight_matches_production_and_hard_is_binary(tmp_path):
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

    L = 20.0
    soft_path, hard_path, stats = BENCH.build_weights(L, 0.5, tmp_path)
    soft = np.load(soft_path, allow_pickle=False)
    hard = np.load(hard_path, allow_pickle=False)
    production, r_over_l = fluid_weight_slab(SuboffGrid.big(L), BASE_MULTS, 0.5)

    assert soft.shape == hard.shape == (42, 42, 120)
    assert np.array_equal(soft, production)
    assert set(np.unique(hard).tolist()) == {0.0, 1.0}
    assert stats["soft_fractional_cells"] > 0
    assert stats["soft_threshold_mismatch_cells"] == 0
    assert stats["hard_solid_cells"] > 0
    assert stats["r_over_l"] == r_over_l
    assert math.isclose(stats["L_over_B"], 8.57, rel_tol=1e-6)
    assert 0.4 < stats["block_coefficient_voxel"] < 0.8


def test_L60_geometry_passes_preregistered_gates(tmp_path):
    _, _, stats = BENCH.build_weights(60.0, 0.5, tmp_path)
    assert 8.3 <= stats["L_over_B"] <= 8.9
    assert 0.55 <= stats["block_coefficient_voxel"] <= 0.68
    assert stats["soft_threshold_mismatch_cells"] == 0
    assert stats["grid"] == [126, 126, 360]


def test_path_redaction_removes_workspace_and_site_paths():
    text = f"{REPO}/src/a.py /home/example/site/bin/python /data/ci/env/python"
    redacted = BENCH._redact_text(text)
    assert str(REPO) not in redacted
    assert "/home/example" not in redacted
    assert "/data/ci" not in redacted
    assert redacted.count("<repo>") == 1
    assert redacted.count("<path>") == 2


def test_tail_window_matches_solver_definition(tmp_path):
    fx_path = tmp_path / "fx.txt"
    rows = ["# step fx fy fz"]
    for step in range(1, 22):
        rows.append(f"{step} {float(step)} 0 0")
    fx_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    sres = {
        "L": 60.0,
        "u_in": 0.06,
        "r_over_l": 0.058343056589365005,
        "fx_mean_tail": 20.5,
    }
    analysis = BENCH.analyze_force_history(fx_path, sres)
    assert analysis["n_tail_rows"] == 2
    assert analysis["fx_mean_tail"] == 20.5
    assert analysis["sres_vs_fx_tail_rel_diff"] == 0.0


def test_gate_uses_soft_over_hard_ratio():
    config = {
        "max_tail_cv": 0.05,
        "ratio_min": 1.80,
        "ratio_max": 2.08,
        "max_repeat_ratio_spread": 0.10,
        "geometry_L_over_B_min": 8.3,
        "geometry_L_over_B_max": 8.9,
        "geometry_Cb_min": 0.55,
        "geometry_Cb_max": 0.68,
    }
    geometry = {"L_over_B": 8.57, "block_coefficient_voxel": 0.617}

    def arm(name, cd):
        return {
            "arm": name,
            "returncode": 0,
            "sres": {"finite": True},
            "analysis": {
                "fx_cv_tail": 0.0,
                "sres_vs_fx_tail_rel_diff": 0.0,
                "cd_tail": cd,
            },
        }

    repeats = [{"repeat": 1, "arms": [arm("soft", 1.94), arm("hard", 1.0)]}]
    verdict = BENCH._gate_result(config, geometry, repeats)
    assert verdict["verdict"] == "PASS"
    assert verdict["soft_over_hard_cd_ratios"] == [1.94]

    repeats[0]["arms"][1]["analysis"]["cd_tail"] = 1.2
    verdict = BENCH._gate_result(config, geometry, repeats)
    assert verdict["verdict"] == "FAIL"
    assert any("soft/hard C_D ratio" in reason for reason in verdict["reasons"])


def test_cli_writes_raw_evidence_and_zero_hand_copy_analysis(tmp_path):
    out = tmp_path / "evidence"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--out",
        str(out),
        "--L",
        "20",
        "--steps",
        "5",
        "--warm",
        "2",
        "--log-every",
        "1",
        "--P",
        "1",
        "--threads",
        "1",
        "--pin",
        "none",
        "--repeats",
        "1",
        "--timeout",
        "120",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=180)
    # A tiny transient case is expected to fail the preregistered stationarity/ratio gate;
    # any harness or solver error is a test failure.
    assert proc.returncode == 2, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    verdict = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    assert result["schema"] == BENCH.SCHEMA
    assert verdict["verdict"] == "FAIL"
    assert len(result["repeats"]) == 1
    arms = {a["arm"]: a for a in result["repeats"][0]["arms"]}
    assert set(arms) == {"soft", "hard"}
    for arm in arms.values():
        assert arm["returncode"] == 0
        assert arm["sres"]["finite"] is True
        analysis = arm["analysis"]
        assert analysis["n_rows"] == 5
        assert analysis["sres_vs_fx_tail_rel_diff"] < 1e-5
        expected_cd = analysis["fx_mean_tail"] / (
            0.5
            * arm["sres"]["u_in"] ** 2
            * math.pi
            * 2.0
            * arm["sres"]["r_over_l"]
            * arm["sres"]["L"] ** 2
        )
        assert analysis["cd_tail"] == expected_cd
        assert (out / f"{arm['arm']}-r1_fx.txt").is_file()
        assert (out / f"{arm['arm']}-r1_stdout.txt").is_file()
    for path in out.glob("*.txt"):
        assert str(REPO) not in path.read_text(encoding="utf-8")
