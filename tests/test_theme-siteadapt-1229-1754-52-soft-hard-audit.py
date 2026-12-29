"""Contract and adversarial tests for the soft/hard SUBOFF result auditor."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-1229-1754-52-soft-hard-audit.py"
SPEC = importlib.util.spec_from_file_location("theme52_soft_hard_audit", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def _arm(result: dict, name: str) -> dict:
    return next(a for a in result["repeats"][0]["arms"] if a["arm"] == name)


def _assert_fail(
    result: dict, needle: str | None = None, *, evidence_dir: Path | None = None
) -> dict:
    verdict = BENCH.audit_result(result, evidence_dir=evidence_dir)
    assert verdict["verdict"] == "FAIL"
    if needle is not None:
        assert any(needle in reason for reason in verdict["reasons"]), verdict["reasons"]
    return verdict


def test_valid_synthetic_bundle_passes() -> None:
    verdict = BENCH.audit_result(BENCH.make_synthetic_result())
    assert verdict["verdict"] == "PASS"
    assert verdict["soft_over_hard_cd_ratios"] == [1.94]
    assert all(check["passed"] for check in verdict["checks"])


def test_malformed_bundle_fails_closed_without_raising() -> None:
    for value in ({}, {"schema": BENCH.SCHEMA, "geometry": {"L_over_B": 8.57}}, [], None):
        verdict = BENCH.audit_result(value)
        assert verdict["verdict"] == "FAIL"
        assert verdict["reasons"]


def test_nan_tail_cv_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "soft")["analysis"]["fx_cv_tail"] = float("nan")
    _assert_fail(result, "fx_cv_tail is not finite")


def test_nan_sres_fx_mismatch_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "hard")["analysis"]["sres_vs_fx_tail_rel_diff"] = float("nan")
    _assert_fail(result, "sres_vs_fx_tail_rel_diff is not finite")


def test_duplicate_arm_cannot_mask_failed_record() -> None:
    result = BENCH.make_synthetic_result()
    failed = copy.deepcopy(_arm(result, "hard"))
    failed["returncode"] = 1
    good = copy.deepcopy(_arm(result, "hard"))
    result["repeats"][0]["arms"] = [_arm(result, "soft"), failed, good]
    _assert_fail(result, "exactly one soft and one hard")


def test_missing_arm_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    result["repeats"][0]["arms"].pop()
    _assert_fail(result, "exactly one soft and one hard")


def test_nonzero_returncode_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "soft")["returncode"] = 1
    _assert_fail(result, "returncode is not zero")


def test_timeout_flag_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "hard")["timed_out"] = True
    _assert_fail(result, "timed out")


def test_string_finite_flag_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "soft")["sres"]["finite"] = "true"
    _assert_fail(result, "not strictly finite")


def test_cd_not_reproducible_from_fx_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "soft")["analysis"]["cd_tail"] *= 1.01
    _assert_fail(result, "C_D is not reproducible")


def test_tail_row_count_mismatch_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "hard")["analysis"]["n_tail_rows"] = 5
    _assert_fail(result, "tail row count")


def test_ratio_outside_range_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    _arm(result, "soft")["analysis"]["cd_tail"] = 2.5
    # Keep the internal C_D identity valid so the ratio gate is the failing check.
    analysis = _arm(result, "soft")["analysis"]
    sres = _arm(result, "soft")["sres"]
    fx = 2.5 * 0.5 * sres["u_in"] ** 2 * math.pi * 2.0 * sres["r_over_l"] * sres["L"] ** 2
    for key in ("fx_mean_tail", "fx_min_tail", "fx_max_tail", "sres_fx_mean_tail"):
        analysis[key] = fx
    sres["fx_mean_tail"] = fx
    _assert_fail(result, "soft/hard C_D ratio")


def test_repeat_count_mismatch_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    result["config"]["repeats"] = 2
    _assert_fail(result, "repeat count")


def test_geometry_threshold_mismatch_is_rejected() -> None:
    result = BENCH.make_synthetic_result()
    result["geometry"]["soft_threshold_mismatch_cells"] = 1
    _assert_fail(result, "threshold mismatch")


def test_soft_map_must_match_production_mapping() -> None:
    result = BENCH.make_synthetic_result()
    result["geometry"]["soft_production_max_abs_diff"] = 1e-8
    _assert_fail(result, "does not match production")


def test_raw_evidence_hash_and_fx_recompute_are_bound(tmp_path: Path) -> None:
    result = BENCH.make_synthetic_result()
    for arm in result["repeats"][0]["arms"]:
        tag = f"{BENCH.OUTPUT_PREFIX}-{arm['arm']}-r1"
        fx_path = tmp_path / f"{tag}_fx.txt"
        stdout_path = tmp_path / f"{tag}_stdout.txt"
        stderr_path = tmp_path / f"{tag}_stderr.txt"
        fx = arm["sres"]["fx_mean_tail"]
        fx_path.write_text(
            "".join(f"{step} {fx:.17g} 0 0\n" for step in range(1, 41)), encoding="utf-8"
        )
        stdout_path.write_text(
            "SRES " + json.dumps(arm["sres"], sort_keys=True) + "\n", encoding="utf-8"
        )
        stderr_path.write_text("", encoding="utf-8")
        arm["fx_file"] = fx_path.name
        arm["stdout_file"] = stdout_path.name
        arm["stderr_file"] = stderr_path.name
        arm["fx_sha256"] = BENCH._sha256(fx_path)
        arm["stdout_sha256"] = BENCH._sha256(stdout_path)
        arm["stderr_sha256"] = BENCH._sha256(stderr_path)
    verdict = BENCH.audit_result(result, evidence_dir=tmp_path)
    assert verdict["verdict"] == "PASS", verdict["reasons"]

    fx_path = tmp_path / result["repeats"][0]["arms"][0]["fx_file"]
    fx_path.write_text(
        fx_path.read_text(encoding="utf-8").replace("40 ", "40.5 ", 1), encoding="utf-8"
    )
    _assert_fail(result, "raw hash mismatch", evidence_dir=tmp_path)


def test_raw_fx_tamper_with_updated_hash_is_still_rejected(tmp_path: Path) -> None:
    result = BENCH.make_synthetic_result()
    for arm in result["repeats"][0]["arms"]:
        tag = f"{BENCH.OUTPUT_PREFIX}-{arm['arm']}-r1"
        fx_path = tmp_path / f"{tag}_fx.txt"
        stdout_path = tmp_path / f"{tag}_stdout.txt"
        stderr_path = tmp_path / f"{tag}_stderr.txt"
        fx = arm["sres"]["fx_mean_tail"]
        fx_path.write_text(
            "".join(f"{step} {fx:.17g} 0 0\n" for step in range(1, 41)), encoding="utf-8"
        )
        stdout_path.write_text(
            "SRES " + json.dumps(arm["sres"], sort_keys=True) + "\n", encoding="utf-8"
        )
        stderr_path.write_text("", encoding="utf-8")
        arm["fx_file"] = fx_path.name
        arm["stdout_file"] = stdout_path.name
        arm["stderr_file"] = stderr_path.name
        arm["fx_sha256"] = BENCH._sha256(fx_path)
        arm["stdout_sha256"] = BENCH._sha256(stdout_path)
        arm["stderr_sha256"] = BENCH._sha256(stderr_path)
    assert BENCH.audit_result(result, evidence_dir=tmp_path)["verdict"] == "PASS"

    fx_path = tmp_path / _arm(result, "soft")["fx_file"]
    rows = fx_path.read_text(encoding="utf-8").splitlines()
    step, value, fy, fz = rows[-1].split()
    rows[-1] = f"{step} {float(value) * 2:.17g} {fy} {fz}"
    fx_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _arm(result, "soft")["fx_sha256"] = BENCH._sha256(fx_path)
    _assert_fail(result, "raw fx does not reproduce", evidence_dir=tmp_path)


def test_predeclared_mutation_audit_rejects_twelve_of_twelve() -> None:
    report = BENCH.run_mutation_audit()
    assert report["verdict"] == "PASS"
    assert report["baseline_verdict"] == "PASS"
    assert report["rejected"] == 12
    assert report["total"] == 12
    assert report["missed"] == 0
    assert all(record["rejected"] for record in report["records"])


def test_legacy_defects_are_reproduced_three_of_three() -> None:
    report = BENCH.reproduce_legacy_defects()
    assert report["verdict"] == "PASS"
    assert report["reproduced_count"] == 3
    assert report["total_count"] == 3
    assert [d["id"] for d in report["defects"]] == [
        "nan_tail_statistics_false_pass",
        "duplicate_arm_masks_failure",
        "timeout_escapes_without_verdict",
    ]


def test_build_weights_matches_production_soft_map(tmp_path: Path) -> None:
    from tensorlbm.suboff_fast_cpu import BASE_MULTS, SuboffGrid, fluid_weight_slab

    soft_path, hard_path, stats = BENCH.build_weights(20.0, 0.5, tmp_path)
    soft = np.load(soft_path, allow_pickle=False)
    hard = np.load(hard_path, allow_pickle=False)
    production, r_over_l = fluid_weight_slab(SuboffGrid.big(20.0), BASE_MULTS, 0.5)
    assert np.array_equal(soft, production)
    assert set(np.unique(hard).tolist()) == {0.0, 1.0}
    assert stats["soft_production_max_abs_diff"] == 0.0
    assert stats["soft_threshold_mismatch_cells"] == 0
    assert stats["r_over_l"] == r_over_l
    assert stats["grid"] == [42, 42, 120]


def test_force_history_rejects_noninteger_steps(tmp_path: Path) -> None:
    path = tmp_path / "fx.txt"
    path.write_text("1 1 0 0\n2.5 1 0 0\n", encoding="utf-8")
    sres = {"L": 20.0, "u_in": 0.06, "r_over_l": 0.058343056589365005, "fx_mean_tail": 1.0}
    with pytest.raises(ValueError, match="non-integer"):
        BENCH.analyze_force_history(path, sres)


def test_cli_micro_run_writes_real_raw_evidence_and_honest_fail(tmp_path: Path) -> None:
    out = tmp_path / "evidence"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        str(SCRIPT),
        "run",
        "--out",
        str(out),
        "--L",
        "20",
        "--re",
        "1000",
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
    assert proc.returncode == 2, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    result_path = out / f"{BENCH.OUTPUT_PREFIX}-result.json"
    verdict_path = out / f"{BENCH.OUTPUT_PREFIX}-verdict.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    assert result["schema"] == BENCH.SCHEMA
    assert verdict["verdict"] == "FAIL"
    assert len(result["repeats"]) == 1
    for arm in result["repeats"][0]["arms"]:
        assert arm["returncode"] == 0
        assert arm["timed_out"] is False
        assert arm["sres"]["finite"] is True
        assert arm["analysis"]["n_rows"] == 5
        assert arm["analysis"]["sres_vs_fx_tail_rel_diff"] < 1e-5
        assert (out / arm["fx_file"]).is_file()
        assert (out / arm["stdout_file"]).is_file()
        assert (out / arm["stderr_file"]).is_file()
    assert BENCH.audit_result(result, evidence_dir=out)["verdict"] == "FAIL"
