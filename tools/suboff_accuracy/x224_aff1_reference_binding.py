#!/usr/bin/env python3
"""X224 — AFF-1 reference binding fix for the SUBOFF bare-hull benchmark.

Repairs the still-live defect pinned by X52/X144/X171: the LBM-SUBOFF-BENCH
driver ``solver_run.py`` built ``SuboffWallModelLesConfig`` without
``ct_reference``/``reference_source``, so every bare-hull (AFF-1) artifact
inherited the fully appended hull (AFF-8) default ``0.003667``.

Deliverables checked by this script (zero hand-copy, all numbers recomputed):

1. Independent Table 14 configuration-1 recomputation of C_T for the three
   declared anchors (A1/A3/A5) against ``benchmarks/LBM-SUBOFF-BENCH/results.json``.
2. The archived pre-fix artifacts: 4/4 bare-hull solver runs carry
   ``result.ct_reference = 0.003667`` (AFF-8).
3. Before/after driver arms: the driver source at ``HEAD`` (guard disabled to
   reproduce the pre-fix library state) and the patched driver source, both
   executed with the expensive solver call stubbed right after ``cfg.validate()``
   so the real constructor path is exercised for A1/A3/A5.
4. Config validation matrix on ``SuboffWallModelLesConfig``: AFF-8 reference
   rejected for BARE_HULL (value and derived anchor value), non-finite and
   negative references rejected, legal combinations accepted.
5. One container micro smoke (48x24x24, 3 steps, CPU) of the real runner
   confirming the artifact carries the injected AFF-1 reference and source.

Usage::

    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x224_aff1_reference_binding.py \
        --build docs/suboff_accuracy/X224_aff1_reference_binding.json
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x224_aff1_reference_binding.py \
        --check docs/suboff_accuracy/X224_aff1_reference_binding.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

DRIVER = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"
CASE = REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json"
RESULTS = REPO / "benchmarks/LBM-SUBOFF-BENCH/results.json"
REFS_LOCK = REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
SOLVER_RUNS = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"

AFF8_DEFAULT_CT = 0.003667
AFF8_DERIVED_CT = 0.0036669035696661055  # refs_lock S1 anchor 1 (V=3.05 m/s, RT=102.3 N)
ANCHOR_RUN_IDS = {"A1": "S0-A1", "A3": "S0-A3", "A5": "S0-A5"}


class _Captured(Exception):
    """Raised by the stub solver so the driver stops right after cfg.validate()."""

    def __init__(self, cfg):
        super().__init__("captured")
        self.cfg = cfg


def _independent_table14(case: dict, refs: dict) -> dict:
    """Recompute the AFF-1 reference from the Table 14 registry (path P1)."""
    from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points

    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    points = get_tow_tank_resistance_points("bare_hull")
    out = {}
    for anchor in case["anchors"]:
        speed_kn = float(anchor["speed_kn"])
        hit = [p for p in points if abs(p.speed_knots - speed_kn) < 1e-9]
        if len(hit) != 1:
            raise RuntimeError(f"anchor {anchor['id']} speed {speed_kn} not unique in Table 14")
        p = hit[0]
        v = float(p.speed_mps)
        ct = float(p.resistance_n) / (0.5 * rho * v * v * wsa)
        out[anchor["id"]] = {
            "speed_kn": speed_kn,
            "speed_mps": v,
            "resistance_n": float(p.resistance_n),
            "ct_reference": ct,
            "configuration": int(p.configuration),
            "source_citation": str(p.source_citation),
        }
    return out


def _results_json_reference() -> dict:
    """Read CT_ref_S0 per declared solver run from the published results.json."""
    data = json.loads(RESULTS.read_text())
    out = {}
    for row in data.get("solver_runs", []):
        anchor = row.get("anchor")
        if anchor in ANCHOR_RUN_IDS and str(row.get("run_id", "")).startswith("S0-A"):
            out[str(row["run_id"])] = {
                "anchor": anchor,
                "CT_ref_S0": float(row["CT_ref_S0"]),
                "CT_ref_S0_source": row.get("CT_ref_S0_source"),
            }
    return out


def _archived_artifacts() -> dict:
    """Census of result.ct_reference in the archived bare-hull solver runs."""
    out = {}
    for path in sorted(SOLVER_RUNS.glob("S0-*.json")):
        blob = json.loads(path.read_text())
        result = blob.get("result", {})
        ct_cv = result.get("Ct_cv")
        ref = result.get("ct_reference")
        err = result.get("reference_error_pct")
        out[path.name] = {
            "ct_reference": ref,
            "Ct_cv": ct_cv,
            "reference_error_pct": err,
            "recorded_reference_error_pct_reproduces": (
                None
                if (ref is None or ct_cv is None or err is None)
                else abs(abs(float(ct_cv) - float(ref)) / float(ref) * 100.0 - float(err)) <= 1e-6
            ),
        }
    return out


def _exec_driver_source(source: str, run_id: str) -> dict:
    """Execute one driver ``main()`` arm up to cfg.validate() and capture the config."""
    import tensorlbm.suboff_wallmodel_les_runner as runner_mod

    ns = {"__name__": "x224_driver_arm", "__file__": str(DRIVER)}
    exec(compile(source, str(DRIVER), "exec"), ns)

    captured: dict = {}
    original = runner_mod.run_suboff_wallmodel_les

    def _stub(cfg=None):
        captured["cfg"] = cfg
        raise _Captured(cfg)

    runner_mod.run_suboff_wallmodel_les = _stub
    argv = sys.argv
    sys.argv = [str(DRIVER), "--run-id", run_id, "--steps", "1", "--warmup", "0"]
    try:
        ns["main"]()
    except _Captured:
        pass
    finally:
        sys.argv = argv
        runner_mod.run_suboff_wallmodel_les = original
    if "cfg" not in captured:
        raise RuntimeError(f"driver arm {run_id} did not reach the runner call")
    cfg = captured["cfg"]
    return {
        "hull_type": cfg.hull_type,
        "ct_reference": float(cfg.ct_reference),
        "reference_source": cfg.reference_source,
        "steps": int(cfg.steps),
        "warmup_steps": int(cfg.warmup_steps),
    }


FIX_MARKER = "ct_reference=ct_reference"


def _prefix_driver_source() -> dict:
    """Newest driver revision in history that predates the reference fix.

    Resolving by content (not by ``HEAD``) keeps the pre-fix arm stable after
    the fix itself is committed: the newest blob without the marker line is
    the driver state that produced the archived bare-hull artifacts.
    """
    proc = subprocess.run(
        ["git", "-C", str(REPO), "log", "--format=%H", "--",
         "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"],
        capture_output=True, text=True, check=True,
    )
    for sha in proc.stdout.split():
        blob = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{sha}:benchmarks/LBM-SUBOFF-BENCH/solver_run.py"],
            capture_output=True, text=True,
        )
        if blob.returncode == 0 and blob.stdout and FIX_MARKER not in blob.stdout:
            return {"commit": sha, "source": blob.stdout}
    raise RuntimeError("no pre-fix driver revision found in git history")


def _driver_arms(table14: dict) -> dict:
    """Pre-fix arm (HEAD driver, guard disabled) and post-fix arm (current driver)."""
    import tensorlbm.suboff_wallmodel_les_runner as runner_mod

    prefix = _prefix_driver_source()
    head_source = prefix["source"]
    current_source = DRIVER.read_text()
    before, after = {}, {}
    for anchor, run_id in ANCHOR_RUN_IDS.items():
        # pre-fix library state: guard inert so the pre-fix driver executes
        saved = runner_mod.FULL_HULL_REFERENCE_CT
        runner_mod.FULL_HULL_REFERENCE_CT = 1.0e9
        try:
            before[run_id] = _exec_driver_source(head_source, run_id)
        finally:
            runner_mod.FULL_HULL_REFERENCE_CT = saved
        after[run_id] = _exec_driver_source(current_source, run_id)
    ref_ct = float(table14["A1"]["ct_reference"])
    # run-id -> anchor mapping for relative-difference bookkeeping
    anchor_of = {v: k for k, v in ANCHOR_RUN_IDS.items()}
    for arms in (before, after):
        for run_id, rec in arms.items():
            a = anchor_of[run_id]
            ct = rec["ct_reference"]
            rec["anchor"] = a
            rec["independent_table14_ct"] = table14[a]["ct_reference"]
            rec["rel_diff_vs_table14"] = abs(ct - table14[a]["ct_reference"]) / table14[a]["ct_reference"]
            rec["bias_pct_vs_table14"] = 100.0 * (ct - table14[a]["ct_reference"]) / table14[a]["ct_reference"]
    return {
        "before": before,
        "after": after,
        "prefix_driver_commit": prefix["commit"],
        "primary_ref_ct_table14": ref_ct,
    }


def _validation_matrix() -> dict:
    """Config-level fail-closed matrix on the main wall-model runner config."""
    from tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig

    base = dict(
        nx=32, ny=16, nz=16, hull_length=8.0, reynolds=1.1647e7,
        resolved_reynolds=1200.0, lattice_speed=0.06, steps=4, warmup_steps=2,
        report_interval=1, wall_diagnostic_interval=1, checkpoint_interval=0,
        device="cpu",
    )

    def attempt(**kw):
        try:
            cfg = SuboffWallModelLesConfig(**{**base, **kw})
            cfg.validate()
            return {"accepted": True, "ct_reference": float(cfg.ct_reference)}
        except ValueError as exc:
            return {"accepted": False, "error": str(exc)[:160]}

    cases = {
        "bare_default_aff8_value": dict(hull_type="BARE_HULL", mesh_source="suboff"),
        "bare_aff8_derived_value": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=AFF8_DERIVED_CT
        ),
        "bare_aff1_a1": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=0.0031420662705313055
        ),
        "bare_aff1_a3": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=0.0029919732879286941
        ),
        "bare_aff1_a5": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=0.0028392778547846219
        ),
        "bare_reference_disabled_zero": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=0.0,
            reference_source="none (diagnostic)",
        ),
        "bare_nan_reference": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=float("nan")
        ),
        "bare_inf_reference": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=float("inf")
        ),
        "bare_negative_reference": dict(
            hull_type="BARE_HULL", mesh_source="suboff", ct_reference=-0.003142
        ),
        "full_default_aff8_accepted": dict(hull_type="FULL", mesh_source="hybrid"),
        "full_with_sail_default_accepted": dict(hull_type="WITH_SAIL", mesh_source="hybrid"),
    }
    results = {name: attempt(**kw) for name, kw in cases.items()}
    expected = {
        "bare_default_aff8_value": False,
        "bare_aff8_derived_value": False,
        "bare_aff1_a1": True,
        "bare_aff1_a3": True,
        "bare_aff1_a5": True,
        "bare_reference_disabled_zero": True,
        "bare_nan_reference": False,
        "bare_inf_reference": False,
        "bare_negative_reference": False,
        "full_default_aff8_accepted": True,
        "full_with_sail_default_accepted": True,
    }
    for name, rec in results.items():
        rec["expected_accepted"] = expected[name]
        rec["matches_expected"] = rec["accepted"] is expected[name]
    return {
        "cases": results,
        "n_cases": len(results),
        "n_matches_expected": sum(1 for r in results.values() if r["matches_expected"]),
    }


def _micro_smoke(ct_reference: float, reference_source: str) -> dict:
    """Container micro smoke: real runner on a 48x24x24 CPU grid, 3 steps."""
    import torch

    torch.set_num_threads(1)
    from tensorlbm.suboff_wallmodel_les_runner import (
        SuboffWallModelLesConfig,
        run_suboff_wallmodel_les,
    )

    cfg = SuboffWallModelLesConfig(
        nx=48, ny=24, nz=24, hull_length=16.0, hull_type="BARE_HULL", mesh_source="suboff",
        reynolds=1.1647e7, resolved_reynolds=1200.0, lattice_speed=0.06, ramp_steps=0,
        wall_law="log", wall_mode="stationary", smagorinsky_cs=0.05, positivity_limiter=True,
        sponge_width=4, sponge_strength=0.2, cv_margin=2, steps=3, warmup_steps=1,
        report_interval=1, wall_diagnostic_interval=1, checkpoint_interval=0,
        ct_reference=ct_reference, reference_source=reference_source, device="cpu",
    )
    t0 = time.time()
    artifact = run_suboff_wallmodel_les(cfg)
    wall_s = time.time() - t0
    return {
        "shape_zyx": artifact["configuration"]["shape_zyx"],
        "steps": cfg.steps,
        "wall_s": wall_s,
        "ct_reference": artifact["result"]["ct_reference"],
        "reference_source": artifact["configuration"]["reference_source"],
        "reference_error_pct": artifact["result"]["reference_error_pct"],
        "n_series_samples": len(artifact.get("ct_time_series", [])),
        "ct_reference_matches_injected": artifact["result"]["ct_reference"] == ct_reference,
        "reference_source_matches_injected": (
            artifact["configuration"]["reference_source"] == reference_source
        ),
    }


def build() -> dict:
    case = json.loads(CASE.read_text())
    refs = json.loads(REFS_LOCK.read_text())
    table14 = _independent_table14(case, refs)
    results_ref = _results_json_reference()
    artifacts = _archived_artifacts()
    arms = _driver_arms(table14)
    matrix = _validation_matrix()

    smoke_source = arms["after"]["S0-A1"]["reference_source"]
    smoke = _micro_smoke(arms["after"]["S0-A1"]["ct_reference"], smoke_source)

    # independent cross-check: Table 14 vs results.json CT_ref_S0
    cross = {}
    for anchor, run_id in ANCHOR_RUN_IDS.items():
        if run_id in results_ref:
            ct_res = results_ref[run_id]["CT_ref_S0"]
            ct_ind = table14[anchor]["ct_reference"]
            cross[run_id] = {
                "results_json_CT_ref_S0": ct_res,
                "independent_table14_ct": ct_ind,
                "rel_diff": abs(ct_res - ct_ind) / ct_ind,
            }

    before_ok = all(
        rec["ct_reference"] == AFF8_DEFAULT_CT for rec in arms["before"].values()
    )
    after_ok = all(
        rec["rel_diff_vs_table14"] <= 1e-15 for rec in arms["after"].values()
    )
    archived_aff8 = sum(
        1 for rec in artifacts.values() if rec["ct_reference"] == AFF8_DEFAULT_CT
    )
    a1_bias = arms["after"]["S0-A1"]["bias_pct_vs_table14"]
    summary = {
        "anchor_count": len(ANCHOR_RUN_IDS),
        "before_all_aff8_default": before_ok,
        "after_all_exact_table14_1e15": after_ok,
        "before_aff8_bias_pct": {
            rid: round(100.0 * (rec["ct_reference"] / rec["independent_table14_ct"] - 1.0), 6)
            for rid, rec in arms["before"].items()
        },
        "archived_runs_total": len(artifacts),
        "archived_runs_aff8_default": archived_aff8,
        "validation_matrix_matches": matrix["n_matches_expected"],
        "validation_matrix_total": matrix["n_cases"],
        "micro_smoke_ok": bool(smoke["ct_reference_matches_injected"]
                               and smoke["reference_source_matches_injected"]),
        "results_json_crosscheck_max_rel_diff": (
            max(v["rel_diff"] for v in cross.values()) if cross else None
        ),
        "aff1_a1_reference_ct": arms["after"]["S0-A1"]["ct_reference"],
        "aff8_default_bias_pct_at_a1": round(a1_bias, 6),
    }
    return {
        "lane": "X224",
        "schema": "tensorlbm.suboff_accuracy.x224-aff1-reference-binding/v1",
        "reference_normalization": (
            "C_T = RT_N / (0.5 * rho * V_mps^2 * WSA_m2); "
            "rho and WSA read from refs_lock, V and RT from Table 14 configuration 1"
        ),
        "table14_configuration1": table14,
        "results_json_reference": results_ref,
        "table14_vs_results_json": cross,
        "archived_solver_runs": artifacts,
        "driver_arms": arms,
        "validation_matrix": matrix,
        "micro_smoke": smoke,
        "summary": summary,
    }


def check(evidence_path: pathlib.Path) -> int:
    saved = json.loads(evidence_path.read_text())
    fresh = build()
    problems = []
    if saved.get("summary") != fresh["summary"]:
        problems.append("summary differs from fresh recomputation")
    for key in ("table14_configuration1", "table14_vs_results_json",
                "archived_solver_runs", "driver_arms", "validation_matrix"):
        if saved.get(key) != fresh[key]:
            problems.append(f"{key} differs from fresh recomputation")
    smoke_keys = ("ct_reference", "reference_source", "reference_error_pct",
                  "ct_reference_matches_injected", "reference_source_matches_injected",
                  "n_series_samples", "shape_zyx", "steps")
    for k in smoke_keys:
        if saved["micro_smoke"].get(k) != fresh["micro_smoke"].get(k):
            problems.append(f"micro_smoke.{k} differs from fresh recomputation")
    s = fresh["summary"]
    ok = (
        s["before_all_aff8_default"] is True
        and s["after_all_exact_table14_1e15"] is True
        and s["validation_matrix_matches"] == s["validation_matrix_total"]
        and s["micro_smoke_ok"] is True
        and s["archived_runs_aff8_default"] == s["archived_runs_total"] == 4
        and not problems
    )
    print(json.dumps({
        "ok": ok,
        "reproduced": not problems,
        "problems": problems,
        "summary": s,
    }, sort_keys=True, default=str))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None)
    ap.add_argument("--check", default=None)
    args = ap.parse_args()
    if args.check:
        return check(pathlib.Path(args.check))
    evidence = build()
    text = json.dumps(evidence, sort_keys=True, indent=2, default=str)
    if args.build:
        pathlib.Path(args.build).write_text(text + "\n", encoding="utf-8")
        print(json.dumps(evidence["summary"], sort_keys=True, default=str))
    else:
        print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
