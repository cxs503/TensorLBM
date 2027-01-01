#!/usr/bin/env python3
"""X319 — independent adversarial audit of the merged AFF-8 default-reference fix.

Audits the fix that closed X52 finding F1 ("Bare-hull constructor inherits the
AFF-8 runner reference"): the runner dataclass default ``ct_reference=0.003667``
is the fully appended hull (AFF-8) anchor, and the merged fix (a) added a
fail-closed guard in ``SuboffWallModelLesConfig.validate()`` and (b) made the
bare-hull benchmark pass per-anchor Table 14 configuration-1 references.

Zero-solver static audit (0 solver steps, 0 remote jobs):

  Part A  Independent re-derivation of the per-anchor AFF-1 references from the
          raw in-repo transcriptions (refs_lock.json + Table 14 configuration 1),
          bypassing the production code path; cross-check against the frozen
          main anchor (Re_L = 1.1647e7, C_T_exp = 0.003142) and against the
          production derivation inputs.
  Part B  Guard probe table with predeclared mutation outcomes (M0..M7).
  Part C  Artifact scan: the four archived solver_runs artifacts carrying
          ct_reference = 0.003667 must be historical records, and no numeric
          field of the current results.json / verdict.json may equal 0.003667
          (string mentions are documentation and allowed).
  Part D  Cross-check of the re-derived references against the P1 (Table 14
          verbatim) reference recomputation stored in results.json.

Usage:  PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x319_x52fix_audit.py
Writes: docs/suboff_accuracy/X319_x52fix_audit.json
Exit:   0 if every predeclared check passes, 1 otherwise.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

REFS_LOCK = REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
CASE_JSON = REPO / "benchmarks/LBM-SUBOFF-BENCH/case.json"
RESULTS_JSON = REPO / "benchmarks/LBM-SUBOFF-BENCH/results.json"
VERDICT_JSON = REPO / "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
SOLVER_RUNS = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
OUT_JSON = REPO / "docs/suboff_accuracy/X319_x52fix_audit.json"

FROZEN_RE_L = 1.1647e7
FROZEN_CT_EXP = 0.003142
AFF8_DEFAULT = 0.003667


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def rederive_anchors() -> list[dict]:
    """Part A: independent re-derivation, raw refs only (zero hand-copy)."""
    from tensorlbm.suboff_reference_data import SUBOFF_TOW_TANK_RESISTANCE_TABLE14

    refs = _load(REFS_LOCK)
    case = _load(CASE_JSON)
    rho = float(refs["assumptions"]["rho"])
    nu = float(refs["assumptions"]["nu_Re_reporting"])
    kn_to_ms = float(refs["assumptions"]["kn_to_ms"])
    l_max = float(refs["S1_Table1_verbatim"]["Lmax_m"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    bare = {
        float(p.speed_knots): float(p.resistance_n)
        for p in SUBOFF_TOW_TANK_RESISTANCE_TABLE14
        if p.hull_type == "bare_hull"
    }
    out = []
    for anchor in case["anchors"]:
        kn = float(anchor["speed_kn"])
        rt_n = bare[kn]
        v_ms = kn * kn_to_ms
        ct = rt_n / (0.5 * rho * v_ms * v_ms * wsa)
        re_l = v_ms * l_max / nu
        out.append(
            {
                "anchor_id": anchor["id"],
                "speed_kn": kn,
                "v_ms": v_ms,
                "rt_n": rt_n,
                "ct_rederived": ct,
                "re_l_rederived": re_l,
            }
        )
    return out


def production_chain_inputs() -> list[dict]:
    """Part A cross-check: the production derivation inputs (solver_run.py)."""
    sys.path.insert(0, str(REPO / "benchmarks/LBM-SUBOFF-BENCH"))
    import solver_run  # noqa: E402

    case = _load(CASE_JSON)
    out = []
    for anchor in case["anchors"]:
        v_ms, rt_n, source = solver_run.anchor_speed_mps(case, anchor["id"])
        out.append(
            {
                "anchor_id": anchor["id"],
                "v_ms": float(v_ms),
                "rt_n": float(rt_n),
                "source": source,
            }
        )
    return out


def _base_cfg(hull_type: str, ct_reference: float) -> dict:
    return {
        "nx": 16,
        "ny": 16,
        "nz": 16,
        "hull_length": 4.356,
        "hull_type": hull_type,
        "mesh_source": "suboff" if hull_type == "BARE_HULL" else "hybrid",
        "reynolds": 1.1647e7,
        "resolved_reynolds": 1.0e5,
        "lattice_speed": 0.06,
        "wall_law": "reichardt",
        "wall_mode": "wall_model_slip",
        "smagorinsky_cs": 0.05,
        "y_plus_lower_bound": 30.0,
        "y_plus_upper_bound": 5000.0,
        "steps": 100,
        "warmup_steps": 50,
        "checkpoint_interval": 2000,
        "ct_reference": ct_reference,
    }


def probe_guard() -> list[dict]:
    """Part B: guard probe table with predeclared outcomes (prereg X319)."""
    from tensorlbm import suboff_wallmodel_les_runner as runner

    probes = [
        ("M0", "BARE_HULL", AFF8_DEFAULT, "raise",
         "exact AFF-8 default on bare hull must be rejected"),
        ("M1", "BARE_HULL", FROZEN_CT_EXP, "pass",
         "correct per-anchor AFF-1 reference must be accepted"),
        ("M2", "FULL", AFF8_DEFAULT, "pass",
         "legitimate full-hull use of the AFF-8 anchor must be accepted"),
        ("M3", "BARE_HULL", AFF8_DEFAULT * (1.0 + 0.5e-3), "raise",
         "within rel_tol=1e-3 of the AFF-8 default must be rejected"),
        ("M4", "BARE_HULL", AFF8_DEFAULT * (1.0 + 2.0e-3), "pass",
         "outside rel_tol passes (tripwire, not a whitelist) - documented gap"),
        ("M5", "BARE_HULL", 0.0, "pass",
         "zero reference is allowed by validate (documented)"),
        ("M6", "BARE_HULL", float("nan"), "raise",
         "non-finite reference must be rejected"),
        ("M7", "BARE_HULL", -1.0e-9, "raise",
         "negative reference must be rejected"),
    ]
    results = []
    for mid, hull, ct, expected, note in probes:
        cfg = runner.SuboffWallModelLesConfig(**_base_cfg(hull, ct))
        try:
            cfg.validate()
            got = "pass"
            msg = None
        except ValueError as exc:
            got = "raise"
            msg = str(exc)
        results.append(
            {
                "mutation": mid,
                "hull_type": hull,
                "ct_reference": None if math.isnan(ct) else ct,
                "expected": expected,
                "got": got,
                "match": got == expected,
                "error_message": msg,
                "note": note,
            }
        )
    return results


def scan_artifacts() -> dict:
    """Part C: archived artifacts historical + current consumers clean."""
    archived = []
    for name in ("S0-A1.json", "S0-A1-G0.json", "S0-A3.json", "S0-A5.json"):
        d = _load(SOLVER_RUNS / name)
        ct_ref = d.get("result", {}).get("ct_reference")
        archived.append(
            {
                "file": f"benchmarks/LBM-SUBOFF-BENCH/solver_runs/{name}",
                "ct_reference": ct_ref,
                "is_aff8_default": (
                    isinstance(ct_ref, (int, float))
                    and math.isclose(ct_ref, AFF8_DEFAULT, rel_tol=0.0, abs_tol=1e-15)
                ),
            }
        )

    def walk(o, path, numeric_hits, string_hits):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{path}/{k}", numeric_hits, string_hits)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}/{i}", numeric_hits, string_hits)
        elif isinstance(o, bool):
            return
        elif isinstance(o, (int, float)):
            if math.isclose(float(o), AFF8_DEFAULT, rel_tol=0.0, abs_tol=1e-15):
                numeric_hits.append(path)
        elif isinstance(o, str) and "0.003667" in o:
            string_hits.append(path)

    consumers = {}
    for label, p in (("results.json", RESULTS_JSON), ("verdict.json", VERDICT_JSON)):
        numeric_hits: list[str] = []
        string_hits: list[str] = []
        walk(_load(p), "", numeric_hits, string_hits)
        consumers[label] = {
            "numeric_fields_equal_aff8": numeric_hits,
            "string_mentions": string_hits,
        }
    return {"archived_solver_runs": archived, "current_consumers": consumers}


def crosscheck_results_p1(anchors: list[dict]) -> list[dict]:
    """Part D: re-derived references vs results.json P1 (Table 14 verbatim)."""
    results = _load(RESULTS_JSON)
    p1 = results.get("reference_recomputation", {}).get("paths", {}).get("P1", {})
    out = []
    for a in anchors:
        key = f"{a['speed_kn']:.2f}"
        pt = p1.get("points", {}).get(key, {})
        ct_p1 = pt.get("CT")
        if ct_p1 is None:
            out.append(
                {
                    "anchor_id": a["anchor_id"],
                    "ct_p1": None,
                    "rel_diff": None,
                    "match": False,
                    "note": "P1 point missing in results.json",
                }
            )
            continue
        rel = abs(a["ct_rederived"] - ct_p1) / ct_p1
        out.append(
            {
                "anchor_id": a["anchor_id"],
                "ct_rederived": a["ct_rederived"],
                "ct_p1": ct_p1,
                "rel_diff": rel,
                "match": rel < 1e-9,
            }
        )
    return out


def main() -> int:
    anchors = rederive_anchors()
    prod = production_chain_inputs()
    guard = probe_guard()
    artifacts = scan_artifacts()
    p1 = crosscheck_results_p1(anchors)

    a1 = next(a for a in anchors if a["anchor_id"] == "A1")
    # frozen 0.003142 is the 4-sig-fig rounding of the exact P1 value; tolerance = half last digit
    frozen_ct_ok = abs(a1["ct_rederived"] - FROZEN_CT_EXP) < 5e-7
    frozen_re_ok = abs(a1["re_l_rederived"] - FROZEN_RE_L) / FROZEN_RE_L < 1e-3
    prod_ok = all(
        math.isclose(a["v_ms"], p["v_ms"], rel_tol=1e-12)
        and math.isclose(a["rt_n"], p["rt_n"], rel_tol=1e-12)
        for a, p in zip(anchors, prod)
    )
    guard_ok = all(g["match"] for g in guard)
    archived_ok = all(x["is_aff8_default"] for x in artifacts["archived_solver_runs"])
    consumers_ok = all(
        len(c["numeric_fields_equal_aff8"]) == 0
        for c in artifacts["current_consumers"].values()
    )
    p1_ok = all(x["match"] for x in p1)

    evidence = {
        "schema": "suboff-accuracy-x319-x52fix-audit/v1",
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "ct_accuracy_claim": False,
            "purpose": "independent audit of the merged AFF-8 default-reference fix (X52 F1)",
        },
        "frozen_anchor": {"re_l": FROZEN_RE_L, "ct_exp": FROZEN_CT_EXP},
        "part_a_rederivation": {
            "anchors": anchors,
            "production_chain_inputs": prod,
            "frozen_ct_match": frozen_ct_ok,
            "frozen_re_match": frozen_re_ok,
            "production_inputs_match": prod_ok,
        },
        "part_b_guard_probes": guard,
        "part_c_artifacts": artifacts,
        "part_d_results_p1_crosscheck": p1,
        "checks": {
            "frozen_ct_match": frozen_ct_ok,
            "frozen_re_match": frozen_re_ok,
            "production_inputs_match": prod_ok,
            "guard_probes_all_match": guard_ok,
            "archived_artifacts_all_aff8_historical": archived_ok,
            "current_consumers_no_numeric_aff8": consumers_ok,
            "results_p1_crosscheck": p1_ok,
        },
        "verdict": "PASS"
        if all(
            [
                frozen_ct_ok,
                frozen_re_ok,
                prod_ok,
                guard_ok,
                archived_ok,
                consumers_ok,
                p1_ok,
            ]
        )
        else "FAIL",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(evidence, indent=1, allow_nan=False) + "\n", encoding="utf-8")

    print(f"verdict={evidence['verdict']}")
    for k, v in evidence["checks"].items():
        print(f"  {k}: {'ok' if v else 'MISMATCH'}")
    for g in guard:
        if not g["match"]:
            print(f"  guard {g['mutation']}: expected {g['expected']} got {g['got']}")
    return 0 if evidence["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
