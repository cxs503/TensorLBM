"""theme-adapp-1231-1730-53: localize the stale-variable defect in the merged
T09 sensitivity-ranking evidence JSON.

The merged artifact (PR #4688 / m37518) writes
``docs/evidence/ad_opt1/sensitivity_ranking_m37518.json``.  In that file the
``g_ad`` column is *identical* for all four hull parameters
(-95.50743917870153) while the ``g_scaled`` column is distinct.  This script
localizes the root cause and produces independent evidence:

* Part A (static, instant): from the committed JSON alone, show the ``g_ad``
  column is stale (4 identical rows) and that the true per-parameter gradient
  ``g_ad_true = g_scaled / theta0`` is distinct and self-consistent.
* Part B (dynamic, ~1 min CPU): re-run the Evaluator audit and re-extract the
  per-parameter ``g_ad`` the *correct* way (per param, not a stale loop
  variable), then confirm it matches ``g_ad_true``.

This script only READS the merged artifact and RE-COMPUTES; it does not modify
any existing test or source.  Output: a task_key-prefixed evidence JSON.
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

JSON_PATH = os.path.join(REPO, "docs", "evidence", "ad_opt1",
                         "sensitivity_ranking_m37518.json")
OUT_PATH = os.path.join(HERE, "theme-adapp-1231-1730-53_gad_stale_evidence.json")


def part_a_static() -> dict:
    """From the committed JSON alone: is the g_ad column stale?"""
    with open(JSON_PATH) as f:
        d = json.load(f)
    theta = d["theta0"]
    rows = d["ranking"]
    g_ad_vals = [r["g_ad"] for r in rows]
    g_scaled_vals = [r["g_scaled"] for r in rows]

    # true per-parameter gradient implied by the (correct) g_scaled column
    true_rows = []
    for r in rows:
        p = r["parameter"]
        g_ad_true = r["g_scaled"] / theta[p]
        true_rows.append({
            "parameter": p,
            "theta0": theta[p],
            "g_ad_in_json": r["g_ad"],
            "g_scaled_in_json": r["g_scaled"],
            "g_ad_true_from_scaled": g_ad_true,
            "self_consistent": abs(r["g_scaled"] - g_ad_true * theta[p]) < 1e-9 * max(1.0, abs(r["g_scaled"])),
        })

    return {
        "n_rows": len(rows),
        "g_ad_column_all_identical": len(set(g_ad_vals)) == 1,
        "g_ad_column_value": g_ad_vals[0],
        "g_scaled_column_all_identical": len(set(g_scaled_vals)) == 1,
        "n_distinct_g_ad_true": len(set(round(t["g_ad_true_from_scaled"], 9) for t in true_rows)),
        "true_rows": true_rows,
    }


def part_b_dynamic() -> dict:
    """Re-run the Evaluator audit and re-extract per-param g_ad correctly."""
    import tempfile
    from tensorlbm.suboff_shape_opt import Evaluator, HULL_PARAMS

    cfg = {
        "L": 12.0, "n_steps": 10, "re": 100.0, "u_in": 0.05, "rho0": 1.0,
        "epsilon": 0.3, "probe_start": 0, "init": "rest", "solver": "gemm",
        "form": "split", "weight_mode": "sdf", "checkpoint": False,
        "wall_method": "free-slip", "device": "cpu", "dtype": "float64",
        "mults": {}, "backward_precision": "float64",
    }
    theta = {"r_over_l": 0.15, "l_over_d_mult": 1.0,
             "nose_len_mult": 1.0, "stern_len_mult": 1.0}
    fd_groups = [{"params": HULL_PARAMS, "rel_steps": ["1e-4"]}]

    with tempfile.TemporaryDirectory() as out_dir:
        ev = Evaluator(cfg, world_size=1, out_dir=out_dir)
        result = ev(mode="audit", theta=theta, n_steps=10, grad=True,
                   fd={"groups": fd_groups})
    fd = result.get("fd", {})

    rows = []
    for p in HULL_PARAMS:
        step_key = min(fd[p].keys(), key=lambda k: float(k))
        rows.append({
            "parameter": p,
            "g_ad_reextracted": fd[p][step_key]["g_ad"],
            "g_fd_reextracted": fd[p][step_key].get("g_fd"),
            "rel_err": fd[p][step_key].get("rel_err"),
        })
    gvals = [r["g_ad_reextracted"] for r in rows]
    return {
        "n_distinct_g_ad": len(set(round(v, 9) for v in gvals)),
        "rows": rows,
    }


def main() -> int:
    out = {"task_key": "theme-adapp-1231-1730-53", "part_a_static": part_a_static()}
    try:
        out["part_b_dynamic"] = part_b_dynamic()
        out["part_b_ok"] = True
    except Exception as e:  # keep static evidence even if the run is unavailable
        out["part_b_dynamic"] = None
        out["part_b_ok"] = False
        out["part_b_error"] = f"{type(e).__name__}: {e}"

    # cross-check: dynamic g_ad should match static g_ad_true
    if out.get("part_b_ok"):
        static_true = {t["parameter"]: t["g_ad_true_from_scaled"]
                       for t in out["part_a_static"]["true_rows"]}
        agree = []
        for r in out["part_b_dynamic"]["rows"]:
            st = static_true.get(r["parameter"])
            agree.append(abs(r["g_ad_reextracted"] - st)
                         <= 1e-6 * max(1.0, abs(st)))
        out["dynamic_matches_static_true"] = all(agree)

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)

    a = out["part_a_static"]
    print("=== Part A (static, from committed JSON) ===")
    print("g_ad column all identical :", a["g_ad_column_all_identical"],
          "->", a["g_ad_column_value"])
    print("g_scaled column all identical:", a["g_scaled_column_all_identical"])
    print("distinct true g_ad (g_scaled/theta):", a["n_distinct_g_ad_true"])
    for t in a["true_rows"]:
        print(f"  {t['parameter']:<16} json_g_ad={t['g_ad_in_json']:.6e} "
              f"true_g_ad={t['g_ad_true_from_scaled']:.6e} "
              f"self_consistent={t['self_consistent']}")
    if out.get("part_b_ok"):
        b = out["part_b_dynamic"]
        print("=== Part B (dynamic, Evaluator re-extract) ===")
        print("distinct re-extracted g_ad:", b["n_distinct_g_ad"])
        for r in b["rows"]:
            print(f"  {r['parameter']:<16} g_ad={r['g_ad_reextracted']:.6e} "
                  f"g_fd={r['g_fd_reextracted']}")
        print("dynamic matches static true:", out["dynamic_matches_static_true"])
    else:
        print("Part B unavailable:", out.get("part_b_error"))
    print("evidence ->", OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
