"""Independent audit of the L=120 SUBOFF shape-optimisation evidence ``mean_cd`` definition.

Task: theme-adapp-1231-2357-79 (AD_APP, verification debt).

The merged evidence ``docs/evidence/ad_opt120/eval_L120.json`` (m35922) reports a
``mean_cd`` of 0.3099 (baseline) / 0.3089 (optimised) and an ``improvement_rel`` of
+0.31% (031% drag decrease).  This audit independently recomputes the same quantity
from the raw force histories and shows that the reported ``mean_cd`` is the **mean of
every sampled step** (including the 300 -> 0.8 early transient), while the **converged**
drag coefficient (last flow-through, steps 2001-4000) is ~0.1009 / ~0.1015 -- i.e. the
optimised shape *increases* the converged drag by ~0.62%.

The audit is deliberately solver-agnostic: it consumes only the JSON records written by
``tools/opt120_collect.py`` and recomputes every number from the ``fx`` histories.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RHO0 = 1.0
U_IN = 0.06
FLOW_THROUGH = 2000  # the predeclared flow-through window of the fast-path runs


def _q() -> float:
    return 0.5 * RHO0 * U_IN * U_IN


def _load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fx_hist(rec: dict) -> list[tuple[int, float]]:
    """(step, fx) pairs from a part record, sorted by step."""
    rows = [(int(r["step"]), float(r["fx"])) for r in rec["fx"]]
    rows.sort(key=lambda r: r[0])
    return rows


def mean_cd_all_steps(rec: dict) -> float:
    """The reported definition: mean of every sampled step / (q * S_ref)."""
    hist = _fx_hist(rec)
    s_ref = float(rec["cd"]["s_ref"])
    return statistics.fmean(v for _, v in hist) / (_q() * s_ref)


def mean_cd_last_flow_through(rec: dict) -> float:
    """The converged definition: mean of the last flow-through window / (q * S_ref).

    The fast-path runs log every 20 steps up to ``steps``; the last flow-through is the
    window ``(steps - FLOW_THROUGH, steps]``.  This is the same window the
    ``suboff_shape_opt.summarize_final`` uses for its ``converged_fx``.
    """
    hist = _fx_hist(rec)
    s_ref = float(rec["cd"]["s_ref"])
    last = hist[-1][0]
    start = last - FLOW_THROUGH
    tail = [v for s, v in hist if s > start]
    if not tail:
        raise ValueError(f"no samples in the last flow-through window (last={last})")
    return statistics.fmean(tail) / (_q() * s_ref)


def mean_cd_last_tail_fraction(rec: dict, fraction: float = 0.20) -> float:
    """The last-20% tail mean (the block-mean window of the stability criterion)."""
    hist = _fx_hist(rec)
    s_ref = float(rec["cd"]["s_ref"])
    last = hist[-1][0]
    start = (1.0 - fraction) * last
    tail = [v for s, v in hist if s > start]
    if not tail:
        raise ValueError(f"no samples in the last {fraction:.0%} window (last={last})")
    return statistics.fmean(tail) / (_q() * s_ref)


def audit_part(rec: dict) -> dict:
    """One part: reported vs independently recomputed mean_cd under both definitions."""
    reported = float(rec["cd"]["mean"])
    all_steps = mean_cd_all_steps(rec)
    last_ft = mean_cd_last_flow_through(rec)
    tail20 = mean_cd_last_tail_fraction(rec)
    return {
        "case": rec["case"],
        "repeat": rec["repeat"],
        "reported_mean_cd": reported,
        "recomputed_all_steps_mean_cd": all_steps,
        "recomputed_last_flow_through_mean_cd": last_ft,
        "recomputed_last20pct_mean_cd": tail20,
        "reported_matches_all_steps": math.isclose(reported, all_steps, rel_tol=1e-12, abs_tol=1e-15),
        "reported_matches_last_flow_through": math.isclose(
            reported, last_ft, rel_tol=1e-12, abs_tol=1e-15
        ),
        "n_fx": len(rec["fx"]),
        "s_ref": float(rec["cd"]["s_ref"]),
    }


def audit_eval(eval_path: str | Path) -> dict:
    """Audit the aggregated eval record: recompute improvement under both definitions."""
    ev = _load(eval_path)
    parts = ev["parts"]
    base = [p for p in parts if p["case"] == "baseline"]
    opt = [p for p in parts if p["case"] == "optimized"]
    if not base or not opt:
        raise ValueError("both baseline and optimised parts are required")

    def _group_mean(parts_list: list[dict], key: str) -> float:
        return statistics.fmean(float(audit_part(p)[key]) for p in parts_list)

    base_all = _group_mean(base, "recomputed_all_steps_mean_cd")
    opt_all = _group_mean(opt, "recomputed_all_steps_mean_cd")
    base_ft = _group_mean(base, "recomputed_last_flow_through_mean_cd")
    opt_ft = _group_mean(opt, "recomputed_last_flow_through_mean_cd")

    reported_improvement = float(ev["improvement_rel"])
    all_steps_improvement = (base_all - opt_all) / abs(base_all)
    last_ft_improvement = (base_ft - opt_ft) / abs(base_ft)

    return {
        "L": ev["L"],
        "reported_improvement_rel": reported_improvement,
        "reported_direction": ev["direction"],
        "all_steps_improvement_rel": all_steps_improvement,
        "all_steps_direction": "decrease" if all_steps_improvement > 0 else "increase",
        "last_flow_through_improvement_rel": last_ft_improvement,
        "last_flow_through_direction": "decrease" if last_ft_improvement > 0 else "increase",
        "baseline": {
            "reported_mean_cd": float(ev["groups"]["baseline"]["mean_cd"]),
            "all_steps_mean_cd": base_all,
            "last_flow_through_mean_cd": base_ft,
        },
        "optimized": {
            "reported_mean_cd": float(ev["groups"]["optimized"]["mean_cd"]),
            "all_steps_mean_cd": opt_all,
            "last_flow_through_mean_cd": opt_ft,
        },
        "parts": [audit_part(p) for p in parts],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval", default="docs/evidence/ad_opt120/eval_L120.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    result = audit_eval(a.eval)
    out = a.out or "docs/evidence/adapp_1231_2357_79/mean_cd_audit.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "parts"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
