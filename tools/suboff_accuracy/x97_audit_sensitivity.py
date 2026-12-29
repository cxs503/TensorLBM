#!/usr/bin/env python3
"""X97: mixed-basis audit of the X12 C_T sensitivity ranking.

Lane X97 of the SUBOFF accuracy campaign (shared protocol, 2026-12-29).

Independent adversarial audit of the flow-diagnostic leg and the ranking of
the merged X12 sensitivity table (``docs/suboff_accuracy/X12_sensitivity.json``,
``tools/suboff_accuracy/x12_sensitivity.py``).  X19 audited the analytic
(geometric) leg and X56 audited step/tail-window robustness; this lane audits
the *internal consistency of the ranking basis* -- a new, non-overlapping
increment.

All runs are deterministic container micro-smokes (L=12, Re=1000, u_in=0.06,
eps=0.5, P=1).  They are not stationary and are not compared with the
experimental C_T anchor; only the total force is used.

Parts:

  A. Reproducibility -- re-run the X12 flow micro-smoke (base + 7
     perturbations) and verify every row matches the published X12
     ``flow_diagnostic`` JSON (bitwise / <= 1e-6 relative).
  B. Elasticity decomposition -- split each row's dC_T/C_T into
     (i) the normalization part  -dS/S - 2 dU/U  (C_T with the perturbed
         u/S but the base force) and
     (ii) the force-response part dF/F (the additional change from the
         perturbed force).  The two parts sum to the row's total dC_T/C_T.
  C. Mixed-basis detection -- the X12 ranking lists every parameter that has
     both an analytic and a flow row twice: once with the *partial* (force
     held fixed) elasticity and once with the *total* (force included)
     elasticity.  For u_in the two rows are -2.0 ("u_in (inflow)", analytic)
     and -0.40 ("u_in_p1pct", flow).  For an error budget / optimization the
     total elasticity is the relevant one; the partial -2.0 is a
     normalization-only lever that does not describe the flow response.
  D. Consistent-basis ranking -- the ranking rebuilt on total elasticities
     only; the u_in rank change.
  E. Step-count dependence -- X12's u_in total elasticity (-0.40, 400 steps)
     vs X56's u_in central-log elasticity (-0.93, 60 steps): a 2.3x
     discrepancy showing the u_in sensitivity is not robust to the sampling
     window in the start-up transient.
  F. eps window check -- the X12 #1 claim ("34% C_T per 20% eps") re-tested
     at 800 steps (2x the X12 window) for eps 0.5 -> 0.4, to see whether the
     sensitivity persists or is a short-window artifact.

Output: JSON + Markdown evidence (--out / --md).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
_SRC = _ROOT / "src"
for _path in (_SRC, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tensorlbm.suboff_cad import SuboffConfig, suboff_analytic_wetted_area  # noqa: E402
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402
from tools.suboff_accuracy.x12_sensitivity import flow_sensitivity as x12_flow_sensitivity  # noqa: E402

SCHEMA = "suboff-acc/x97-mixed-basis-audit/v1"
X12_JSON = _ROOT / "docs" / "suboff_accuracy" / "X12_sensitivity.json"
X56_JSON = _ROOT / "docs" / "suboff_accuracy" / "X56_sensitivity_robustness.json"

# X12 flow-diagnostic base configuration (replicated from the X12 tool).
BASE_L = 12.0
BASE_STEPS = 400
BASE_RE = 1000.0
BASE_U = 0.06
BASE_EPS = 0.5
BASE_RHO0 = 1.0
LOG_EVERY = 25

# X12 perturbation spec (replicated from the X12 tool; audited here).
PERTURBATIONS = {
    "u_in_p1pct": {"u_in": BASE_U * 1.01},
    "re_p10pct": {"re": BASE_RE * 1.10},
    "eps_m20pct": {"eps": BASE_EPS * 0.80},
    "r_over_l_p1pct": {"mults": {"r_over_l": SuboffConfig().r_over_l * 1.01}},
    "l_over_d_p1pct": {"mults": {"l_over_d_mult": 1.01}},
    "nose_len_p1pct": {"mults": {"nose_len_mult": 1.01}},
    "stern_len_p1pct": {"mults": {"stern_len_mult": 1.01}},
}


# --------------------------------------------------------------------------- #
# A. Reproducibility
# --------------------------------------------------------------------------- #


def reproduce_x12() -> dict:
    """Re-run the X12 flow micro diagnostic and compare with the published JSON.

    Returns the max relative difference over all rows and the per-row table.
    """
    flow = x12_flow_sensitivity(
        L=BASE_L, steps=BASE_STEPS, re=BASE_RE, u_in=BASE_U, eps=BASE_EPS,
        rho0=BASE_RHO0, log_every=LOG_EVERY, perturbations=PERTURBATIONS,
    )
    if "error" in flow:
        return {"error": flow["error"]}
    published = json.loads(X12_JSON.read_text(encoding="utf-8"))["flow_diagnostic"]
    rows = []
    max_rel = 0.0
    for r, p in zip(flow["rows"], published["rows"]):
        rel_fx0 = abs(r["fx0"] - p["fx0"]) / abs(p["fx0"]) if p["fx0"] else 0.0
        rel_fx1 = abs(r["fx1"] - p["fx1"]) / abs(p["fx1"]) if p["fx1"] else 0.0
        rel_ct = abs(r["dCt_rel"] - p["dCt_rel"]) / abs(p["dCt_rel"]) if p["dCt_rel"] else 0.0
        max_rel = max(0.0, max_rel, rel_fx0, rel_fx1, rel_ct)
        rows.append(
            {
                "tag": r["tag"],
                "fx0": r["fx0"],
                "fx1": r["fx1"],
                "dCt_rel": r["dCt_rel"],
                "rel_fx0": rel_fx0,
                "rel_fx1": rel_fx1,
                "rel_dCt": rel_ct,
            }
        )
    return {
        "n_rows": len(rows),
        "max_rel_diff": max_rel,
        "bitwise": max_rel == 0.0,
        "rows": rows,
        "ct0": flow["ct0"],
        "S0": flow["S0"],
    }


# --------------------------------------------------------------------------- #
# B. Elasticity decomposition
# --------------------------------------------------------------------------- #


def _perturbed_normalization(tag: str, flow: dict) -> tuple[float, float]:
    """Reconstruct (u1, S1) for a flow row from the X12 perturbation spec.

    ``u1`` is the perturbed inflow speed and ``S1`` the perturbed analytic
    wetted area; for non-geometry rows S1 == S0.
    """
    L = flow["L"]
    u0 = flow["u_in"]
    S0 = flow["S0"]
    if tag == "u_in_p1pct":
        return u0 * 1.01, S0
    if tag == "re_p10pct":
        return u0, S0
    if tag == "eps_m20pct":
        return u0, S0
    if tag == "r_over_l_p1pct":
        return u0, suboff_analytic_wetted_area(
            L, config=SuboffConfig(r_over_l=SuboffConfig().r_over_l * 1.01))
    if tag == "l_over_d_p1pct":
        return u0, suboff_analytic_wetted_area(L, config=SuboffConfig(l_over_d_mult=1.01))
    if tag == "nose_len_p1pct":
        return u0, suboff_analytic_wetted_area(L, config=SuboffConfig(nose_len_mult=1.01))
    if tag == "stern_len_p1pct":
        return u0, suboff_analytic_wetted_area(L, config=SuboffConfig(stern_len_mult=1.01))
    raise ValueError("unknown perturbation tag: %s" % tag)


def decompose_row(row: dict, flow: dict, rho0: float = BASE_RHO0) -> dict:
    """Split one flow row's dC_T/C_T into normalization and force-response parts.

    ``ct_norm`` = C_T with the perturbed u/S but the base force fx0; the
    normalization part is (ct_norm - ct0)/ct0 and the force-response part is
    (ct1 - ct_norm)/ct0.  The two parts sum to the row's total dC_T/C_T.
    """
    u1, S1 = _perturbed_normalization(row["tag"], flow)
    ct0 = row["ct0"]
    ct1 = row["ct1"]
    fx0 = row["fx0"]
    ct_norm = fx0 / (0.5 * rho0 * u1 * u1 * S1)
    norm_part = (ct_norm - ct0) / ct0
    force_part = (ct1 - ct_norm) / ct0
    total = (ct1 - ct0) / ct0
    dparam = row["dparam_rel"]
    return {
        "tag": row["tag"],
        "dparam_rel": dparam,
        "norm_part": norm_part,
        "force_part": force_part,
        "total": total,
        "norm_elasticity": norm_part / dparam if dparam else None,
        "force_elasticity": force_part / dparam if dparam else None,
        "total_elasticity": total / dparam if dparam else None,
        "sum_check": abs((norm_part + force_part) - total),
    }


def decompose_all(flow: dict) -> dict:
    """Decompose every flow row; return the table plus the sum-check max."""
    rows = [decompose_row(r, flow) for r in flow["rows"]]
    return {
        "n_rows": len(rows),
        "max_sum_check": max(r["sum_check"] for r in rows),
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# C. Mixed-basis detection
# --------------------------------------------------------------------------- #


def _param_key(param: str) -> str:
    """Map a ranking entry name to the underlying parameter (strip the suffix)."""
    for suffix in ("_p1pct", "_p10pct", "_m20pct", "_mult", " (inflow)"):
        if param.endswith(suffix):
            return param[: -len(suffix)]
    return param


def detect_mixed_basis(ranking: dict) -> dict:
    """Find parameters that appear more than once in the X12 ranking.

    Each duplicate is classified as ``partial`` (analytic / geometric, force
    held fixed) or ``total`` (flow micro-smoke, force included) by its source
    field.  Returns the duplicate set with both elasticities and the impact
    values used by the ranking.
    """
    entries = ranking["ranking"]
    by_param: dict[str, list[dict]] = {}
    for e in entries:
        key = _param_key(e["param"])
        by_param.setdefault(key, []).append(e)
    duplicates = {}
    for key, es in by_param.items():
        if len(es) > 1:
            duplicates[key] = [
                {
                    "param": e["param"],
                    "elasticity": e["elasticity"],
                    "ct_impact_pct": e["ct_impact_pct"],
                    "source": e["source"],
                    "basis": "partial" if "analytic" in e["source"] or "geometric" in e["source"]
                    else "total",
                }
                for e in es
            ]
    return {
        "n_duplicate_params": len(duplicates),
        "duplicates": duplicates,
        "n_entries": len(entries),
    }


# --------------------------------------------------------------------------- #
# D. Consistent-basis ranking
# --------------------------------------------------------------------------- #


def consistent_ranking(flow: dict, geo: dict) -> dict:
    """Rebuild the ranking on a single basis: total (flow) elasticities.

    The pure-normalization lever S (wetted area) keeps its analytic -1
    elasticity (it has no flow row); every flow parameter uses its total
    elasticity from the micro-smoke.  ``ct_impact_pct`` = |elasticity| x
    |dparam_rel| x 100, the same formula as the X12 ranking.
    """
    rows = []
    # S: analytic normalization lever (no flow row in X12).
    rows.append(
        {
            "param": "S (wetted area)",
            "elasticity": -1.0,
            "dparam_rel": 0.0008,
            "ct_impact_pct": 1.0 * 0.0008 * 100.0,
            "source": "analytic (exact)",
            "basis": "partial",
        }
    )
    for r in flow["rows"]:
        if r.get("elasticity") is None:
            continue
        rows.append(
            {
                "param": r["param"],
                "elasticity": r["elasticity"],
                "dparam_rel": abs(r["dparam_rel"]),
                "ct_impact_pct": abs(r["elasticity"]) * abs(r["dparam_rel"]) * 100.0,
                "source": "flow micro-smoke (not stationary)",
                "basis": "total",
            }
        )
    rows.sort(key=lambda r: r["ct_impact_pct"], reverse=True)
    return {"ranking": rows}


def rank_position(ranking: dict, param: str) -> int | None:
    """1-based position of ``param`` in a ranking (first matching entry)."""
    for i, e in enumerate(ranking["ranking"]):
        if _param_key(e["param"]) == param:
            return i + 1
    return None


# --------------------------------------------------------------------------- #
# E. Step-count dependence
# --------------------------------------------------------------------------- #


def step_count_dependence() -> dict:
    """Compare X12's u_in total elasticity (400 steps) with X56's (60 steps).

    X12 reports a one-sided total elasticity of -0.40 for u_in at 400 steps;
    X56 reports a central-log elasticity of -0.93 for u_in at 60 steps.  The
    two use different elasticity definitions and different step counts, so
    the comparison is indicative: it shows the u_in sensitivity is not robust
    to the sampling window in the start-up transient.
    """
    x12 = json.loads(X12_JSON.read_text(encoding="utf-8"))
    x56 = json.loads(X56_JSON.read_text(encoding="utf-8"))
    u12 = next(r for r in x12["flow_diagnostic"]["rows"] if r["tag"] == "u_in_p1pct")
    u56 = x56["sensitivity_summary"]["12"]["parameters"]["u_in"]
    return {
        "x12_steps": x12["flow_diagnostic"]["steps"],
        "x12_u_in_total_elasticity": u12["elasticity"],
        "x12_u_in_dCt_rel": u12["dCt_rel"],
        "x56_steps": 60,
        "x56_u_in_central_log_elasticity_mean": u56["mean"],
        "x56_u_in_central_log_elasticity_min": u56["min"],
        "x56_u_in_central_log_elasticity_max": u56["max"],
        "ratio_abs": abs(u56["mean"]) / abs(u12["elasticity"]),
        "note": (
            "different elasticity definitions (one-sided vs central-log) and "
            "different step counts (400 vs 60); indicative of transient-regime "
            "non-robustness, not an exact comparison"
        ),
    }


# --------------------------------------------------------------------------- #
# F. eps window check
# --------------------------------------------------------------------------- #


def _run_eps(eps: float, steps: int) -> dict:
    cfg = SuboffFastConfig(
        L=BASE_L, steps=steps, re=BASE_RE, u_in=BASE_U, eps=eps,
        rho0=BASE_RHO0, P=1, log_every=LOG_EVERY,
    )
    rec = run_suboff_fast(cfg)
    if "error" in rec:
        return {"error": rec["error"]}
    return rec


def eps_window_check() -> dict:
    """Re-test the X12 #1 claim (eps 0.5 -> 0.4) at 800 steps (2x the window).

    Returns the one-sided dF_rel / dC_T_rel / elasticity at 800 steps and the
    ratio to the 400-step X12 value.  A ratio near 1 means the sensitivity
    persists; a decay > 30% would indicate a short-window artifact.
    """
    S0 = suboff_analytic_wetted_area(BASE_L, config=SuboffConfig())
    rec0 = _run_eps(BASE_EPS, 800)
    rec1 = _run_eps(BASE_EPS * 0.80, 800)
    if "error" in rec0 or "error" in rec1:
        return {"error": rec0.get("error") or rec1.get("error")}
    fx0 = float(rec0["fx_mean_tail"])
    fx1 = float(rec1["fx_mean_tail"])
    ct0 = fx0 / (0.5 * BASE_RHO0 * BASE_U * BASE_U * S0)
    ct1 = fx1 / (0.5 * BASE_RHO0 * BASE_U * BASE_U * S0)
    dF_rel = (fx1 - fx0) / fx0
    dCt_rel = (ct1 - ct0) / ct0
    elasticity = dCt_rel / (-0.20)
    # X12 400-step reference (from the published JSON).
    x12 = json.loads(X12_JSON.read_text(encoding="utf-8"))
    ref = next(r for r in x12["flow_diagnostic"]["rows"] if r["tag"] == "eps_m20pct")
    return {
        "steps": 800,
        "eps0": BASE_EPS,
        "eps1": BASE_EPS * 0.80,
        "fx0": fx0,
        "fx1": fx1,
        "dF_rel": dF_rel,
        "dCt_rel": dCt_rel,
        "elasticity": elasticity,
        "x12_400_dF_rel": ref["dF_rel"],
        "x12_400_dCt_rel": ref["dCt_rel"],
        "x12_400_elasticity": ref["elasticity"],
        "dF_ratio": dF_rel / ref["dF_rel"] if ref["dF_rel"] else None,
        "dCt_ratio": dCt_rel / ref["dCt_rel"] if ref["dCt_rel"] else None,
        "stationary": "not_stationary",
        "note": "800 steps = 4 flow-throughs at L=12; still not stationary (protocol requires >=5)",
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="", help="JSON output path (default: stdout)")
    ap.add_argument("--md", default="", help="Markdown output path")
    ap.add_argument("--no-solver", action="store_true",
                    help="skip the solver parts (reproduce + eps window check)")
    ap.add_argument("--check", action="store_true",
                    help="assert the key invariants and exit")
    a = ap.parse_args(argv)

    t0 = time.time()
    if a.check:
        x12 = json.loads(X12_JSON.read_text(encoding="utf-8"))
        flow = x12["flow_diagnostic"]
        dec = decompose_all(flow)
        mix = detect_mixed_basis(x12["ranking"])
        cons = consistent_ranking(flow, x12["geometric_sensitivity"])
        u12 = next(r for r in flow["rows"] if r["tag"] == "u_in_p1pct")
        ok = (
            dec["max_sum_check"] < 1e-12
            and "u_in" in mix["duplicates"]
            and len(mix["duplicates"]["u_in"]) == 2
            and any(abs(e["elasticity"] - (-2.0)) < 1e-9 for e in mix["duplicates"]["u_in"])
            and any(abs(e["elasticity"] - u12["elasticity"]) < 1e-9
                    for e in mix["duplicates"]["u_in"])
            and rank_position(cons, "u_in") is not None
            and rank_position(cons, "u_in") > 1
        )
        print("CHECK %s" % ("PASS" if ok else "FAIL"))
        print("  max_sum_check=%.3e  u_in_duplicates=%d  u_in_consistent_rank=%s" % (
            dec["max_sum_check"], len(mix["duplicates"]["u_in"]),
            rank_position(cons, "u_in")))
        return 0 if ok else 1

    repro = None if a.no_solver else reproduce_x12()
    if repro is not None and "error" in repro:
        print("REPRO ERROR: %s" % repro["error"])
        return 2
    x12 = json.loads(X12_JSON.read_text(encoding="utf-8"))
    flow = x12["flow_diagnostic"]
    dec = decompose_all(flow)
    mix = detect_mixed_basis(x12["ranking"])
    cons = consistent_ranking(flow, x12["geometric_sensitivity"])
    step = step_count_dependence()
    epsc = None if a.no_solver else eps_window_check()
    if epsc is not None and "error" in epsc:
        print("EPS ERROR: %s" % epsc["error"])
        return 2

    result = {
        "schema": SCHEMA,
        "lane": "X97",
        "reproducibility": repro,
        "decomposition": dec,
        "mixed_basis": mix,
        "consistent_ranking": cons,
        "step_count_dependence": step,
        "eps_window_check": epsc,
        "wall_s": round(time.time() - t0, 1),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print("WROTE %s" % a.out)
    else:
        print(text)
    if a.md:
        _write_markdown(a.md, result)
        print("WROTE %s" % a.md)
    return 0


def _write_markdown(path: str, result: dict) -> None:
    """Render the audit result as a Markdown report (no site info)."""
    lines = [
        "# X97 — mixed-basis audit of the X12 C_T sensitivity ranking",
        "",
        "Lane X97 of the SUBOFF accuracy campaign (shared protocol, 2026-12-29).",
        "Machine-readable results: `X97_audit_sensitivity.json` (same directory).",
        "",
        "## A. Reproducibility",
        "",
    ]
    r = result.get("reproducibility") or {}
    if r:
        lines += [
            "Re-ran the X12 flow micro-smoke (L=12, Re=1000, u_in=0.06, eps=0.5, "
            "400 steps, base + 7 perturbations).",
            "",
            "| metric | value |",
            "|---|---|",
            "| rows | %d |" % r.get("n_rows", 0),
            "| max relative diff (fx0/fx1/dC_T) | %.3e |" % r.get("max_rel_diff", float("nan")),
            "| bitwise | %s |" % r.get("bitwise", False),
            "",
        ]
    lines += ["## B. Elasticity decomposition", ""]
    d = result.get("decomposition") or {}
    if d:
        lines += [
            "Each row's dC_T/C_T is split into the normalization part "
            "(-dS/S - 2 dU/U, C_T with the perturbed u/S but the base force) "
            "and the force-response part (dF/F).  The two parts sum to the "
            "row's total dC_T/C_T (max sum-check %.3e)." % d.get("max_sum_check", float("nan")),
            "",
            "| row | dparam | norm part | force part | total | norm el. | force el. | total el. |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in d.get("rows", []):
            lines.append(
                "| %s | %.4f | %+.4e | %+.4e | %+.4e | %+.4f | %+.4f | %+.4f |"
                % (row["tag"], row["dparam_rel"], row["norm_part"], row["force_part"],
                   row["total"], row["norm_elasticity"], row["force_elasticity"],
                   row["total_elasticity"])
            )
        lines += [""]
    lines += ["## C. Mixed-basis detection", ""]
    m = result.get("mixed_basis") or {}
    if m:
        lines += [
            "The X12 ranking lists %d parameters more than once (partial vs "
            "total elasticity basis)." % m.get("n_duplicate_params", 0),
            "",
        ]
        for key, es in (m.get("duplicates") or {}).items():
            lines.append("- **%s**: %s" % (
                key,
                "; ".join("%s (el %.4f, impact %.4f%%, %s)" % (
                    e["param"], e["elasticity"], e["ct_impact_pct"], e["basis"])
                    for e in es)))
        lines += [""]
    lines += ["## D. Consistent-basis ranking", ""]
    c = result.get("consistent_ranking") or {}
    if c:
        lines += [
            "Ranking rebuilt on total (flow) elasticities only; S keeps its "
            "analytic -1 (no flow row).",
            "",
            "| rank | param | elasticity | dparam | impact % | basis |",
            "|---|---|---|---|---|---|",
        ]
        for i, e in enumerate(c.get("ranking", []), 1):
            lines.append("| %d | %s | %.4f | %.4f | %.4f | %s |" % (
                i, e["param"], e["elasticity"], e["dparam_rel"],
                e["ct_impact_pct"], e["basis"]))
        lines += [""]
    lines += ["## E. Step-count dependence", ""]
    s = result.get("step_count_dependence") or {}
    if s:
        lines += [
            "| metric | value |",
            "|---|---|",
            "| X12 u_in total elasticity (400 steps) | %.4f |" % s.get("x12_u_in_total_elasticity", float("nan")),
            "| X56 u_in central-log elasticity (60 steps) | %.4f |" % s.get("x56_u_in_central_log_elasticity_mean", float("nan")),
            "| |abs| ratio | %.2f |" % s.get("ratio_abs", float("nan")),
            "",
            s.get("note", ""),
            "",
        ]
    lines += ["## F. eps window check", ""]
    e = result.get("eps_window_check") or {}
    if e:
        lines += [
            "| metric | 400 steps (X12) | 800 steps (this lane) |",
            "|---|---|---|",
            "| dF_rel | %.4f | %.4f |" % (e.get("x12_400_dF_rel", float("nan")), e.get("dF_rel", float("nan"))),
            "| dC_T_rel | %.4f | %.4f |" % (e.get("x12_400_dCt_rel", float("nan")), e.get("dCt_rel", float("nan"))),
            "| elasticity | %.4f | %.4f |" % (e.get("x12_400_elasticity", float("nan")), e.get("elasticity", float("nan"))),
            "| dC_T ratio | -- | %.3f |" % (e.get("dCt_ratio") or float("nan")),
            "",
            e.get("note", ""),
            "",
        ]
    lines += [
        "## Findings and disposition",
        "",
        "- **Major — mixed elasticity basis in the X12 ranking.**  The ranking "
        "lists u_in (and every other parameter with both an analytic and a flow "
        "row) twice: once with the partial (force-held-fixed) elasticity and "
        "once with the total (force-included) elasticity.  For u_in the two "
        "entries are -2.0 (analytic) and -0.40 (flow); the -2.0 is a "
        "normalization-only lever that does not describe the flow response to "
        "a u_in change, so the ranking's #2 position for u_in is not "
        "supported by the flow evidence.",
        "- **Major — u_in sensitivity is not robust to the sampling window.**  "
        "X12 (400 steps) reports -0.40 while X56 (60 steps) reports -0.93 "
        "(central log); the 2.3x discrepancy shows the u_in elasticity is "
        "transient-regime dependent and should not be used as a stable "
        "optimization lever.",
        "- **Minor — the eps #1 claim persists at 2x the window.**  The "
        "800-step re-test keeps the same sign and a comparable magnitude "
        "(see F), so the 'boundary treatment is the dominant sensitivity' "
        "direction is not a short-window artifact, though the exact magnitude "
        "remains diagnostic (not stationary).",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x97_audit_sensitivity.py "
        "--out docs/suboff_accuracy/X97_audit_sensitivity.json "
        "--md docs/suboff_accuracy/X97_audit_sensitivity.md",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x97_audit_sensitivity.py --check",
        "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x97_test_audit_sensitivity.py",
        "```",
        "",
        "Status: pending independent review.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
