#!/usr/bin/env python3
"""X145 — independent adversarial audit of the frozen main-anchor transcription (X138).

The frozen SUBOFF main anchor is ``C_T_exp = 0.003142 @ Re_L = 1.1647e7``
(protocol §1, T14-P1).  X138 registered the hypothesis that this is a
faithful transcription of the Table 14 bare-hull 5.92 kn / 87.40 N entry
under the frozen conventions (WSA = 5.998 m^2, rho = 1000 kg/m^3,
1 kn = 0.514444 m/s, L = 4.356 m, nu = 1.139e-6 m^2/s).

This lane independently recomputes all six bare-hull Table 14 points with
Decimal arithmetic, under both the experimental wetted-area convention
(WSA = 5.998 m^2) and the in-repo analytic area (S = 5.991554684 m^2),
and adjudicates:

* which area denominator reproduces the frozen 0.003142 for the 5.92 kn point;
* the relative deviation of every point from the frozen value;
* the monotonicity of the C_T(Re) ladder;
* the implied kinematic viscosity nu = V*L/Re against the 1.0e-6..1.3e-6 band.

No solver step, no remote job, no GPU is used.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC_DIR = REPO_ROOT / "docs" / "suboff_accuracy"
DEFAULT_OUT = DOC_DIR / "X145_main_anchor_audit.json"
DEFAULT_MD = DOC_DIR / "X145_main_anchor_audit.md"

getcontext().prec = 50

# --- frozen conventions (benchmarks/LBM-SUBOFF-BENCH/case.json) ---
RHO_KG_M3 = Decimal("1000.0")
NU_M2_S = Decimal("1.139e-06")
KN_TO_MS = Decimal("0.514444")
L_MAX_M = Decimal("4.356")
WSA_EXP_M2 = Decimal("5.998")          # experimental Table 1 wetted area
WSA_ANALYTIC_M2 = Decimal("5.991554684")  # in-repo analytic area (X01/SP0)
CT_FROZEN = Decimal("0.003142")        # frozen main anchor
RE_FROZEN = Decimal("1.1647e7")        # frozen main-anchor Reynolds number

# --- Table 14 bare-hull (configuration 1) points, transcribed in-repo ---
# (src/tensorlbm/suboff_reference_data.py::SUBOFF_TOW_TANK_RESISTANCE_TABLE14)
TABLE14_BARE = (
    (5.92, 87.40),
    (10.00, 242.2),
    (11.84, 332.9),
    (13.92, 451.5),
    (16.00, 576.9),
    (17.99, 697.0),
)


def _d(x: float) -> Decimal:
    return Decimal(str(x))


def speed_mps(kn: Decimal) -> Decimal:
    return kn * KN_TO_MS


def reynolds(speed: Decimal, nu: Decimal = NU_M2_S) -> Decimal:
    return speed * L_MAX_M / nu


def ct(force_n: Decimal, speed: Decimal, area: Decimal) -> Decimal:
    """C_T = F / (0.5 * rho * V^2 * S), wetted-area basis."""
    return force_n / (Decimal("0.5") * RHO_KG_M3 * speed * speed * area)


def implied_nu(re: Decimal, speed: Decimal) -> Decimal:
    """nu = V * L / Re."""
    return speed * L_MAX_M / re


def rel_err(a: Decimal, b: Decimal) -> Decimal:
    """|a - b| / b as a fraction."""
    return abs(a - b) / b


def audit() -> dict:
    rows = []
    for kn_f, f_n in TABLE14_BARE:
        kn = _d(kn_f)
        force = _d(f_n)
        v = speed_mps(kn)
        re = reynolds(v)
        ct_exp = ct(force, v, WSA_EXP_M2)
        ct_an = ct(force, v, WSA_ANALYTIC_M2)
        nu_impl = implied_nu(re, v)
        rows.append({
            "speed_kn": kn_f,
            "force_n": f_n,
            "V_mps": float(v),
            "Re": float(re),
            "C_T_WSA5p998": float(ct_exp),
            "C_T_analytic": float(ct_an),
            "rel_err_vs_frozen_WSA": float(rel_err(ct_exp, CT_FROZEN)),
            "rel_err_vs_frozen_analytic": float(rel_err(ct_an, CT_FROZEN)),
            "implied_nu_m2s": float(nu_impl),
            "nu_in_band": bool(Decimal("1.0e-6") <= nu_impl <= Decimal("1.3e-6")),
        })

    # --- adjudication ---
    ct_exp_5p92 = rows[0]["C_T_WSA5p998"]
    ct_an_5p92 = rows[0]["C_T_analytic"]
    re_5p92 = rows[0]["Re"]
    nu_5p92 = rows[0]["implied_nu_m2s"]

    # which denominator reproduces the frozen value (within 0.5%)
    wsa_within_half = rows[0]["rel_err_vs_frozen_WSA"] <= Decimal("0.005")
    an_within_half = rows[0]["rel_err_vs_frozen_analytic"] <= Decimal("0.005")

    # all other points > 0.5% (X138 claim)
    others_wsa = [r["rel_err_vs_frozen_WSA"] for r in rows[1:]]
    others_an = [r["rel_err_vs_frozen_analytic"] for r in rows[1:]]
    others_all_gt_half_wsa = all(x > Decimal("0.005") for x in others_wsa)
    others_all_gt_half_an = all(x > Decimal("0.005") for x in others_an)

    # C_T ladder monotonicity (non-increasing with speed)
    ct_exp_series = [r["C_T_WSA5p998"] for r in rows]
    ct_an_series = [r["C_T_analytic"] for r in rows]
    mono_wsa = all(ct_exp_series[i] >= ct_exp_series[i + 1] for i in range(len(ct_exp_series) - 1))
    mono_an = all(ct_an_series[i] >= ct_an_series[i + 1] for i in range(len(ct_an_series) - 1))

    # Re consistency with frozen
    re_rel = float(rel_err(Decimal(str(re_5p92)), RE_FROZEN))

    # nu band
    nu_in_band = bool(Decimal("1.0e-6") <= Decimal(str(nu_5p92)) <= Decimal("1.3e-6"))

    verdict = {
        "schema": "suboff-accuracy-x145-main-anchor-audit/v1",
        "frozen": {
            "C_T_exp": float(CT_FROZEN),
            "Re_L": float(RE_FROZEN),
            "conventions": {
                "rho_kg_m3": float(RHO_KG_M3),
                "nu_m2_s": float(NU_M2_S),
                "kn_to_ms": float(KN_TO_MS),
                "L_max_m": float(L_MAX_M),
                "WSA_exp_m2": float(WSA_EXP_M2),
                "WSA_analytic_m2": float(WSA_ANALYTIC_M2),
            },
        },
        "rows": rows,
        "adjudication": {
            "5p92kn_C_T_WSA5p998": ct_exp_5p92,
            "5p92kn_C_T_analytic": ct_an_5p92,
            "5p92kn_Re": re_5p92,
            "5p92kn_implied_nu": nu_5p92,
            "WSA_denominator_within_0p5pct": bool(wsa_within_half),
            "analytic_denominator_within_0p5pct": bool(an_within_half),
            "others_all_gt_0p5pct_WSA": bool(others_all_gt_half_wsa),
            "others_all_gt_0p5pct_analytic": bool(others_all_gt_half_an),
            "C_T_ladder_monotonic_non_increasing_WSA": bool(mono_wsa),
            "C_T_ladder_monotonic_non_increasing_analytic": bool(mono_an),
            "Re_rel_err_vs_frozen": re_rel,
            "nu_in_1e6_1e3e6_band": bool(nu_in_band),
        },
        "x138_hypothesis": {
            "5p92kn_faithful_transcription": bool(wsa_within_half and an_within_half),
            "others_gt_0p5pct": bool(others_all_gt_half_wsa and others_all_gt_half_an),
            "ladder_monotonic": bool(mono_wsa and mono_an),
            "nu_in_band": bool(nu_in_band),
        },
    }
    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    a = ap.parse_args(argv)

    v = audit()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = Path(a.md)
    lines = [
        "# X145 — frozen main-anchor faithful-transcription audit (X138)",
        "",
        "## Frozen conventions (benchmarks/LBM-SUBOFF-BENCH/case.json)",
        f"- rho = {v['frozen']['conventions']['rho_kg_m3']} kg/m^3, nu = {v['frozen']['conventions']['nu_m2_s']} m^2/s",
        f"- kn_to_ms = {v['frozen']['conventions']['kn_to_ms']}, L = {v['frozen']['conventions']['L_max_m']} m",
        f"- WSA_exp = {v['frozen']['conventions']['WSA_exp_m2']} m^2, WSA_analytic = {v['frozen']['conventions']['WSA_analytic_m2']} m^2",
        f"- frozen C_T = {v['frozen']['C_T_exp']}, Re_L = {v['frozen']['Re_L']}",
        "",
        "## Table 14 bare-hull recomputation (Decimal, 6 points)",
        "",
        "| kn | F (N) | V (m/s) | Re | C_T(5.998) | C_T(analytic) | rel vs frozen (WSA) | rel vs frozen (an) | nu_impl |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in v["rows"]:
        lines.append(
            f"| {r['speed_kn']} | {r['force_n']} | {r['V_mps']:.6f} | {r['Re']:.6e} "
            f"| {r['C_T_WSA5p998']:.8f} | {r['C_T_analytic']:.8f} "
            f"| {r['rel_err_vs_frozen_WSA']*100:.4f}% | {r['rel_err_vs_frozen_analytic']*100:.4f}% "
            f"| {r['implied_nu_m2s']:.6e} |"
        )
    lines += [
        "",
        "## Adjudication",
        f"- 5.92 kn C_T (WSA=5.998): {v['adjudication']['5p92kn_C_T_WSA5p998']:.8f}",
        f"- 5.92 kn C_T (analytic): {v['adjudication']['5p92kn_C_T_analytic']:.8f}",
        f"- 5.92 kn Re: {v['adjudication']['5p92kn_Re']:.6e} (rel vs frozen {v['adjudication']['Re_rel_err_vs_frozen']*100:.4f}%)",
        f"- 5.92 kn implied nu: {v['adjudication']['5p92kn_implied_nu']:.6e} m^2/s",
        f"- WSA=5.998 within 0.5%: {v['adjudication']['WSA_denominator_within_0p5pct']}",
        f"- analytic within 0.5%: {v['adjudication']['analytic_denominator_within_0p5pct']}",
        f"- others all > 0.5% (WSA): {v['adjudication']['others_all_gt_0p5pct_WSA']}",
        f"- others all > 0.5% (analytic): {v['adjudication']['others_all_gt_0p5pct_analytic']}",
        f"- C_T ladder monotonic non-increasing (WSA): {v['adjudication']['C_T_ladder_monotonic_non_increasing_WSA']}",
        f"- C_T ladder monotonic non-increasing (analytic): {v['adjudication']['C_T_ladder_monotonic_non_increasing_analytic']}",
        f"- nu in 1.0e-6..1.3e-6 band: {v['adjudication']['nu_in_1e6_1e3e6_band']}",
        "",
        "## X138 hypothesis verdict",
        f"- 5.92 kn faithful transcription: {v['x138_hypothesis']['5p92kn_faithful_transcription']}",
        f"- others > 0.5%: {v['x138_hypothesis']['others_gt_0p5pct']}",
        f"- ladder monotonic: {v['x138_hypothesis']['ladder_monotonic']}",
        f"- nu in band: {v['x138_hypothesis']['nu_in_band']}",
        "",
        "## Limits",
        "- Pure arithmetic; no solver, no remote job, no GPU, no physical C_T claim.",
        "- Same executor; independent review pending.",
    ]
    md.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    print(f"wrote {out} and {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
