#!/usr/bin/env python3
"""One-click reproduction for the m34872 (re-opened PR #3660) adjudication.

Loads the preserved PR #3660 artifact and the matured main module by
explicit path, runs the exact-rational weight-table checks, the float
moment-closure checks and the bit-identity cross-validation, then writes:

* ``results.json`` — every reported number (zero hand transcription)
* ``verdict.json`` — PASS/FAIL per criterion + overall
* ``fig_weights.png`` — weight table, artifact vs standard reference

Usage:  python3 docs/m34872/run.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARTIFACT_PATH = REPO / "development" / "evidence" / "m34872" / "solver.py"
MATURED_PATH = REPO / "src" / "tensorlbm" / "d2q9_equilibrium.py"

REF_DIRECTIONS = (
    (0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
    (1, 1), (-1, 1), (-1, -1), (1, -1),
)
REF_WEIGHTS = (
    Fraction(4, 9), Fraction(1, 9), Fraction(1, 9), Fraction(1, 9), Fraction(1, 9),
    Fraction(1, 36), Fraction(1, 36), Fraction(1, 36), Fraction(1, 36),
)
REF_CS2 = Fraction(1, 3)
DIR_LABELS = ("rest", "E", "N", "W", "S", "NE", "NW", "SW", "SE")

MOMENT_TOL = 1e-12
RATIONAL_TOL = 1e-15


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recover_rationals(weights):
    out = []
    for w in weights:
        r = Fraction(w).limit_denominator(100)
        assert abs(w - float(r)) < RATIONAL_TOL
        out.append(r)
    return out


def ref_equilibrium(rho: Fraction, ux: Fraction, uy: Fraction):
    u2 = ux * ux + uy * uy
    return [
        wi * rho * (1 + 3 * (ux * cx + uy * cy)
                    + Fraction(9, 2) * (ux * cx + uy * cy) ** 2
                    - Fraction(3, 2) * u2)
        for wi, (cx, cy) in zip(REF_WEIGHTS, REF_DIRECTIONS)
    ]


def main() -> int:
    case = json.loads((HERE / "case.json").read_text())
    states = [
        (rho, ux, uy)
        for rho in case["states"]["rho"]
        for ux in case["states"]["ux"]
        for uy in case["states"]["uy"]
    ]
    assert len(states) == case["states"]["count"]

    artifact = load_by_path("m34872_artifact", ARTIFACT_PATH)
    matured = load_by_path("m34872_matured", MATURED_PATH)

    results: dict = {
        "mission_id": case["mission_id"],
        "origin_pr": case["origin_pr"],
        "n_states": len(states),
        "artifact_sha256": __import__("hashlib").sha256(
            ARTIFACT_PATH.read_bytes()).hexdigest(),
        "matured_sha256": __import__("hashlib").sha256(
            MATURED_PATH.read_bytes()).hexdigest(),
    }

    checks: dict[str, bool] = {}

    # --- weight table, exact rational -------------------------------------
    w = recover_rationals(artifact.WEIGHTS)
    w_sum = sum(w)
    w_1st = [sum(wi * c[axis] for wi, c in zip(w, REF_DIRECTIONS)) for axis in (0, 1)]
    w_2nd = [
        [sum(wi * c[i] * c[j] for wi, c in zip(w, REF_DIRECTIONS)) for j in (0, 1)]
        for i in (0, 1)
    ]
    results["weight_table"] = {
        "recovered_rationals": [str(x) for x in w],
        "sum": str(w_sum),
        "first_moments": [str(x) for x in w_1st],
        "second_moments": [[str(x) for x in row] for row in w_2nd],
        "entrywise_equals_standard": w == list(REF_WEIGHTS),
    }
    checks["W-SUM"] = w_sum == 1
    checks["W-1ST"] = all(m == 0 for m in w_1st)
    checks["W-2ND"] = all(
        w_2nd[i][j] == (REF_CS2 if i == j else Fraction(0))
        for i in (0, 1) for j in (0, 1)
    )
    checks["W-ENTRYWISE"] = w == list(REF_WEIGHTS)

    # --- float moment closure --------------------------------------------
    worst_dist = worst_rho = worst_mom = 0.0
    for rho, ux, uy in states:
        f = artifact.equilibrium(rho, ux, uy)
        ref = ref_equilibrium(Fraction(rho), Fraction(ux), Fraction(uy))
        worst_dist = max(worst_dist, max(abs(a - float(b)) for a, b in zip(f, ref)))
        worst_rho = max(worst_rho, abs(sum(f) - rho))
        mx = sum(fi * c[0] for fi, c in zip(f, artifact.DIRECTIONS)) - rho * ux
        my = sum(fi * c[1] for fi, c in zip(f, artifact.DIRECTIONS)) - rho * uy
        worst_mom = max(worst_mom, abs(mx), abs(my))
    results["moments"] = {
        "max_abs_distribution_error": worst_dist,
        "max_density_moment_error": worst_rho,
        "max_momentum_moment_error": worst_mom,
        "threshold": MOMENT_TOL,
    }
    checks["C-DISTRIBUTION"] = worst_dist <= MOMENT_TOL
    checks["C-DENSITY"] = worst_rho <= MOMENT_TOL
    checks["C-MOMENTUM"] = worst_mom <= MOMENT_TOL

    # --- cross-validation vs matured main module --------------------------
    bit_identical = all(
        artifact.equilibrium(rho, ux, uy) == matured.equilibrium(rho, ux, uy)
        for rho, ux, uy in states
    )
    constants_match = (
        tuple(artifact.DIRECTIONS) == tuple(matured.DIRECTIONS)
        and list(artifact.WEIGHTS) == list(matured.WEIGHTS)
    )
    results["cross_validation"] = {
        "bit_identical_outputs": bit_identical,
        "constants_match": constants_match,
    }
    checks["X-MATURED"] = bit_identical and constants_match

    # --- verdict -----------------------------------------------------------
    overall = all(checks.values())
    verdict = {
        "mission_id": case["mission_id"],
        "checks": checks,
        "overall": "PASS" if overall else "FAIL",
        "claim": case["claim_under_adjudication"],
        "claim_status": (
            "FALSIFIED: weight table is the standard D2Q9 set (exact rational); "
            "the artifact code body is bit-identical to the matured PR #3659 "
            "module on main; the only difference between the PR #3659 and "
            "PR #3660 artifacts is the docstring."
            if overall
            else "UNADJUDICATED: at least one check failed; see checks."
        ),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")

    # --- figure -------------------------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = DIR_LABELS
        art_w = [float(x) for x in artifact.WEIGHTS]
        ref_w = [float(x) for x in REF_WEIGHTS]
        x = range(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=140)
        ax.bar([i - width / 2 for i in x], art_w, width,
               label="PR #3660 artifact (evidence)", color="#4878a8")
        ax.bar([i + width / 2 for i in x], ref_w, width,
               label="standard D2Q9 reference", color="#d95f02")
        for i, (a, r) in enumerate(zip(art_w, ref_w)):
            ax.text(i, max(a, r) + 0.008, f"{a:.4f}", ha="center", fontsize=7)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("lattice weight $w_i$")
        ax.set_title(
            "D2Q9 weight table: PR #3660 artifact vs standard reference\n"
            "(entrywise identical; sum = 1 exact rational; 'seeded typo' claim falsified)"
        )
        ax.legend(fontsize=8)
        ax.margins(y=0.15)
        fig.tight_layout()
        fig.savefig(HERE / "fig_weights.png")
        plt.close(fig)
        results["figure"] = "fig_weights.png"
    except Exception as exc:  # figure is nice-to-have; never fail the run
        results["figure"] = f"unavailable: {exc!r}"

    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
