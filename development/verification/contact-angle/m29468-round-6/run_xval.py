#!/usr/bin/env python3
"""XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS — entry (rework round 2, m29468).

Two *independent* implementations of one static contact-angle wall condition
on the same diffuse-interface free energy, cross-validated against the
continuum Young reference:

    dirichlet        wall VALUE  psi_w,  cos(theta) = (3 psi_w - psi_w^3)/2
    neumann_flux     wall FLUX   kappa d_n psi = (3/4) sigma cos(theta) (1-psi^2)
    geometric_ghost  GEOMETRIC   psi_ghost = psi_0 + cot(theta) |d_t psi|

plus a fourth, production-solver arm (G7): the CAC2D D2Q9 CAC/HCH solver with
``wall_phi_policy="wall_order"`` driven from
``tensorlbm.wetting.ladder.contact_two_impl``.

This file is the *entry* of the anchor: it is a thin wrapper around the
pool case ``benchmarks/case_pool/two_impl_contact_angle/run_case.py`` (the
single implementation of the sweep, gates G1..G7 and artefact writers), so
there is exactly one code path from this entry to the numbers in
``runs_r6/summary.json``.  Predeclared gates live in ``predeclared.json``
(next to this file); nothing is tuned after the sweep is inspected.

Usage
-----
    PYTHONPATH=src python3 xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/run_xval.py
        # full acceptance sweep (4 angles x 3 arms) + production-solver arm,
        # artefacts -> xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6/
    PYTHONPATH=src python3 xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/run_xval.py --quick
        # smoke (2 angles, no solver arm)

repro_cmd (full acceptance, as executed for the committed artefacts):

    PYTHONPATH=src python3 benchmarks/case_pool/two_impl_contact_angle/run_case.py \
        --out xval/XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS/runs_r6 \
        --solver --solver-steps 2000 --threads 8
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks"))

from case_pool.two_impl_contact_angle.run_case import main as pool_main  # noqa: E402

DEFAULT_OUT = HERE / "runs_r6"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(a.startswith("--out") for a in args):
        args += ["--out", str(DEFAULT_OUT)]
    if "--solver" not in args and "--quick" not in args and "--smoke" not in args:
        args += ["--solver", "--solver-steps", "2000"]
    return pool_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
