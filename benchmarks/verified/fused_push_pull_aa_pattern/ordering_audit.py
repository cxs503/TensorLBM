#!/usr/bin/env python3
"""Non-degenerate upstream-fidelity and operator-ordering audit (mission m29563).

Why this file exists
--------------------
The benchmark ``run.py`` certifies the fused push-pull kernel with an
*equivalence* arm that compares

    fused_state  vs  collide_bgk(ab_state)

and reports ``max_abs_fused_vs_collided_ab = 3.3e-16`` (i.e. "round-off").
That number is **degenerate**: the arm starts from the Taylor-Green
*equilibrium* state, and the BGK collision operator is the identity on an
equilibrium (``C f_eq = f_eq``).  With ``f0 = f_eq``,

    C (S C)^n f_eq  =  (C S)^n C f_eq  =  (C S)^n f_eq ,

so the equality holds for *any* pair of operators that agree on equilibria --
the comparison cannot distinguish "fused == textbook AB" from "fused has a
different operator ordering" (the fused kernel applies the collision *after*
the streaming, ``C S``, while the textbook AB pattern applies it *before*,
``S C``).  The same degeneracy affects ``tests/test_fused_push_pull_xval.py::
test_agrees_with_repo_ab_reference``, which compares against
``collide_bgk(stream(f))`` -- i.e. against ``C S``, the fused operator itself,
not against the textbook AB operator.

This audit removes the degeneracy:

* **arm ``fidelity``** -- the repo torch kernel is compared with an
  *independent* transliteration of the upstream CUDA kernel
  (``evidence/m17839/oss_port.py``, a line-by-line NumPy copy of
  ``lbm-principles-practice/code`` chapter 13 ``gpu_stream_collide_save``),
  starting from a **non-equilibrium** state.  Bit-level agreement here is the
  upstream-fidelity claim; it cannot be produced by an equilibrium state alone.
* **arm ``ordering``** -- the *state* difference between the upstream ordering
  ``C S`` and the textbook ordering ``S C`` is quantified on the same
  non-equilibrium state, together with the difference of the macroscopic
  fields, and its grid convergence is measured (steps scale with ``n**2`` so the
  physical time is fixed).
* **arm ``controls``** -- two deliberately wrong arms (viscosity biased by
  +25 %, and a mirrored east/west pull index) must exceed the fidelity
  tolerance, so a green fidelity number means something.

Numbers land in ``ordering_audit.json`` (and ``figures/fig4_ordering.png``);
nothing is hand-copied.

Usage::

    python benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.py
    python benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.py --quick
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE / "evidence" / "m17839"))

from oss_port import OSSFusedStepper  # noqa: E402

from tensorlbm.d2q9 import C  # noqa: E402
from tensorlbm.fused_push_pull import (  # noqa: E402
    FusedPushPullStepper,
    equilibrium_upstream,
    nu_from_tau,
    tau_from_nu,
    taylor_green_fields,
)
from tensorlbm.solver import collide_bgk, stream  # noqa: E402

NU = 1.0 / 6.0
TAU = tau_from_nu(NU)
U_MAX = 0.02
GATE = 0.15  # owner precision standard
#: fidelity tolerance: two independent implementations of the same kernel must
#: agree to floating-point round-off (the upstream kernel is deterministic and
#: branch-free, so the difference is pure summation order).
FIDELITY_ATOL = 1e-13
#: the ordering difference must be *visible* (not a tautology) on the
#: non-equilibrium state -- otherwise the audit would be degenerate again.
ORDERING_MIN_REL = 1e-6


def macroscopic(f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rho = f.sum(dim=0)
    c = C.to(f.device)
    ux = (f * c[:, 0].view(9, 1, 1)).sum(dim=0) / rho
    uy = (f * c[:, 1].view(9, 1, 1)).sum(dim=0) / rho
    return rho, ux, uy


def equilibrium_ic(n: int) -> torch.Tensor:
    """Taylor-Green equilibrium state (the *degenerate* reference of ``run.py``)."""
    rho, ux, uy = taylor_green_fields(n, n, u_max=U_MAX, nu=NU, t=0)
    return equilibrium_upstream(rho, ux, uy)


def non_equilibrium_ic(n: int, amp: float = 1.0e-3) -> torch.Tensor:
    """Equilibrium + a smooth, deterministic, *non-equilibrium* perturbation.

    The perturbation is a sum of low-order Fourier modes with direction-dependent
    phases, so ``rho`` and ``u`` vary in space while the state is far from any
    equilibrium (the collision operator is not the identity on it).  Amplitude
    ``amp = 1e-3`` keeps ``|u| < 0.05`` (Mach < 0.09), i.e. the run stays in the
    incompressible regime.
    """
    base = equilibrium_ic(n)
    x = np.arange(n) / n
    y = np.arange(n) / n
    xx, yy = np.meshgrid(x, y, indexing="ij")  # (nx, ny)
    delta = np.zeros((9, n, n), dtype=np.float64)
    for i in range(9):
        phase = 2.0 * math.pi * ((1 + (i % 3)) * xx + (1 + (i % 2)) * yy + 0.37 * i)
        delta[i] = amp * (np.cos(phase) if i == 0 else np.sin(phase))
    out = base.numpy() + delta
    return torch.as_tensor(out, dtype=torch.float64)


def rough_ic(n: int, amp: float = 0.05, seed: int = 3) -> torch.Tensor:
    """Equilibrium of a *rough* (white-noise) velocity field.

    Same construction as the KB card
    ``cap:TensorLBM:m18111_XVAL-LBM-FUSED-KERNEL-TYPE-SELECTOR`` (its
    ``_random_field``: ``rho = 1``, ``ux, uy ~ N(0, 0.05)``), which recorded
    "C o S != S o C: 14.5 % on random non-equilibrium fields -- operator-order
    trap, near the 15 % gate".  This arm reproduces that regime (deterministic
    seed) so the delivery states the worst case instead of only the benign
    smooth one.
    """
    g = torch.Generator().manual_seed(seed)
    rho = torch.ones((n, n), dtype=torch.float64)
    ux = amp * torch.randn((n, n), dtype=torch.float64, generator=g)
    uy = amp * torch.randn((n, n), dtype=torch.float64, generator=g)
    return equilibrium_upstream(rho, ux, uy)


def run_fused(f0: torch.Tensor, tau: float, steps: int) -> torch.Tensor:
    st = FusedPushPullStepper(f0, tau)
    for _ in range(steps):
        st.step()
    return st.fields()


def run_ab(f0: torch.Tensor, tau: float, steps: int) -> torch.Tensor:
    """Textbook AB pattern: ``stream(collide_bgk(f))`` = ``S C``."""
    f = f0.clone()
    for _ in range(steps):
        f = stream(collide_bgk(f, tau))
    return f


def run_oss(f0: torch.Tensor, tau: float, steps: int, nu: float | None = None) -> np.ndarray:
    """Independent NumPy transliteration of the upstream CUDA kernel."""
    n = f0.shape[1]
    ref = OSSFusedStepper(n, n, NU if nu is None else nu, U_MAX)
    ref.f0 = f0[0].numpy().copy()
    ref.f1 = f0[1:].numpy().copy()
    for _ in range(steps):
        ref.step()
    return ref.fields()


def run_mirrored(f0: torch.Tensor, tau: float, steps: int) -> torch.Tensor:
    """Control arm: east/west pull indices swapped (a classic porting bug)."""
    f = f0.clone()
    for _ in range(steps):
        st = FusedPushPullStepper(f, tau)
        st._sy, st._sx = _mirror_pull_index(st._sy, st._sx)
        st.step()
        f = st.fields()
    return f


def _mirror_pull_index(sy: torch.Tensor, sx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap the east/west (and the diagonal pairs) pull offsets."""
    sy = sy.clone()
    sx = sx.clone()
    # directions 1..8 are stored as rows 0..7; mirror pairs are (1,3), (5,7), (6,8)
    for a, b in ((0, 2), (4, 6), (5, 7)):
        sy[a], sy[b] = sy[b].clone(), sy[a].clone()
        sx[a], sx[b] = sx[b].clone(), sx[a].clone()
    return sy, sx


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    num = float(((a - b) ** 2).sum()) ** 0.5
    den = float((b * b).sum()) ** 0.5
    return num / den if den > 0 else float("nan")


def _order(e_coarse: float, e_fine: float, n_coarse: int, n_fine: int) -> float:
    if e_coarse <= 0 or e_fine <= 0:
        return float("nan")
    return math.log(e_coarse / e_fine) / math.log(n_fine / n_coarse)


def audit_grid(n: int, steps: int) -> dict:
    f_eq = equilibrium_ic(n)
    f_neq = non_equilibrium_ic(n)

    # --- arm fidelity: repo torch kernel vs upstream NumPy transliteration ----
    fu = run_fused(f_neq, TAU, steps)
    oss = run_oss(f_neq, TAU, steps)
    fid_max_abs = float(np.abs(fu.numpy() - oss).max())
    fid_rel = rel_l2(fu, torch.as_tensor(oss))

    # the same comparison from the degenerate equilibrium state (for contrast)
    fu_eq = run_fused(f_eq, TAU, steps)
    oss_eq = run_oss(f_eq, TAU, steps)
    fid_eq_max_abs = float(np.abs(fu_eq.numpy() - oss_eq).max())

    # --- arm ordering: upstream ordering C S vs textbook ordering S C --------
    ab = run_ab(f_neq, TAU, steps)
    ord_state_rel = rel_l2(fu, ab)
    ord_macro_rel = rel_l2(torch.stack(macroscopic(fu)), torch.stack(macroscopic(ab)))
    # degenerate counterpart: same comparison from the equilibrium state
    ab_eq = run_ab(f_eq, TAU, steps)
    ord_eq_state_rel = rel_l2(fu_eq, ab_eq)

    # --- arm degeneracy: the *equivalence metric* of run.py ------------------
    # run.py compares ``fused`` with ``C(ab)``.  On an equilibrium state that
    # comparison collapses to a tautology (C f_eq = f_eq  =>  C (S C)^n f_eq =
    # (C S)^n f_eq), on the non-equilibrium state it does not.  Both numbers are
    # reported so the reader can see the difference instead of taking 3.3e-16
    # for a proof of equivalence.
    equiv_metric_neq = rel_l2(fu, collide_bgk(ab, TAU))
    equiv_metric_eq = rel_l2(fu_eq, collide_bgk(ab_eq, TAU))

    # --- arm rough field: white-noise initial state -------------------------
    f_rough = rough_ic(n)
    fu_rough = run_fused(f_rough, TAU, steps)
    oss_rough = run_oss(f_rough, TAU, steps)
    fid_rough = float(np.abs(fu_rough.numpy() - oss_rough).max())
    ab_rough = run_ab(f_rough, TAU, steps)
    ord_rough_state = rel_l2(fu_rough, ab_rough)
    ord_rough_macro = rel_l2(torch.stack(macroscopic(fu_rough)), torch.stack(macroscopic(ab_rough)))
    # worst case of the ordering difference: a *single* step from the rough
    # field.  This is the construction of the KB card
    # ``cap:TensorLBM:m18111_XVAL-LBM-FUSED-KERNEL-TYPE-SELECTOR`` ("C o S !=
    # S o C: 14.5 % on random non-equilibrium fields -- operator-order trap,
    # near the 15 % gate"); it is reported here so the delivery states the
    # worst case and not only the relaxed one.
    cs1 = collide_bgk(stream(f_rough), TAU)
    ab1 = run_ab(f_rough, TAU, 1)
    one_step_gap_rel = float((cs1 - ab1).abs().max() / f_rough.abs().max())
    cs1_08 = collide_bgk(stream(f_rough), 0.8)
    ab1_08 = run_ab(f_rough, 0.8, 1)
    one_step_gap_rel_tau08 = float((cs1_08 - ab1_08).abs().max() / f_rough.abs().max())

    return {
        "grid": n,
        "steps": steps,
        "fidelity_max_abs_vs_upstream_port": fid_max_abs,
        "fidelity_rel_l2_vs_upstream_port": fid_rel,
        "fidelity_max_abs_equilibrium_ic": fid_eq_max_abs,
        "ordering_state_rel_l2_vs_textbook_ab": ord_state_rel,
        "ordering_macro_rel_l2_vs_textbook_ab": ord_macro_rel,
        "ordering_state_rel_l2_equilibrium_ic": ord_eq_state_rel,
        "equivalence_metric_rel_l2_non_equilibrium_ic": equiv_metric_neq,
        "equivalence_metric_rel_l2_equilibrium_ic": equiv_metric_eq,
        "pass_fidelity": fid_max_abs <= FIDELITY_ATOL,
        "pass_ordering_visible": ord_state_rel >= ORDERING_MIN_REL,
        "pass_degeneracy_broken": (
            equiv_metric_neq >= ORDERING_MIN_REL and equiv_metric_eq <= 1e-12
        ),
        "rough_field_fidelity_max_abs_vs_upstream_port": fid_rough,
        "rough_field_ordering_state_rel_l2": ord_rough_state,
        "rough_field_ordering_macro_rel_l2": ord_rough_macro,
        "rough_field_one_step_gap_rel_to_max_f": one_step_gap_rel,
        "rough_field_one_step_gap_rel_to_max_f_tau0p8": one_step_gap_rel_tau08,
        "pass_rough_fidelity": fid_rough <= FIDELITY_ATOL,
    }


def controls(n: int, steps: int) -> list[dict]:
    """Two deliberately wrong arms must break the fidelity claim."""
    f_neq = non_equilibrium_ic(n)
    fu = run_fused(f_neq, TAU, steps)
    oss = run_oss(f_neq, TAU, steps)
    base = float(np.abs(fu.numpy() - oss).max())

    oss_visc = run_oss(f_neq, TAU, steps, nu=NU * 1.25)
    visc = float(np.abs(fu.numpy() - oss_visc).max())

    mir = run_mirrored(f_neq, TAU, steps)
    mirr = float(np.abs(fu.numpy() - mir.numpy()).max())
    return [
        {
            "name": "viscosity_bias_25pct",
            "note": "upstream port run with nu*1.25 -> must break the fidelity claim",
            "max_abs_vs_reference_kernel": visc,
            "exceeds_fidelity_tolerance": visc > FIDELITY_ATOL,
        },
        {
            "name": "mirror_ew_pull_index",
            "note": "east/west pull offsets swapped -> must break the fidelity claim",
            "max_abs_vs_reference_kernel": mirr,
            "exceeds_fidelity_tolerance": mirr > FIDELITY_ATOL,
        },
        {
            "name": "reference_fidelity",
            "note": "unmodified upstream port (the arm that must pass)",
            "max_abs_vs_reference_kernel": base,
            "exceeds_fidelity_tolerance": base > FIDELITY_ATOL,
        },
    ]


def make_figure(rows: list[dict], figdir: pathlib.Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional
        return None
    figdir.mkdir(parents=True, exist_ok=True)
    n = [r["grid"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(
        n,
        [max(r["ordering_state_rel_l2_vs_textbook_ab"], 1e-18) for r in rows],
        "o-",
        label=r"state rel. $L_2$: fused ($CS$) vs textbook AB ($SC$)",
    )
    ax.loglog(
        n,
        [max(r["ordering_macro_rel_l2_vs_textbook_ab"], 1e-18) for r in rows],
        "s-",
        label=r"macro rel. $L_2$ ($\rho, u_x, u_y$): fused vs textbook AB",
    )
    ax.loglog(
        n,
        [max(r["fidelity_max_abs_vs_upstream_port"], 1e-18) for r in rows],
        "^-",
        label=r"max abs diff vs upstream NumPy port (fidelity)",
    )
    ax.loglog(
        n,
        [max(r["rough_field_ordering_state_rel_l2"], 1e-18) for r in rows],
        "d-",
        label=r"rough (white-noise) IC: state rel. $L_2$, fused vs AB",
    )
    ax.set_xlabel("grid $n$ (steps $\\propto n^2$, fixed physical time)")
    ax.set_ylabel("difference")
    ax.set_title("m29563: non-degenerate fidelity + operator-ordering audit")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = figdir / "fig4_ordering.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return str(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse ladder (CI smoke)")
    ap.add_argument("--out", default=str(HERE / "ordering_audit.json"))
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    ladder = [(24, 60), (32, 120), (48, 270)] if args.quick else [(32, 120), (48, 270), (64, 480)]

    rows = []
    for n, steps in ladder:
        row = audit_grid(n, steps)
        rows.append(row)
        print(
            f"[audit] n={n:3d} steps={steps:4d} "
            f"fidelity_max_abs={row['fidelity_max_abs_vs_upstream_port']:.3e} "
            f"ordering_state_rel={row['ordering_state_rel_l2_vs_textbook_ab']:.3e} "
            f"ordering_macro_rel={row['ordering_macro_rel_l2_vs_textbook_ab']:.3e} "
            f"equiv_metric(eq/non-eq)={row['equivalence_metric_rel_l2_equilibrium_ic']:.2e}/"
            f"{row['equivalence_metric_rel_l2_non_equilibrium_ic']:.2e} "
            f"rough_state_rel={row['rough_field_ordering_state_rel_l2']:.2e} "
            f"rough_1step_gap={row['rough_field_one_step_gap_rel_to_max_f']:.3f}"
        )

    orders = [
        _order(
            rows[i]["ordering_state_rel_l2_vs_textbook_ab"],
            rows[i + 1]["ordering_state_rel_l2_vs_textbook_ab"],
            rows[i]["grid"],
            rows[i + 1]["grid"],
        )
        for i in range(len(rows) - 1)
    ]
    ctrl = controls(rows[0]["grid"], rows[0]["steps"])

    out = pathlib.Path(args.out)
    fig = make_figure(rows, out.parent / "figures")
    result = {
        "anchor": "XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN",
        "mission": "m29563",
        "audit": "non-degenerate upstream fidelity + operator ordering",
        "why": (
            "the equilibrium IC makes C(f_eq)=f_eq, hence C(SC)^n f_eq=(CS)^n f_eq; "
            "the previous equivalence arm could therefore not distinguish the "
            "upstream ordering CS from the textbook ordering SC"
        ),
        "reference": {
            "upstream": "lbm-principles-practice/code chapter13/gpu/LBM.cu "
            "gpu_stream_collide_save (MIT, Krueger et al.)",
            "upstream_transliteration": "benchmarks/verified/fused_push_pull_aa_pattern/"
            "evidence/m17839/oss_port.py",
            "analytic": "closed-form Taylor-Green decay (run.py physics arm)",
        },
        "parameters": {
            "nu": NU,
            "tau": TAU,
            "u_max": U_MAX,
            "dtype": "float64",
            "boundary": "periodic",
            "perturbation_amplitude": 1.0e-3,
            "ladder": [{"grid": n, "steps": s} for n, s in ladder],
            "fidelity_atol": FIDELITY_ATOL,
            "ordering_min_rel": ORDERING_MIN_REL,
        },
        "rows": rows,
        "ordering_state_convergence_orders": orders,
        "controls": ctrl,
        "figures": ([{"name": "fig4_ordering.png", "path": fig}] if fig else []),
    }
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"[audit] wrote {out}")

    ok = (
        all(r["pass_fidelity"] for r in rows)
        and all(r["pass_ordering_visible"] for r in rows)
        and all(r["pass_degeneracy_broken"] for r in rows)
        and all(r["pass_rough_fidelity"] for r in rows)
    )
    ok = ok and all(
        c["exceeds_fidelity_tolerance"] for c in ctrl if c["name"] != "reference_fidelity"
    )
    print(f"[audit] VERDICT {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
