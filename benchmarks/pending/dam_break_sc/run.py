#!/usr/bin/env python3
"""B20 2D dam break (SCMP — Shan-Chen single-component) vs Martin & Moyce (1952).

Model: SC94 pseudopotential psi(rho) = 1 - exp(-rho), physical coupling
       G_eff = -5.0, tau = 1.0 — the exact configuration verified in
       benchmarks/verified/laplace_droplet (Laplace law 0.8%) and
       droplet_oscillation (+/-2.6%).  The library is called with G = +5.0
       (sign-flip workaround: the library SC neighbour sum gathers psi(x-c)
       backward, so G_lib = +5 realises the standard attractive SC94 model
       with G_eff = -5; see laplace_droplet README/gap file).

Discrete coexistence (measured from the same scheme, laplace_droplet):
  rho_l = 1.957, rho_v = 0.1596  -> density ratio ~12.3
  (continuum Maxwell values differ due to lattice discreteness — init only)

Setup: closed 2D box nx x ny, bounce-back walls on all four sides.
       Water column a x 2a in the bottom-left corner, gas elsewhere.
       Gravity -y as body force F = rho*g on both phases (the natural SC
       form).  For a two-phase fluid this is exactly equivalent to a
       liquid-only dam break with effective gravity
         g_eff = g*(1 - rho_v/rho_l) = 0.9184*g
       (the gas weight cancels in the momentum balance; incompressible
       limit).  Non-dimensional time uses the MARTIN & MOYCE definition
       (2026-09-29 correction — see the reference section below):
         T_MM      = t*sqrt(2*g/a)      <- primary, the M&M convention
         T_MM_geff = t*sqrt(2*g_eff/a)  <- secondary (buoyancy-reduced g)
         T_code    = t*sqrt(g/a)        <- the OLD/wrong axis, kept only as
                                           a provenance annotation

Diagnostics (every --sample-interval steps):
  X_toe  = x_front/a,   x_front = max x with rho > rho_mid in the bottom
           n_toe fluid rows (the M&M "toe" advancing on the floor)
  X_glob = global max x of liquid (any row)
  H      = h_left/(2a), h_left  = max y with rho > rho_mid at x in [1,4]
  max_u, mass drift (stability / conservation guards)

Reference (Martin & Moyce 1952, Phil. Trans. R. Soc. A 244, 312,
doi:10.1098/rsta.1952.0006).

*** TIME CONVENTION (decisive, 2026-09-29) ***

M&M use the dimensionless time

      T = t * sqrt(2 g / a),      X = x_front / a      (X(0) = 1)

where `a` is the initial column WIDTH (the column is a wide x 2a tall).
The sqrt(2 g / a) form follows from the shallow-water (Ritter) scaling and is
confirmed VERBATIM by Lethe's official post-processing script
(examples/multiphysics/dam-break/dam-break-2d.py):

      time_list = [x * ((2 * g / L1) ** 0.5) for x in time_list]
      x_list    = [x / L1 for x in x_list]

The repository kernel already uses this convention (dam_break.py:299,
dam_break_3d.py:500).  The three benchmark scripts
(bench_fs_2d.py / dam_break_sc/run.py / dam_break_3d_mm/run.py) instead used
T = t*sqrt(g/a) — a factor sqrt(2) too small.  THIS FILE WAS ONE OF THEM and
is fixed here.  All historical error numbers for this benchmark are therefore
on the wrong axis and have been recomputed (benchmarks/dam_break_mm_reference_recomputation/recompute_mm_errors.py,
benchmarks/pending/dam_break_recompute_mm.json).

Reference table (Lethe digitisation, x_exp/y_exp in dam-break-2d.py; identical
to the K&O/Trixi-family digitisation, T = t*sqrt(2g/a)):
    T = [0.00, 0.41, 0.84, 1.19, 1.43, 1.63, 1.82, 1.97, 2.20,
         2.32, 2.50, 2.64, 2.82, 2.96]
    Z = [1.00, 1.11, 1.23, 1.44, 1.67, 1.89, 2.11, 2.33, 2.56,
         2.78, 3.00, 3.22, 3.44, 3.67]
Checkpoints used below (linear interpolation of the table above):
    T=1.0 -> 1.326 ;  T=2.0 -> 2.360 ;  T=2.96 -> 3.670
NB: the last tabulated point is T=2.96, so that is used as the final
checkpoint (evaluating T=3 would require extrapolation — forbidden by the
repo "no extrapolation" standard).

Historical-tables note (for the record, both are superseded):
  * wrong table 1: {T=1 -> 1.5, T=2 -> 2.7} — mapped the M&M T=3 value (2.7)
    onto T=2 and used an unsourced T=1 value;
  * wrong table 2: {T=1 -> 1.1, T=2 -> 1.8, T=3 -> 2.7} — a coarse digitisation
    valid only on the t*sqrt(g/a) axis.
The final +50~82% errors historically reported here were the product of a
DOUBLE error: wrong axis (missing sqrt2) AND wrong table.

Pass criteria (repo standard, real runs only, no extrapolation):
  1. fine grid (a=80): |X_sim - X_ref|/X_ref <= 3% at T=1, T=2 and T=2.96
     (all on the M&M axis T_MM = t*sqrt(2g/a))
  2. two-grid convergence: a=40 vs a=80 within 3% at the checkpoints

Usage: python run.py --a 80 --g 2e-4 --steps 1600 --device cpu [--out DIR]
       (1600 steps reaches T_MM = 3.13 at a=80 and 4.43 at a=40, i.e. safely
        past the last checkpoint T_MM = 2.96)

Forcing scheme (2026-09-29): --forcing velocity_shift (default, historical
       velocity-shifted SC force) or --forcing guo (Guo 2002 source term +
       half-force-corrected velocity).  NB: with the correct mass-conserving
       Guo source term the two schemes give essentially the same front; the
       earlier "Guo is the decisive lever" claim came from a non-mass-conserving
       prototype and is retracted (see README.md section 0c).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <repo>/benchmarks

import numpy as np
import torch
from compile_route import add_compile_mode_arg, compile_mode_from_args, route_step  # noqa: E402

torch.set_num_threads(32)

from tensorlbm.boundaries import bounce_back_cells  # noqa: E402
from tensorlbm.d2q9 import equilibrium, macroscopic  # noqa: E402
from tensorlbm.multiphase import collide_sc_single_component, psi_exp  # noqa: E402
from tensorlbm.solver import advance_populations, stream  # noqa: E402


def psi_sqrt(rho: torch.Tensor) -> torch.Tensor:
    """Alternative SCMP pseudopotential ψ(ρ) = √ρ (van der Waals-like loop)."""
    return torch.sqrt(torch.clamp(rho, min=0.0))


CS2 = 1.0 / 3.0
G_LIB = 5.0  # library argument (sign-flipped convention, see laplace_droplet)
G_EFF = -5.0  # physical standard-convention SC94 coupling
TAU = 1.0
PSI_FN = psi_exp  # SCMP pseudopotential (CLI --psi overrides)
FORCING = "velocity_shift"  # Guo source-term forcing opt-in (CLI --forcing)
FORCE_SCHEME = "standard"  # interaction-force discretisation (CLI --force-scheme)
WALL_PSI = None  # None = historical dry wall (psi->0 at solid); float = wetting wall
RHO_L, RHO_V = 1.957, 0.1596  # discrete coexistence (measured)
RHO_MID = 0.5 * (RHO_L + RHO_V)
W_INT = 3.0  # interface width (cells) for the tanh initial condition

# Martin & Moyce (1952) reference checkpoints on the CORRECT M&M axis
# T_MM = t*sqrt(2 g / a)  (Lethe digitisation, linear interpolation):
#     T=1.0 -> 1.326 ;  T=2.0 -> 2.360 ;  T=2.96 -> 3.670
# Historical wrong tables (for the record):
#   {1.0: 1.5, 2.0: 2.7}         -- mapped M&M's T=3 value onto T=2
#   {1.0: 1.1, 2.0: 1.8, 3.0: 2.7} -- coarse digitisation, only valid on the
#                                    old t*sqrt(g/a) axis
MM = {1.0: 1.326, 2.0: 2.360, 2.96: 3.670}


def init_rho(nx: int, ny: int, a: float, device: torch.device) -> torch.Tensor:
    """tanh water column: liquid rho_l inside x<a, y<2a; gas rho_v outside."""
    ys = torch.arange(ny, dtype=torch.float32, device=device)
    xs = torch.arange(nx, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    inside = (xx < a) & (yy < 2.0 * a)
    dist_in = torch.minimum(a - xx, 2.0 * a - yy)
    # Outside distance: NEGATIVE everywhere outside (so tanh -> gas).
    # NB: the historical ``min(xx-a, yy-2a)`` was positive in the top-right
    # quadrant (xx>a & yy>2a), wrongly seeding ~10k cells as liquid and giving
    # an average density of 0.89 (above coexistence) -> whole box separated as
    # liquid.  Use the true (signed) Euclidean distance to the box edge:
    dx = torch.clamp(xx - a, min=0.0)
    dy = torch.clamp(yy - 2.0 * a, min=0.0)
    dist_out = -torch.sqrt(dx * dx + dy * dy)
    dist = torch.where(inside, dist_in, dist_out)
    rho = RHO_V + 0.5 * (RHO_L - RHO_V) * (1.0 + torch.tanh(dist / W_INT))
    return rho.clamp(min=1e-3)


def wall_mask(nx: int, ny: int, device: torch.device) -> torch.Tensor:
    """Closed-box wall ring (bounce-back on all four sides)."""
    mask = torch.zeros((ny, nx), dtype=torch.bool, device=device)
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True
    return mask


def measure(f: torch.Tensor, a: float, n_toe: int) -> dict:
    """Front/height/mass/velocity diagnostics (rho-mid threshold)."""
    rho = f.sum(dim=0)
    liq = rho > RHO_MID
    # M&M toe: rightmost liquid cell in the bottom band of the fluid region.
    # NB: the cells immediately above the floor (rows 1-2) form a ~2-cell
    # density-depleted layer from the no-slip bounce-back wall (psi is zeroed
    # at the solid so the wall pulls no fluid), so sampling rows 1..n_toe made
    # X_toe flicker to 0.  Sample the bottom 1/8 of the box from row 3 up —
    # this is the physically coherent floor toe (rows 3..ny/8 agree to ~1 cell).
    lo = 3
    hi = max(lo + 3, liq.shape[0] // 8)
    toe = liq[lo:hi, 1:-1]
    cols = toe.any(dim=0).nonzero(as_tuple=True)[0]
    x_toe = float(cols.max().item()) if cols.numel() > 0 else 0.0
    # global front: rightmost liquid cell anywhere (fluid region)
    cols_g = liq[1:-1, 1:-1].any(dim=0).nonzero(as_tuple=True)[0]
    x_glob = float(cols_g.max().item()) if cols_g.numel() > 0 else 0.0
    # residual column height at the left wall (columns x=1..4)
    left = liq[1:-1, 1:5].any(dim=1).nonzero(as_tuple=True)[0]
    h_left = float(left.max().item()) + 1.0 if left.numel() > 0 else 0.0
    _, ux, uy = macroscopic(f)
    umag = torch.sqrt(ux * ux + uy * uy)
    return {
        "x_toe": x_toe,
        "x_glob": x_glob,
        "h_left": h_left,
        "max_u": float(umag.max().item()),
        "rho_min": float(rho.min().item()),
        "rho_max": float(rho.max().item()),
        "mass": float(rho.sum().item()),
    }


def interp_x(recs: list[dict], Tq: float, key: str = "T_MM") -> float:
    """Linear interpolation of X(T) at Tq from the sampled history (real data).

    ``key`` selects the dimensionless-time axis (T_MM primary, T_MM_geff
    secondary, T_code for the legacy axis).
    """
    Ts = np.array([r[key] for r in recs])
    Xs = np.array([r["X_toe"] for r in recs])
    if Tq <= Ts[0]:
        return float(Xs[0])
    if Tq >= Ts[-1]:
        return float(Xs[-1])
    i = int(np.searchsorted(Ts, Tq))
    t0, t1, x0, x1 = Ts[i - 1], Ts[i], Xs[i - 1], Xs[i]
    return float(x0 + (x1 - x0) * (Tq - t0) / (t1 - t0))


def run_case(
    a: float,
    g: float,
    max_steps: int,
    sample_interval: int,
    device: torch.device,
    compile_mode: str | None,
    out: Path,
) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    nx = int(round(6.4 * a))
    ny = int(round(3.2 * a))
    n_toe = max(2, ny // 64)

    rho0 = init_rho(nx, ny, a, device)
    mass0 = float(rho0.sum().item())
    zero = torch.zeros_like(rho0)
    f = equilibrium(rho0, zero, zero)
    wall = wall_mask(nx, ny, device)

    g_eff = g * (1.0 - RHO_V / RHO_L)
    # --- M&M time convention (decisive fix, 2026-09-29) -------------------
    #   T_MM      = t*sqrt(2*g/a)      primary  (Martin & Moyce / Lethe)
    #   T_MM_geff = t*sqrt(2*g_eff/a)  secondary (buoyancy-reduced gravity)
    #   T_code    = t*sqrt(g/a)        OLD wrong axis, kept for provenance
    sqrt_2ga = math.sqrt(2.0 * g / a)
    sqrt_2geff_a = math.sqrt(2.0 * g_eff / a)
    sqrt_ga = math.sqrt(g / a)  # legacy code axis, annotation only

    def collision(f):
        return collide_sc_single_component(
            f,
            G=G_LIB,
            tau=TAU,
            psi_fn=PSI_FN,
            gy=-g,
            solid_mask=wall,
            wall_psi=WALL_PSI,
            forcing=FORCING,
            scheme=FORCE_SCHEME,
        )

    def _step(f):
        return advance_populations(
            f,
            collision=collision,
            streaming=stream,
            boundary=lambda streamed, post: bounce_back_cells(streamed, wall),
        )

    step_fn = route_step(_step, compile_mode, name=f"dam_break_sc[a={a:.0f}]")

    hist: list[dict] = []
    for step in range(1, max_steps + 1):
        f = step_fn(f)
        if step % sample_interval == 0:
            m = measure(f, a, n_toe)
            if (
                m["rho_min"] < 0.0
                or not math.isfinite(m["rho_min"])
                or not math.isfinite(m["rho_max"])
            ):
                raise RuntimeError(f"a={a:.0f}: NaN/negative rho at step {step}")
            rec = {
                "step": step,
                "T_MM": float(step) * sqrt_2ga,
                "T_MM_geff": float(step) * sqrt_2geff_a,
                "T_code": float(step) * sqrt_ga,
                "X_toe": m["x_toe"] / a,
                "X_glob": m["x_glob"] / a,
                "H": m["h_left"] / (2.0 * a),
                "max_u": m["max_u"],
                "rho_min": m["rho_min"],
                "rho_max": m["rho_max"],
                "mass_drift": abs(m["mass"] - mass0) / mass0,
            }
            hist.append(rec)
            print(
                f"  a={a:6.0f} step={step:6d} T_MM={rec['T_MM']:6.3f} "
                f"X_toe={rec['X_toe']:6.3f} X_glob={rec['X_glob']:6.3f} "
                f"H={rec['H']:5.3f} max_u={rec['max_u']:7.4f} md={rec['mass_drift']:.1e}",
                flush=True,
            )

    # checkpoint errors on the M&M axis T_MM (primary) and T_MM_geff (secondary)
    ck = {}
    for Tq, Xref in MM.items():
        x_mm = interp_x(hist, Tq, "T_MM")
        x_geff = interp_x(hist, Tq, "T_MM_geff")
        ck[f"T{Tq:g}"] = {
            "X_ref": Xref,
            "X_sim_T_MM": round(x_mm, 6),
            "X_sim_T_MM_geff": round(x_geff, 6),
            "err_pct_T_MM": round(100.0 * (x_mm - Xref) / Xref, 3),
            "err_pct_T_MM_geff": round(100.0 * (x_geff - Xref) / Xref, 3),
            "pass_le_3pct_T_MM": abs(x_mm - Xref) / Xref <= 0.03,
        }

    final = {
        "a": a,
        "nx": nx,
        "ny": ny,
        "g": g,
        "g_eff": g_eff,
        "max_steps": max_steps,
        "sample_interval": sample_interval,
        "time_convention": "T_MM = t*sqrt(2*g/a)  (Martin & Moyce 1952; Lethe digitisation)",
        "T_max_MM": float(hist[-1]["T_MM"]),
        "T_max_MM_geff": float(hist[-1]["T_MM_geff"]),
        "T_max_code": float(hist[-1]["T_code"]),
        "max_u_max": float(max(r["max_u"] for r in hist)),
        "mass_drift_max": float(max(r["mass_drift"] for r in hist)),
        "checkpoints": ck,
        "dt_s": time.perf_counter() - t0,
    }
    return final, hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=80.0)
    ap.add_argument("--g", type=float, default=2e-4)
    ap.add_argument(
        "--steps",
        type=int,
        default=1600,
        help="steps; 1600 reaches T_MM=3.13 at a=80 (>= last checkpoint T_MM=2.96)",
    )
    ap.add_argument("--sample-interval", type=int, default=20)
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--out", default="")
    # Optional SC configuration override (defaults = the laplace_droplet-verified
    # case).  Exposed only to study the density-ratio dependence of the front
    # (M&M water/air ~800; this SC94 exponential potential gives ~13 at G=5).
    ap.add_argument(
        "--g-coupling",
        type=float,
        default=5.0,
        dest="g_coupling",
        help="SC library coupling G (default 5.0 -> rho_l/rho_v ~ 13)",
    )
    ap.add_argument("--rho-l", type=float, default=1.957, dest="rho_l")
    ap.add_argument("--rho-v", type=float, default=0.1596, dest="rho_v")
    ap.add_argument("--tau", type=float, default=1.0, help="BGK relaxation time (nu = (tau-0.5)/3)")
    ap.add_argument(
        "--psi-wall",
        type=float,
        default=None,
        dest="psi_wall",
        help="wall pseudopotential: None (default) = historical dry "
        "wall; e.g. 0.4 = partially wetting wall (removes the "
        "artificial floor density-depletion layer)",
    )
    ap.add_argument(
        "--psi",
        choices=["exp", "sqrt"],
        default="exp",
        dest="psi",
        help="SCMP pseudopotential form: exp (SC94, default) or "
        "sqrt (psi=sqrt(rho), van der Waals-like loop)",
    )
    ap.add_argument(
        "--forcing",
        choices=["velocity_shift", "guo"],
        default="velocity_shift",
        dest="forcing",
        help="SC force coupling scheme: velocity_shift (default, "
        "historical) or guo (Guo 2002 source term + half-force "
        "velocity correction; removes the interface spurious "
        "force that lags the late-time dam-break front)",
    )
    ap.add_argument(
        "--force-scheme",
        choices=["standard", "pressure_tensor", "pressure_tensor_cd"],
        default="standard",
        dest="force_scheme",
        help="interaction-force discretisation: standard (default, "
        "historical SC D2Q9 stencil); pressure_tensor "
        "(Ramshaw-Phathanapirom divergence form F=-(G/2)*sum_i "
        "w_i*psi^2(x-c_i)*c_i on the isotropic D2Q9 stencil -> "
        "exactly zero net force / Newton-3); pressure_tensor_cd "
        "(central-difference psi^2 gradient -> exactly curl-free "
        "but UNSTABLE at a=80, record only)",
    )
    add_compile_mode_arg(ap)
    args = ap.parse_args()
    compile_mode = compile_mode_from_args(args)

    global G_LIB, RHO_L, RHO_V, RHO_MID, TAU, WALL_PSI, PSI_FN, FORCING
    global FORCE_SCHEME
    G_LIB = args.g_coupling
    TAU = args.tau
    WALL_PSI = args.psi_wall
    PSI_FN = psi_exp if args.psi == "exp" else psi_sqrt
    FORCING = args.forcing
    FORCE_SCHEME = args.force_scheme
    RHO_L = args.rho_l
    RHO_V = args.rho_v
    RHO_MID = 0.5 * (RHO_L + RHO_V)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print(f"WARN: {args.device} unavailable, falling back to cpu")
        device = torch.device("cpu")

    out = Path(args.out) if args.out else Path(__file__).resolve().parent
    out.mkdir(parents=True, exist_ok=True)

    final, hist = run_case(
        args.a, args.g, args.steps, args.sample_interval, device, compile_mode, out
    )
    print(
        f"\n  RESULT a={final['a']:.0f} (axis T_MM = t*sqrt(2g/a)): "
        + "  ".join(
            f"T={Tq:g}: X={final['checkpoints'][f'T{Tq:g}']['X_sim_T_MM']:.3f} "
            f"(err_MM={final['checkpoints'][f'T{Tq:g}']['err_pct_T_MM']:+.2f}%, "
            f"err_MM_geff={final['checkpoints'][f'T{Tq:g}']['err_pct_T_MM_geff']:+.2f}%)"
            for Tq in MM
        )
    )

    case_id = f"a{int(args.a)}"
    if args.forcing != "velocity_shift" or args.force_scheme != "standard":
        case_id += f"_{args.force_scheme}_{args.forcing}_G{args.g_coupling:g}_tau{args.tau:g}"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"hist_{case_id}.csv").write_text(
        "step,T_MM,T_MM_geff,T_code,X_toe,X_glob,H,max_u,rho_min,rho_max,mass_drift\n"
        + "\n".join(
            f"{r['step']},{r['T_MM']:.8f},{r['T_MM_geff']:.8f},{r['T_code']:.8f},"
            f"{r['X_toe']:.8f},"
            f"{r['X_glob']:.8f},{r['H']:.8f},{r['max_u']:.8e},{r['rho_min']:.8e},"
            f"{r['rho_max']:.8e},{r['mass_drift']:.8e}"
            for r in hist
        )
        + "\n",
        encoding="utf-8",
    )
    (out / f"case_{case_id}.json").write_text(
        json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Saved -> {out / f'case_{case_id}.json'}  ({final['dt_s']:.0f}s)")


if __name__ == "__main__":
    main()
