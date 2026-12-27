#!/usr/bin/env python3
"""LBM-SPHERE-DRAG-SN-R3 benchmark runner (R3 cluster re-run).

D3Q19 BGK + BFL interpolated smooth wall + wet-node momentum-exchange ledger.

R3 = fresh full re-run of the R2-fixed configuration on the cluster:
  * force measurement: library-verified BFL (Boundary Force Ledger)
    momentum-exchange kernel tensorlbm.bfl_common.bfl_force_ledger_sparse
    (same kernel as the verified LBM-SPHERE-DRAG-SN-RE100 tier);
  * domain 8D x 7D x 7D (320 x 280 x 280, 1.6% blockage);
  * lattice params tau=0.56 / nu=0.02 / u_in=0.05 (Re=100 anchored);
  * 12000 steps (drag converges by ~8000).

R2's cluster job cj9418 never actually ran (node git-checkout failure on a
branch that was never pushed; queue recorded a false "succeeded").  R3 stages
the worktree code directly (stage_dir) so the run is self-contained.

R3.1 (this revision) adds checkpoint/resume to the runner.  The full 12000-step
run costs ~140-200 CPU-h, which exceeds the cluster's 7200 s wall-clock limit
on a single 96-128 core job (cj16039 orphan died with no results).  With
``--ckpt_every``/``--resume`` the run can be split across consecutive cluster
jobs; a resumed run executes the identical op sequence from the checkpointed
state, so the sampled force history is unchanged (regression test:
tests/test_lbm_sphere_drag_sn_r3.py).

Physics: uniform flow past a sphere, Re = U*D/nu = 100.
Observable: total drag coefficient Cd = Fx / (0.5*rho*U^2*pi*R^2),
window-mean over the last `window_frac` of sampled steps.

Reference (pre-registered, see case.json):
    Cd_ref(Re=100) = 24/100*(1 + 0.15*100^0.687) = 1.0917310910948732
    (Schiller-Naumann 1933; Clift, Grace & Weber 1978 Table 3.2.
     The R3 spec sheet listed 1.087, a rounded table value 0.43% below the
     exact formula value; per task protocol the verified formula value is
     used for the verdict and the correction is recorded in verdict.notes.)

Usage (one-click reproduce, per case.json suggested_command):
    PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-R3/run.py \
        --D 40 --Re 100 --steps 12000 --device cpu --threads 128

Split run across two cluster jobs (each < 7200 s wall clock):
    ... run.py --D 40 --Re 100 --steps 12000 --device cpu --threads 96 \
        --ckpt_every 1000 --steps 6000          # job 1 (writes ckpt_step6000.pt)
    ... run.py --D 40 --Re 100 --steps 12000 --device cpu --threads 96 \
        --resume ckpt_step6000.pt               # job 2 (continues to 12000)
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorlbm.bfl_common import (  # noqa: E402
    bfl_bounce_back_sparse,
    bfl_boundary_link_indices,
    bfl_force_ledger_sparse,
)
from tensorlbm.boundaries3d import (  # noqa: E402
    bounce_back_cells_3d,
    far_field_bc_3d,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d_low_memory  # noqa: E402
from tensorlbm.interpolated_bc import compute_q_sphere  # noqa: E402
from tensorlbm.solver3d import (  # noqa: E402
    collide_bgk3d,
    correct_mass3d,
    stream3d_roll,
)

# Configuration keys that must match between a run and its resume target.
# Physics-defining parameters only.  ``steps``/``warmup`` are deliberately
# NOT checked: in the split-run workflow the sub-run that wrote the
# checkpoint used its own (shorter) steps/warmup, and the resumed run
# re-derives the full-run sample grid (checkpoint samples before the full
# warmup are dropped, see run_case).  The physics up to the checkpoint step
# is identical either way (sampling never affects the state evolution).
CKPT_META_KEYS = (
    "D",
    "Re",
    "tau",
    "nu",
    "u_in",
    "nx",
    "ny",
    "nz",
    "sample",
    "window_frac",
    "tol",
)


def cd_ref_schiller_naumann(re: float) -> float:
    """Schiller-Naumann drag correlation (pre-registered reference)."""
    return 24.0 / re * (1.0 + 0.15 * re**0.687)


def build_sphere_solid(
    nx: int, ny: int, nz: int, cx: float, cy: float, cz: float, r: float, dev: torch.device
) -> torch.Tensor:
    """Voxelised sphere mask (node position inside radius r).

    R3.1 fix: the mask MUST use the same node-position convention as the BFL
    q field (tensorlbm.interpolated_bc.compute_q_sphere tests node (i, j, k)
    at integer position (i, j, k)).  The previous cell-centre (+0.5) test
    described a surface offset by half a cell from the q-field surface, so
    ~2000 surface cells were solid in one convention and fluid in the other
    (leaky boundary -> systematically low drag, Cd 0.697 vs verified 1.122).
    """
    z = torch.arange(nz, dtype=torch.float32, device=dev)
    y = torch.arange(ny, dtype=torch.float32, device=dev)
    x = torch.arange(nx, dtype=torch.float32, device=dev)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
    return ((xx - cx) ** 2 + (yy - cy) ** 2 + (zz - cz) ** 2) < r * r


def _save_ckpt(
    path: Path,
    f: torch.Tensor,
    step: int,
    hist: list,
    meta: dict,
    target_mass: float,
    initial_mass: float,
    last_fx: float,
) -> None:
    """Persist the full simulation state (atomic write via tmp+rename)."""
    payload = {
        "f": f.detach().cpu().contiguous(),
        "step": int(step),
        "hist": hist,
        "meta": meta,
        "target_mass": float(target_mass),
        "initial_mass": float(initial_mass),
        # x-force at the checkpoint step: lets a resumed run re-insert the
        # boundary sample if the full run's sample grid includes it but the
        # sub-run's grid did not (keeps the resumed hist exact).
        "last_fx": float(last_fx),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_ckpt(
    path: Path, meta: dict, dev: torch.device
) -> tuple[torch.Tensor, int, list, float, float, float]:
    """Load a checkpoint and verify its configuration matches this run."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    ckpt_meta = payload["meta"]
    bad = [k for k in CKPT_META_KEYS if ckpt_meta.get(k) != meta.get(k)]
    if bad:
        raise ValueError(
            f"checkpoint {path} config mismatch on keys {bad}: "
            f"ckpt={ {k: ckpt_meta.get(k) for k in bad} } vs run={ {k: meta.get(k) for k in bad} }"
        )
    f = payload["f"].to(device=dev, dtype=torch.float32).contiguous()
    return (
        f,
        int(payload["step"]),
        list(payload["hist"]),
        float(payload["target_mass"]),
        float(payload["initial_mass"]),
        float(payload.get("last_fx", float("nan"))),
    )


def run_case(args) -> dict:
    # Heterogeneous cluster nodes: "auto" picks CUDA when available, else CPU.
    dev_name = args.device
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_name)
    torch.set_num_threads(max(1, args.threads))

    D = args.D
    Re = args.Re
    steps = args.steps
    R = D / 2.0

    # Lattice params anchored on Re: pick a stable tau, derive nu and u.
    tau = args.tau if args.tau is not None else 0.56
    nu = (tau - 0.5) / 3.0
    u_in = Re * nu / D
    re_eff = u_in * D / nu

    # Domain: lat/up/down in units of D (verified tier: 7/8/7 -> 1.6% blockage).
    nx = int(round((args.up + 1.0 + args.down) * D))
    ny = int(round((args.lat + 1.0 + args.lat) * D))
    nz = int(round((args.lat + 1.0 + args.lat) * D))
    # R3.1 fix: sphere centre at up*D + R from the inlet (verified W8-A
    # geometry: 3D upstream / 4D downstream padding).  The previous nx/2
    # placement gave 3.5D/3.5D, not the specified 3D/4D.
    cx = args.up * D + R
    cy, cz = ny / 2.0, nz / 2.0

    solid = build_sphere_solid(nx, ny, nz, cx, cy, cz, R, dev)
    n_solid = int(solid.sum().item())

    # BFL interpolated smooth wall (fractional-distance q field) + sparse links
    bfl_mask, bfl_q = compute_q_sphere(nx, ny, nz, cx, cy, cz, R, dev)
    links = bfl_boundary_link_indices(bfl_mask, bfl_q, lattice="D3Q19")
    n_links = int(links.n_links)
    del bfl_mask, bfl_q

    warmup = int(steps * args.warmup_frac)
    sample = max(1, args.sample)
    sample_set = set(range(max(warmup, sample), steps + 1, sample))

    meta = {
        "D": D,
        "Re": Re,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "steps": steps,
        "warmup": warmup,
        "sample": sample,
        "window_frac": args.window_frac,
        "tol": args.tol,
    }

    bench_dir = Path(__file__).parent
    out_dir = Path(args.out_dir) if args.out_dir else bench_dir
    if not out_dir.is_absolute():
        out_dir = (bench_dir / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out_dir
    if not ckpt_dir.is_absolute():
        ckpt_dir = (bench_dir / ckpt_dir).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    A = math.pi * R * R
    dpS = 0.5 * u_in**2 * A  # dynamic-pressure reference (rho=1)

    # --- resume or fresh start ---------------------------------------------
    start_step = 1
    hist: list = []
    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.is_absolute():
            ckpt_path = (out_dir / ckpt_path).resolve()
        f, done_step, hist, target_mass, initial_mass, ckpt_last_fx = _load_ckpt(
            ckpt_path, meta, dev
        )
        if done_step >= steps:
            raise ValueError(
                f"checkpoint {ckpt_path} already at step {done_step} >= steps {steps}; nothing to resume"
            )
        # Keep only checkpoint samples that lie on THIS run's sample grid:
        # the sub-run that wrote the checkpoint used its own (shorter)
        # warmup, so its early samples (and, if the grids are offset, any
        # off-grid samples) are not part of the full run's sample grid.
        # Filtering makes the resumed hist identical to a continuous run's.
        hist = [e for e in hist if e["step"] in sample_set]
        # Re-insert the boundary sample if the full run's grid includes the
        # checkpoint step but the sub-run's grid did not record it.
        if done_step in sample_set and all(e["step"] != done_step for e in hist):
            hist.append({"step": done_step, "fx": ckpt_last_fx, "cd": ckpt_last_fx / dpS})
            hist.sort(key=lambda e: e["step"])
        start_step = done_step + 1
        print(
            f"[resume] loaded {ckpt_path} at step {done_step}; continuing from {start_step}",
            flush=True,
        )
    else:
        # Initial condition: uniform flow (equilibrium) everywhere.
        ones = torch.ones(nz, ny, nx, dtype=torch.float32, device=dev)
        f = equilibrium3d(
            ones,
            torch.full((nz, ny, nx), u_in, dtype=torch.float32, device=dev),
            torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
            torch.zeros(nz, ny, nx, dtype=torch.float32, device=dev),
            device=dev,
        )
        target_mass = float(f.sum().item())
        initial_mass = target_mass

    bc_config = {"far_field_faces": ["y-", "y+", "z-", "z+"], "periodic_faces": []}
    far_field_fn = functools.partial(far_field_bc_3d, bc_config=bc_config)

    finite = True
    diverged_at = None
    last_fx = float("nan")
    t0 = time.time()
    print(
        f"[LBM-SPHERE-DRAG-SN-R3] D={D} Re={Re} tau={tau} nu={nu:.5f} u_in={u_in:.5f}", flush=True
    )
    print(f"  domain={nx}x{ny}x{nz} (x,y,z)  solid={n_solid}  bfl_links={n_links}", flush=True)
    print(
        f"  blockage={math.pi * R * R / (ny * nz) * 100:.2f}%  steps={steps} "
        f"warmup={warmup} sample={sample} start_step={start_step}",
        flush=True,
    )

    for step in range(start_step, steps + 1):
        f = collide_bgk3d(f, tau=tau)
        f = bounce_back_cells_3d(f, solid)
        f_pre = f.clone()
        f = stream3d_roll(f)
        f = far_field_fn(f, u_in)
        force3, _ = bfl_force_ledger_sparse(f, f_pre, links)
        f = bfl_bounce_back_sparse(f, f_pre, links)
        del f_pre
        last_fx = float(force3[0].item())

        if step in sample_set:
            hist.append(
                {
                    "step": step,
                    "fx": float(force3[0].item()),
                    "cd": float(force3[0].item()) / dpS,
                }
            )

        if step % 200 == 0:
            f = correct_mass3d(f, target_mass)
        if step % 500 == 0:
            if not bool(torch.isfinite(f).all()):
                finite = False
                diverged_at = step
                break
            el = time.time() - t0
            last_cd = hist[-1]["cd"] if hist else float("nan")
            print(
                f"  step {step}/{steps} ({el:.0f}s, {el / step * 1000:.0f} ms/step) "
                f"last_cd={last_cd:.4f}",
                flush=True,
            )

        # Checkpoint (also at the final step, so a kill between the last
        # periodic ckpt and the results write loses at most one interval).
        if args.ckpt_every > 0 and (step % args.ckpt_every == 0 or step == steps):
            _save_ckpt(
                ckpt_dir / f"ckpt_step{step}.pt",
                f,
                step,
                hist,
                meta,
                target_mass,
                initial_mass,
                last_fx,
            )

    # Observable: window-mean Cd over the last `window_frac` of samples.
    n_win = max(1, int(len(hist) * args.window_frac))
    win = hist[-n_win:]
    cd_window = float(np.mean([e["cd"] for e in win]))
    cd_prev = (
        float(np.mean([e["cd"] for e in hist[-2 * n_win : -n_win]]))
        if len(hist) >= 2 * n_win
        else None
    )
    drift_pct = (cd_window - cd_prev) / cd_prev * 100.0 if cd_prev else None
    cd_ref = cd_ref_schiller_naumann(re_eff)
    rel_err = (cd_window - cd_ref) / cd_ref
    fx_avg = float(np.mean([e["fx"] for e in win]))
    mass_end = float(f.sum().item())

    # --- R3 report instrumentation (no physics change) ---------------------
    # 1) full Cd history for the convergence figure
    # 2) mid-plane (y = ny/2) velocity slice at the final step for the
    #    field-contour figure
    with open(out_dir / "cd_history.json", "w") as fh:
        json.dump({"case": "LBM-SPHERE-DRAG-SN-R3", "history": hist}, fh)

    rho, ux, uy, uz = macroscopic3d_low_memory(f)
    midy = ny // 2
    speed = torch.sqrt(ux**2 + uy**2 + uz**2)
    np.savez_compressed(
        out_dir / "velocity_slice_midy.npz",
        ux=ux[:, midy, :].cpu().numpy(),
        uy=uy[:, midy, :].cpu().numpy(),
        uz=uz[:, midy, :].cpu().numpy(),
        speed=speed[:, midy, :].cpu().numpy(),
        rho=rho[:, midy, :].cpu().numpy(),
        D=np.float64(D),
        R=np.float64(R),
        nx=np.int64(nx),
        ny=np.int64(ny),
        nz=np.int64(nz),
        step=np.int64(steps if finite else (diverged_at or 0)),
    )
    del rho, ux, uy, uz, speed

    result = {
        "case": "LBM-SPHERE-DRAG-SN-R3",
        "round": 3,
        "D": D,
        "Re": Re,
        "re_eff": re_eff,
        "tau": tau,
        "nu": nu,
        "u_in": u_in,
        "domain": f"{nx}x{ny}x{nz}",
        "blockage_pct": math.pi * R * R / (ny * nz) * 100.0,
        "solid_cells": n_solid,
        "bfl_links": n_links,
        "steps": steps if finite else diverged_at,
        "diverged": not finite,
        "warmup": warmup,
        "n_samples": len(hist),
        "n_window": n_win,
        "Fx_avg": fx_avg,
        "Cd": cd_window,
        "Cd_prev_window": cd_prev,
        "drift_pct": drift_pct,
        "Cd_ref": cd_ref,
        "Cd_ref_spec_original": 1.087,
        "rel_error": rel_err,
        "rel_error_vs_spec_1p087": (cd_window - 1.087) / 1.087,
        "within_tol": abs(rel_err) <= args.tol,
        "mass_drift": (mass_end - initial_mass) / initial_mass,
        "resumed_from": (start_step - 1) if args.resume else None,
        "ckpt_every": args.ckpt_every,
        "device": str(dev),
        "sim_time_s": time.time() - t0,
    }

    with open(out_dir / "results.json", "w") as fh:
        json.dump(result, fh, indent=2)
    print(
        f"\nResult: Cd={cd_window:.6f}  Ref={cd_ref:.6f}  "
        f"rel_err={rel_err * 100:+.3f}%  within_{args.tol * 100:.0f}%="
        f"{abs(rel_err) <= args.tol}",
        flush=True,
    )
    print(f"Verdict: {'PASS' if abs(rel_err) <= args.tol else 'FAIL'}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=int, default=40)
    ap.add_argument("--Re", type=int, default=100)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument(
        "--tau", type=float, default=None, help="lattice relaxation time (default 0.56, stable)"
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="cpu | cuda | auto (auto: cuda if available, else cpu)",
    )
    ap.add_argument("--threads", type=int, default=128)
    ap.add_argument(
        "--lat",
        type=float,
        default=3.0,
        help="lateral padding in units of D (verified tier: 3 -> 7D box)",
    )
    ap.add_argument(
        "--up", type=float, default=3.0, help="upstream padding in units of D (verified tier: 3)"
    )
    ap.add_argument(
        "--down",
        type=float,
        default=4.0,
        help="downstream padding in units of D (verified tier: 4)",
    )
    ap.add_argument("--warmup_frac", type=float, default=0.5)
    ap.add_argument("--window_frac", type=float, default=0.2)
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument(
        "--ckpt_every",
        type=int,
        default=1000,
        help="save a checkpoint every N steps (0 disables; a final ckpt is always saved)",
    )
    ap.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint file (ckpt_stepN.pt) to continue from",
    )
    ap.add_argument(
        "--ckpt_dir",
        type=str,
        default=None,
        help="directory for checkpoint files (default: this benchmark dir)",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="directory for results.json/cd_history.json/velocity slice (default: this benchmark dir)",
    )
    args = ap.parse_args()
    run_case(args)


if __name__ == "__main__":
    main()
