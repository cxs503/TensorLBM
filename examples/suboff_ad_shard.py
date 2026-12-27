"""Sharded differentiable SUBOFF drag: equivalence table against the single-process rollout.

Runs the single-process reference (:func:`tensorlbm.suboff_ad.suboff_bare_hull_rollout`) and the
z-slab sharded rollout of :mod:`tensorlbm.suboff_ad_shard` for several rank counts, prints the
relative deviations of the per-step force, of the loss and of the seven shape gradients, and writes
the raw numbers as JSON.

    python examples/suboff_ad_shard.py --L 12 --steps 4 --world-sizes 1,2,4 \
        --fd-rel-list 1e-3,1e-4 --out docs/evidence/ad_shard1/equivalence_container.json

Central differences of the simulated drag (fp64) at several relative steps are the independent
reference of the gradient itself; their deviation from the AD gradient is the truncation error of
the difference, which shrinks as ``h^2``.

``--sdf-dtype float64`` evaluates the SDF -> fluid-weight map (and hence its derivative) in fp64
while the state stays fp32; ``--sdf-dtype`` empty keeps the literal configuration (SDF in the state
dtype).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import spawn_sharded

TOL = {
    "float32": {"fx": 1e-6, "grad": 1e-4},
    "float64": {"fx": 1e-12, "grad": 1e-10},
}


def rel(a, b):
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def cfg_dict(L, steps, dtype, **over):
    cfg = {
        "L": L,
        "n_steps": steps,
        "device": "cpu",
        "dtype": dtype,
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "checkpoint": False,
        "mults": {},
    }
    cfg.update(over)
    return cfg


def make_geom(cfg, mults=None, sdf_dtype=None):
    """The rollout geometry; with *sdf_dtype* the SDF -> weight map is evaluated in that precision
    and the weight is cast to the state dtype (the same construction as the sharded rollout)."""
    mults = cfg.mults if mults is None else mults
    if sdf_dtype is None or getattr(torch, sdf_dtype) == cfg.dt:
        return SuboffAdGeometry(cfg.grid, mults, epsilon=cfg.epsilon, device="cpu", dtype=cfg.dt)
    sdt = getattr(torch, sdf_dtype)

    class _Geom(SuboffAdGeometry):
        def fluid_weight(self, nz=None, ny=None, nx=None, *, dtype=None, device=None):
            w = super().fluid_weight(nz, ny, nx, dtype=sdt, device=device)
            return w.to(dtype if dtype is not None else self.dtype)

    return _Geom(cfg.grid, mults, epsilon=cfg.epsilon, device="cpu", dtype=sdt)


def baseline(cfg, sdf_dtype=None):
    geom = make_geom(cfg, sdf_dtype=sdf_dtype)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = [float(obstacle_force(p, 1.0 - run.weight)[0]) for p in run.probes]
    loss.backward()
    grads = {}
    for n in DIFF_PARAM_NAMES:
        g = getattr(geom.params, n).grad
        grads[n] = None if g is None else float(g)
    return {"loss": float(loss), "fx": fx, "grads": grads}


def central_difference(cfg, name, rel_step, sdf_dtype=None):
    p0 = float(getattr(make_geom(cfg, mults={}, sdf_dtype=sdf_dtype).params, name))

    def loss_at(value):
        g = make_geom(cfg, mults={name: value}, sdf_dtype=sdf_dtype)
        with torch.no_grad():
            return float(suboff_drag_loss(suboff_bare_hull_rollout(g, cfg), cfg))

    h = p0 * rel_step
    return (loss_at(p0 + h) - loss_at(p0 - h)) / (2.0 * h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--L", type=float, default=12.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--world-sizes", default="1,2,4")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--fd-rel", type=float, default=1e-2)
    ap.add_argument("--fd-rel-list", default="", help="extra relative steps for the O(h^2) study")
    ap.add_argument(
        "--sdf-dtype", default="", help="precision of the SDF -> weight map (default: state dtype)"
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)  # tiny grids: thread overhead dominates otherwise

    dtypes = ["float32", "float64"]
    sdf_dtype = args.sdf_dtype or None
    ref = {
        dt: baseline(SuboffAdConfig(**cfg_dict(args.L, args.steps, dt)), sdf_dtype) for dt in dtypes
    }
    fd_steps = [args.fd_rel] + [float(x) for x in args.fd_rel_list.split(",") if x]
    fd = {
        str(h): {
            n: central_difference(
                SuboffAdConfig(**cfg_dict(args.L, args.steps, "float64")), n, h, sdf_dtype
            )
            for n in DIFF_PARAM_NAMES
        }
        for h in fd_steps
    }
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for world in [int(w) for w in args.world_sizes.split(",")]:
            for dt in dtypes:
                rec = spawn_sharded(
                    cfg_dict(args.L, args.steps, dt),
                    world,
                    os.path.join(tmp, f"w{world}_{dt}"),
                    steps=args.steps,
                    threads=args.threads,
                    sdf_dtype=sdf_dtype,
                )
                r = ref[dt]
                row = {
                    "world_size": world,
                    "dtype": dt,
                    "sdf_dtype": sdf_dtype or dt,
                    "slabs": [[x["z0"], x["nzl"]] for x in rec["ranks"]],
                    "loss": rec["loss"],
                    "fx": rec["fx"],
                    "grads": rec["grads"],
                    "rel_fx_max": max(rel(a, b) for a, b in zip(rec["fx"], r["fx"])),
                    "rel_loss": rel(rec["loss"], r["loss"]),
                    "rel_grad": {n: rel(rec["grads"][n], r["grads"][n]) for n in DIFF_PARAM_NAMES},
                    "rel_grad_max": max(
                        rel(rec["grads"][n], r["grads"][n]) for n in DIFF_PARAM_NAMES
                    ),
                    "rel_grad_vs_fp64": {
                        n: rel(rec["grads"][n], ref["float64"]["grads"][n])
                        for n in DIFF_PARAM_NAMES
                    },
                    "ref_rel_grad_vs_fp64": {
                        n: rel(r["grads"][n], ref["float64"]["grads"][n]) for n in DIFF_PARAM_NAMES
                    },
                    "halo_s": rec.get("halo_s", 0.0),
                    "ad_s": rec.get("ad_s"),
                }
                if dt == "float64":
                    row["rel_grad_vs_fd"] = {
                        h: {
                            n: (None if rec["grads"][n] is None else rel(rec["grads"][n], fd[h][n]))
                            for n in DIFF_PARAM_NAMES
                        }
                        for h in fd
                    }
                    row["ref_rel_grad_vs_fd"] = {
                        h: {
                            n: (None if r["grads"][n] is None else rel(r["grads"][n], fd[h][n]))
                            for n in DIFF_PARAM_NAMES
                        }
                        for h in fd
                    }
                tol = TOL[dt]
                row["pass"] = bool(
                    row["rel_fx_max"] <= tol["fx"] and row["rel_grad_max"] <= tol["grad"]
                )
                rows.append(row)
    print(
        f"{'ranks':>5} {'dtype':>8} {'sdf':>8} {'rel fx max':>11} {'rel loss':>11} {'rel grad max':>13}  pass"
    )
    for row in rows:
        print(
            f"{row['world_size']:>5} {row['dtype']:>8} {row['sdf_dtype']:>8} {row['rel_fx_max']:>11.3e} "
            f"{row['rel_loss']:>11.3e} {row['rel_grad_max']:>13.3e}  {'PASS' if row['pass'] else 'FAIL'}"
        )
    for row in rows:
        if "rel_grad_vs_fd" in row:
            for h, dev in row["rel_grad_vs_fd"].items():
                print(
                    f"  AD vs central difference, h={h}: "
                    + ", ".join(f"{n}={v:.2e}" for n, v in dev.items() if v is not None)
                )
    grid = SuboffAdConfig(**cfg_dict(args.L, args.steps, "float32")).grid
    out = {
        "case": {
            "L": args.L,
            "steps": args.steps,
            "init": "rest",
            "solver": "gemm",
            "form": "split",
            "checkpoint": False,
            "threads_per_rank": args.threads,
            "sdf_dtype": sdf_dtype or "state dtype",
        },
        "grid": {"nz": grid.nz, "ny": grid.ny, "nx": grid.nx},
        "tolerance": TOL,
        "fd_rel_steps": fd_steps,
        "reference_single_process": ref,
        "central_difference_fp64": fd,
        "rows": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
