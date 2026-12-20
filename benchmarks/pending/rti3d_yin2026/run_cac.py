"""Fail-closed GPU/CPU runner for the CAC/HCH RTI independent comparison.

This is not the Yin SC model. Full state checkpoint is resumable. Output samples
are numerical fields, not interpolated animations. Return 2 on health failures.
"""

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from tensorlbm.cac_lbm import init_phi_droplet

from tensorlbm.rti3d_cac import CACRTI3D, CACRTIConfig


def save_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def mem_estimate(shape, tile_z, dtype):
    # Conservative working-set planning bound; profile actual CUDA peak on pilot.
    cells = math.prod(shape)
    tiles = min(shape[0], tile_z) * shape[1] * shape[2]
    return (112 * cells + 320 * tiles) * torch.empty((), dtype=dtype).element_size()


def build(args):
    cfg = CACRTIConfig(
        nl=args.nl,
        atwood=args.atwood,
        re=args.re,
        u_star=args.u_star,
        weber=args.weber,
        mobility=args.mobility,
        amplitude_fraction=args.amplitude_fraction,
        perturbation={
            "flat": "flat",
            "stable": "flat",
            "linear": "mode",
            "random": "random",
            "droplet": "flat",
        }[args.case],
        gravity_factor=0 if args.case in ("flat", "droplet") else args.gravity_factor,
        stable_layers=args.case == "stable",
        horizontal_walls=args.walls,
        collision=args.collision,
        dsm=args.dsm,
        mrt_blend=args.mrt_blend,
        seed=args.seed,
        tile_z=args.tile_z,
    )
    if args.case == "droplet":
        shape = (args.droplet_grid,) * 3
        if (
            args.droplet_radius <= cfg.width
            or 2 * args.droplet_radius + 2 * cfg.width >= args.droplet_grid
        ):
            raise ValueError("droplet must have bulk inside and outside")
        if args.dsm:
            raise ValueError("droplet calibration uses DSM off")
    else:
        shape = cfg.shape
    return cfg, shape


def field_sample(sim, out, step, volume_stride):
    import numpy as np

    phi, rho, _, _, u, p = sim.physical()
    # Central x-z plane plus horizontal means, keep time and physical units explicit.
    y = sim.shape[1] // 2
    arr = torch.stack((phi[:, y], rho[:, y], u[0, :, y], u[1, :, y], u[2, :, y], p[:, y]))
    np.savez_compressed(
        out / f"slice_{step:08d}.npz",
        fields=arr.cpu().numpy(),
        profile=torch.stack(
            (
                phi.mean((1, 2)),
                rho.mean((1, 2)),
                p.mean((1, 2)),
                u.square().sum(0).sqrt().mean((1, 2)),
            )
        )
        .cpu()
        .numpy(),
    )

    if volume_stride:
        np.savez_compressed(
            out / f"volume_{step:08d}.npz",
            phi=phi[::volume_stride, ::volume_stride, ::volume_stride].cpu().numpy(),
            stride=volume_stride,
            step=step,
            t_star=step * sim.cfg.u_star / sim.shape[-1],
        )


def checkpoint(sim, out, meta, mass0, rows):
    # A checkpoint is intentionally a large file: no default automatic copy to Git.
    tmp = out / "state.pt.tmp"
    torch.save(
        dict(
            f=sim.f.cpu(),
            g=sim.g.cpu(),
            prev=sim.prev.cpu(),
            step=sim.step_count,
            meta=meta,
            mass0=mass0,
            history=rows,
            last_c=float(sim.last_c),
            last_nut=float(sim.last_nut),
        ),
        tmp,
    )
    os.replace(tmp, out / "state.pt")


def drop_metrics(sim, radius):
    phi, rho, _, _, u, p = sim.physical()
    inside = phi > 0.9
    outside = phi < 0.1
    if not inside.any() or not outside.any():
        return dict(dp=None, sigma_recovered=None, sigma_relative_error=None)
    dp = float(p[inside].mean() - p[outside].mean())
    rec = dp * radius / 2
    return dict(dp=dp, sigma_recovered=rec, sigma_relative_error=rec / sim.cfg.sigma_target - 1)


def run(args):
    if (
        args.steps < 1
        or args.every < 1
        or args.checkpoint_every < 0
        or args.field_every < 0
        or args.volume_stride < 0
    ):
        raise ValueError("invalid run interval")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable; no CPU fallback")
    device = torch.device(args.device)
    dtype = {"fp64": torch.float64, "fp32": torch.float32}[args.dtype]
    cfg, shape = build(args)
    estimate = mem_estimate(shape, cfg.tile_z, dtype)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        print(
            f"memory planning estimate={estimate / 2**30:.2f} GiB, device free={free / 2**30:.2f} GiB",
            flush=True,
        )
        if estimate > 0.8 * free:
            raise RuntimeError(
                "planning estimate exceeds 80% of currently free GPU RAM; reduce grid/tile or use larger GPU"
            )
        torch.cuda.reset_peak_memory_stats(device)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        model="CAC/HCH comparison (NOT Shan-Chen)",
        config=asdict(cfg),
        shape=list(shape),
        dtype=args.dtype,
        case=args.case,
        droplet_radius=args.droplet_radius if args.case == "droplet" else None,
        sigma_target=cfg.sigma_target,
        sigma_model=cfg.sigma_model,
        torch=str(torch.__version__),
        memory_estimate_bytes=estimate,
    )
    sim = CACRTI3D(
        cfg, device=device, dtype=dtype, shape=shape, periodic_all=args.case == "droplet"
    )
    if args.case == "droplet":
        phi = init_phi_droplet(shape, args.droplet_radius, cfg.width, device=device, dtype=dtype)
        sim.initialize(phi, pressure=cfg.p0 + (2 * cfg.sigma_target / args.droplet_radius) * phi)
    else:
        sim.initialize()
    rows = []
    mass0 = sim.diagnostic()["phase_mass"]
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError(
                "checkpoint metadata mismatch; use the original configuration/device dtype"
            )
        if state["step"] > args.steps:
            raise ValueError("target steps precede checkpoint")
        sim.f = state["f"].to(device)
        sim.g = state["g"].to(device)
        sim.prev = state["prev"].to(device)
        sim.step_count = state["step"]
        mass0 = state["mass0"]
        rows = state["history"]
        sim.last_c = torch.as_tensor(state["last_c"], device=device, dtype=dtype)
        sim.last_nut = torch.as_tensor(state["last_nut"], device=device, dtype=dtype)
    elif (args.out / "result.json").exists() or (args.out / "state.pt").exists():
        raise FileExistsError(
            "output already has a run/checkpoint; use fresh --out or explicit --resume"
        )
    save_json(args.out / "config.json", meta)
    initial_step = sim.step_count
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    fail = []
    # Defined before runs: flat equilibrium, density bounds, Mach, phase inventory.
    mass_tol = 1e-9 if dtype == torch.float64 else 1e-4
    for k in range(sim.step_count, args.steps + 1):
        if k % args.every == 0 or k == args.steps or k == sim.step_count and not rows:
            d = sim.diagnostic()
            if args.case == "droplet":
                d.update(drop_metrics(sim, args.droplet_radius))
            d["phase_mass_relative_error"] = abs(d["phase_mass"] / mass0 - 1)
            if not all(math.isfinite(v) for v in d.values() if isinstance(v, (float, int))):
                fail.append(f"nonfinite@{k}")
                break
            if not rows or rows[-1]["step"] != k:
                rows.append(d)
            if d["rho_min"] <= 0 or d["phi_min"] < -0.01 or d["phi_max"] > 1.01:
                fail.append(f"phase/density@{k}")
            if d["ma_max"] > 0.1:
                fail.append(f"lowMach@{k}")
            if d["phase_mass_relative_error"] > mass_tol:
                fail.append(f"mass@{k}")
            if args.case == "flat" and (d["ma_max"] > 2e-4 * math.sqrt(3) or d["p_span"] > 1e-4):
                fail.append(f"static-equilibrium@{k}")
            if args.case == "stable" and d["ma_max"] > 2e-4 * math.sqrt(3):
                fail.append(f"hydrostatic-equilibrium@{k}")
            print(
                k,
                "Ma",
                f"{d['ma_max']:.6g}",
                "Mass",
                f"{d['phase_mass_relative_error']:.3g}",
                "amp",
                d.get("mode_amplitude"),
                "sigma err",
                d.get("sigma_relative_error"),
                flush=True,
            )
            if fail:
                break
        if args.field_every and (k % args.field_every == 0 or k == args.steps):
            field_sample(sim, args.out, k, args.volume_stride)
        if args.checkpoint_every and k > 0 and (k % args.checkpoint_every == 0 or k == args.steps):
            checkpoint(sim, args.out, meta, mass0, rows)
        if k != args.steps:
            sim.step()
    if rows:
        with (args.out / "history.csv").open("w") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if args.case == "droplet" and rows:
        tail = [
            r["sigma_relative_error"]
            for r in rows[-min(3, len(rows)) :]
            if r["sigma_relative_error"] is not None
        ]
        if len(tail) != min(3, len(rows)) or max(abs(x) for x in tail) > 0.1:
            fail.append("Laplace-10%-tail")
        if max(r["ma_max"] for r in rows[-min(3, len(rows)) :]) > 2e-4 * math.sqrt(3):
            fail.append("Laplace-spurious-velocity-tail")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = dict(
        meta=meta,
        requested_steps=args.steps,
        actual_steps=sim.step_count,
        samples=len(rows),
        failures=fail,
        health_pass=not fail and sim.step_count == args.steps,
        scientific_verified=False,
        wall_seconds=elapsed,
        device=str(device),
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda_version=torch.version.cuda,
        mlups_including_diagnostics_io=(sim.step_count - initial_step)
        * math.prod(shape)
        / max(elapsed, 1e-12)
        / 1e6,
        gpu_peak_reserved=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        gpu_peak_allocated=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        max_ma=max((r["ma_max"] for r in rows), default=None),
        max_mass_error=max((r["phase_mass_relative_error"] for r in rows), default=None),
        final=rows[-1] if rows else None,
    )
    save_json(args.out / "result.json", result)
    return result


def parser():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--case", choices=("flat", "stable", "linear", "random", "droplet"), default="linear"
    )
    p.add_argument("--nl", type=int, default=8)
    p.add_argument("--atwood", type=float, default=0.5)
    p.add_argument("--re", type=float, default=100.0)
    p.add_argument("--u-star", type=float, default=0.04)
    p.add_argument("--weber", type=float, default=1000.0)
    p.add_argument("--mobility", type=float, default=0.05)
    p.add_argument("--amplitude-fraction", type=float, default=0.015625)
    p.add_argument("--gravity-factor", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--walls", action="store_true")
    p.add_argument("--collision", choices=("trt", "mrt"), default="trt")
    p.add_argument("--dsm", action="store_true")
    p.add_argument("--mrt-blend", type=float, default=0.05)
    p.add_argument("--tile-z", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=("fp64", "fp32"), default="fp64")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--every", type=int, default=60)
    p.add_argument("--field-every", type=int, default=0)
    p.add_argument(
        "--volume-stride",
        type=int,
        default=0,
        help="export 3-D phase samples with --field-every; 1=full resolution",
    )
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--resume", type=Path)
    p.add_argument("--droplet-radius", type=float, default=8.0)
    p.add_argument("--droplet-grid", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        result = run(args)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["health_pass"] else 2)
