"""Paper-aligned diagnostic: never upgrades a low-Mach or density failure."""

import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tensorlbm.rti3d_dsm import RTI3D, RTI3DConfig


def run(cfg, steps, every, out, device):
    out.mkdir(parents=True, exist_ok=True)
    s = RTI3D(cfg, device=device)
    f = s.initial()
    rows = []
    started = time.perf_counter()
    mass = f.sum((1, 2, 3, 4))
    failures = []
    reason = "completed"
    for k in range(steps + 1):
        if k % every == 0 or k == steps:
            row = s.diagnostic(f, k)
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, (int, float))):
                reason = f"nonfinite at step {k}"
                break
            row["mass_error"] = float(((f.sum((1, 2, 3, 4)) - mass) / mass).abs().max())
            rows.append(row)
            print(
                out.name,
                k,
                "Ma",
                round(row["ma_max"], 4),
                "At",
                round(row["apparent_atwood"], 4),
                flush=True,
            )
            if row["rho_min"] <= 0:
                reason = f"nonpositive component density at step {k}"
                failures.append("component_density")
                break
            # record actual central slice, not a rendered shape approximation
            rho, _, u = s.macros(f)
            a = rho[0] / (rho[0] + rho[1] / cfg.rho_light)
            if k == 0 or k == steps or k % max(every, steps // 4) == 0:
                slice_data = torch.stack(
                    (
                        a[:, cfg.nl, :],
                        rho.sum(0)[:, cfg.nl, :],
                        u[0, :, cfg.nl, :],
                        u[2, :, cfg.nl, :],
                    )
                )
                import numpy as np

                np.savez_compressed(out / f"slice_{k:06d}.npz", fields=slice_data.cpu().numpy())
        if k != steps:
            f = s.step(f)
    with (out / "history.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if max(r["mass_error"] for r in rows) > 1e-10:
        failures.append("mass")
    if max(r["ma_max"] for r in rows) > 0.1:
        failures.append("low_mach")
    if min(r["population_min"] for r in rows) < -1e-12:
        failures.append("negative_population")
    if reason != "completed":
        failures.append("incomplete")
    result = dict(
        config=asdict(cfg),
        grid=cfg.shape,
        g=cfg.g,
        nu=cfg.nu,
        dtype=str(s.dtype),
        device=device,
        requested_steps=steps,
        executed_steps=rows[-1]["step"],
        reason=reason,
        wall_seconds=time.perf_counter() - started,
        max_mass_error=max(r["mass_error"] for r in rows),
        max_ma=max(r["ma_max"] for r in rows),
        final_apparent_atwood=rows[-1]["apparent_atwood"],
        failed_diagnostic_gates=failures,
        verified=False,
        note="Coarse pilot. No paper-figure comparison or grid-converged DNS/LES claim.",
    )
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nl", type=int, default=8)
    p.add_argument("--atwood", type=float, default=0.5)
    p.add_argument("--re", type=float, default=100)
    p.add_argument("--coupling", type=float, default=2.0)
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--gravity-factor", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--walls", action="store_true")
    p.add_argument("--no-dsm", action="store_true")
    p.add_argument("--force-corrected-rest", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = RTI3DConfig(
        nl=args.nl,
        atwood=args.atwood,
        re=args.re,
        coupling=args.coupling,
        eta=args.eta,
        horizontal_walls=args.walls,
        dsm=not args.no_dsm,
        gravity_factor=args.gravity_factor,
        force_corrected_rest=args.force_corrected_rest,
    )
    with torch.inference_mode():
        print(json.dumps(run(cfg, args.steps, args.every, args.out, args.device), indent=2))
