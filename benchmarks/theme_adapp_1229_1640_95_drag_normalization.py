#!/usr/bin/env python3
"""Reproduce the SUBOFF drag-normalisation gradient audit and write strict JSON evidence."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import spawn_sharded


def config(*, mults: dict[str, float] | None = None, steps: int = 2) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=12.0,
        n_steps=steps,
        device="cpu",
        dtype="float64",
        solver="gemm",
        form="split",
        checkpoint=False,
        mults=dict(mults or {}),
    )


def geometry(cfg: SuboffAdConfig) -> SuboffAdGeometry:
    return SuboffAdGeometry(cfg.grid, cfg.mults, device="cpu", dtype=torch.float64)


def single_process() -> dict:
    cfg = config()
    geom = geometry(cfg)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = torch.stack([obstacle_force(p, 1.0 - run.weight)[0] for p in run.probes]).mean()
    legacy_loss = cfg.drag_coefficient(fx)
    r = geom.params.r_over_l
    fixed_grad = torch.autograd.grad(loss, r, retain_graph=True)[0]
    legacy_grad = torch.autograd.grad(legacy_loss, r)[0]
    return {
        "loss": float(loss),
        "legacy_loss": float(legacy_loss),
        "forward_bitwise_equal": bool(torch.equal(loss, legacy_loss)),
        "mean_force": float(fx.detach()),
        "r_over_l": float(r.detach()),
        "gradient_fixed": float(fixed_grad),
        "gradient_legacy": float(legacy_grad),
        "normalization_term": float(-loss.detach() / r.detach()),
    }


def central_difference(r0: float, step: float = 1e-5) -> float:
    def loss_at(value: float) -> float:
        cfg = config(mults={"r_over_l": value})
        with torch.no_grad():
            return float(suboff_drag_loss(suboff_bare_hull_rollout(geometry(cfg), cfg), cfg))

    return (loss_at(r0 + step) - loss_at(r0 - step)) / (2.0 * step)


def relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / abs(expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.world_size < 1:
        parser.error("--world-size must be positive")
    torch.set_num_threads(args.threads)

    single = single_process()
    fd = central_difference(single["r_over_l"])
    single["gradient_fd_total"] = fd
    single["relative_error_fixed"] = relative_error(single["gradient_fixed"], fd)
    single["relative_error_legacy"] = relative_error(single["gradient_legacy"], fd)

    cfg_dict = {
        "L": 12.0,
        "n_steps": 2,
        "device": "cpu",
        "dtype": "float64",
        "solver": "gemm",
        "form": "split",
        "checkpoint": False,
        "mults": {},
    }
    with tempfile.TemporaryDirectory(prefix="drag_normalization_") as tmp:
        record = spawn_sharded(
            cfg_dict,
            args.world_size,
            str(Path(tmp) / "sharded"),
            threads=args.threads,
            timeout_s=100,
        )
    sharded = {
        "world_size": args.world_size,
        "loss": float(record["loss"]),
        "gradient_r_over_l": float(record["grads"]["r_over_l"]),
        "relative_error_vs_single": relative_error(
            float(record["grads"]["r_over_l"]), single["gradient_fixed"]
        ),
    }

    acceptance = {
        "forward_bitwise_equal": single["forward_bitwise_equal"],
        "fixed_relative_error_le_1e-5": single["relative_error_fixed"] <= 1e-5,
        "legacy_relative_error_gt_1": single["relative_error_legacy"] > 1.0,
        "sharded_relative_error_le_1e_9": sharded["relative_error_vs_single"] <= 1e-9,
    }
    result = {
        "schema": "theme-adapp-1229-1640-95-drag-normalization/v1",
        "parameters": {
            "L": 12.0,
            "steps": 2,
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "fd_step": 1e-5,
            "threads": args.threads,
        },
        "single_process": single,
        "sharded": sharded,
        "acceptance": acceptance,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "fixed_relative_error": single["relative_error_fixed"],
                "legacy_relative_error": single["relative_error_legacy"],
                "sharded_relative_error": sharded["relative_error_vs_single"],
                "acceptance": acceptance,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
