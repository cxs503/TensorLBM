"""Run from repository root: PYTHONPATH=src python examples/suboff_mixed_ad.py --device cuda --L 40 --steps 10."""

import argparse
import json
import time

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--L", type=int, default=12)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--re", type=float, default=1000)
    p.add_argument("--modes", default="float64,float32")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--no-checkpoint", action="store_true")
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    cuda = torch.device(a.device).type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(a.device)

    baseline = None
    for mode in a.modes.split(","):
        cfg = SuboffAdConfig(
            L=a.L,
            n_steps=a.steps,
            re=a.re,
            device=a.device,
            dtype="float64",
            backward_precision=mode,
            checkpoint=not a.no_checkpoint,
        )
        geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
        if cuda:
            torch.cuda.reset_peak_memory_stats(a.device)
        sync()
        t = time.perf_counter()
        run = suboff_bare_hull_rollout(geom, cfg)
        loss = suboff_drag_loss(run, cfg)
        sync()
        forward = time.perf_counter() - t
        t = time.perf_counter()
        loss.backward()
        sync()
        backward = time.perf_counter() - t
        grad = geom.params.l_over_d_mult.grad.detach().item()
        cd = loss.detach().item()
        if not torch.isfinite(torch.tensor([grad, cd], dtype=torch.float64)).all():
            raise RuntimeError("nonfinite result")
        if mode == "float64":
            baseline = (cd, grad)
        result = dict(
            mode=mode,
            L=a.L,
            steps=a.steps,
            re=a.re,
            tau=cfg.tau,
            device=a.device,
            torch_version=torch.__version__,
            tf32=a.tf32,
            checkpoint=cfg.checkpoint,
            cd=cd,
            shape_gradient=grad,
            forward_s=forward,
            backward_s=backward,
            peak_bytes=torch.cuda.max_memory_allocated(a.device) if cuda else None,
        )
        if baseline is not None:
            result.update(
                cd_abs_error=abs(cd - baseline[0]),
                gradient_relative_error=abs(grad - baseline[1]) / max(abs(baseline[1]), 1e-30),
            )
        print(json.dumps(result), flush=True)
        del run, loss, geom


if __name__ == "__main__":
    main()
