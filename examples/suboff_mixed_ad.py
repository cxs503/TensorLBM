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

VALID_MODES = ("float64", "float32", "bfloat16")
BASELINE_MODE = "float64"
RESULT_SCHEMA = "tensorlbm.suboff-mixed-ad-result/v2"


def parse_modes(text: str) -> list[str]:
    """Validate the comparison plan before constructing a solver configuration.

    Exactly one FP64 baseline is required and it must run first.  Without that
    contract the runner can exit successfully while emitting rows that have no
    common reference, or compare a duplicate baseline against itself.
    """
    if not isinstance(text, str):
        raise ValueError("--modes must be a comma-separated string")
    normalized = text.strip()
    if not normalized:
        raise ValueError("--modes must not be empty")
    modes = normalized.split(",")
    if any(mode == "" for mode in modes):
        raise ValueError("--modes must not contain empty entries")
    invalid = [mode for mode in modes if mode not in VALID_MODES]
    if invalid:
        raise ValueError(
            f"--modes contains unsupported entries {invalid!r}; "
            f"expected only {VALID_MODES!r}"
        )
    if len(set(modes)) != len(modes):
        raise ValueError("--modes must not contain duplicate entries")
    if modes.count(BASELINE_MODE) != 1:
        raise ValueError("--modes must contain exactly one 'float64' baseline")
    if modes[0] != BASELINE_MODE:
        raise ValueError("--modes must start with the 'float64' baseline")
    return modes


def run_comparison(
    modes: str,
    *,
    device: str = "cpu",
    L: int = 12,
    steps: int = 4,
    re: float = 1000,
    tf32: bool = False,
    checkpoint: bool = True,
) -> list[dict]:
    """Run a validated mixed-precision comparison and return JSON-ready rows."""
    parsed_modes = parse_modes(modes)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    cuda = torch.device(device).type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    baseline = None
    results = []
    for mode in parsed_modes:
        cfg = SuboffAdConfig(
            L=L,
            n_steps=steps,
            re=re,
            device=device,
            dtype="float64",
            backward_precision=mode,
            checkpoint=checkpoint,
        )
        geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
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
        if mode == BASELINE_MODE:
            baseline = (cd, grad)
        elif baseline is None:  # defensive: parse_modes makes this unreachable
            raise RuntimeError("internal error: mixed-precision row has no FP64 baseline")
        result = dict(
            schema=RESULT_SCHEMA,
            mode=mode,
            requested_modes=parsed_modes,
            baseline_mode=BASELINE_MODE,
            comparison_reference=BASELINE_MODE,
            is_baseline=mode == BASELINE_MODE,
            L=L,
            steps=steps,
            re=re,
            tau=cfg.tau,
            device=device,
            torch_version=torch.__version__,
            tf32=tf32,
            checkpoint=cfg.checkpoint,
            cd=cd,
            shape_gradient=grad,
            forward_s=forward,
            backward_s=backward,
            peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
            cd_abs_error=abs(cd - baseline[0]),
            gradient_relative_error=abs(grad - baseline[1]) / max(abs(baseline[1]), 1e-30),
        )
        results.append(result)
        del run, loss, geom
    return results


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--L", type=int, default=12)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--re", type=float, default=1000)
    p.add_argument(
        "--modes",
        default="float64,float32",
        help="comma-separated comparison modes; must start with exactly one float64 baseline",
    )
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--no-checkpoint", action="store_true")
    a = p.parse_args(argv)
    results = run_comparison(
        a.modes,
        device=a.device,
        L=a.L,
        steps=a.steps,
        re=a.re,
        tf32=a.tf32,
        checkpoint=not a.no_checkpoint,
    )
    for result in results:
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
