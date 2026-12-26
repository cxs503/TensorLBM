"""Compare real BGK kernels, including periodic streaming, without speed gates."""

import argparse
import json
import statistics
import time

import torch

from tensorlbm.gemm_collision import (
    _matrices,
    collide_bgk_backend,
    collide_bgk_gemm,
    collide_bgk_gemm_fused,
)


def run(lattice, n, device, dtype, repeats, autodiff=False, model="bgk"):
    if lattice == "D2Q9":
        from tensorlbm.solver import collide_bgk as direct
        from tensorlbm.solver import stream

        d = 2
    elif lattice == "D3Q19":
        from tensorlbm.solver3d import collide_bgk3d as direct
        from tensorlbm.solver3d import stream3d as stream

        d = 3
    else:
        from tensorlbm.d3q27 import collide_bgk27 as direct
        from tensorlbm.d3q27 import stream27_roll as stream

        d = 3
    p, a = _matrices(lattice, str(device), dtype)
    q = p.shape[1]
    torch.manual_seed(42)
    f = a[:, 0].reshape(q, *([1] * d)) * (
        1 + 0.01 * torch.rand((q, *([n] * d)), device=device, dtype=dtype)
    )

    def sync():
        if device.type != "cpu":
            getattr(torch, device.type).synchronize()

    routes = {
        "direct": lambda x: direct(x, 0.8),
        "gemm": lambda x: collide_bgk_gemm(x, 0.8, lattice=lattice),
        "fused": lambda x: collide_bgk_gemm_fused(x, 0.8, lattice=lattice),
    }
    if model == "bgk":
        routes["split"] = lambda x: collide_bgk_backend(x, 0.8, lattice=lattice, backend="split")
        if dtype == torch.float32:
            for backend in ("mixed", "mixed_conservative"):
                routes[backend] = lambda x, b=backend: collide_bgk_backend(
                    x, 0.8, lattice=lattice, backend=b
                )
    if model != "bgk":
        from tensorlbm.gemm_collision import regularized_relax_gemm, trt_relax_gemm

        if lattice == "D2Q9":
            from tensorlbm.d2q9 import equilibrium, macroscopic
            from tensorlbm.solver import collide_mrt, collide_rlbm, collide_trt

            fused_mrt = lambda x: collide_mrt(x, 0.8, fused=True)
        elif lattice == "D3Q19":
            from tensorlbm.d3q19 import equilibrium3d as equilibrium
            from tensorlbm.d3q19 import macroscopic3d as macroscopic
            from tensorlbm.solver3d import (
                collide_mrt3d as collide_mrt,
            )
            from tensorlbm.solver3d import (
                collide_mrt3d_fused,
            )
            from tensorlbm.solver3d import (
                collide_rlbm3d as collide_rlbm,
            )
            from tensorlbm.solver3d import (
                collide_trt3d as collide_trt,
            )

            fused_mrt = lambda x: collide_mrt3d_fused(x, 0.8)
        else:
            from tensorlbm.d3q27 import (
                collide_mrt27 as collide_mrt,
            )
            from tensorlbm.d3q27 import (
                collide_rlbm27 as collide_rlbm,
            )
            from tensorlbm.d3q27 import (
                collide_trt27 as collide_trt,
            )
            from tensorlbm.d3q27 import (
                equilibrium27 as equilibrium,
            )
            from tensorlbm.d3q27 import (
                macroscopic27 as macroscopic,
            )

            fused_mrt = lambda x: collide_mrt(x, 0.8, fused=True)
        if model == "mrt":
            routes = {"direct": lambda x: collide_mrt(x, 0.8), "fused": fused_mrt}
        elif model == "trt":
            routes = {
                "direct": lambda x: collide_trt(x, 0.8),
                "gemm": lambda x: trt_relax_gemm(
                    x, equilibrium(*macroscopic(x)), 0.8, lattice=lattice
                ),
            }
        elif model == "rlbm":
            routes = {
                "direct": lambda x: collide_rlbm(x, 0.8),
                "gemm": lambda x: regularized_relax_gemm(
                    x, equilibrium(*macroscopic(x)), 0.8, lattice=lattice
                ),
            }
        else:
            raise ValueError("unknown collision model")
    rows = []
    with torch.no_grad():
        ref = routes["direct"](f)
        for name, collision in routes.items():
            got = collision(f)
            err = float((got - ref).abs().max())
            for mode in ("collision", "periodic_step"):
                op = collision if mode == "collision" else lambda x: stream(collision(x))
                for _ in range(5):
                    op(f)
                sync()
                times = []
                for _ in range(repeats):
                    sync()
                    t = time.perf_counter()
                    out = op(f)
                    sync()
                    times.append(time.perf_counter() - t)
                median = statistics.median(times)
                rows.append(
                    dict(
                        lattice=lattice,
                        n=n,
                        model=model,
                        route=name,
                        mode=mode,
                        median_s=median,
                        min_s=min(times),
                        max_s=max(times),
                        mlups=n**d / median / 1e6,
                        max_abs_collision_error=err,
                        finite=bool(torch.isfinite(out).all()),
                    )
                )
    if autodiff:
        probe = torch.randn_like(f)
        ref_input = f.detach().requires_grad_()
        (ref_grad,) = torch.autograd.grad((routes["direct"](ref_input) * probe).sum(), ref_input)
        for name, collision in routes.items():
            forward, backward, peaks = [], [], []
            for i in range(repeats + 5):
                x = f.detach().requires_grad_()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                    baseline = torch.cuda.memory_allocated(device)
                sync()
                t = time.perf_counter()
                out = collision(x)
                loss = (out * probe).sum()
                sync()
                mid = time.perf_counter()
                (grad,) = torch.autograd.grad(loss, x)
                sync()
                end = time.perf_counter()
                if i >= 5:
                    forward.append(mid - t)
                    backward.append(end - mid)
                    if device.type == "cuda":
                        peaks.append(torch.cuda.max_memory_allocated(device) - baseline)
                del x, out, loss
            rows.append(
                dict(
                    lattice=lattice,
                    n=n,
                    model=model,
                    route=name,
                    mode="autodiff_collision",
                    forward_median_s=statistics.median(forward),
                    backward_median_s=statistics.median(backward),
                    total_median_s=statistics.median([a + b for a, b in zip(forward, backward)]),
                    max_abs_gradient_error=float((grad - ref_grad).abs().max()),
                    finite=bool(torch.isfinite(grad).all()),
                    peak_incremental_allocated_bytes=max(peaks) if peaks else None,
                )
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--autodiff", action="store_true")
    ap.add_argument("--model", choices=["bgk", "mrt", "trt", "rlbm", "all"], default="bgk")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.repeats < 3:
        ap.error("at least three repeats required")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rows = []
    for lattice, sizes in (
        ("D2Q9", (64, 256, 512)),
        ("D3Q19", (16, 32, 64)),
        ("D3Q27", (16, 32, 64)),
    ):
        for n in sizes:
            for model in ("bgk", "mrt", "trt", "rlbm") if args.model == "all" else (args.model,):
                rows.extend(
                    run(
                        lattice,
                        n,
                        device,
                        getattr(torch, args.dtype),
                        args.repeats,
                        args.autodiff,
                        model,
                    )
                )
    report = dict(
        device=str(device),
        dtype=args.dtype,
        threads=args.threads,
        torch_version=str(torch.__version__),
        repeats=args.repeats,
        physical_validation=False,
        rows=rows,
    )
    with open(args.out, "w") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
