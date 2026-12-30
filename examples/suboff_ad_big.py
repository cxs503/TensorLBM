"""SUBOFF bare hull on the production grid with the differentiable GEMM step: forward, benchmark, gradient check.

Phases (``PYTHONPATH=src``)::

    python examples/suboff_ad_big.py bench   --L 40,60,120 --device cuda --ad-window 20
    python examples/suboff_ad_big.py forward --L 120 --device cuda --steps 2000 --solver gemm
    python examples/suboff_ad_big.py adcheck --L 40 --device cuda --ad-window 10

``bench`` times the eager production step against the GEMM step (packed / split form) under
``no_grad`` and inside an autograd window of ``--ad-window`` steps: forward and backward time per
step, bytes saved for the backward per cell per step, peak memory — with and without gradient
checkpointing.  A window whose estimated memory exceeds the budget (``--mem-frac`` of the memory
available to the process) is halved before it is tried; the largest window that fit is reported.
``--blocks`` adds cubic periodic blocks of the given edge lengths (the per-level cost of a refined
grid).  ``forward`` rolls the hull without gradients and reports the drag coefficient history.
``adcheck`` compares the autograd shape gradients of the window-mean drag coefficient with central
finite differences.  ``--device`` takes any torch device (``cuda``, ``sdaa``, ``cpu``).
"""

from __future__ import annotations

import argparse
import resource
import time

import torch
import torch.utils.checkpoint

from tensorlbm.autograd_path import differentiable_step, obstacle_force
from tensorlbm.gemm_step import differentiable_step_gemm, equilibrium_plane
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    WeightField,
    initial_field,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

SOLVERS = (
    ("eager", "eager", "split"),
    ("gemm packed", "gemm", "packed"),
    ("gemm split", "gemm", "split"),
)
PARAMS = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")


def saved_per_cell(solver: str, form: str, checkpoint: bool) -> int:
    """Conservative FP32 bytes saved per cell per step for the AD window precheck.

    Checkpointing saves one 19-float population per step.  The plain eager and GEMM
    chains keep larger intermediate sets; the GEMM value is rounded above the
    measured 392.27--396.16 B/cell/step range so both split and packed forms fit.
    ``fit_window`` scales these FP32 values by the population element size.
    """
    if checkpoint:
        return 76
    return 768 if solver == "eager" else 400


def backend(device: torch.device):
    """``torch.cuda`` / ``torch.sdaa`` for accelerator devices, ``None`` on the CPU."""
    return getattr(torch, device.type, None) if device.type not in ("cpu", "mps") else None


def sync(device: torch.device) -> None:
    mod = backend(device)
    if mod is not None:
        mod.synchronize(device)


def peak_mb(device: torch.device) -> float:
    mod = backend(device)
    if mod is not None:
        return mod.max_memory_allocated(device) / 2**20
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def reset_peak(device: torch.device) -> None:
    mod = backend(device)
    if mod is not None:
        mod.reset_peak_memory_stats(device)


def budget_bytes(device: torch.device, frac: float) -> int:
    mod = backend(device)
    if mod is not None:
        try:
            return int(mod.mem_get_info(device)[0] * frac)
        except (AttributeError, RuntimeError, TypeError):
            return int(mod.get_device_properties(device).total_memory * frac)
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(int(line.split()[1]) * 1024 * frac)
    return 0


def release_cache(device: torch.device) -> None:
    mod = backend(device)
    if mod is not None:
        mod.empty_cache()


def is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        isinstance(exc, (torch.cuda.OutOfMemoryError, MemoryError))
        or "out of memory" in msg
        or "not enough memory" in msg
    )


class SavedBytes:
    """Counts the bytes of every tensor saved for backward inside the block."""

    def __enter__(self):
        self.n = 0
        self._cm = torch.autograd.graph.saved_tensors_hooks(self._pack, lambda t: t)
        self._cm.__enter__()
        return self

    def _pack(self, t: torch.Tensor) -> torch.Tensor:
        self.n += t.numel() * t.element_size()
        return t

    def __exit__(self, *a):
        return self._cm.__exit__(*a)


def make_step(cfg: SuboffAdConfig, w: torch.Tensor, solver: str, form: str):
    """One step ``(f, probe) -> (f_new, probe)`` on the given fluid weight."""
    inlet, outlet, walls = cfg.specs
    if solver == "gemm":
        return lambda f: differentiable_step_gemm(
            f,
            cfg.tau,
            None,
            return_probe=True,
            weight=w,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
            form=form,
        )
    soft = WeightField(w)
    return lambda f: differentiable_step(
        f, cfg.tau, None, return_probe=True, soft=soft, inlet=inlet, outlet=outlet, walls=walls
    )


def case(L: float, device: torch.device, dtype: torch.dtype):
    """Config, detached fluid weight and the rest initial field of the bare hull at hull length *L*."""
    cfg = SuboffAdConfig(L=L, device=str(device), dtype=str(dtype).split(".")[-1])
    with torch.no_grad():
        w = SuboffAdGeometry(cfg.grid, cfg.mults, device=device, dtype=dtype).fluid_weight(
            dtype=dtype, device=device
        )
        f0 = initial_field(w, cfg)
    return cfg, w, f0


def ad_window(
    cfg: SuboffAdConfig, w: torch.Tensor, solver: str, form: str, window: int, checkpoint: bool
) -> dict:
    """Window-mean drag coefficient over *window* steps from the rest field, differentiated w.r.t. the weight."""
    device, dtype = w.device, w.dtype
    w_g = w.detach().requires_grad_(True)
    f = initial_field(w_g, cfg)
    step = make_step(cfg, w_g, solver, form)

    def step_force(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_new, probe = step(x)
        return x_new, obstacle_force(probe, 1.0 - w_g)[0]

    reset_peak(device)
    with SavedBytes() as sb:
        sync(device)
        t0 = time.perf_counter()
        forces = []
        for _ in range(window):
            if checkpoint:
                f, fx = torch.utils.checkpoint.checkpoint(step_force, f, use_reentrant=False)
            else:
                f, fx = step_force(f)
            forces.append(fx)
        loss = cfg.drag_coefficient(torch.stack(forces).mean())
        sync(device)
        t_fwd = time.perf_counter() - t0
    t0 = time.perf_counter()
    loss.backward()
    sync(device)
    t_bwd = time.perf_counter() - t0
    return dict(
        window=window,
        fwd_ms=1e3 * t_fwd / window,
        bwd_ms=1e3 * t_bwd / window,
        saved=sb.n / w.numel() / window,
        peak_mb=peak_mb(device),
        loss=float(loss),
        gw=float(w_g.grad.abs().max()),
    )


def fit_window(cfg, w, solver, form, window, checkpoint, budget) -> int:
    """Largest window <= *window* whose estimated footprint (fields + saved) stays inside *budget*."""
    itemsize = w.element_size()
    field = w.numel() * 19 * itemsize
    while window >= 1:
        saved = saved_per_cell(solver, form, checkpoint) * w.numel() * window * (itemsize / 4)
        if 4 * field + saved < budget:
            return window
        window //= 2
    return 0


def bench(args) -> None:
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    solvers = [s for s in SOLVERS if not args.solvers or s[0] in args.solvers.split(",")]
    for L in (float(x) for x in args.L.split(",")):
        cfg, w, f0 = case(L, device, dtype)
        n = w.numel()
        print(
            f"L={L:g}: grid {w.shape[0]}x{w.shape[1]}x{w.shape[2]} = {n / 1e6:.3f} M cells, tau {cfg.tau:.5f}",
            flush=True,
        )
        for label, solver, form in solvers:
            step = make_step(cfg, w, solver, form)
            with torch.no_grad():
                f = step(f0)[0]
                sync(device)
                t0 = time.perf_counter()
                for _ in range(args.reps):
                    f = step(f)[0]
                sync(device)
                dt = (time.perf_counter() - t0) / args.reps
            print(
                f"  forward  {label:11s} {1e3 * dt:9.2f} ms/step  {n / dt / 1e6:9.1f} MLUPS",
                flush=True,
            )
            del f, step
        release_cache(device)
        budget = budget_bytes(device, args.mem_frac)
        print(f"  AD budget {budget / 2**30:.2f} GB (mem-frac {args.mem_frac})", flush=True)
        for label, solver, form in solvers:
            for checkpoint in (False, True):
                window = fit_window(cfg, w, solver, form, args.ad_window, checkpoint, budget)
                if window == 0:
                    print(
                        f"  AD  {label:11s} ckpt={int(checkpoint)}: window {args.ad_window} exceeds budget, skipped",
                        flush=True,
                    )
                    continue
                if window != args.ad_window:
                    print(
                        f"  AD  {label:11s} ckpt={int(checkpoint)}: window {args.ad_window} exceeds budget, trying {window}",
                        flush=True,
                    )
                try:
                    r = ad_window(cfg, w, solver, form, window, checkpoint)
                except RuntimeError as e:
                    if not is_oom(e):
                        raise
                    release_cache(device)
                    print(
                        f"  AD  {label:11s} ckpt={int(checkpoint)}: window {window} out of memory",
                        flush=True,
                    )
                    continue
                print(
                    f"  AD  {label:11s} ckpt={int(checkpoint)} W={r['window']:<4d} fwd {r['fwd_ms']:9.2f}  bwd {r['bwd_ms']:9.2f}"
                    f"  total {r['fwd_ms'] + r['bwd_ms']:9.2f} ms/step  saved {r['saved']:6.1f} B/cell/step"
                    f"  peak {r['peak_mb'] / 1024:7.2f} GB  Cd {r['loss']:.6e} |g_w|max {r['gw']:.3e}",
                    flush=True,
                )
                del r
                release_cache(device)
    for n in (int(x) for x in args.blocks.split(",") if x):
        gen = torch.Generator().manual_seed(1)
        f = equilibrium_plane(1.0, 0.05, 0.0, 0.0, dtype, device).expand(19, n, n, n).contiguous()
        noise = 0.01 * (torch.rand(f.shape, generator=gen, dtype=torch.float64).to(dtype) - 0.5)
        f = f + noise.to(device)
        del noise
        print(f"block {n}^3 = {n**3 / 1e6:.3f} M cells (periodic)", flush=True)
        for label, solver, form in solvers:
            step = (
                (lambda x: differentiable_step_gemm(x, 0.55, None, form=form))
                if solver == "gemm"
                else (lambda x: differentiable_step(x, 0.55, None))
            )
            with torch.no_grad():
                g = step(f)
                sync(device)
                t0 = time.perf_counter()
                for _ in range(args.reps):
                    g = step(f)
                sync(device)
                dt = (time.perf_counter() - t0) / args.reps
            del g
            x = f.detach().requires_grad_(True)
            with SavedBytes() as sb:
                step(x)[0].sum().backward()
            del x
            print(
                f"  {label:11s} {1e3 * dt:8.3f} ms/step  {n**3 / dt / 1e6:9.1f} MLUPS  saved {sb.n / n**3:6.1f} B/cell",
                flush=True,
            )
            release_cache(device)


def forward(args) -> None:
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    cfg, w, f0 = case(float(args.L), device, dtype)
    cfg = SuboffAdConfig(
        L=float(args.L),
        device=args.device,
        dtype=args.dtype,
        solver=args.solver,
        form=args.form,
        init=args.init,
    )
    step = make_step(cfg, w, args.solver, args.form)
    solid = 1.0 - w
    print(
        f"L={args.L}: grid {tuple(w.shape)} = {w.numel() / 1e6:.3f} M cells, tau {cfg.tau:.5f}, solver {args.solver} {args.form}, init {args.init}",
        flush=True,
    )
    f, hist = f0, []
    sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for n in range(1, args.steps + 1):
            f, probe = step(f)
            if n % args.log_every == 0 or n == args.steps:
                fx = float(obstacle_force(probe, solid)[0])
                hist.append((n, fx))
                print(
                    f"  step {n:7d}  fx {fx:.6e}  Cd {float(cfg.drag_coefficient(fx)):.6f}",
                    flush=True,
                )
    sync(device)
    wall = time.perf_counter() - t0
    tail = [fx for _, fx in hist[len(hist) * 3 // 4 :]]
    cd_tail = float(cfg.drag_coefficient(sum(tail) / len(tail)))
    print(
        f"  wall {wall:.1f} s  {1e3 * wall / args.steps:.2f} ms/step  {w.numel() * args.steps / wall / 1e6:.1f} MLUPS"
        f"  Cd(tail 25%) {cd_tail:.6f}  peak {peak_mb(device) / 1024:.2f} GB",
        flush=True,
    )


def adcheck(args) -> None:
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    cfg = SuboffAdConfig(
        L=float(args.L),
        n_steps=args.ad_window,
        device=args.device,
        dtype=args.dtype,
        solver=args.solver,
        form=args.form,
    )
    geom = SuboffAdGeometry(cfg.grid, {}, device=device, dtype=dtype)
    base = {name: float(getattr(geom.params, name)) for name in PARAMS}
    t0 = time.perf_counter()
    loss = suboff_drag_loss(suboff_bare_hull_rollout(geom, cfg), cfg)
    t_fwd = time.perf_counter() - t0
    t0 = time.perf_counter()
    loss.backward()
    t_bwd = time.perf_counter() - t0
    print(
        f"L={args.L} window {args.ad_window} solver {args.solver} {args.form} ckpt={cfg.checkpoint}: Cd {float(loss):.6e}"
        f"  fwd {t_fwd:.1f} s  bwd {t_bwd:.1f} s  peak {peak_mb(device) / 1024:.2f} GB",
        flush=True,
    )
    names = [p for p in PARAMS if not args.params or p in args.params.split(",")]
    for name in names:
        g_ad = getattr(geom.params, name).grad.item()

        def cd_at(value: float) -> float:
            g = SuboffAdGeometry(cfg.grid, {name: value}, device=device, dtype=dtype)
            with torch.no_grad():
                return float(suboff_drag_loss(suboff_bare_hull_rollout(g, cfg), cfg))

        h = args.fd_h * max(1.0, abs(base[name]))
        g_fd = (cd_at(base[name] + h) - cd_at(base[name] - h)) / (2.0 * h)
        ratio = g_ad / g_fd if g_fd else float("nan")
        print(f"  d(Cd)/d({name})  AD {g_ad:+.6e}  FD {g_fd:+.6e}  ratio {ratio:.5f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("phase", choices=["bench", "forward", "adcheck"])
    ap.add_argument(
        "--L", default="40,60,120", help="hull length(s) in lattice units (comma separated)"
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--solver", default="gemm", choices=["eager", "gemm"])
    ap.add_argument(
        "--solvers",
        default="",
        help="bench phase only: comma separated subset of eager, gemm packed, gemm split",
    )
    ap.add_argument("--form", default="split", choices=["split", "packed"])
    ap.add_argument("--init", default="rest", choices=["rest", "uniform"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--ad-window", type=int, default=20)
    ap.add_argument(
        "--mem-frac",
        type=float,
        default=0.6,
        help="share of the available memory an AD window may use",
    )
    ap.add_argument("--blocks", default="", help="comma separated cubic block edges (bench phase)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--fd-h", type=float, default=1e-2)
    ap.add_argument(
        "--params",
        default="",
        help="comma separated subset of the shape parameters (adcheck phase)",
    )
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: library default)")
    args = ap.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    print(
        f"torch {torch.__version__}  device {args.device}  threads {torch.get_num_threads()}"
        f"  cuda available {torch.cuda.is_available()}",
        flush=True,
    )
    {"bench": bench, "forward": forward, "adcheck": adcheck}[args.phase](args)


if __name__ == "__main__":
    main()
