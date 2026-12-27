"""Single-NUMA-domain CPU baseline ledger for the D3Q19 GEMM step, its autodiff step and the
raw GEMM shapes the collision is built from.

The script is site-neutral: it only calls :mod:`tensorlbm` and PyTorch, pins nothing and names no
machine.  Thread counts and NUMA placement are the caller's job (environment variables,
``numactl``), because on CPU builds ``torch.set_num_threads`` does not control every BLAS the
wheel bundles.

Cases (``--cases``):

``gemm_step``       forward GEMM step on the SUBOFF bare-hull production grid (L = 40 / 60), for
                    both collision forms (``split`` / ``packed``): collision only and full step.
``ad_step``         one autodiff step (window W = 1, ``split`` form, checkpointing off) on the same
                    grid: forward, backward and the shape-parameter gradients.
``collision_shapes``the three GEMM shapes of the collision, ``(4x19)@(19xN)``, ``(19x29)@(29xN)``
                    and ``(19x4)@(4xN)`` with ``N`` the cell count of L = 40, with the real kernel
                    matrices and seeded equilibrium populations (no CAD / SDF module): ms, GFLOP/s
                    and the GB/s of the minimal traffic (read A, read B, write C).
``dense_gemm``      dense 4096 x 4096 ``torch.mm`` in fp32 / fp64: GFLOP/s.
``capability_probe``  support and indicative speed of bf16 / fp16 matrix products, ``torch.mm(out_dtype=)``,
                    ``torch._int_mm`` and ``torch.compile``.
``proxy_step`` / ``proxy_ad``  the same forward and autodiff steps on an analytic spheroid stand-in for the
                    hull (no CAD / SDF modules), for interpreters where that chain is unavailable.

Every row carries a checksum of the produced tensor so that two builds can be compared numerically
without re-running.

Usage::

    python benchmarks/cpu_single_domain_baseline.py --build-label upstream_wheel --threads 37 \
        --cases gemm_step,ad_step,proxy_step,proxy_ad,collision_shapes,dense_gemm --out ledger.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import time
from types import SimpleNamespace
from typing import Any

import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, obstacle_force
from tensorlbm.gemm_step import (
    band_plan,
    collide_gemm,
    differentiable_step_gemm,
    equilibrium_plane,
    kernels,
)
from tensorlbm.suboff_cad import SuboffConfig

try:  # the SUBOFF SDF chain pulls in the optional plotting dependency of tensorlbm.ai
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        initial_field,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    HAVE_SUBOFF_AD = True
except Exception as exc:  # pragma: no cover - depends on the interpreter's optional packages
    HAVE_SUBOFF_AD = False
    _SUBOFF_AD_IMPORT_ERROR = f"{type(exc).__name__}: {str(exc)[:200]}"

ALL_CASES = (
    "gemm_step",
    "ad_step",
    "proxy_step",
    "proxy_ad",
    "collision_shapes",
    "dense_gemm",
    "capability_probe",
)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _checksum(t: torch.Tensor) -> dict[str, float]:
    d = t.detach().to(torch.float64)
    return {
        "sum": float(d.sum()),
        "abs_max": float(d.abs().max()),
        "finite": bool(torch.isfinite(t).all()),
    }


def _timeit(
    fn, repeats: int, warmup: int = 2, warmup_seconds: float = 0.0
) -> tuple[list[float], Any]:
    """Time ``repeats`` calls of *fn* after ``warmup`` calls and, if requested, after running the same
    operator for ``warmup_seconds`` (the audited node needed several seconds of sustained load before the
    timings of a process became stationary)."""
    out = None
    for _ in range(max(warmup, 1)):
        out = fn()
    if warmup_seconds > 0:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < warmup_seconds:
            out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return times, out


def _stat(times: list[float]) -> dict[str, float]:
    half = max(len(times) // 2, 1)
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "repeats": len(times),
        "first_half_median_s": statistics.median(times[:half]),
        "second_half_median_s": statistics.median(times[-half:]),
        "times_s": [round(t, 9) for t in times],
    }


def _warmup(seconds: float) -> None:
    """Spin the BLAS and OpenMP thread pools and let the cores reach their steady frequency before any
    timing.  Without it the first case of a process measured about three times slower than the same
    operator measured later in the same process on the audited node."""
    if seconds <= 0:
        return
    n = 2048
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        torch.mm(a, b)
    del a, b


def _build_state(L: float) -> tuple[SuboffAdConfig, SuboffAdGeometry, torch.Tensor, torch.Tensor]:
    """SUBOFF bare-hull production grid, its (detached) fluid weight and the rest initial field."""
    cfg = SuboffAdConfig(
        L=L,
        n_steps=1,
        device="cpu",
        dtype="float32",
        solver="gemm",
        form="split",
        checkpoint=False,
        backward_precision="float64",
    )
    geom = SuboffAdGeometry(cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        w = geom.fluid_weight(
            cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=torch.float32, device=torch.device("cpu")
        ).detach()
        f0 = initial_field(w, cfg)
    return cfg, geom, w, f0


def case_gemm_step(args) -> list[dict[str, Any]]:
    if not HAVE_SUBOFF_AD:
        raise RuntimeError("tensorlbm.suboff_ad unavailable: " + _SUBOFF_AD_IMPORT_ERROR)
    rows: list[dict[str, Any]] = []
    for L in args.L:
        t0 = time.perf_counter()
        cfg, _geom, w, f0 = _build_state(L)
        inlet, outlet, walls = cfg.specs
        with torch.no_grad():
            plan = band_plan(1.0 - w)
        k = kernels(cfg.tau, dtype=torch.float32, device=torch.device("cpu"))
        ncell = cfg.grid.nz * cfg.grid.ny * cfg.grid.nx
        setup_s = time.perf_counter() - t0
        for form in ("split", "packed"):
            with torch.no_grad():
                times, out = _timeit(
                    lambda: collide_gemm(f0, k.P, k.M, split=form == "split"),
                    args.repeats,
                    warmup_seconds=args.op_warmup_seconds,
                )
                st = _stat(times)
                rows.append(
                    {
                        "case": "gemm_collision_forward",
                        "L": L,
                        "form": form,
                        "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
                        "n_cells": ncell,
                        "dtype": "float32",
                        "setup_s": setup_s,
                        **st,
                        "median_ms": 1000.0 * st["median_s"],
                        "mlups": ncell / st["median_s"] / 1e6,
                        "checksum": _checksum(out),
                    }
                )

                def step():
                    return differentiable_step_gemm(
                        f0,
                        cfg.tau,
                        None,
                        weight=w,
                        form=form,
                        inlet=inlet,
                        outlet=outlet,
                        walls=walls,
                        band=plan,
                    )

                times, out = _timeit(step, args.repeats, warmup_seconds=args.op_warmup_seconds)
                st = _stat(times)
                rows.append(
                    {
                        "case": "gemm_step_forward",
                        "L": L,
                        "form": form,
                        "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
                        "n_cells": ncell,
                        "dtype": "float32",
                        "setup_s": setup_s,
                        **st,
                        "median_ms": 1000.0 * st["median_s"],
                        "mlups": ncell / st["median_s"] / 1e6,
                        "peak_rss_gb": _rss_gb(),
                        "checksum": _checksum(out),
                    }
                )
    return rows


def case_ad_step(args) -> list[dict[str, Any]]:
    if not HAVE_SUBOFF_AD:
        raise RuntimeError("tensorlbm.suboff_ad unavailable: " + _SUBOFF_AD_IMPORT_ERROR)
    rows: list[dict[str, Any]] = []
    for L in args.L:
        cfg = SuboffAdConfig(
            L=L,
            n_steps=args.window,
            device="cpu",
            dtype="float32",
            solver="gemm",
            form="split",
            checkpoint=False,
            weight_mode="sdf",
            backward_precision="float64",
        )
        geom = SuboffAdGeometry(
            cfg.grid, {}, epsilon=cfg.epsilon, device="cpu", dtype=torch.float32
        )
        ncell = cfg.grid.nz * cfg.grid.ny * cfg.grid.nx
        t0 = time.perf_counter()
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=args.window)
        loss = suboff_drag_loss(run, cfg)
        t_fwd = time.perf_counter() - t0
        rss_fwd = _rss_gb()
        t0 = time.perf_counter()
        loss.backward()
        t_bwd = time.perf_counter() - t0
        grads = {}
        for name in ("l_over_d_mult", "nose_len_mult", "stern_len_mult", "r_over_l"):
            g = getattr(geom.params, name, None)
            if g is not None and getattr(g, "grad", None) is not None:
                grads[name] = float(g.grad)
        rows.append(
            {
                "case": "ad_step",
                "L": L,
                "form": "split",
                "window_steps": args.window,
                "checkpoint": False,
                "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
                "n_cells": ncell,
                "dtype": "float32",
                "backward_precision": "float64",
                "forward_s": t_fwd,
                "backward_s": t_bwd,
                "total_s": t_fwd + t_bwd,
                "loss_cd": float(loss.detach()),
                "grads": grads,
                "rss_after_forward_gb": rss_fwd,
                "peak_rss_gb": _rss_gb(),
                "checksum": _checksum(run.f),
            }
        )
        del run, loss, geom
    return rows


def _proxy_state(
    L: float, u_in: float = 0.06, rho0: float = 1.0, re: float = 1000.0, eps: float = 0.5
):
    """Analytic stand-in for the SUBOFF bare hull on the production grid.

    A prolate spheroid with the hull's length and radius (``nx = 6 L``, ``ny = nz = 2.1 L``, centre at
    ``x = 2 L``), fluid weight ``w = sigmoid(phi / eps)`` saturated beyond ``|phi / eps| = 30`` — the same
    mapping as the hull, without the CAD / SDF modules.  Used to time the GEMM step and its autodiff
    step on interpreters where the SDF chain (and its optional plotting dependency) is unavailable."""
    nx, ny = int(round(6.0 * L)), int(round(2.1 * L))
    nz = ny
    cx, cy, cz = 2.0 * L, ny / 2.0, nz / 2.0
    r = float(SuboffConfig().r_over_l) * L
    x = torch.arange(nx, dtype=torch.float32) + 0.5 - cx
    y = torch.arange(ny, dtype=torch.float32) + 0.5 - cy
    z = torch.arange(nz, dtype=torch.float32) + 0.5 - cz
    q = torch.sqrt(
        (z / r)[:, None, None] ** 2
        + (y / r)[None, :, None] ** 2
        + (x / (0.5 * L))[None, None, :] ** 2
    )
    ratio = (q - 1.0) * r / eps
    w = torch.sigmoid(ratio)
    w = torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )
    return SimpleNamespace(
        nz=nz,
        ny=ny,
        nx=nx,
        L=L,
        w=w,
        r=r,
        eps=eps,
        u_in=u_in,
        rho0=rho0,
        tau=0.5 + 3.0 * u_in * L / re,
    )


def _rest_field(w: torch.Tensor, u_in: float, rho0: float):
    """Rest initial field ``w feq(u_in) + (1 - w) feq(0)`` on the soft band (same construction as
    :func:`tensorlbm.suboff_ad.initial_field`) and its band plan."""
    dev, dt = w.device, w.dtype
    feq_in = equilibrium_plane(rho0, u_in, 0.0, 0.0, dt, dev)
    nz, ny, nx = w.shape
    f0 = feq_in.expand(19, nz, ny, nx).contiguous()
    plan = band_plan(1.0 - w)
    if not plan.empty:
        assert plan.bb4 is not None
        feq_rest = equilibrium_plane(rho0, 0.0, 0.0, 0.0, dt, dev)
        w4 = w.unsqueeze(0)[plan.bb4]
        f0[plan.bb4] = w4 * feq_in + (1.0 - w4) * feq_rest
    return f0, plan


def _closures(u_in: float, rho0: float):
    return (
        InletSpec(ux=u_in, rho0=rho0, method="equilibrium"),
        OutletSpec(method="copy"),
        WallSpec(method="free-slip"),
    )


def case_proxy_step(args) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for L in args.L:
        st = _proxy_state(L)
        inlet, outlet, walls = _closures(st.u_in, st.rho0)
        t0 = time.perf_counter()
        with torch.no_grad():
            f0, plan = _rest_field(st.w, st.u_in, st.rho0)
        k = kernels(st.tau, dtype=torch.float32, device=torch.device("cpu"))
        ncell = st.nz * st.ny * st.nx
        setup_s = time.perf_counter() - t0
        for form in ("split", "packed"):
            with torch.no_grad():
                times, out = _timeit(
                    lambda: collide_gemm(f0, k.P, k.M, split=form == "split"),
                    args.repeats,
                    warmup_seconds=args.op_warmup_seconds,
                )
                stt = _stat(times)
                rows.append(
                    {
                        "case": "proxy_collision_forward",
                        "geometry": "spheroid",
                        "L": L,
                        "form": form,
                        "grid": [st.nz, st.ny, st.nx],
                        "n_cells": ncell,
                        "dtype": "float32",
                        "setup_s": setup_s,
                        **stt,
                        "median_ms": 1000.0 * stt["median_s"],
                        "mlups": ncell / stt["median_s"] / 1e6,
                        "checksum": _checksum(out),
                    }
                )

                def step():
                    return differentiable_step_gemm(
                        f0,
                        st.tau,
                        None,
                        weight=st.w,
                        form=form,
                        inlet=inlet,
                        outlet=outlet,
                        walls=walls,
                        band=plan,
                    )

                times, out = _timeit(step, args.repeats, warmup_seconds=args.op_warmup_seconds)
                stt = _stat(times)
                rows.append(
                    {
                        "case": "proxy_step_forward",
                        "geometry": "spheroid",
                        "L": L,
                        "form": form,
                        "grid": [st.nz, st.ny, st.nx],
                        "n_cells": ncell,
                        "dtype": "float32",
                        "setup_s": setup_s,
                        **stt,
                        "median_ms": 1000.0 * stt["median_s"],
                        "mlups": ncell / stt["median_s"] / 1e6,
                        "peak_rss_gb": _rss_gb(),
                        "checksum": _checksum(out),
                    }
                )
    return rows


def case_proxy_ad(args) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for L in args.L:
        st = _proxy_state(L)
        inlet, outlet, walls = _closures(st.u_in, st.rho0)
        ncell = st.nz * st.ny * st.nx
        w = st.w.detach().requires_grad_(True)
        t0 = time.perf_counter()
        f = None
        fxs = []
        for _ in range(args.window):
            f0, _plan = _rest_field(w, st.u_in, st.rho0)
            f, probe = differentiable_step_gemm(
                f0,
                st.tau,
                None,
                weight=w,
                form="split",
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                band="auto",
                return_probe=True,
            )
            fxs.append(obstacle_force(probe, 1.0 - w)[0])
        loss = torch.stack(fxs).mean() / (0.5 * st.rho0 * st.u_in**2 * math.pi * 2.0 * st.r * L * L)
        t_fwd = time.perf_counter() - t0
        rss_fwd = _rss_gb()
        t0 = time.perf_counter()
        loss.backward()
        t_bwd = time.perf_counter() - t0
        rows.append(
            {
                "case": "proxy_ad_step",
                "geometry": "spheroid",
                "L": L,
                "form": "split",
                "window_steps": args.window,
                "checkpoint": False,
                "grid": [st.nz, st.ny, st.nx],
                "n_cells": ncell,
                "dtype": "float32",
                "backward_precision": "float64",
                "forward_s": t_fwd,
                "backward_s": t_bwd,
                "total_s": t_fwd + t_bwd,
                "loss_cd": float(loss.detach()),
                "grads": {
                    "w_sum": float(w.grad.sum()),
                    "w_abs_max": float(w.grad.abs().max()),
                },
                "rss_after_forward_gb": rss_fwd,
                "peak_rss_gb": _rss_gb(),
                "checksum": _checksum(f),
            }
        )
    return rows


def case_collision_shapes(args) -> list[dict[str, Any]]:
    """The three GEMM shapes of :func:`tensorlbm.gemm_step.collide_gemm` with the real kernel matrices.

    Operands: the equilibrium populations of the uniform inlet state with a seeded 1 % perturbation on
    the production grid of L = ``--shape-L`` (the same construction as
    ``benchmarks/gemm_collision_performance.py``), so the case needs no CAD / SDF module and is
    bit-for-bit the same input on every build."""
    nx, ny = int(round(6.0 * args.shape_L)), int(round(2.1 * args.shape_L))
    nz = ny
    ncell = nz * ny * nx
    u_in, tau = 0.06, 0.5 + 3.0 * 0.06 * args.shape_L / 1000.0
    k = kernels(tau, dtype=torch.float32, device=torch.device("cpu"))
    torch.manual_seed(42)
    feq = equilibrium_plane(1.0, u_in, 0.0, 0.0, torch.float32, torch.device("cpu"))
    f0 = (
        feq.expand(19, nz, ny, nx)
        * (1.0 + 0.01 * torch.rand((19, nz, ny, nx), dtype=torch.float32))
    ).contiguous()
    with torch.no_grad():
        f2 = f0.reshape(19, -1).contiguous()
        rho_j = torch.mm(k.P, f2)  # (4, N)
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        kk = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho_j[0]
        packed = torch.cat([f2, rho_j, kk]).contiguous()  # (29, N)
        shapes = [
            ("moments_4x19_19xN", k.P, f2),
            ("packed_19x29_29xN", k.M, packed),
            ("split_19x4_4xN", k.M[:, 19:23].contiguous(), rho_j),
        ]
        rows: list[dict[str, Any]] = []
        for name, a, b in shapes:
            m, kk_dim = a.shape
            n = b.shape[1]
            times, out = _timeit(
                lambda: torch.mm(a, b), args.shape_repeats, warmup_seconds=args.op_warmup_seconds
            )
            st = _stat(times)
            traffic = (m * kk_dim + kk_dim * n + m * n) * a.element_size()
            flops = 2.0 * m * kk_dim * n
            rows.append(
                {
                    "case": "collision_shape",
                    "shape": name,
                    "m": m,
                    "k": kk_dim,
                    "n": n,
                    "dtype": "float32",
                    "L": args.shape_L,
                    **st,
                    "median_ms": 1000.0 * st["median_s"],
                    "gflops": flops / st["median_s"] / 1e9,
                    "min_traffic_bytes": traffic,
                    "gb_per_s_min_traffic": traffic / st["median_s"] / 1e9,
                    "checksum": _checksum(out),
                }
            )
    return rows


def case_capability_probe(args) -> list[dict[str, Any]]:
    """Support / speed probe of the low-precision GEMM paths and of ``torch.compile``.

    The audit's test selection does not exercise any of them, so the probe records what each build can
    do: whether bf16 / fp16 matrix products run and how fast (one warm-up, one timed product, so the
    figure is indicative only), whether ``torch.mm(..., out_dtype=)`` and ``torch._int_mm`` exist and
    whether ``torch.compile`` can build a graph."""
    rows: list[dict[str, Any]] = []
    n = args.probe_n

    def add(name: str, ok: bool, detail: str, gflops: float | None = None) -> None:
        rows.append(
            {
                "case": "capability_probe",
                "probe": name,
                "supported": bool(ok),
                "detail": str(detail)[:200],
                "gflops": gflops,
            }
        )

    torch.manual_seed(7)
    for dtype, name in (
        (torch.float32, "mm_float32_reference"),
        (torch.bfloat16, "mm_bfloat16"),
        (torch.float16, "mm_float16"),
    ):
        try:
            a = torch.randn(n, n, dtype=dtype)
            b = torch.randn(n, n, dtype=dtype)
            torch.mm(a, b)
            t0 = time.perf_counter()
            c = torch.mm(a, b)
            el = time.perf_counter() - t0
            add(name, True, f"dtype={c.dtype}", 2.0 * n**3 / el / 1e9)
        except Exception as exc:  # noqa: BLE001 - the probe records the failure text
            add(name, False, f"{type(exc).__name__}: {str(exc)[:160]}")
    try:
        a = torch.randn(64, 64, dtype=torch.bfloat16)
        b = torch.randn(64, 64, dtype=torch.bfloat16)
        c = torch.mm(a, b, out_dtype=torch.float32)
        add("mm_out_dtype_float32", c.dtype == torch.float32, f"dtype={c.dtype}")
    except Exception as exc:  # noqa: BLE001
        add("mm_out_dtype_float32", False, f"{type(exc).__name__}: {str(exc)[:160]}")
    try:
        a = torch.randint(-8, 8, (256, 256), dtype=torch.int8)
        b = torch.randint(-8, 8, (256, 256), dtype=torch.int8)
        c = torch._int_mm(a, b)
        add("int_mm", True, f"dtype={c.dtype}")
    except Exception as exc:  # noqa: BLE001
        add("int_mm", False, f"{type(exc).__name__}: {str(exc)[:160]}")
    try:
        fn = torch.compile(lambda x: x * 2 + 1, dynamic=False)
        out = fn(torch.ones(8))
        add(
            "torch_compile", bool(torch.allclose(out, torch.full((8,), 3.0))), "graph built and ran"
        )
    except Exception as exc:  # noqa: BLE001
        add("torch_compile", False, f"{type(exc).__name__}: {str(exc)[:160]}")
    return rows


def case_dense_gemm(args) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = args.dense_n
    for dtype in (torch.float32, torch.float64):
        torch.manual_seed(1234)
        a = torch.randn(n, n, dtype=dtype)
        b = torch.randn(n, n, dtype=dtype)
        times, out = _timeit(
            lambda: torch.mm(a, b),
            args.dense_repeats,
            warmup=3,
            warmup_seconds=args.op_warmup_seconds,
        )
        st = _stat(times)
        flops = 2.0 * n**3
        traffic = 3.0 * n * n * a.element_size()
        rows.append(
            {
                "case": "dense_gemm",
                "n": n,
                "dtype": str(dtype).split(".")[-1],
                **st,
                "median_ms": 1000.0 * st["median_s"],
                "gflops": flops / st["median_s"] / 1e9,
                "gb_per_s_min_traffic": traffic / st["median_s"] / 1e9,
                "checksum": _checksum(out),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-label", default="unknown")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--shape-repeats", type=int, default=20)
    ap.add_argument("--dense-repeats", type=int, default=10)
    ap.add_argument("--dense-n", type=int, default=4096)
    ap.add_argument("--probe-n", type=int, default=2048)
    ap.add_argument("--warmup-seconds", type=float, default=3.0)
    ap.add_argument("--op-warmup-seconds", type=float, default=0.0)
    ap.add_argument("--shape-L", type=float, default=40.0)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--L", type=float, nargs="+", default=[40.0, 60.0])
    ap.add_argument("--cases", default="gemm_step,ad_step,collision_shapes,dense_gemm")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.threads < 1 or args.repeats < 3 or args.window < 1:
        ap.error("invalid thread count, repeats or window")
    cases = [c for c in args.cases.split(",") if c]
    unknown = [c for c in cases if c not in ALL_CASES]
    if unknown:
        ap.error(f"unknown cases: {unknown}")
    torch.set_num_threads(args.threads)
    _warmup(args.warmup_seconds)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        try:
            rows.extend(
                {
                    "gemm_step": case_gemm_step,
                    "ad_step": case_ad_step,
                    "proxy_step": case_proxy_step,
                    "proxy_ad": case_proxy_ad,
                    "collision_shapes": case_collision_shapes,
                    "dense_gemm": case_dense_gemm,
                    "capability_probe": case_capability_probe,
                }[case](args)
            )
        except Exception as exc:  # keep the ledger honest: a failed case is recorded, not hidden
            import traceback

            tb = traceback.format_exc().strip().splitlines()
            errors.append(
                {
                    "case": case,
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                    "traceback_tail": [line.strip()[:200] for line in tb[-4:]],
                }
            )
        print(
            f"CASE {case} done in {time.perf_counter() - t0:.1f}s rows={len(rows)}",
            flush=True,
        )
    report = {
        "schema": "tensorlbm.cpu_single_domain_baseline/1",
        "build_label": args.build_label,
        "torch_version": str(torch.__version__),
        "threads": args.threads,
        "torch_num_threads": torch.get_num_threads(),
        "cpu_capability": str(torch.backends.cpu.get_cpu_capability()),
        "affinity_cores": len(os.sched_getaffinity(0)),
        "env_threads": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_PROC_BIND",
                "OMP_PLACES",
            )
        },
        "cases_requested": cases,
        "warmup_seconds": args.warmup_seconds,
        "op_warmup_seconds": args.op_warmup_seconds,
        "peak_rss_gb": _rss_gb(),
        "rows": rows,
        "errors": errors,
    }
    with open(args.out, "w") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    print(f"WROTE {args.out} rows={len(rows)} errors={len(errors)}", flush=True)
    if errors:
        for e in errors:
            print("ERR " + json.dumps(e)[:600], flush=True)


if __name__ == "__main__":
    main()
