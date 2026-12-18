#!/usr/bin/env python3
"""方柱 Re=100 自由流涡脱落 — 2D 自由流数值口径验证（播种+sponge 工程链复用）。

基于 benchmarks/verified/cylinder/re100/run.py（Braza 验证）的完整工程链
直接改造：圆形掩码 → 方块掩码（half-way BB 精确边长 D），其余环节
（播种 + sponge + MRT + far_field + Ladd MEM 测力 + FFT 测 St）全部复用。

工程链（库 solver + 库 BC，零手写 collide/stream/equilibrium）：
- tensorlbm.solver.collide_mrt（tau_field 逐格松弛 = sponge）+ stream
- tensorlbm.boundaries.far_field_bc_2d（入口/两侧自由流 Dirichlet + 出口
  零梯度 + obstacle bounce-back，一次调用）
- tensorlbm.boundaries.make_sponge_strength（下游 10D 渐变吸收层）
- tensorlbm.boundaries.compute_obstacle_forces（Ladd 动量交换 Cd/Cl，
  post-stream、pre-bounce-back 采样）
- tensorlbm.d2q9.equilibrium

物理设置：
- 自由流方柱（正置，尖锐前缘分离），Re = U·D/ν = 100
- 域 40D×40D（blockage 2.5%），方块中心距入口 10D
- 下游 10D sponge：τ_eff = τ·(1 + α·σ)，α=10，σ 二次渐变
- 入口播种：2 个 St_seed=0.14 周期、10% 振幅正弦横向扰动后回归自由流
- ν = U·D/Re，τ = 3ν + 0.5

参考口径（2D 自由流、无障/低阻塞数值基准，正置 α=0°；多源核对见
REFERENCE_AUDIT.md）：
- St ≈ 0.147（2D 自由流数值簇 0.145-0.149；实验 Okajima 1982 为 0.143-0.145，
  2D 数值系统性略高于实验——2D 忽略展向三维失稳，高估 St，故不以实验为参考）
- Cd ≈ 1.48（2D 自由流数值簇 1.44-1.52，中位 1.488）
- 来源（ar5iv/arxiv 全文表格）：arxiv 2411.03124v4 Table 1（Re=100:
  Sohankar 1.46/0.147、Yoon 1.44/0.145、Present 1.48/0.147）、
  arxiv 2309.09197 Table 2（Sohankar 1.477/0.146、Sahu 1.488/0.149、
  Sen 1.530/0.145、Present 1.495/0.145）、arxiv 2308.08085v3 Table 8
  （Fakhari&Lee 1.51/0.149、González 1.50/0.145 等）、arxiv 2404.12123
  （Present 1.476）、arxiv 2405.12834（≈1.47-1.55/0.145-0.148）
- 误用排除：Sohankar 1997 通道配置 Cd≈2.05（高阻塞加速）不适用自由流；
  Sharma&Eswaran 2004 Cd=1.57 为较小域（较高阻塞）结果，亦不适用 40D 低阻塞域

compile 路径（tensorlbm.compile_utils，lesson 2 双变体）：
- 播种期（前 2 个 St_seed 周期）与自由流期是两种步进模式 → 编译两个
  变体（_step_seeded / _step_plain），eager 驱动循环按步序号选择
- Cd/Cl 为编译函数的 per-step 张量输出，留在 GPU 上累积，结束后一次性
  .cpu()——逐步 .item() 同步留在编译域外

用法：
    run.py --D 32 48 --device sdaa:0 [--compile-mode default|eager] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <repo>/benchmarks (compile_route)

import numpy as np
import torch
from compile_route import (  # noqa: E402
    add_compile_mode_arg,
    compile_mode_from_args,
    compile_status_of,
    route_step,
)


def _default_device() -> str:
    """Pick the first available accelerator on this host (SDAA > CUDA > CPU).

    Historical runs hardcoded ``cuda:0``; the current host is a Hygon/SDAA
    node (torch built without CUDA).  Mirrors the suboff_re1000 standard.
    """
    try:
        import torch_sdaa  # noqa: F401

        if getattr(torch, "sdaa", None) is not None and torch.sdaa.is_available():
            return "sdaa:0"
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


from tensorlbm.boundaries import (
    compute_obstacle_forces,
    far_field_bc_2d,
    make_sponge_strength,
)
from tensorlbm.d2q9 import equilibrium
from tensorlbm.solver import collide_mrt, stream

# 参考值 = 2D 自由流无障/低阻塞数值基准簇的中心值（多源核对见 REFERENCE_AUDIT.md）。
# 参考口径裁定（2026-09-29）：本 solver 为 2D、域 40D（blockage 2.5%），正确对标
# 2D 自由流数值基准（非实验、非通道/受限口径）。
# 参考常量与测力列口径的唯一来源：refspec.py（audit m16183 返修项 3）。
# 本文件禁止再定义 REF_CD/REF_ST —— tests/test_square_cylinder_case.py 结构性强校验。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from refspec import (  # noqa: E402
    DOMAIN_D,
    REF_CD,
    REF_ST,
    SPONGE_D,
    ST_SEED,
)

# 域/播种参数（与 cylinder_re100 完全同口径，仅 St_seed 换方柱值）
SQUARE_X_D = 10.0  # 方块中心距入口 10D
SPONGE_ALPHA = 10.0  # τ_eff = τ·(1 + α·σ)，collide_mrt docstring 公式
SEED_AMPL = 0.10  # 播种 uy 振幅（× u_in）
SEED_PERIODS = 2.0  # 播种持续 2 个 St_seed 周期


def square_mask(
    nx: int, ny: int, cx: float, cy: float, side: float, device: torch.device
) -> torch.Tensor:
    """正置方块掩码，half-way BB → 有效边长精确等于 side。

    与 cylinder_mask 同接口风格（nx, ny, cx, cy, size, device）。
    x0..x1 覆盖 side 个固体格，half-way bounce-back 把壁面放在
    x0-0.5 / x1+0.5，流体-固体交界面的有效尺寸恰为 side 格。
    """
    x0 = int(round(cx - side / 2.0))
    x1 = x0 + int(round(side)) - 1
    y0 = int(round(cy - side / 2.0))
    y1 = y0 + int(round(side)) - 1
    yy, xx = torch.meshgrid(
        torch.arange(ny, device=device),
        torch.arange(nx, device=device),
        indexing="ij",
    )
    return (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)


def analyze_forces(
    fx_np: np.ndarray,
    fy_np: np.ndarray,
    *,
    D: int,
    u_in: float,
    warmup_frac: float = 0.5,
    min_samples: int = 256,
) -> dict:
    """Cd mean + Strouhal number from per-step force histories (numpy, post-run).

    Extracted from :func:`run_case` so chunked/restarted drivers can reuse the
    exact same post-processing (``benchmarks/pending/square_cylinder_norberg/run_chunked.py``).

    - ``q_dyn = 0.5 * rho * u_in^2 * D`` (rho = 1 in lattice units, D in cells)
    - Cd = mean of ``fx/q_dyn`` over the last ``1 - warmup_frac`` of the record
    - St = spectral peak of the mean-removed Cl with Hann window + parabolic
      interpolation (robust to per-step noise); lagged zero-crossing period as
      an independent cross-check.
    """
    q_dyn = 0.5 * 1.0 * u_in * u_in * D  # 动压尺度（rho=1，D 为边长格数）
    n = fx_np.size
    w0 = int(warmup_frac * n)  # 稳态分析窗起点
    cd_series = fx_np / q_dyn
    cl_series = fy_np / q_dyn
    cd_mean = float(cd_series[w0:].mean())

    cl_w = cl_series[w0:] - cl_series[w0:].mean()
    st_val = float("nan")
    st_cross = float("nan")
    if cl_w.size >= min_samples:
        spec = np.abs(np.fft.rfft(cl_w * np.hanning(cl_w.size)))
        k = int(np.argmax(spec[1:])) + 1  # 跳过 DC
        delta = 0.0
        if 0 < k < spec.size - 1:
            a, b, c = spec[k - 1], spec[k], spec[k + 1]
            den = a - 2 * b + c
            if abs(den) > 1e-30:
                delta = float(0.5 * (a - c) / den)
        st_val = float((k + delta) / cl_w.size * D / u_in)
        thr = 0.25 * float(np.abs(cl_w).max())
        sig = np.where(cl_w >= thr, 1, np.where(cl_w <= -thr, -1, 0))
        idx = np.where(sig != 0, np.arange(sig.size), -1)
        last = np.maximum.accumulate(idx)
        state = np.where(last >= 0, sig[np.maximum(last, 0)], 0)
        crossings = np.where((state[:-1] < 0) & (state[1:] > 0))[0] + 1
        if len(crossings) >= 3:
            t_shed = float(np.median(np.diff(crossings)))
            st_cross = D / (u_in * t_shed)

    return {
        "cd_series": cd_series,
        "cl_series": cl_series,
        "cd_mean": cd_mean,
        "st": st_val,
        "st_crossing": st_cross,
        "cl_amp": float(np.abs(cl_w).max()) if cl_w.size else float("nan"),
        "analyze_from": w0,
        "q_dyn": q_dyn,
    }


def run_case(
    D: int,
    re: float,
    u_in: float,
    steps: int,
    device: torch.device,
    compile_mode: str | None = "default",
    warmup_frac: float = 0.5,
    out_path: str | None = None,
    series_path: str | None = None,
    field_dump_path: str | None = None,
    # --- geometry / reference overrides (defaults = Re=100 40D case, bit-identical) ---
    domain_x_d: float = DOMAIN_D,
    domain_y_d: float = DOMAIN_D,
    sponge_d: float = SPONGE_D,
    st_seed: float = ST_SEED,
    ref_cd: float = REF_CD,
    ref_st: float = REF_ST,
    x_center_d: float = SQUARE_X_D,
) -> dict:
    """Run one square-cylinder free-stream case.

    ``domain_y_d`` sets the cross-stream height -> blockage ratio = 1/domain_y_d
    (e.g. 20.0 -> blockage 1/20 = 5%, the Norberg-1993 wind-tunnel blockage).
    ``domain_x_d`` is the streamwise length (independent of blockage).
    Overrides default to the historical Re=100 40D x 40D configuration, so the
    existing verified case is untouched when they are not passed.
    """
    nx = int(domain_x_d * D)
    ny = int(domain_y_d * D)
    nu = u_in * D / re
    tau = 0.5 + 3.0 * nu

    mask = square_mask(nx, ny, x_center_d * D, ny / 2.0, D, device)
    sigma = make_sponge_strength(
        ny, nx, int(nx - sponge_d * D), int(sponge_d * D), power=2.0, device=device
    )
    tau_field = tau * (1.0 + SPONGE_ALPHA * sigma)  # τ_eff = τ·(1 + α·σ)

    # 初值：自由流平衡态（固体格内分布由首步 BB 覆盖，同 cylinder 口径）
    rho0 = torch.ones((ny, nx), device=device)
    f = equilibrium(rho0, torch.full_like(rho0, u_in), torch.zeros_like(rho0))

    # ---- 整步步进函数（共性 compile 路径，双变体：播种期 / 自由流期）----
    def _forces_and_farfield(f):
        fx, fy = compute_obstacle_forces(f, mask)  # post-stream, pre-bounce-back
        return far_field_bc_2d(f, u_in, mask), fx, fy

    def _step_plain(f):
        return _forces_and_farfield(stream(collide_mrt(f, tau, tau_field=tau_field)))

    def _step_seeded(f, uy_col):
        f, fx, fy = _forces_and_farfield(stream(collide_mrt(f, tau, tau_field=tau_field)))
        # 入口播种：整列覆盖为 feq(rho=1, u_in, uy_seed(t))；两周期后由
        # _step_plain 回归纯自由流
        f[:, :, 0] = equilibrium(
            torch.ones((ny, 1), device=f.device, dtype=f.dtype),
            torch.full((ny, 1), u_in, device=f.device, dtype=f.dtype),
            uy_col.view(ny, 1),
        )[:, :, 0]
        return f, fx, fy

    step_plain = route_step(_step_plain, compile_mode, name=f"square_re100[D{D}]plain")
    step_seeded = route_step(_step_seeded, compile_mode, name=f"square_re100[D{D}]seed", quiet=True)

    omega_seed = 2.0 * math.pi * st_seed * u_in / D
    seed_steps = int(round(SEED_PERIODS / (st_seed * u_in / D)))
    uy_amp = SEED_AMPL * u_in

    fx_hist: list[torch.Tensor] = []
    fy_hist: list[torch.Tensor] = []
    t0 = time.time()
    for step in range(1, steps + 1):
        if step <= seed_steps:
            uy_val = uy_amp * math.sin(omega_seed * step)
            uy_col = torch.full((ny,), uy_val, device=device, dtype=f.dtype)
            f, fx, fy = step_seeded(f, uy_col)
        else:
            f, fx, fy = step_plain(f)
        fx_hist.append(fx)
        fy_hist.append(fy)
    elapsed = time.time() - t0
    if not bool(torch.isfinite(f).all().item()):
        raise RuntimeError(f"D={D}: non-finite populations after {steps} steps")

    fx_np = torch.stack(fx_hist).detach().cpu().numpy().astype(np.float64)
    fy_np = torch.stack(fy_hist).detach().cpu().numpy().astype(np.float64)

    ana = analyze_forces(fx_np, fy_np, D=D, u_in=u_in, warmup_frac=warmup_frac)
    cd_series, cl_series = ana["cd_series"], ana["cl_series"]
    cd_mean, st_val, st_cross, cl_amp = ana["cd_mean"], ana["st"], ana["st_crossing"], ana["cl_amp"]
    w0 = ana["analyze_from"]

    err_cd = (cd_mean - ref_cd) / ref_cd * 100.0
    err_st = (st_val - ref_st) / ref_st * 100.0

    # Routing outcome (final after the loop): 'compiled', 'eager_fallback' or
    # 'eager'.  A run is effective-eager if ANY routed variant fell back (or
    # was eager); persisted to result.json for auditability (see
    # compile_route docstring, SDAA teco limitation).
    _cs = [compile_status_of(step_plain), compile_status_of(step_seeded)]
    _fb = next((c for c in _cs if c["compile_status"] == "eager_fallback"), None)
    if _fb is not None:
        compile_status_v = "eager_fallback"
        compile_status_reason_v = _fb["compile_status_reason"]
    elif _cs and all(c["compile_status"] == "eager" for c in _cs):
        compile_status_v, compile_status_reason_v = "eager", None
    else:
        compile_status_v, compile_status_reason_v = "compiled", None
    compile_mode_effective_v = (
        "eager" if compile_status_v in ("eager", "eager_fallback") else compile_mode
    )

    if series_path:
        np.savez(series_path, cd=cd_series, cl=cl_series, warmup_from=w0)

    if field_dump_path:
        # Post-processing only (no numerics touched): final velocity field +
        # mask, for report figures (vorticity/speed contours).
        rho = f.sum(0)
        ex = torch.tensor([0.0, 1, 0, -1, 0, 1, -1, -1, 1]).view(9, 1, 1)
        ey = torch.tensor([0.0, 0, 1, 0, -1, 1, 1, -1, -1]).view(9, 1, 1)
        ux = ((f * ex).sum(0) / rho).cpu().numpy()
        uy = ((f * ey).sum(0) / rho).cpu().numpy()
        np.savez_compressed(
            field_dump_path, ux=ux, uy=uy, mask=mask.cpu().numpy(), D=D, u_in=u_in
        )

    result = {
        "case": (
            "square_cylinder_re100_free_stream_vortex_shedding"
            if (domain_x_d, domain_y_d) == (DOMAIN_D, DOMAIN_D)
            else "square_cylinder_free_stream"
        ),
        "domain_x_d": domain_x_d,
        "domain_y_d": domain_y_d,
        "blockage": round(1.0 / domain_y_d, 5),
        "x_center_d": x_center_d,
        "D": D,
        "nx": nx,
        "ny": ny,
        "re": re,
        "u_in": u_in,
        "nu_lb": nu,
        "tau": round(tau, 6),
        "sponge": {
            "x0": int(nx - sponge_d * D),
            "width": int(sponge_d * D),
            "alpha": SPONGE_ALPHA,
            "power": 2.0,
        },
        "seed": {
            "st_seed": st_seed,
            "ampl_frac": SEED_AMPL,
            "periods": SEED_PERIODS,
            "steps": seed_steps,
        },
        "steps": steps,
        "warmup_frac": warmup_frac,
        "analyze_from": w0,
        "compile_mode": compile_mode,
        "compile_mode_effective": compile_mode_effective_v,
        "compile_status": compile_status_v,
        "compile_status_reason": compile_status_reason_v,
        "cd": round(cd_mean, 4),
        "cd_ref": ref_cd,
        "err_pct": round(err_cd, 2),
        "st": round(st_val, 4) if math.isfinite(st_val) else None,
        "st_ref": ref_st,
        "st_err_pct": round(err_st, 2) if math.isfinite(err_st) else None,
        "st_crossing": round(st_cross, 4) if math.isfinite(st_cross) else None,
        "cl_amp": cl_amp,
        "finite": True,
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"[square D={D} Re={re:g}] steps={steps} t={elapsed:.0f}s Cd={cd_mean:.4f} "
        f"({err_cd:+.2f}%) St={st_val:.4f} ({err_st:+.2f}%) "
        f"cl_amp={cl_amp:.4f} seed_steps={seed_steps} "
        f"compile_effective={compile_mode_effective_v!r}",
        flush=True,
    )
    if out_path:
        Path(out_path).write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="square cylinder Re=100 free-stream vortex shedding (Okajima)"
    )
    ap.add_argument("--D", type=int, nargs="+", default=[32, 48])
    ap.add_argument("--re", type=float, default=100.0)
    ap.add_argument("--u-in", type=float, default=0.05)
    ap.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=None,
        help="per-D step counts; default 60000 (D=32) / 90000 (D=48)",
    )
    ap.add_argument(
        "--device",
        default=None,
        help="torch device, e.g. sdaa:0 / cuda:0 (auto-detect if unset)",
    )
    ap.add_argument("--warmup-frac", type=float, default=0.5)
    ap.add_argument(
        "--domain-x",
        type=float,
        default=DOMAIN_D,
        help="streamwise domain length in D (default 40, the Re=100 case)",
    )
    ap.add_argument(
        "--domain-y",
        type=float,
        default=DOMAIN_D,
        help="cross-stream domain height in D -> blockage = 1/domain-y (default 40)",
    )
    ap.add_argument("--sponge-d", type=float, default=SPONGE_D, help="sponge width in D")
    ap.add_argument("--st-seed", type=float, default=ST_SEED, help="inlet seeding Strouhal")
    ap.add_argument("--ref-cd", type=float, default=REF_CD, help="reference Cd for error")
    ap.add_argument("--ref-st", type=float, default=REF_ST, help="reference St for error")
    ap.add_argument("--out", default="")
    add_compile_mode_arg(ap)
    args = ap.parse_args()

    device = torch.device(args.device if args.device else _default_device())
    compile_mode = compile_mode_from_args(args)
    default_steps = {32: 60000, 48: 90000}
    steps_list = args.steps or [default_steps.get(D, 60000) for D in args.D]

    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    grids = {}
    for D, steps in zip(args.D, steps_list):
        grids[str(D)] = run_case(
            D,
            args.re,
            args.u_in,
            steps,
            device,
            compile_mode=compile_mode,
            warmup_frac=args.warmup_frac,
            out_path=str(out / f"case_D{D}.json") if out else None,
            domain_x_d=args.domain_x,
            domain_y_d=args.domain_y,
            sponge_d=args.sponge_d,
            st_seed=args.st_seed,
            ref_cd=args.ref_cd,
            ref_st=args.ref_st,
        )

    cds = [g["cd"] for g in grids.values()]
    cd_errs = [g["err_pct"] for g in grids.values()]
    st_errs = [g["st_err_pct"] for g in grids.values()]

    def _within_3pct(vals: list[float | None]) -> bool | None:
        """True/False over the measured error percentages; ``None`` if none.

        ``st_err_pct`` is ``None`` whenever the lift spectrum cannot be
        resolved (analysis window too short for a Strouhal peak).  A bare
        ``abs(g["st_err_pct"])`` would then raise ``TypeError`` at summary
        time — *after* every expensive grid has finished stepping — so the
        aggregate treats an unmeasured St as not-passing, and reports
        ``None`` only when the tolerance is genuinely not applicable
        (every grid unmeasured).
        """
        if vals and all(v is None for v in vals):
            return None
        return all(v is not None and abs(v) <= 3.0 for v in vals)

    summary = {
        "case": "square_cylinder_re100_free_stream_vortex_shedding",
        "reference": "2D free-stream (unconfined/low-blockage) numerical, Re=100, "
        "alpha=0: Cd~1.48 [1.44-1.52], St~0.147 [0.145-0.149] "
        "(arxiv 2411.03124v4, 2309.09197, 2308.08085v3, 2404.12123, 2405.12834)",
        "grids": grids,
        "compile_mode": compile_mode,
        "compile_mode_effective": (
            "eager"
            if any(g.get("compile_status") in ("eager", "eager_fallback") for g in grids.values())
            else compile_mode
        ),
        "convergence": {
            "cd": cds,
            "err_decreased": abs(grids[str(args.D[-1])]["err_pct"])
            <= abs(grids[str(args.D[0])]["err_pct"])
            if len(cds) > 1
            else None,
            "cd_within_3pct": _within_3pct(cd_errs),
            "st_within_3pct": _within_3pct(st_errs),
        },
    }
    if out:
        (out / "result.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["convergence"]), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
