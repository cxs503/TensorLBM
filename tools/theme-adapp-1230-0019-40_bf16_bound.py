"""T10 mixed-precision AD gradient error-bound benchmark (AD_APP theme).

Scheme under test (the production SUBOFF differentiable chain, CPU):

* forward: FP64 GEMM collision (``differentiable_step_gemm``), exact;
* backward: the constant-left GEMM VJP quantized to BF16 with FP32
  accumulation (``bf16_mm_fp32``), result cast back to FP64 by autograd;
  the FP32 arm is the same chain with FP32 VJP quantization;
* reference: the identical chain with the FP64 VJP.

The BF16 arm runs on CPU through the explicit opt-in
``TENSORLBM_BF16_CPU=1`` (default contract stays CUDA-only).

Predeclared gates (fixed before any result was inspected):

* ``rel_fp32 = ||g32 - g64|| / ||g64|| <= 1e-4`` at 20 and 40 steps;
* ``rel_bf16 = ||g16 - g64|| / ||g64|| <= 5e-2`` at 20 and 40 steps;
* long-term stability: ``rel(40) <= 2 * rel(20) + 1e-6`` per arm;
* reference validation: FP64 AD gradient vs central finite difference
  (relative step 1e-6) with ``||g64 - gfd|| / ||gfd|| <= 1e-5``.

The gradient vector stacks the four bare-hull shape parameters
``(r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult)``.

Every arm and every FD evaluation runs in a fresh child process, so no
cache or allocator state can leak between arms.

Usage (from the repository root)::

    PYTHONPATH=src python3 tools/theme-adapp-1230-0019-40_bf16_bound.py \
        --out docs/theme-adapp-1230-0019-40
    PYTHONPATH=src python3 tools/theme-adapp-1230-0019-40_bf16_bound.py \
        --check docs/theme-adapp-1230-0019-40/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
MODES = ("float64", "float32", "bfloat16")
STEPS = (20, 40)
FD_REL_STEP = 1e-6

# Predeclared gates (see module docstring).  Do not tune after seeing results.
GATE_FP32 = 1e-4
GATE_BF16 = 5e-2
GATE_FD = 1e-5
STABILITY_FACTOR = 2.0
STABILITY_FLOOR = 1e-6


def _rel_l2(a: list[float], b: list[float]) -> float:
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(x * x for x in b))
    return num / den if den > 0.0 else float("inf")


def _run_one_arm(steps: int, mode: str) -> dict:
    """One (steps, mode) rollout in this process; returns loss + 4 gradients."""
    import torch

    torch.set_num_threads(8)
    if mode == "bfloat16":
        os.environ["TENSORLBM_BF16_CPU"] = "1"
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    cfg = SuboffAdConfig(
        L=12,
        n_steps=steps,
        re=1000.0,
        device="cpu",
        dtype="float64",
        backward_precision=mode,
        checkpoint=True,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads = {}
    for name in PARAMS:
        p = getattr(geom.params, name)
        if p.grad is None:
            raise RuntimeError(f"parameter {name} has no gradient")
        grads[name] = float(p.grad.item())
    return {"steps": steps, "mode": mode, "loss": float(loss.item()), "grads": grads}


def _run_one_fd(steps: int, param: str, sign: int) -> dict:
    """One perturbed FP64 forward (loss only) for the central difference."""
    import torch

    torch.set_num_threads(8)
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    cfg = SuboffAdConfig(
        L=12,
        n_steps=steps,
        re=1000.0,
        device="cpu",
        dtype="float64",
        backward_precision="float64",
        checkpoint=True,
    )
    from tensorlbm.suboff_cad import SuboffConfig

    value = float(getattr(SuboffConfig(), param))
    mults = {param: value * (1.0 + sign * FD_REL_STEP)}
    geom = SuboffAdGeometry(cfg.grid, mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    return {"steps": steps, "param": param, "sign": sign, "loss": float(loss.item()), "value": value}


def _spawn(role: str, **kw) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--role", role]
    for key, val in kw.items():
        cmd += [f"--{key.replace('_', '-')}", str(val)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"{role} {kw} failed rc={proc.returncode}\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _cached(cache_dir: str | None, key: str, role: str, **kw) -> dict:
    if cache_dir:
        path = Path(cache_dir) / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    payload = _spawn(role, **kw)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path = Path(cache_dir) / f"{key}.json"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return payload


def run_suite(cache_dir: str | None = None) -> dict:
    arms = {}
    for steps in STEPS:
        for mode in MODES:
            arms[f"{steps}_{mode}"] = _cached(cache_dir, f"arm_{steps}_{mode}", "arm", steps=steps, mode=mode)
    fd = {}
    for steps in STEPS:
        for param in PARAMS:
            for sign in (+1, -1):
                fd[f"{steps}_{param}_{sign}"] = _cached(
                    cache_dir, f"fd_{steps}_{param}_{sign}", "fd", steps=steps, param=param, sign=sign
                )

    rows = []
    for steps in STEPS:
        g64 = arms[f"{steps}_float64"]["grads"]
        g32 = arms[f"{steps}_float32"]["grads"]
        g16 = arms[f"{steps}_bfloat16"]["grads"]
        v64 = [g64[p] for p in PARAMS]
        v32 = [g32[p] for p in PARAMS]
        v16 = [g16[p] for p in PARAMS]
        rel32 = _rel_l2(v32, v64)
        rel16 = _rel_l2(v16, v64)
        fd_vec = []
        for p in PARAMS:
            lo = fd[f"{steps}_{p}_{-1}"]["loss"]
            hi = fd[f"{steps}_{p}_{1}"]["loss"]
            value = fd[f"{steps}_{p}_{1}"]["value"]
            h = FD_REL_STEP * value
            fd_vec.append((hi - lo) / (2.0 * h))
        fd_rel = _rel_l2(v64, fd_vec)
        rows.append(
            {
                "steps": steps,
                "loss_fp64": arms[f"{steps}_float64"]["loss"],
                "loss_fp32": arms[f"{steps}_float32"]["loss"],
                "loss_bf16": arms[f"{steps}_bfloat16"]["loss"],
                "grad_fp64": g64,
                "grad_fp32": g32,
                "grad_bf16": g16,
                "grad_fd": dict(zip(PARAMS, fd_vec)),
                "rel_fp32": rel32,
                "rel_bf16": rel16,
                "rel_fd": fd_rel,
            }
        )

    r20 = next(r for r in rows if r["steps"] == 20)
    r40 = next(r for r in rows if r["steps"] == 40)
    gates = {
        "fp32_20": r20["rel_fp32"] <= GATE_FP32,
        "fp32_40": r40["rel_fp32"] <= GATE_FP32,
        "bf16_20": r20["rel_bf16"] <= GATE_BF16,
        "bf16_40": r40["rel_bf16"] <= GATE_BF16,
        "stability_fp32": r40["rel_fp32"] <= STABILITY_FACTOR * r20["rel_fp32"] + STABILITY_FLOOR,
        "stability_bf16": r40["rel_bf16"] <= STABILITY_FACTOR * r20["rel_bf16"] + STABILITY_FLOOR,
        "fd_20": r20["rel_fd"] <= GATE_FD,
        "fd_40": r40["rel_fd"] <= GATE_FD,
    }
    payload = {
        "task_key": "theme-adapp-1230-0019-40",
        "scheme": {
            "forward": "FP64 GEMM (differentiable_step_gemm, checkpoint=True)",
            "backward": "constant-left GEMM VJP quantized to the arm dtype, FP32 accumulation for bf16 (bf16_mm_fp32), cast to FP64",
            "cpu_bf16_optin": "TENSORLBM_BF16_CPU=1",
            "grid": "L=12 SUBOFF bare hull, 25x25x72 cells, Re=1000, u_in=0.06",
            "params": list(PARAMS),
            "fd_relative_step": FD_REL_STEP,
        },
        "gates": {
            "fp32_max": GATE_FP32,
            "bf16_max": GATE_BF16,
            "fd_max": GATE_FD,
            "stability": "rel(40) <= 2*rel(20) + 1e-6",
        },
        "rows": rows,
        "gates_passed": gates,
        "pass": all(gates.values()),
    }
    return payload


def render_markdown(payload: dict) -> str:
    lines = [
        "# T10 mixed-precision AD gradient error bound (bf16 backward, FP64 accumulation)",
        "",
        "Scheme: FP64 GEMM forward; VJP quantized to the arm dtype (FP32 / BF16 with FP32",
        "accumulation); gradient accumulated in FP64.  Grid: L=12 SUBOFF bare hull",
        "(25x25x72), Re=1000, checkpoint=True, four shape parameters.",
        "",
        "| steps | arm | loss | rel vs FP64 | gate | pass |",
        "|---:|---|---:|---:|---:|:---:|",
    ]
    for row in payload["rows"]:
        s = row["steps"]
        lines.append(f"| {s} | fp64 (ref) | {row['loss_fp64']:.12g} | 0 (reference) | - | - |")
        lines.append(f"| {s} | fp32 | {row['loss_fp32']:.12g} | {row['rel_fp32']:.3e} | <={GATE_FP32:g} | {'yes' if row['rel_fp32'] <= GATE_FP32 else 'NO'} |")
        lines.append(f"| {s} | bf16 | {row['loss_bf16']:.12g} | {row['rel_bf16']:.3e} | <={GATE_BF16:g} | {'yes' if row['rel_bf16'] <= GATE_BF16 else 'NO'} |")
        lines.append(f"| {s} | FD (ref check) | - | {row['rel_fd']:.3e} | <={GATE_FD:g} | {'yes' if row['rel_fd'] <= GATE_FD else 'NO'} |")
    r20 = payload["rows"][0]
    r40 = payload["rows"][1]
    lines += [
        "",
        "Long-term stability (predeclared: rel(40) <= 2*rel(20) + 1e-6):",
        "",
        f"* fp32: {r40['rel_fp32']:.3e} vs 2*{r20['rel_fp32']:.3e}+1e-6 -> "
        f"{'pass' if r40['rel_fp32'] <= 2 * r20['rel_fp32'] + 1e-6 else 'FAIL'}",
        f"* bf16: {r40['rel_bf16']:.3e} vs 2*{r20['rel_bf16']:.3e}+1e-6 -> "
        f"{'pass' if r40['rel_bf16'] <= 2 * r20['rel_bf16'] + 1e-6 else 'FAIL'}",
        "",
        "Per-parameter gradients (FP64 reference / FP32 / BF16 / FD):",
        "",
        "| steps | param | fp64 | fp32 | bf16 | fd |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        for p in PARAMS:
            lines.append(
                f"| {row['steps']} | {p} | {row['grad_fp64'][p]:.9g} | {row['grad_fp32'][p]:.9g} "
                f"| {row['grad_bf16'][p]:.9g} | {row['grad_fd'][p]:.9g} |"
            )
    lines += [
        "",
        f"All gates passed: **{str(payload['pass']).lower()}** "
        f"({sum(payload['gates_passed'].values())}/{len(payload['gates_passed'])}).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="run", choices=("run", "arm", "fd"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--mode", default="float64")
    ap.add_argument("--param", default="r_over_l")
    ap.add_argument("--sign", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--check", default=None)
    a = ap.parse_args()

    if a.role == "arm":
        print(json.dumps(_run_one_arm(a.steps, a.mode)))
        return 0
    if a.role == "fd":
        print(json.dumps(_run_one_fd(a.steps, a.param, a.sign)))
        return 0
    if a.check is not None:
        payload = json.loads(Path(a.check).read_text(encoding="utf-8"))
        ok = bool(payload.get("pass")) and all(payload.get("gates_passed", {}).values())
        print(json.dumps({"check": a.check, "pass": ok}))
        return 0 if ok else 1
    payload = run_suite(a.cache_dir)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        (out / "results.md").write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "gates": payload["gates_passed"]}))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
