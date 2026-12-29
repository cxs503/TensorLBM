#!/usr/bin/env python3
"""One-click evidence for the differentiable Guo body force of the GEMM LBM step.

Produces ``results.json`` / ``results.md`` and re-verifies an archived payload (``--check``):
exact discrete invariants, AD-vs-central-FD gradients over six directions, the Newton calibration
application and the fail-closed invalid-force table.  Thresholds are predeclared constants and
``--check`` recomputes every measurement in a fresh process; any divergence or threshold breach
exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec  # noqa: E402
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.gemm_step import differentiable_step_gemm, kernels  # noqa: E402
from tensorlbm.theme_adapp_1229_2056_93_forced_step import (  # noqa: E402
    collide_gemm_forced,
    guo_force_term,
    validate_force,
)

TASK_KEY = "theme_adapp_1229_2056_93"
SCHEMA = "theme_adapp_1229_2056_93_forced_step/v1"
DTYPE = torch.float64
TAU = 0.9
FD_STEP = 1e-6

# predeclared acceptance thresholds
BALANCE_LIMIT = 1e-12
RAMP_LIMIT = 1e-12
ANALYTIC_LIMIT = 1e-12
FD_LIMIT = 1e-6
NEWTON_LIMIT = 1e-10
MIN_INVALID_CASES = 15
INVALID_ACCEPTED_MAX = 0


def _rest_state(shape):
    nz, ny, nx = shape
    zero = torch.tensor(0.0, dtype=DTYPE)
    feq = equilibrium3d(torch.tensor(1.0, dtype=DTYPE), zero, zero, zero, "cpu")
    return feq.view(19, 1, 1, 1).expand(19, nz, ny, nx).clone()


def _moments(f):
    k = kernels(TAU, dtype=f.dtype, device=f.device)
    return k.P @ f.reshape(19, -1)


def _energy(f):
    m = _moments(f)
    return ((m[1] ** 2 + m[2] ** 2 + m[3] ** 2) / m[0]).sum() / m[0].numel()


def _rollout(f, force, steps, **kwargs):
    out = f
    for _ in range(steps):
        out = differentiable_step_gemm(out, TAU, force=force, **kwargs)
    return out


def _fd_grad(fn, x, eps=FD_STEP):
    grad = torch.zeros_like(x)
    flat = x.reshape(-1)
    gflat = grad.reshape(-1)
    for i in range(flat.numel()):
        xp = flat.clone()
        xm = flat.clone()
        xp[i] += eps
        xm[i] -= eps
        gflat[i] = (fn(xp.view(x.shape)) - fn(xm.view(x.shape))) / (2.0 * eps)
    return grad


def _direction_rel(fn, x, seed):
    v = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=DTYPE)
    v = v / v.norm()
    leaf = x.detach().clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(fn(leaf), leaf)
    ad = float((g_ad * v).sum())
    fd = float((fn(x + FD_STEP * v) - fn(x - FD_STEP * v)) / (2.0 * FD_STEP))
    denom = max(abs(fd), abs(ad), 1e-12)
    return abs(ad - fd) / denom


def _full_rel(fn, x):
    leaf = x.detach().clone().requires_grad_(True)
    (g_ad,) = torch.autograd.grad(fn(leaf), leaf)
    g_fd = _fd_grad(fn, x)
    return float((g_ad - g_fd).norm() / g_fd.norm())


def measure() -> dict:
    out: dict = {}

    # 1. exact per-cell momentum balance (uniform and spatial force)
    shape = (6, 6, 6)
    f = _rest_state(shape)
    k = kernels(TAU, dtype=DTYPE)
    amp = torch.tensor([1e-4, -2e-5, 3e-5], dtype=DTYPE)
    force_u = validate_force(amp, shape, DTYPE, f.device)
    fc = collide_gemm_forced(f, k.P, k.M, force_u, TAU, split=True)
    m = k.P @ (fc.reshape(19, -1) - f.reshape(19, -1))
    out["balance_uniform_max_abs"] = max(
        float(m[0].abs().max()), float((m[1:4] - amp.view(3, 1)).abs().max())
    )
    g = torch.Generator().manual_seed(7)
    field = torch.randn((3,) + shape, generator=g, dtype=DTYPE) * 1e-4
    fv = validate_force(field, shape, DTYPE, f.device)
    fc2 = collide_gemm_forced(f, k.P, k.M, fv, TAU, split=False)
    m2 = k.P @ (fc2.reshape(19, -1) - f.reshape(19, -1))
    out["balance_spatial_max_abs"] = max(
        float(m2[0].abs().max()), float((m2[1:4] - fv).abs().max())
    )

    # 2. uniform-force exact linear ramp over 5 streamed steps
    g6 = _rest_state(shape)
    ramp = 0.0
    rho_err = 0.0
    series_jx = []
    series_analytic = []
    for n in range(1, 6):
        g6 = differentiable_step_gemm(g6, TAU, force=amp)
        mm = _moments(g6)
        rho_err = max(rho_err, float((mm[0] - 1.0).abs().max()))
        ramp = max(ramp, float((mm[1:4] - amp.view(3, 1) * n).abs().max()))
        series_jx.append(float(mm[1].mean()))
        series_analytic.append(float(amp[0]) * n)
    out["ramp_max_abs_5step"] = ramp
    out["ramp_rho_max_abs_5step"] = rho_err
    out["ramp_series_jx"] = series_jx
    out["ramp_series_analytic"] = series_analytic

    # 3. zero force bitwise identical to force-free; split/packed agreement
    f4 = _rest_state((4, 4, 4))
    out["zero_force_bitwise_split"] = bool(
        torch.equal(
            differentiable_step_gemm(f4, TAU, form="split"),
            differentiable_step_gemm(f4, TAU, form="split", force=torch.zeros(3, dtype=DTYPE)),
        )
    )
    out["zero_force_bitwise_packed"] = bool(
        torch.equal(
            differentiable_step_gemm(f4, TAU, form="packed"),
            differentiable_step_gemm(f4, TAU, form="packed", force=torch.zeros(3, dtype=DTYPE)),
        )
    )
    a = differentiable_step_gemm(f4, TAU, form="split", force=amp)
    b = differentiable_step_gemm(f4, TAU, form="packed", force=amp)
    out["split_packed_rel"] = float((a - b).norm() / b.norm())

    # 4. AD vs analytic (uniform ramp) and AD vs central FD over five nonlinear/parameter paths
    weights = torch.tensor([[0.7], [-0.3], [0.5]], dtype=DTYPE)

    def obj_uniform(force):
        mm = _moments(_rollout(f4, force, 3))
        return (mm[1:4] * weights).sum() / mm.shape[1]

    leaf = amp.clone().requires_grad_(True)
    (grad_u,) = torch.autograd.grad(obj_uniform(leaf), leaf)
    analytic = weights.view(3) * 3.0
    out["ad_uniform_force_vs_analytic_rel"] = float(
        (grad_u - analytic).norm() / analytic.norm()
    )

    g = torch.Generator().manual_seed(11)
    base_field = torch.randn((3,) + (4, 4, 4), generator=g, dtype=DTYPE) * 1e-5
    out["ad_nonuniform_force_vs_fd_rel"] = _full_rel(
        lambda x: _energy(_rollout(_rest_state((4, 4, 4)), x, 2)), base_field
    )

    g = torch.Generator().manual_seed(23)
    f_non = _rest_state((3, 4, 4)) + 1e-3 * torch.randn(
        (19, 3, 4, 4), generator=g, dtype=DTYPE
    )
    out["ad_f0_vs_fd_rel"] = _direction_rel(
        lambda s: _energy(_rollout(s, amp, 2)), f_non, 5
    )

    g = torch.Generator().manual_seed(17)
    f_tau = _rest_state((4, 4, 4)) + 2e-3 * torch.randn(
        (19, 4, 4, 4), generator=g, dtype=DTYPE
    )

    def obj_tau(tau):
        o = f_tau
        for _ in range(2):
            o = differentiable_step_gemm(o, tau, force=amp)
        return _energy(o)

    tau_leaf = torch.tensor(TAU, dtype=DTYPE, requires_grad=True)
    (g_tau,) = torch.autograd.grad(obj_tau(tau_leaf), tau_leaf)
    fd_tau = float(
        (obj_tau(torch.tensor(TAU + FD_STEP, dtype=DTYPE)) - obj_tau(torch.tensor(TAU - FD_STEP, dtype=DTYPE)))
        / (2 * FD_STEP)
    )
    out["ad_tau_vs_fd_rel"] = abs(float(g_tau) - fd_tau) / max(abs(fd_tau), 1e-12)

    g = torch.Generator().manual_seed(31)
    shape5 = (5, 5, 5)
    f5 = _rest_state(shape5) + 1e-3 * torch.randn((19,) + shape5, generator=g, dtype=DTYPE)
    zz, yy, xx = torch.meshgrid(
        torch.arange(5, dtype=DTYPE),
        torch.arange(5, dtype=DTYPE),
        torch.arange(5, dtype=DTYPE),
        indexing="ij",
    )
    r = ((xx - 2) ** 2 + (yy - 2) ** 2 + (zz - 2) ** 2).sqrt()
    weight = torch.sigmoid(1.5 * (r - 1.0)).to(DTYPE)
    out["ad_band_force_vs_fd_rel"] = _full_rel(
        lambda x: _energy(_rollout(f5, x, 2, weight=weight)), amp.clone() * 2.0
    )
    out["ad_band_weight_vs_fd_rel"] = _direction_rel(
        lambda w: _energy(_rollout(f5, amp, 2, weight=w)), weight, 41
    )

    shape_b = (4, 6, 6)
    g = torch.Generator().manual_seed(3)
    f_b = _rest_state(shape_b) + 1e-3 * torch.randn((19,) + shape_b, generator=g, dtype=DTYPE)
    inlet = InletSpec(rho0=1.0, ux=0.03, uy=0.0, uz=0.0, method="equilibrium")
    outlet = OutletSpec(method="copy")
    walls = WallSpec(method="free-slip")
    out["ad_boundary_force_vs_fd_rel"] = _full_rel(
        lambda x: _energy(_rollout(f_b, x, 2, inlet=inlet, outlet=outlet, walls=walls)),
        torch.tensor([5e-5, 0.0, 1e-5], dtype=DTYPE),
    )

    # 5. application: Newton calibration recovers the analytic uniform force
    target = 0.01
    n_steps = 4

    def mean_ux(fv_):
        return _moments(_rollout(_rest_state((4, 4, 4)), fv_, n_steps))[1].mean()

    leaf = torch.tensor([1e-5, 0.0, 0.0], dtype=DTYPE, requires_grad=True)
    newton_ux = []
    for _ in range(3):
        value = mean_ux(leaf)
        newton_ux.append(float(value.detach()))
        (grad,) = torch.autograd.grad(value, leaf)
        leaf = (leaf.detach() - (value.detach() - target) / grad[0].detach()).requires_grad_(True)
    newton_ux.append(float(mean_ux(leaf).detach()))
    recovered = float(leaf.detach()[0])
    out["newton_iterations_mean_ux"] = newton_ux
    analytic_force = target / n_steps
    out["newton_recovered_force"] = recovered
    out["newton_analytic_force"] = analytic_force
    out["newton_rel"] = abs(recovered - analytic_force) / analytic_force

    # 6. fail-closed invalid force table
    shape = (4, 4, 4)
    nan = torch.zeros(3, dtype=DTYPE)
    nan[1] = float("nan")
    inf = torch.zeros(3, dtype=DTYPE)
    inf[0] = float("inf")
    cases = [
        ("list", [1e-4, 0.0, 0.0]),
        ("float", 1e-4),
        ("none", None),
        ("bool_tensor", torch.tensor([True, False, True])),
        ("complex_tensor", torch.tensor([1.0 + 1.0j, 0.0, 0.0])),
        ("int_tensor", torch.tensor([1, 2, 3])),
        ("scalar_tensor", torch.tensor(1e-4, dtype=DTYPE)),
        ("len2", torch.zeros(2, dtype=DTYPE)),
        ("len4", torch.zeros(4, dtype=DTYPE)),
        ("ndim2", torch.zeros((3, 4), dtype=DTYPE)),
        ("ndim3", torch.zeros((3, 4, 4), dtype=DTYPE)),
        ("transposed4", torch.zeros((4, 4, 4, 3), dtype=DTYPE)),
        ("channels_not_3", torch.zeros((2, 4, 4, 4), dtype=DTYPE)),
        ("spatial_mismatch", torch.zeros((3, 4, 4, 5), dtype=DTYPE)),
        ("nan", nan),
        ("pos_inf", inf),
        ("neg_inf", -inf),
        ("field_nan", torch.full((3,) + shape, float("nan"), dtype=DTYPE)),
    ]
    rejected = 0
    accepted = []
    for name, value in cases:
        fref = _rest_state(shape)
        ok = False
        try:
            validate_force(value, shape, DTYPE, fref.device)
        except ValueError:
            ok = True
        except Exception:  # noqa: BLE001 - a crash is not a deterministic rejection
            ok = False
        if value is not None and ok:
            try:
                differentiable_step_gemm(fref, TAU, force=value)
            except ValueError:
                pass
            except Exception:  # noqa: BLE001
                ok = False
            else:
                ok = False
        if ok:
            rejected += 1
        else:
            accepted.append(name)
    out["invalid_cases_total"] = len(cases)
    out["invalid_cases_rejected"] = rejected
    out["invalid_cases_accepted"] = accepted

    # 7. non-BGK collisions reject a force
    rates_mrt = {"s_e": 1.3, "s_eps": 1.3, "s_q": 1.2, "s_pi": 1.2}
    rates_cum = {"omega_b": 1.0, "omega_odd": 1.0, "omega_even": 1.0}
    non_bgk_rejected = 0
    for kwargs in (
        {"collision": "mrt", "collision_rates": rates_mrt},
        {"collision": "cumulant", "collision_rates": rates_cum},
    ):
        try:
            differentiable_step_gemm(f4, TAU, force=amp, **kwargs)
        except ValueError:
            non_bgk_rejected += 1
    out["non_bgk_force_rejected"] = non_bgk_rejected

    # 8. Guo force term is mass-source free
    S = guo_force_term(
        torch.zeros((3, 4), dtype=DTYPE),
        torch.tensor([[1e-3], [-2e-3], [5e-4]], dtype=DTYPE),
        1.0 - 0.5 / TAU,
        DTYPE,
        torch.device("cpu"),
    )
    out["guo_term_mass_source_max_abs"] = float(S.sum(dim=0).abs().max())
    return out


def evaluate(payload: dict) -> dict:
    """Apply the predeclared thresholds; return the per-check verdict table."""
    checks = {
        "balance_uniform": payload["balance_uniform_max_abs"] <= BALANCE_LIMIT,
        "balance_spatial": payload["balance_spatial_max_abs"] <= BALANCE_LIMIT,
        "ramp_momentum": payload["ramp_max_abs_5step"] <= RAMP_LIMIT,
        "ramp_density": payload["ramp_rho_max_abs_5step"] <= RAMP_LIMIT,
        "zero_force_bitwise_split": payload["zero_force_bitwise_split"] is True,
        "zero_force_bitwise_packed": payload["zero_force_bitwise_packed"] is True,
        "split_packed_agree": payload["split_packed_rel"] <= 1e-13,
        "ad_uniform_force_analytic": payload["ad_uniform_force_vs_analytic_rel"] <= ANALYTIC_LIMIT,
        "ad_nonuniform_force_fd": payload["ad_nonuniform_force_vs_fd_rel"] <= FD_LIMIT,
        "ad_f0_fd": payload["ad_f0_vs_fd_rel"] <= FD_LIMIT,
        "ad_tau_fd": payload["ad_tau_vs_fd_rel"] <= FD_LIMIT,
        "ad_band_force_fd": payload["ad_band_force_vs_fd_rel"] <= FD_LIMIT,
        "ad_band_weight_fd": payload["ad_band_weight_vs_fd_rel"] <= FD_LIMIT,
        "ad_boundary_force_fd": payload["ad_boundary_force_vs_fd_rel"] <= FD_LIMIT,
        "newton_calibration": payload["newton_rel"] <= NEWTON_LIMIT,
        "invalid_force_fail_closed": (
            payload["invalid_cases_total"] >= MIN_INVALID_CASES
            and payload["invalid_cases_rejected"] == payload["invalid_cases_total"]
            and len(payload["invalid_cases_accepted"]) <= INVALID_ACCEPTED_MAX
        ),
        "non_bgk_force_rejected": payload["non_bgk_force_rejected"] == 2,
        "guo_term_mass_source_free": payload["guo_term_mass_source_max_abs"] <= 1e-15,
    }
    return checks


def render_markdown(payload: dict, checks: dict) -> str:
    lines = [
        f"# {TASK_KEY} — differentiable Guo body force on the GEMM LBM step",
        "",
        f"Schema: `{payload['schema']}`; overall: **{'PASS' if all(checks.values()) else 'FAIL'}**",
        "",
        "## Exact discrete invariants",
        "",
        "| quantity | value | limit | pass |",
        "|---|---|---|---|",
        f"| per-cell momentum balance, uniform force | {payload['balance_uniform_max_abs']:.3e} | {BALANCE_LIMIT:.0e} | {checks['balance_uniform']} |",
        f"| per-cell momentum balance, spatial force | {payload['balance_spatial_max_abs']:.3e} | {BALANCE_LIMIT:.0e} | {checks['balance_spatial']} |",
        f"| 5-step uniform-force ramp max abs err | {payload['ramp_max_abs_5step']:.3e} | {RAMP_LIMIT:.0e} | {checks['ramp_momentum']} |",
        f"| 5-step density drift | {payload['ramp_rho_max_abs_5step']:.3e} | {RAMP_LIMIT:.0e} | {checks['ramp_density']} |",
        f"| zero force bitwise identical (split / packed) | {payload['zero_force_bitwise_split']} / {payload['zero_force_bitwise_packed']} | True | {checks['zero_force_bitwise_split'] and checks['zero_force_bitwise_packed']} |",
        f"| split vs packed relative diff | {payload['split_packed_rel']:.3e} | 1e-13 | {checks['split_packed_agree']} |",
        "",
        "## AD correctness",
        "",
        "| direction | relative error | limit | pass |",
        "|---|---|---|---|",
        f"| uniform force vs analytic | {payload['ad_uniform_force_vs_analytic_rel']:.3e} | {ANALYTIC_LIMIT:.0e} | {checks['ad_uniform_force_analytic']} |",
        f"| non-uniform force vs central FD | {payload['ad_nonuniform_force_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_nonuniform_force_fd']} |",
        f"| input state vs central FD | {payload['ad_f0_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_f0_fd']} |",
        f"| tau vs central FD | {payload['ad_tau_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_tau_fd']} |",
        f"| soft-band force vs central FD | {payload['ad_band_force_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_band_force_fd']} |",
        f"| soft-band weight vs central FD | {payload['ad_band_weight_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_band_weight_fd']} |",
        f"| plane-boundary force vs central FD | {payload['ad_boundary_force_vs_fd_rel']:.3e} | {FD_LIMIT:.0e} | {checks['ad_boundary_force_fd']} |",
        "",
        "## Application and fail-closed contract",
        "",
        f"- Newton calibration: recovered force {payload['newton_recovered_force']:.12e} vs analytic "
        f"{payload['newton_analytic_force']:.12e} (relative {payload['newton_rel']:.3e}, limit {NEWTON_LIMIT:.0e})",
        f"- invalid force inputs rejected: {payload['invalid_cases_rejected']}/{payload['invalid_cases_total']} "
        f"(accepted: {payload['invalid_cases_accepted']})",
        f"- force rejected with non-BGK collisions: {payload['non_bgk_force_rejected']}/2",
        f"- Guo term mass source max abs: {payload['guo_term_mass_source_max_abs']:.3e}",
        "",
    ]
    return "\n".join(lines)


def render_figure(payload: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        "uniform force/analytic",
        "non-uniform force/FD",
        "input state/FD",
        "tau/FD",
        "soft band force/FD",
        "soft band weight/FD",
        "plane boundary force/FD",
    ]
    keys = [
        "ad_uniform_force_vs_analytic_rel",
        "ad_nonuniform_force_vs_fd_rel",
        "ad_f0_vs_fd_rel",
        "ad_tau_vs_fd_rel",
        "ad_band_force_vs_fd_rel",
        "ad_band_weight_vs_fd_rel",
        "ad_boundary_force_vs_fd_rel",
    ]
    limits = [ANALYTIC_LIMIT, FD_LIMIT, FD_LIMIT, FD_LIMIT, FD_LIMIT, FD_LIMIT, FD_LIMIT]
    values = [payload[k] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    y = list(range(len(names)))
    ax.barh(y, values, color="#3b6ea5")
    for i, (v, lim) in enumerate(zip(values, limits)):
        ax.plot([lim, lim], [i - 0.4, i + 0.4], color="#c0392b", linestyle="--", linewidth=1.4)
        ax.text(max(v, 1e-18) * 1.6, i, f"{v:.2e}", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("relative error (AD vs reference)")
    ax.set_title("AD gradient errors vs predeclared limits")
    ax.set_xlim(1e-18, 1e-3)
    ax.invert_yaxis()

    ax = axes[1]
    n = list(range(1, len(payload["ramp_series_jx"]) + 1))
    ax.plot(n, payload["ramp_series_analytic"], "--", color="#c0392b", label="analytic n F_x / rho")
    ax.plot(n, payload["ramp_series_jx"], "o-", color="#2e7d32", label="forced GEMM step")
    ax.set_xlabel("streamed step n")
    ax.set_ylabel("mean x momentum")
    ax.set_title("uniform body force: exact linear ramp")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _compare_fresh(stored: dict, fresh: dict) -> list[str]:
    diffs = []
    if set(stored) != set(fresh):
        diffs.append(f"key set differs: {sorted(set(stored) ^ set(fresh))}")
        return diffs
    for key, value in fresh.items():
        old = stored[key]
        if isinstance(value, bool):
            if old is not value:
                diffs.append(f"{key}: stored {old!r} != fresh {value!r}")
        elif isinstance(value, float):
            if not math.isfinite(value) or abs(old - value) > 1e-15 * max(1.0, abs(value)):
                diffs.append(f"{key}: stored {old!r} != fresh {value!r}")
        elif isinstance(value, list) and value and isinstance(value[0], float):
            if len(old) != len(value) or any(
                abs(a - b) > 1e-15 * max(1.0, abs(b)) for a, b in zip(old, value)
            ):
                diffs.append(f"{key}: stored {old!r} != fresh {value!r}")
        elif old != value:
            diffs.append(f"{key}: stored {old!r} != fresh {value!r}")
    return diffs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / f"docs/{TASK_KEY}"))
    parser.add_argument("--check", action="store_true", help="re-verify the archived payload")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {"schema": SCHEMA, "task_key": TASK_KEY}
    payload.update(measure())
    checks = evaluate(payload)
    ok = all(checks.values())

    if args.check:
        path = out_dir / "results.json"
        if not path.exists():
            print(f"MISSING {path}")
            return 2
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("schema") != SCHEMA:
            print("SCHEMA MISMATCH")
            return 2
        stored_checks = evaluate(stored)
        stored_body = {
            k: v for k, v in stored.items() if k not in ("schema", "task_key", "checks", "overall_pass")
        }
        fresh_body = {k: v for k, v in payload.items() if k not in ("schema", "task_key")}
        diffs = _compare_fresh(stored_body, fresh_body)
        if not all(stored_checks.values()) or diffs:
            print(json.dumps({"ok": False, "stored_checks": stored_checks, "diffs": diffs}, indent=2))
            return 1
        print(json.dumps({"ok": True, "checks": len(stored_checks), "diffs": 0}))
        return 0

    payload["checks"] = checks
    payload["overall_pass"] = ok
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "results.md").write_text(render_markdown(payload, checks), encoding="utf-8")
    render_figure(payload, out_dir / "ad_errors_and_ramp.png")
    print(json.dumps({"overall_pass": ok, "failed": [k for k, v in checks.items() if not v]}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
