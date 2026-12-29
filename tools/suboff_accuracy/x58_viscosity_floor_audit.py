"""X58 adversarial audit of the X17 fp32 viscosity stall floor.

The X17 floor search assumes that the predicate ``abs(e) <= 5%`` is monotone in
amplitude.  This tool keeps the production packed GEMM collision and the same
one-cell pure-stress probe, but replaces the single-window bisection with a
dense amplitude scan, a five-window sensitivity check, and an independent
endpoint decay estimator.

Only operator-level evidence is produced: there is no solver case, no C_T and
no stationarity claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

SCHEMA = "suboff-accuracy/x58-viscosity-floor-audit/v1"
ANCHOR_RE = 1.1647e7
ANCHOR_L = 60.0
U_IN = 0.06
ANCHOR_TAU = 0.5 + 3.0 * U_IN * ANCHOR_L / ANCHOR_RE
DENSE_EPS = np.logspace(-4.0, math.log10(2.0e-2), 61)
WINDOWS = (120, 600, 1200, 2400, 4800)
DENSE_STEPS = 600
PUBLISHED_STEPS = 1200
PASS_GATE = 0.05


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stress_mode_vector() -> np.ndarray:
    """Independently reconstruct the unit X17 stress mode from lattice moments."""
    from tensorlbm import gemm_step as gs

    c = np.asarray(gs.C, dtype=np.float64)
    basis = np.column_stack([np.ones(19), c])
    v = c[:, 0] * c[:, 1]
    coef, *_ = np.linalg.lstsq(basis, v, rcond=None)
    h = v - basis @ coef
    return h / float((c[:, 0] * c[:, 1]) @ h)


def stress_mode_moments(h: np.ndarray) -> dict:
    from tensorlbm import gemm_step as gs

    c = np.asarray(gs.C, dtype=np.float64)
    return {
        "mass": float(h.sum()),
        "momentum": [float(x) for x in (c.T @ h)],
        "stress_xy": float((c[:, 0] * c[:, 1]) @ h),
        "max_abs_entry": float(np.abs(h).max()),
    }


def _equilibrium(dtype):
    import torch
    from tensorlbm.d3q19 import equilibrium3d

    one = (1, 1, 1)
    rho = torch.ones(one, dtype=dtype)
    ux = torch.full(one, U_IN, dtype=dtype)
    z = torch.zeros(one, dtype=dtype)
    return equilibrium3d(rho, ux, z, z, None).to(dtype).contiguous()


def production_stress_trace(tau: float, dtype, eps: float, steps: int) -> np.ndarray:
    """Production packed-GEMM collision trace, including the background arm."""
    import torch
    from tensorlbm import gemm_step as gs

    if steps < 4:
        raise ValueError("steps must be at least 4")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be positive and finite")
    h = torch.tensor(stress_mode_vector(), dtype=dtype).reshape(19, 1, 1, 1)
    cxy = torch.tensor(
        np.asarray(gs.C, dtype=np.float64)[:, 0] * np.asarray(gs.C, dtype=np.float64)[:, 1],
        dtype=torch.float64,
    ).reshape(19, 1, 1, 1)
    ker = gs.kernels(float(tau), dtype=dtype)
    f0 = _equilibrium(dtype)

    def arm(amplitude: float) -> np.ndarray:
        f = (f0 + float(amplitude) * h).contiguous()
        out = np.empty(steps + 1, dtype=np.float64)
        for n in range(steps + 1):
            out[n] = float((f.to(torch.float64) * cxy).sum())
            if n < steps:
                f = gs.collide_gemm(f, ker.P, ker.M).contiguous()
        return out

    return arm(eps) - arm(0.0)


def _error_from_c(c_eff: float, tau: float) -> float:
    if c_eff == 1.0:
        return float("inf")
    delta_eff = 1.0 / (1.0 - c_eff) - 0.5
    return delta_eff / (tau - 0.5) - 1.0


def _sign_of_first_step(trace: np.ndarray) -> float | None:
    nz = np.flatnonzero(trace[1:] != 0.0)
    if nz.size == 0 or trace[0] == 0.0:
        return None
    first = int(nz[0]) + 1
    return -1.0 if trace[first] * trace[0] < 0.0 else 1.0


def fit_log_linear(trace: np.ndarray, tau: float, skip_frac: float = 0.1) -> dict:
    """Independent implementation of the X17-style log-linear decay fit."""
    n_all = len(trace) - 1
    empty = {"status": "not_fit", "c_eff": None, "e": None, "decision": "NOT_RUN"}
    if n_all < 4 or trace[0] == 0.0 or not np.all(np.isfinite(trace)):
        return empty
    if np.any(trace[1:] == 0.0):
        return dict(empty, status="vanished", c_eff=0.0, e=-1.0, decision="FAIL")
    sign = _sign_of_first_step(trace)
    if sign is None:
        return empty
    skip = min(max(1, int(skip_frac * n_all)), n_all - 3)
    n = np.arange(len(trace), dtype=np.float64)[skip:]
    y = np.log(np.abs(trace))[skip:]
    slope, _intercept = np.polyfit(n, y, 1)
    c_eff = float(sign * math.exp(float(slope)))
    e = float(_error_from_c(c_eff, tau))
    return {
        "status": "fitted",
        "c_eff": c_eff,
        "e": e,
        "decision": "PASS" if abs(e) <= PASS_GATE else "FAIL",
        "slope": float(slope),
    }


def fit_endpoint(trace: np.ndarray, tau: float) -> dict:
    """Independent two-point decay estimator; no regression or window skipping."""
    n_all = len(trace) - 1
    empty = {"status": "not_fit", "c_eff": None, "e": None, "decision": "NOT_RUN"}
    if n_all < 4 or trace[0] == 0.0 or trace[-1] == 0.0 or not np.all(np.isfinite(trace)):
        return dict(empty, status="vanished" if trace[-1] == 0.0 else "not_fit")
    sign = _sign_of_first_step(trace)
    if sign is None:
        return empty
    ratio = abs(float(trace[-1] / trace[0]))
    if ratio <= 0.0:
        return dict(empty, status="vanished", c_eff=0.0, e=-1.0, decision="FAIL")
    c_eff = float(sign * ratio ** (1.0 / n_all))
    e = float(_error_from_c(c_eff, tau))
    return {
        "status": "fitted",
        "c_eff": c_eff,
        "e": e,
        "decision": "PASS" if abs(e) <= PASS_GATE else "FAIL",
        "endpoint_ratio": ratio,
    }


def measure(tau: float, dtype, eps: float, steps: int, *, keep_trace: bool = False) -> dict:
    import torch

    trace = production_stress_trace(tau, dtype, eps, steps)
    out = {
        "tau": float(tau),
        "dtype": str(dtype).split(".")[-1],
        "eps": float(eps),
        "steps": int(steps),
        "initial_stress_after_cast": float(trace[0]),
        "final_stress_after_background_subtraction": float(trace[-1]),
        "log_linear": fit_log_linear(trace, tau),
        "endpoint": fit_endpoint(trace, tau),
    }
    if keep_trace:
        out["trace"] = [float(x) for x in trace]
    return out


def _published_x17() -> tuple[dict, dict]:
    root = Path(__file__).resolve().parents[2]
    path = root / "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = next(r for r in payload["config_table"] if r["config"] == "anchor_L60")
    return payload, row


def _relative_difference(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def build_payload() -> dict:
    import torch

    published, published_row = _published_x17()
    floor = float(published_row["amplitude_floor"]["eps_floor"])

    reproductions = []
    for eps, key in ((3.0e-2, "fp32_at_eps3e-2"), (1.0e-2, "fp32_at_eps1e-2")):
        got = measure(ANCHOR_TAU, torch.float32, eps, PUBLISHED_STEPS)
        ref = float(published_row[key]["e"])
        reproductions.append({
            "eps": eps,
            "steps": PUBLISHED_STEPS,
            "x17_e": ref,
            "x58_log_linear_e": got["log_linear"]["e"],
            "relative_difference": _relative_difference(got["log_linear"]["e"], ref),
            "pass": _relative_difference(got["log_linear"]["e"], ref) <= 1.0e-3,
        })

    dense = []
    for eps in DENSE_EPS:
        got = measure(ANCHOR_TAU, torch.float32, float(eps), DENSE_STEPS)
        dense.append({
            "eps": float(eps),
            "below_x17_floor": bool(eps < floor),
            "log_linear_e": got["log_linear"]["e"],
            "log_linear_decision": got["log_linear"]["decision"],
            "endpoint_e": got["endpoint"]["e"],
            "endpoint_decision": got["endpoint"]["decision"],
            "initial_stress_after_cast": got["initial_stress_after_cast"],
        })

    below_fit_passes = [r for r in dense if r["below_x17_floor"] and r["log_linear_decision"] == "PASS"]
    below_both_passes = [r for r in dense if r["below_x17_floor"] and
                         r["log_linear_decision"] == "PASS" and r["endpoint_decision"] == "PASS"]

    # Predeclared selection: among below-floor amplitudes that both estimators
    # pass at 600 steps, choose the one with the largest five-window log-fit span.
    window_rows = []
    selected_eps = None
    for row in below_both_passes:
        eps = float(row["eps"])
        windows = []
        for steps in WINDOWS:
            got = measure(ANCHOR_TAU, torch.float32, eps, steps, keep_trace=True)
            windows.append({
                "steps": steps,
                "log_linear_e": got["log_linear"]["e"],
                "log_linear_decision": got["log_linear"]["decision"],
                "endpoint_e": got["endpoint"]["e"],
                "endpoint_decision": got["endpoint"]["decision"],
                "trace": got["trace"],
            })
        values = [w["log_linear_e"] for w in windows]
        window_rows.append({
            "eps": eps,
            "window_e_range": float(max(values) - min(values)),
            "windows": windows,
        })
    if window_rows:
        selected = max(window_rows, key=lambda r: r["window_e_range"])
        selected_eps = float(selected["eps"])
        selected_windows = selected
    else:
        selected_windows = None

    adjacent_disagreements = []
    for a, b in zip(dense, dense[1:]):
        if a["below_x17_floor"] and b["below_x17_floor"] and \
                a["log_linear_decision"] != b["log_linear_decision"]:
            adjacent_disagreements.append({
                "eps_lo": a["eps"], "eps_hi": b["eps"],
                "decision_lo": a["log_linear_decision"],
                "decision_hi": b["log_linear_decision"],
                "e_lo": a["log_linear_e"], "e_hi": b["log_linear_e"],
            })

    # fp64 analytical control: the pure stress mode must decay as eps*c**n.
    c_exact = 1.0 - 1.0 / ANCHOR_TAU
    eps_control = 1.0e-2
    n = np.arange(121, dtype=np.float64)
    analytical = eps_control * c_exact ** n
    fp64 = measure(ANCHOR_TAU, torch.float64, eps_control, 120, keep_trace=True)
    fp64_trace = np.asarray(fp64["trace"], dtype=np.float64)
    fp64_max_rel = float(np.max(np.abs(fp64_trace - analytical) / np.maximum(np.abs(analytical), 1.0e-300)))

    checks = {
        "published_points_reproduced": all(r["pass"] for r in reproductions),
        "at_least_three_below_floor_fit_passes": len(below_fit_passes) >= 3,
        "at_least_three_below_floor_both_estimator_passes": len(below_both_passes) >= 3,
        "nonmonotone_adjacent_below_floor_pair": bool(adjacent_disagreements),
        "selected_window_range_at_least_5pp": bool(selected_windows and
                                                    selected_windows["window_e_range"] >= 0.05),
        "selected_estimators_agree_at_all_windows": bool(selected_windows and all(
            w["log_linear_decision"] == w["endpoint_decision"] for w in selected_windows["windows"])),
        "fp64_control_max_rel_le_1e-12": fp64_max_rel <= 1.0e-12,
    }

    root = Path(__file__).resolve().parents[2]
    sources = {
        "x17_tool_sha256": _sha256(root / "tools/suboff_accuracy/x17_fp32_viscosity_recovery.py"),
        "x17_evidence_sha256": _sha256(root / "docs/suboff_accuracy/X17_fp32_viscosity_recovery.json"),
        "x58_tool_sha256": _sha256(Path(__file__)),
    }
    return {
        "schema": SCHEMA,
        "scope": "production packed-GEMM pure-stress operator audit; no solver case and no C_T",
        "anchor": {"Re": ANCHOR_RE, "L": ANCHOR_L, "u_in": U_IN, "tau": ANCHOR_TAU,
                   "delta": ANCHOR_TAU - 0.5},
        "x17_floor": floor,
        "pass_gate": PASS_GATE,
        "dense_scan": {"eps_min": float(DENSE_EPS[0]), "eps_max": float(DENSE_EPS[-1]),
                       "n": len(DENSE_EPS), "steps": DENSE_STEPS, "rows": dense},
        "published_reproduction": reproductions,
        "below_floor_fit_passes": below_fit_passes,
        "below_floor_both_estimator_passes": below_both_passes,
        "adjacent_below_floor_disagreements": adjacent_disagreements,
        "selected_counterexample": selected_windows,
        "selected_counterexample_eps": selected_eps,
        "fp64_control": {"eps": eps_control, "steps": 120, "c_exact": c_exact,
                         "max_relative_error": fp64_max_rel, "trace": fp64["trace"]},
        "stress_mode_moments": stress_mode_moments(stress_mode_vector()),
        "source_sha256": sources,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": __import__("torch").__version__, "device_class": "cpu"},
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def payload_sha256(payload: dict) -> str:
    body = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


def render_markdown(payload: dict) -> str:
    a = payload["anchor"]
    dense = payload["dense_scan"]["rows"]
    fit_passes = payload["below_floor_fit_passes"]
    both_passes = payload["below_floor_both_estimator_passes"]
    selected = payload["selected_counterexample"]
    lines = [
        "# X58 — adversarial audit of the X17 viscosity stall floor",
        "",
        "## 1. Case and frozen criterion",
        "",
        f"Object: the production packed D3Q19 BGK GEMM collision on the X17 one-cell pure-stress probe. "
        f"Anchor Re={a['Re']:.7g}, L={a['L']:g}, u_in={a['u_in']:g}, "
        f"tau={a['tau']:.16g}, delta={a['delta']:.12g}.",
        f"X17 published floor: {payload['x17_floor']:.12g}. X58 PASS gate: |e| <= {payload['pass_gate']:.0%}, "
        "where e=nu_eff/nu_intended-1. No C_T is produced; protocol stationarity is not applicable.",
        "",
        "## 2. Method",
        "",
        "The production collision is unchanged. X58 independently reconstructs the stress mode, runs a "
        "61-point logarithmic amplitude scan at 600 steps, repeats the predeclared max-range below-floor "
        "counterexample at 120/600/1200/2400/4800 steps, and compares a log-linear decay fit with a two-point "
        "endpoint estimator. The fp64 arm is checked against the analytical trace eps*(1-1/tau)^n.",
        "",
        "## 3. Results",
        "",
        "### Published-point reproduction",
        "",
        "| eps | X17 e | X58 log-fit e | relative difference | result |",
        "|---:|---:|---:|---:|:---:|",
    ]
    for r in payload["published_reproduction"]:
        lines.append(f"| {r['eps']:.3g} | {r['x17_e']:.12g} | {r['x58_log_linear_e']:.12g} | "
                     f"{r['relative_difference']:.3e} | {'PASS' if r['pass'] else 'FAIL'} |")
    lines += [
        "",
        "### Dense amplitude scan",
        "",
        f"Below-floor amplitudes: {sum(r['below_x17_floor'] for r in dense)}/{len(dense)}. "
        f"Log-fit PASS: {len(fit_passes)}. Both-estimator PASS: {len(both_passes)}. "
        f"Adjacent below-floor decision changes: {len(payload['adjacent_below_floor_disagreements'])}.",
        "",
        "The complete machine-readable scan is in the companion JSON. The table lists every below-floor "
        "amplitude passed by both estimators.",
        "",
        "| eps | log-fit e | endpoint e | log-fit | endpoint |",
        "|---:|---:|---:|:---:|:---:|",
    ]
    for r in both_passes:
        lines.append(f"| {r['eps']:.12g} | {r['log_linear_e']:.12g} | {r['endpoint_e']:.12g} | "
                     f"{r['log_linear_decision']} | {r['endpoint_decision']} |")
    if selected:
        lines += [
            "",
            "### Selected counterexample and window sensitivity",
            "",
            f"Selected eps={selected['eps']:.12g}; five-window log-fit e range="
            f"{selected['window_e_range']:.12g} ({100.0 * selected['window_e_range']:.6f} percentage points).",
            "",
            "| steps | log-fit e | endpoint e | log-fit | endpoint |",
            "|---:|---:|---:|:---:|:---:|",
        ]
        for w in selected["windows"]:
            lines.append(f"| {w['steps']} | {w['log_linear_e']:.12g} | {w['endpoint_e']:.12g} | "
                         f"{w['log_linear_decision']} | {w['endpoint_decision']} |")
    lines += [
        "",
        "### fp64 control",
        "",
        f"Maximum relative error against eps*c^n: {payload['fp64_control']['max_relative_error']:.3e}.",
        "",
        "## 4. Acceptance",
        "",
        "| check | result |",
        "|:---|:---:|",
    ]
    for key, value in payload["checks"].items():
        lines.append(f"| {key} | {'PASS' if value else 'FAIL'} |")
    lines += [
        "",
        f"Overall: {'PASS' if payload['all_checks_pass'] else 'FAIL'}.",
        "",
        "## 5. Interpretation and limits",
        "",
        "A monotone stall floor requires every amplitude below the floor to fail. Any below-floor PASS "
        "therefore falsifies that predicate; adjacent decision changes demonstrate non-monotonicity "
        "directly. Large window spread further shows that a single bisection window cannot define a "
        "physical stall boundary.",
        "",
        "This is an operator-level rounding audit, not a hull-flow accuracy result. It does not measure the "
        "actual SUBOFF stress distribution, wall-model closure, C_T, or statistical stationarity. The X17 "
        "shear-wave comparison remains a diagnostic extrapolation, not a validated hull-flow diagnosis.",
        "",
        "## 6. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x58_viscosity_floor_audit.py --out docs/suboff_accuracy/X58_viscosity_floor_audit.json --md docs/suboff_accuracy/X58_viscosity_floor_audit.md",
        "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x58_viscosity_floor_audit.py --check",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="X58 adversarial audit of X17 viscosity floor")
    ap.add_argument("--out", default="")
    ap.add_argument("--md", default="")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    payload = build_payload()
    digest = payload_sha256(payload)
    if args.check:
        path = Path(args.out or "docs/suboff_accuracy/X58_viscosity_floor_audit.json")
        stored = json.loads(path.read_text(encoding="utf-8"))
        ok = stored.get("payload_sha256") == digest and stored.get("all_checks_pass") is True
        print(json.dumps({"reproduced": ok, "payload_sha256": digest,
                          "all_checks_pass": payload["all_checks_pass"],
                          "below_floor_fit_passes": len(payload["below_floor_fit_passes"]),
                          "selected_window_range": None if payload["selected_counterexample"] is None
                          else payload["selected_counterexample"]["window_e_range"]}, sort_keys=True))
        return 0 if ok else 1
    payload["payload_sha256"] = digest
    text = json.dumps(payload, indent=1, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    if args.md:
        md = Path(args.md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"wrote": args.out, "payload_sha256": digest,
                      "all_checks_pass": payload["all_checks_pass"],
                      "below_floor_fit_passes": len(payload["below_floor_fit_passes"]),
                      "selected_eps": payload["selected_counterexample_eps"],
                      "selected_window_range": None if payload["selected_counterexample"] is None
                      else payload["selected_counterexample"]["window_e_range"]}, sort_keys=True))
    return 0 if payload["all_checks_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
