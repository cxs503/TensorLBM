"""T10 full-SUBOFF BF16 backward long-horizon error envelope.

The forward is always the FP64 differentiable SUBOFF bare-hull chain.  The
reference arm uses an FP64 VJP, the precision control uses an FP32 VJP, and
the treatment uses the production BF16 VJP with FP32 accumulation.  Parameter
gradients are accumulated in FP64 by autograd.  Four shape parameters are
measured at 40/80/160/320 steps.

Predeclared gates (see docs/theme-adapp-1230-1024-11/PLAN.md):

* FP32 relative L2 error <= 1e-4 and BF16 relative L2 error <= 5e-2 at every
  horizon;
* forward loss relative difference across arms <= 1e-12;
* adjacent-doubling stability E(2N) <= 2 E(N) + 1e-6 for both approximate arms;
* FP64 AD versus central FD relative L2 <= 1e-5 at 40 and 160 steps;
* all values finite and the repeated 160-step BF16 arm bit-identical.

The checker recomputes every metric and gate from raw gradients/losses.  It
never trusts stored ``pass`` or ``gates`` fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TASK_KEY = "theme-adapp-1230-1024-11"
SCHEMA = f"{TASK_KEY}/v1"
PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
MODES = ("float64", "float32", "bfloat16")
STEPS = (40, 80, 160, 320)
FD_STEPS = (40, 160)
FD_REL_STEP = 1e-6
GATE_FP32 = 1e-4
GATE_BF16 = 5e-2
GATE_FD = 1e-5
GATE_FORWARD = 1e-12
STABILITY_FACTOR = 2.0
STABILITY_FLOOR = 1e-6
REPEAT_STEPS = 160
REPEAT_MODE = "bfloat16"


class EvidenceError(ValueError):
    """Raised when an evidence bundle violates the predeclared contract."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise EvidenceError(f"{label} must be finite")
    return out


def _rel_l2(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise EvidenceError("gradient vectors have different lengths")
    # hypot scales internally, avoiding overflow/underflow in sum-of-squares.
    num = math.hypot(*(x - y for x, y in zip(a, b, strict=True)))
    den = math.hypot(*b)
    return num / den if den > 0.0 else float("inf")


def _param_values() -> dict[str, float]:
    from tensorlbm.suboff_cad import SuboffConfig

    cfg = SuboffConfig()
    return {name: float(getattr(cfg, name)) for name in PARAMS}


def _threads() -> int:
    value = int(os.environ.get("TENSORLBM_THREADS", "8"))
    if value < 1:
        raise ValueError("TENSORLBM_THREADS must be positive")
    return value


def _run_one_arm(steps: int, mode: str) -> dict[str, Any]:
    import torch

    threads = _threads()
    torch.set_num_threads(threads)
    if mode == "bfloat16":
        os.environ["TENSORLBM_BF16_CPU"] = "1"
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )

    cfg = SuboffAdConfig(
        L=8,
        n_steps=steps,
        re=1000.0,
        u_in=0.06,
        device="cpu",
        dtype="float64",
        backward_precision=mode,
        checkpoint=True,
    )
    geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    loss.backward()
    grads: dict[str, float] = {}
    for name in PARAMS:
        grad = getattr(geom.params, name).grad
        if grad is None:
            raise RuntimeError(f"parameter {name} has no gradient")
        grads[name] = float(grad.item())
    return {
        "steps": steps,
        "mode": mode,
        "loss": float(loss.item()),
        "grads": grads,
        "threads": threads,
    }


def _run_one_fd(steps: int, param: str, sign: int) -> dict[str, Any]:
    import torch

    threads = _threads()
    torch.set_num_threads(threads)
    from tensorlbm.suboff_ad import (
        SuboffAdConfig,
        SuboffAdGeometry,
        suboff_bare_hull_rollout,
        suboff_drag_loss,
    )
    from tensorlbm.suboff_cad import SuboffConfig

    value = float(getattr(SuboffConfig(), param))
    h = FD_REL_STEP * value
    mults = {param: value + sign * h}
    cfg = SuboffAdConfig(
        L=8,
        n_steps=steps,
        re=1000.0,
        u_in=0.06,
        device="cpu",
        dtype="float64",
        backward_precision="float64",
        checkpoint=True,
    )
    geom = SuboffAdGeometry(cfg.grid, mults, device=cfg.device, dtype=cfg.dt)
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        loss = suboff_drag_loss(run, cfg)
    return {
        "steps": steps,
        "param": param,
        "sign": sign,
        "value": value,
        "h": h,
        "loss": float(loss.item()),
        "threads": threads,
    }


def _spawn(role: str, **kwargs: Any) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--role", role]
    for key, value in kwargs.items():
        cmd.extend([f"--{key.replace('_', '-')}", str(value)])
    env = os.environ.copy()
    if role == "arm" and kwargs.get("mode") == "bfloat16":
        env["TENSORLBM_BF16_CPU"] = "1"
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{role} {kwargs} failed rc={proc.returncode}\n{proc.stderr[-2000:]}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{role} {kwargs} produced no JSON")
    return json.loads(lines[-1])


def _cached(cache_dir: str | None, key: str, role: str, **kwargs: Any) -> dict[str, Any]:
    if cache_dir:
        path = Path(cache_dir) / f"{key}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("source_sha256") != _source_sha256():
                raise RuntimeError(f"stale cache entry: {path}")
            return payload
    payload = _spawn(role, **kwargs)
    payload["source_sha256"] = _source_sha256()
    if cache_dir:
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{key}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return payload


def _public_arm(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: payload[key] for key in ("steps", "mode", "loss", "grads", "threads")}


def _public_fd(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: payload[key]
        for key in ("steps", "param", "sign", "value", "h", "loss", "threads")
    }


def _metrics_and_gates(
    rows: list[dict[str, Any]], fd_raw: list[dict[str, Any]], repeat: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, bool]]:
    by_steps = {row["steps"]: row for row in rows}
    fd_map = {(item["steps"], item["param"], item["sign"]): item for item in fd_raw}

    finite = True
    forward_diffs: list[float] = []
    for row in rows:
        ref = row["loss_fp64"]
        for key in ("loss_fp64", "loss_fp32", "loss_bf16"):
            finite = finite and math.isfinite(row[key])
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
            finite = finite and all(math.isfinite(row[key][p]) for p in PARAMS)
        forward_diffs.extend(
            [
                abs(row["loss_fp32"] - ref) / max(1.0, abs(ref)),
                abs(row["loss_bf16"] - ref) / max(1.0, abs(ref)),
            ]
        )
    for item in fd_raw:
        finite = finite and all(math.isfinite(item[key]) for key in ("value", "h", "loss"))
    finite = finite and math.isfinite(repeat["loss"])
    finite = finite and all(math.isfinite(repeat["grads"][p]) for p in PARAMS)

    gates: dict[str, bool] = {"all_finite": bool(finite)}
    gates["forward_identical"] = max(forward_diffs, default=float("inf")) <= GATE_FORWARD
    for row in rows:
        gates[f"fp32_{row['steps']}"] = row["rel_fp32"] <= GATE_FP32
        gates[f"bf16_{row['steps']}"] = row["rel_bf16"] <= GATE_BF16
    for steps in STEPS[:-1]:
        nxt = steps * 2
        gates[f"stability_fp32_{steps}_{nxt}"] = (
            by_steps[nxt]["rel_fp32"]
            <= STABILITY_FACTOR * by_steps[steps]["rel_fp32"] + STABILITY_FLOOR
        )
        gates[f"stability_bf16_{steps}_{nxt}"] = (
            by_steps[nxt]["rel_bf16"]
            <= STABILITY_FACTOR * by_steps[steps]["rel_bf16"] + STABILITY_FLOOR
        )
    for steps in FD_STEPS:
        gates[f"fd_{steps}"] = by_steps[steps]["rel_fd"] <= GATE_FD

    repeat_row = by_steps[REPEAT_STEPS]
    repeat_diffs = [
        abs(repeat["grads"][p] - repeat_row["grad_bf16"][p]) for p in PARAMS
    ]
    gates[f"repeat_{REPEAT_STEPS}_{REPEAT_MODE}"] = (
        repeat["steps"] == REPEAT_STEPS
        and repeat["mode"] == REPEAT_MODE
        and repeat["loss"] == repeat_row["loss_bf16"]
        and all(diff == 0.0 for diff in repeat_diffs)
    )

    metrics = {
        "max_rel_fp32": max(row["rel_fp32"] for row in rows),
        "max_rel_bf16": max(row["rel_bf16"] for row in rows),
        "max_rel_fd": max(row["rel_fd"] for row in rows if row["steps"] in FD_STEPS),
        "max_forward_rel_diff": max(forward_diffs, default=float("inf")),
        "repeat_max_abs_diff": max(repeat_diffs, default=float("inf")),
        "bf16_growth_ratio": {
            f"{steps}_to_{steps * 2}": by_steps[steps * 2]["rel_bf16"]
            / by_steps[steps]["rel_bf16"]
            for steps in STEPS[:-1]
        },
        "fp32_growth_ratio": {
            f"{steps}_to_{steps * 2}": by_steps[steps * 2]["rel_fp32"]
            / by_steps[steps]["rel_fp32"]
            for steps in STEPS[:-1]
        },
        "max_bf16_param_rel": max(
            row["param_rel_bf16"][p] for row in rows for p in PARAMS
        ),
    }
    # fd_map is intentionally read above so a missing/duplicate FD record cannot
    # be hidden by a stored rel_fd value.
    if len(fd_map) != len(fd_raw):
        raise EvidenceError("duplicate FD records")
    return metrics, gates


def run_suite(cache_dir: str | None = None) -> dict[str, Any]:
    arms: dict[tuple[int, str], dict[str, Any]] = {}
    for steps in STEPS:
        for mode in MODES:
            arms[(steps, mode)] = _public_arm(
                _cached(cache_dir, f"arm_{steps}_{mode}", "arm", steps=steps, mode=mode)
            )

    repeat = _public_arm(
        _cached(
            cache_dir,
            f"arm_{REPEAT_STEPS}_{REPEAT_MODE}_repeat",
            "arm",
            steps=REPEAT_STEPS,
            mode=REPEAT_MODE,
        )
    )

    fd_raw: list[dict[str, Any]] = []
    for steps in FD_STEPS:
        for param in PARAMS:
            for sign in (-1, 1):
                fd_raw.append(
                    _public_fd(
                        _cached(
                            cache_dir,
                            f"fd_{steps}_{param}_{sign}",
                            "fd",
                            steps=steps,
                            param=param,
                            sign=sign,
                        )
                    )
                )

    rows: list[dict[str, Any]] = []
    for steps in STEPS:
        ref = arms[(steps, "float64")]
        fp32 = arms[(steps, "float32")]
        bf16 = arms[(steps, "bfloat16")]
        v64 = [ref["grads"][p] for p in PARAMS]
        v32 = [fp32["grads"][p] for p in PARAMS]
        v16 = [bf16["grads"][p] for p in PARAMS]
        if steps in FD_STEPS:
            values = _param_values()
            fd_vec = {
                p: (
                    next(
                        item["loss"]
                        for item in fd_raw
                        if item["steps"] == steps and item["param"] == p and item["sign"] == 1
                    )
                    - next(
                        item["loss"]
                        for item in fd_raw
                        if item["steps"] == steps and item["param"] == p and item["sign"] == -1
                    )
                )
                / (2.0 * FD_REL_STEP * values[p])
                for p in PARAMS
            }
        else:
            fd_vec = {p: 0.0 for p in PARAMS}
        rows.append(
            {
                "steps": steps,
                "loss_fp64": ref["loss"],
                "loss_fp32": fp32["loss"],
                "loss_bf16": bf16["loss"],
                "grad_fp64": ref["grads"],
                "grad_fp32": fp32["grads"],
                "grad_bf16": bf16["grads"],
                "grad_fd": fd_vec,
                "rel_fp32": _rel_l2(v32, v64),
                "rel_bf16": _rel_l2(v16, v64),
                "rel_fd": _rel_l2([fd_vec[p] for p in PARAMS], v64)
                if steps in FD_STEPS
                else 0.0,
                "param_rel_bf16": {
                    p: abs(bf16["grads"][p] - ref["grads"][p]) / abs(ref["grads"][p])
                    for p in PARAMS
                },
                "threads": ref["threads"],
            }
        )

    metrics, gates = _metrics_and_gates(rows, fd_raw, repeat)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_sha256": _source_sha256(),
        "scheme": {
            "forward": "FP64 differentiable SUBOFF bare-hull GEMM chain, checkpoint=True",
            "backward": "FP64 reference / FP32 VJP / BF16 VJP with FP32 accumulation; parameter gradients accumulated in FP64",
            "cpu_bf16_optin": "TENSORLBM_BF16_CPU=1",
            "L": 8,
            "grid_nx_ny_nz": [48, 17, 17],
            "re": 1000.0,
            "u_in": 0.06,
            "params": list(PARAMS),
            "param_values": _param_values(),
            "steps": list(STEPS),
            "fd_steps": list(FD_STEPS),
            "fd_relative_step": FD_REL_STEP,
            "threads": rows[0]["threads"],
        },
        "thresholds": {
            "fp32_max": GATE_FP32,
            "bf16_max": GATE_BF16,
            "fd_max": GATE_FD,
            "forward_max": GATE_FORWARD,
            "stability": "E(2N) <= 2*E(N) + 1e-6",
        },
        "rows": rows,
        "fd_raw": fd_raw,
        "repeat": repeat,
        "metrics": metrics,
        "gates": gates,
        "pass": all(gates.values()),
    }


def _exact_keys(obj: dict[str, Any], expected: set[str], label: str) -> None:
    if set(obj) != expected:
        raise EvidenceError(f"{label} keys mismatch: {sorted(set(obj) ^ expected)}")


def _close(actual: Any, expected: float, label: str) -> None:
    value = _number(actual, label)
    if not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-15):
        raise EvidenceError(f"{label} mismatch: {value!r} != {expected!r}")


def validate_payload(payload: Any, *, check_source: bool = True) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise EvidenceError("top level must be an object")
    _exact_keys(
        payload,
        {
            "schema",
            "task_key",
            "source_sha256",
            "scheme",
            "thresholds",
            "rows",
            "fd_raw",
            "repeat",
            "metrics",
            "gates",
            "pass",
        },
        "top level",
    )
    if payload["schema"] != SCHEMA or payload["task_key"] != TASK_KEY:
        raise EvidenceError("schema/task_key mismatch")
    if check_source and payload["source_sha256"] != _source_sha256():
        raise EvidenceError("source hash mismatch")

    scheme = payload["scheme"]
    _exact_keys(
        scheme,
        {
            "forward",
            "backward",
            "cpu_bf16_optin",
            "L",
            "grid_nx_ny_nz",
            "re",
            "u_in",
            "params",
            "param_values",
            "steps",
            "fd_steps",
            "fd_relative_step",
            "threads",
        },
        "scheme",
    )
    expected_scheme = {
        "forward": "FP64 differentiable SUBOFF bare-hull GEMM chain, checkpoint=True",
        "backward": "FP64 reference / FP32 VJP / BF16 VJP with FP32 accumulation; parameter gradients accumulated in FP64",
        "cpu_bf16_optin": "TENSORLBM_BF16_CPU=1",
        "L": 8,
        "grid_nx_ny_nz": [48, 17, 17],
        "re": 1000.0,
        "u_in": 0.06,
        "params": list(PARAMS),
        "steps": list(STEPS),
        "fd_steps": list(FD_STEPS),
        "fd_relative_step": FD_REL_STEP,
    }
    for key, expected in expected_scheme.items():
        if scheme[key] != expected:
            raise EvidenceError(f"scheme.{key} mismatch")
    _exact_keys(scheme["param_values"], set(PARAMS), "param_values")
    for name in PARAMS:
        _close(scheme["param_values"][name], _param_values()[name], f"param_values.{name}")
    if not isinstance(scheme["threads"], int) or isinstance(scheme["threads"], bool):
        raise EvidenceError("scheme.threads must be an integer")
    if scheme["threads"] < 1:
        raise EvidenceError("scheme.threads must be positive")

    thresholds = payload["thresholds"]
    _exact_keys(
        thresholds,
        {"fp32_max", "bf16_max", "fd_max", "forward_max", "stability"},
        "thresholds",
    )
    for key, expected in {
        "fp32_max": GATE_FP32,
        "bf16_max": GATE_BF16,
        "fd_max": GATE_FD,
        "forward_max": GATE_FORWARD,
    }.items():
        _close(thresholds[key], expected, f"thresholds.{key}")
    if thresholds["stability"] != "E(2N) <= 2*E(N) + 1e-6":
        raise EvidenceError("thresholds.stability mismatch")

    rows = payload["rows"]
    if not isinstance(rows, list) or [row.get("steps") for row in rows] != list(STEPS):
        raise EvidenceError("rows must contain exactly 40/80/160/320 in order")
    row_keys = {
        "steps",
        "loss_fp64",
        "loss_fp32",
        "loss_bf16",
        "grad_fp64",
        "grad_fp32",
        "grad_bf16",
        "grad_fd",
        "rel_fp32",
        "rel_bf16",
        "rel_fd",
        "param_rel_bf16",
        "threads",
    }
    for row in rows:
        _exact_keys(row, row_keys, f"row {row.get('steps')}")
        if row["threads"] != scheme["threads"]:
            raise EvidenceError("row thread count mismatch")
        for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd", "param_rel_bf16"):
            _exact_keys(row[key], set(PARAMS), f"row.{key}")
            for name in PARAMS:
                _number(row[key][name], f"row.{key}.{name}")
        for key in ("loss_fp64", "loss_fp32", "loss_bf16", "rel_fp32", "rel_bf16", "rel_fd"):
            _number(row[key], f"row.{key}")
        v64 = [row["grad_fp64"][p] for p in PARAMS]
        _close(row["rel_fp32"], _rel_l2([row["grad_fp32"][p] for p in PARAMS], v64), "rel_fp32")
        _close(row["rel_bf16"], _rel_l2([row["grad_bf16"][p] for p in PARAMS], v64), "rel_bf16")
        expected_rel_fd = (
            _rel_l2([row["grad_fd"][p] for p in PARAMS], v64)
            if row["steps"] in FD_STEPS
            else 0.0
        )
        _close(row["rel_fd"], expected_rel_fd, "rel_fd")
        for name in PARAMS:
            expected = abs(row["grad_bf16"][name] - row["grad_fp64"][name]) / abs(
                row["grad_fp64"][name]
            )
            _close(row["param_rel_bf16"][name], expected, f"param_rel_bf16.{name}")

    fd_raw = payload["fd_raw"]
    expected_fd_keys = {
        (steps, param, sign) for steps in FD_STEPS for param in PARAMS for sign in (-1, 1)
    }
    if not isinstance(fd_raw, list) or len(fd_raw) != len(expected_fd_keys):
        raise EvidenceError("fd_raw must contain exactly 16 records")
    seen: set[tuple[int, str, int]] = set()
    fd_map: dict[tuple[int, str, int], dict[str, Any]] = {}
    for item in fd_raw:
        _exact_keys(item, {"steps", "param", "sign", "value", "h", "loss", "threads"}, "fd_raw")
        key = (item["steps"], item["param"], item["sign"])
        if key in seen or key not in expected_fd_keys:
            raise EvidenceError(f"invalid or duplicate FD record: {key}")
        seen.add(key)
        fd_map[key] = item
        if item["threads"] != scheme["threads"]:
            raise EvidenceError("FD thread count mismatch")
        for field in ("value", "h", "loss"):
            _number(item[field], f"fd_raw.{field}")
        _close(item["value"], _param_values()[item["param"]], "fd_raw.value")
        _close(item["h"], FD_REL_STEP * item["value"], "fd_raw.h")
    if seen != expected_fd_keys:
        raise EvidenceError("FD record set mismatch")
    for row in rows:
        if row["steps"] not in FD_STEPS:
            if any(row["grad_fd"][p] != 0.0 for p in PARAMS):
                raise EvidenceError("non-FD horizon must have zero grad_fd")
            continue
        for name in PARAMS:
            lo = fd_map[(row["steps"], name, -1)]
            hi = fd_map[(row["steps"], name, 1)]
            expected = (hi["loss"] - lo["loss"]) / (2.0 * hi["h"])
            _close(row["grad_fd"][name], expected, f"grad_fd.{name}")

    repeat = payload["repeat"]
    _exact_keys(repeat, {"steps", "mode", "loss", "grads", "threads"}, "repeat")
    if repeat["steps"] != REPEAT_STEPS or repeat["mode"] != REPEAT_MODE:
        raise EvidenceError("repeat identity mismatch")
    if repeat["threads"] != scheme["threads"]:
        raise EvidenceError("repeat thread count mismatch")
    _number(repeat["loss"], "repeat.loss")
    _exact_keys(repeat["grads"], set(PARAMS), "repeat.grads")
    for name in PARAMS:
        _number(repeat["grads"][name], f"repeat.grads.{name}")

    metrics, gates = _metrics_and_gates(rows, fd_raw, repeat)
    stored_metrics = payload["metrics"]
    _exact_keys(
        stored_metrics,
        {
            "max_rel_fp32",
            "max_rel_bf16",
            "max_rel_fd",
            "max_forward_rel_diff",
            "repeat_max_abs_diff",
            "bf16_growth_ratio",
            "fp32_growth_ratio",
            "max_bf16_param_rel",
        },
        "metrics",
    )
    for key in (
        "max_rel_fp32",
        "max_rel_bf16",
        "max_rel_fd",
        "max_forward_rel_diff",
        "repeat_max_abs_diff",
        "max_bf16_param_rel",
    ):
        _close(stored_metrics[key], metrics[key], f"metrics.{key}")
    for key in ("bf16_growth_ratio", "fp32_growth_ratio"):
        _exact_keys(stored_metrics[key], set(metrics[key]), f"metrics.{key}")
        for name, expected in metrics[key].items():
            _close(stored_metrics[key][name], expected, f"metrics.{key}.{name}")
    if payload["gates"] != gates:
        raise EvidenceError("stored gates do not match recomputed gates")
    if payload["pass"] is not all(gates.values()):
        raise EvidenceError("stored pass does not match recomputed gates")
    return {"pass": payload["pass"], "gates": gates, "metrics": metrics}


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# T10 full-SUBOFF BF16 backward long-horizon envelope",
        "",
        "FP64 forward is held fixed; only the backward VJP precision changes. The reference is",
        "the identical FP64 AD chain. Values below are generated from `results.json`.",
        "",
        "| steps | FP32 rel L2 | BF16 rel L2 | FP64-vs-FD rel L2 | max BF16 param rel |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['steps']} | {row['rel_fp32']:.6e} | {row['rel_bf16']:.6e} | "
            f"{row['rel_fd']:.6e} | {max(row['param_rel_bf16'].values()):.6e} |"
        )
    lines += [
        "",
        "## Adjacent-doubling stability",
        "",
        "| arm | 40→80 | 80→160 | 160→320 | rule |",
        "|---|---:|---:|---:|---|",
    ]
    for arm, key in (("FP32", "fp32_growth_ratio"), ("BF16", "bf16_growth_ratio")):
        ratios = payload["metrics"][key]
        lines.append(
            f"| {arm} | {ratios['40_to_80']:.6g} | {ratios['80_to_160']:.6g} | "
            f"{ratios['160_to_320']:.6g} | E(2N) <= 2E(N)+1e-6 |"
        )
    lines += [
        "",
        "## Gates",
        "",
        f"Pass: `{payload['pass']}`; passed gates: `{sum(payload['gates'].values())}/{len(payload['gates'])}`.",
        "",
        "| gate | result |",
        "|---|:---:|",
    ]
    lines.extend(f"| {name} | {value} |" for name, value in payload["gates"].items())
    lines += [
        "",
        "## Reference qualification and limits",
        "",
        "The FP64 AD chain is the numerical reference; central FD is an independent derivative check.",
        "This experiment does not compare against towing-tank data and does not establish SUBOFF drag",
        "accuracy, mesh convergence, or engineering usability. Independent verification is pending.",
        "",
    ]
    return "\n".join(lines)


def _write_figure(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["steps"] for row in payload["rows"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(steps, [row["rel_fp32"] for row in payload["rows"]], "o-", label="FP32 VJP")
    ax.plot(steps, [row["rel_bf16"] for row in payload["rows"]], "o-", label="BF16 VJP")
    ax.axhline(GATE_FP32, color="C0", linestyle="--", label="FP32 gate 1e-4")
    ax.axhline(GATE_BF16, color="C1", linestyle="--", label="BF16 gate 5e-2")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(steps, [str(value) for value in steps])
    ax.set_xlabel("SUBOFF rollout steps")
    ax.set_ylabel("Relative L2 gradient error vs FP64 AD")
    ax.set_title("BF16 backward error on the full differentiable SUBOFF chain")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("arm", "fd"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--param", choices=PARAMS)
    parser.add_argument("--sign", type=int, choices=(-1, 1))
    parser.add_argument("--out")
    parser.add_argument("--cache-dir")
    parser.add_argument("--check")
    args = parser.parse_args(argv)

    if args.role == "arm":
        if args.steps is None or args.mode is None:
            parser.error("--role arm requires --steps and --mode")
        print(json.dumps(_run_one_arm(args.steps, args.mode), ensure_ascii=False))
        return 0
    if args.role == "fd":
        if args.steps is None or args.param is None or args.sign is None:
            parser.error("--role fd requires --steps, --param and --sign")
        print(json.dumps(_run_one_fd(args.steps, args.param, args.sign), ensure_ascii=False))
        return 0
    if args.check:
        payload = json.loads(Path(args.check).read_text(encoding="utf-8"))
        try:
            summary = validate_payload(payload)
        except EvidenceError as exc:
            print(json.dumps({"check": args.check, "pass": False, "error": str(exc)}))
            return 1
        print(json.dumps({"check": args.check, **summary}, ensure_ascii=False))
        return 0 if summary["pass"] else 1

    if not args.out:
        parser.error("--out is required when running the suite")
    payload = run_suite(args.cache_dir)
    # Validate our own fresh artifact before writing it.
    validate_payload(payload)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "results.md").write_text(render_markdown(payload), encoding="utf-8")
    _write_figure(payload, out / "bf16_long_horizon.png")
    print(
        json.dumps(
            {
                "task_key": TASK_KEY,
                "pass": payload["pass"],
                "metrics": payload["metrics"],
                "gates_passed": sum(payload["gates"].values()),
                "gates_total": len(payload["gates"]),
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
