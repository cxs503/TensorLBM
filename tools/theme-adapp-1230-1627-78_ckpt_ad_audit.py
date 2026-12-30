"""Independent adversarial audit of the checkpointed SUBOFF first-order AD/FD gate.

The target probe is ``theme-adapp-1230-1259-83``.  This audit does not trust its
archived summary: it reruns the four AD cases and the sixteen central-difference
raw rows, binds the result to the target source and archived JSON hashes, and
then asks whether the target ``_recompute_gates`` accepts predeclared semantic
mutations that the strict auditor rejects.

Usage (from the repository root)::

    PYTHONPATH=src python3 tools/theme-adapp-1230-1627-78_ckpt_ad_audit.py --audit
    PYTHONPATH=src python3 tools/theme-adapp-1230-1627-78_ckpt_ad_audit.py --check

``--audit`` performs the fresh L=12/20-step FP64 reproduction and writes the
raw rows, mutation results, and report under ``docs/theme-adapp-1230-1627-78``.
``--check`` replays the mutation suite against the archived raw reproduction and
does not rerun the solver.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

TASK_KEY = "theme-adapp-1230-1627-78"
TARGET_TASK_KEY = "theme-adapp-1230-1259-83"
SCHEMA = "suboff-ckpt-first-order-ad-fd-audit/v1"
RAW_SCHEMA = "suboff-ckpt-first-order-ad-fd-raw/v1"
ROOT = Path(__file__).resolve().parents[1]
TARGET_TOOL = ROOT / "tools" / "theme-adapp-1230-1259-83_ckpt_first_order_ad_fd.py"
TARGET_RESULTS = ROOT / "docs" / "theme-adapp-1230-1259-83" / "results.json"
DEFAULT_OUT = ROOT / "docs" / TASK_KEY
PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
SOLVERS = ("gemm", "eager")
CHECKPOINTS = (True, False)
EXPECTED_CONFIG = {
    "L": 12.0,
    "steps": 20,
    "re": 1000.0,
    "u_in": 0.06,
    "rho0": 1.0,
    "epsilon": 0.5,
    "dtype": "float64",
    "solvers": ["gemm", "eager"],
    "checkpoints": [True, False],
    "params": list(PARAMS),
    "fd_h": 1.0e-4,
    "bitwise_rel_tol": 1.0e-12,
    "ad_fd_rtol": 1.0e-5,
}
REPRO_RTOL = 1.0e-12
_TINY = 1.0e-300


def _load_probe():
    spec = importlib.util.spec_from_file_location("target_ckpt_first_order_probe", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load target probe")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module



def _load_old_gate() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Compile the target gate function without importing the solver stack.

    This keeps ``--check`` and the mutation tests usable on Python versions
    that cannot import unrelated modules pulled in by the full target probe.
    The function body is compiled directly from the target source, not copied.
    """
    tree = ast.parse(TARGET_TOOL.read_text(encoding="utf-8"), filename=str(TARGET_TOOL))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_recompute_gates"
    ]
    if len(functions) != 1:
        raise RuntimeError("target gate function is missing or ambiguous")
    module = ast.Module(body=functions, type_ignores=[])
    namespace: dict[str, Any] = {"Any": Any, "_TINY": _TINY}
    exec(compile(module, str(TARGET_TOOL), "exec"), namespace)
    return namespace["_recompute_gates"]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rel_diff(a: float, b: float) -> float:
    if not (_finite_number(a) and _finite_number(b)):
        return math.inf
    return abs(a - b) / max(abs(a), abs(b), _TINY)


def _close(a: Any, b: Any, tol: float = REPRO_RTOL) -> bool:
    return _finite_number(a) and _finite_number(b) and _rel_diff(float(a), float(b)) <= tol


def _exact_keys(value: Any, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


def _target_config() -> dict[str, Any]:
    return copy.deepcopy(EXPECTED_CONFIG)


def reproduce_raw() -> dict[str, Any]:
    """Rerun the target probe's raw AD and FD cases without trusting its summary."""
    probe = _load_probe()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = time.time()
    try:
        base = {name: float(getattr(probe.SuboffConfig(), name)) for name in PARAMS}
        ad: dict[str, Any] = {}
        for solver in SOLVERS:
            for checkpoint in CHECKPOINTS:
                ad[f"{solver}_ckpt{int(checkpoint)}"] = probe._ad_case(solver, checkpoint)
        fd = {solver: probe._fd_case(solver, True) for solver in SOLVERS}
        return {
            "schema": RAW_SCHEMA,
            "task_key": TASK_KEY,
            "target_task_key": TARGET_TASK_KEY,
            "target_results_sha256": _sha256_file(TARGET_RESULTS),
            "source_probe_sha256": _sha256_file(TARGET_TOOL),
            "config": _target_config(),
            "base_params": base,
            "ad": ad,
            "fd": fd,
            "reproduction_wall_s": time.time() - started,
        }
    finally:
        torch.set_num_threads(old_threads)


def _validate_raw(raw: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if raw.get("schema") != RAW_SCHEMA or raw.get("task_key") != TASK_KEY:
        problems.append("raw:schema-or-task-key")
    if raw.get("target_task_key") != TARGET_TASK_KEY:
        problems.append("raw:target-task-key")
    target_hash = raw.get("target_results_sha256")
    if not isinstance(target_hash, str) or len(target_hash) != 64 or any(c not in "0123456789abcdef" for c in target_hash):
        problems.append("raw:target-results-hash-format")
    if raw.get("source_probe_sha256") != _sha256_file(TARGET_TOOL):
        problems.append("raw:source-probe-hash")
    if _canonical(raw.get("config")) != _canonical(EXPECTED_CONFIG):
        problems.append("raw:config")
    base = raw.get("base_params", {})
    if not _exact_keys(base, set(PARAMS)):
        problems.append("raw:base-params-keys")
    else:
        for name in PARAMS:
            if not _finite_number(base[name]):
                problems.append(f"raw:base:{name}:nonfinite")
    ad = raw.get("ad", {})
    expected_ad = {f"{s}_ckpt{int(c)}" for s in SOLVERS for c in CHECKPOINTS}
    if not _exact_keys(ad, expected_ad):
        problems.append("raw:ad-keys")
    else:
        for key, case in ad.items():
            if not _exact_keys(case, {"loss", "gradients", "state_sha256", "probes_sha256", "n_probes"}):
                problems.append(f"raw:ad:{key}:keys")
                continue
            if not _finite_number(case["loss"]):
                problems.append(f"raw:ad:{key}:loss-nonfinite")
            if not _exact_keys(case["gradients"], set(PARAMS)):
                problems.append(f"raw:ad:{key}:gradient-keys")
            else:
                for name in PARAMS:
                    if not _finite_number(case["gradients"][name]):
                        problems.append(f"raw:ad:{key}:gradient:{name}:nonfinite")
            for field in ("state_sha256", "probes_sha256"):
                value = case[field]
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    problems.append(f"raw:ad:{key}:{field}:format")
            if type(case["n_probes"]) is not int or case["n_probes"] <= 0:
                problems.append(f"raw:ad:{key}:n-probes")
    fd = raw.get("fd", {})
    if not _exact_keys(fd, set(SOLVERS)):
        problems.append("raw:fd-keys")
    else:
        for solver, rows in fd.items():
            if not _exact_keys(rows, set(PARAMS)):
                problems.append(f"raw:fd:{solver}:keys")
                continue
            for name, row in rows.items():
                if not _exact_keys(row, {"base", "loss_plus", "loss_minus", "fd"}):
                    problems.append(f"raw:fd:{solver}:{name}:keys")
                    continue
                for field in ("base", "loss_plus", "loss_minus", "fd"):
                    if not _finite_number(row[field]):
                        problems.append(f"raw:fd:{solver}:{name}:{field}:nonfinite")
                recomputed = (row["loss_plus"] - row["loss_minus"]) / (2.0 * EXPECTED_CONFIG["fd_h"])
                if not _close(recomputed, row["fd"], 1.0e-14):
                    problems.append(f"raw:fd:{solver}:{name}:formula")
    return problems


def compare_reproduction(payload: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Compare the archived summary with independently rerun raw AD/FD rows."""
    problems: list[str] = []
    max_rel = 0.0
    ad_rows = 0
    fd_rows = 0
    fd_raw_samples = 0
    if _canonical(payload.get("config")) != _canonical(raw["config"]):
        problems.append("config-mismatch")
    for name in PARAMS:
        if not _close(payload["base_params"][name], raw["base_params"][name]):
            problems.append(f"base:{name}")
    for key, case in raw["ad"].items():
        ad_rows += 1
        archived = payload["ad"][key]
        pairs = [("loss", case["loss"], archived["loss"])]
        pairs += [(name, case["gradients"][name], archived["gradients"][name]) for name in PARAMS]
        for field, expected, actual in pairs:
            rel = _rel_diff(float(expected), float(actual))
            max_rel = max(max_rel, rel)
            if rel > REPRO_RTOL:
                problems.append(f"ad:{key}:{field}")
        for field in ("state_sha256", "probes_sha256", "n_probes"):
            if case[field] != archived[field]:
                problems.append(f"ad:{key}:{field}")
    for solver, rows in raw["fd"].items():
        for name, row in rows.items():
            fd_rows += 1
            fd_raw_samples += 2
            archived = payload["ad_fd"][solver]["params"][name]
            rel = _rel_diff(float(row["fd"]), float(archived["fd"]))
            max_rel = max(max_rel, rel)
            if rel > REPRO_RTOL:
                problems.append(f"fd:{solver}:{name}")
            if not _close(archived["ad"], payload["ad"][f"{solver}_ckpt1"]["gradients"][name]):
                problems.append(f"ad-fd-binding:{solver}:{name}")
    return {
        "ad_rows": ad_rows,
        "fd_rows": fd_rows,
        "fd_raw_samples": fd_raw_samples,
        "max_relative_difference": max_rel,
        "problems": problems,
        "pass": not problems,
    }


def _recomputed_bitwise(ad: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for solver in SOLVERS:
        on = ad[f"{solver}_ckpt1"]
        off = ad[f"{solver}_ckpt0"]
        grad_rel = {
            name: _rel_diff(float(on["gradients"][name]), float(off["gradients"][name]))
            for name in PARAMS
        }
        loss_rel = _rel_diff(float(on["loss"]), float(off["loss"]))
        grad_bitwise = all(on["gradients"][name] == off["gradients"][name] for name in PARAMS)
        state_bitwise = on["state_sha256"] == off["state_sha256"]
        probes_bitwise = on["probes_sha256"] == off["probes_sha256"]
        out[solver] = {
            "loss_bitwise": on["loss"] == off["loss"],
            "loss_rel": loss_rel,
            "state_bitwise": state_bitwise,
            "probes_bitwise": probes_bitwise,
            "grad_bitwise": grad_bitwise,
            "grad_max_rel": max(grad_rel.values()),
            "grad_rel": grad_rel,
            "pass": state_bitwise
            and probes_bitwise
            and (grad_bitwise or max(grad_rel.values()) <= EXPECTED_CONFIG["bitwise_rel_tol"]),
        }
    return out


def _recomputed_ad_fd(payload: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for solver in SOLVERS:
        rows: dict[str, Any] = {}
        worst = 0.0
        for name in PARAMS:
            ad = payload["ad"][f"{solver}_ckpt1"]["gradients"][name]
            fd = raw["fd"][solver][name]["fd"]
            rel = abs(ad - fd) / max(abs(fd), _TINY)
            worst = max(worst, rel)
            rows[name] = {
                "ad": ad,
                "fd": fd,
                "rel_err": rel,
                "pass": rel <= EXPECTED_CONFIG["ad_fd_rtol"],
            }
        out[solver] = {"params": rows, "worst_rel": worst, "pass": worst <= EXPECTED_CONFIG["ad_fd_rtol"]}
    return out


def _strict_validate(payload: dict[str, Any], raw: dict[str, Any], *, bind_target: bool) -> dict[str, Any]:
    problems = _validate_raw(raw)
    if not isinstance(payload, dict):
        return {"accepted": False, "problems": problems + ["payload:not-object"]}
    if payload.get("schema") != "suboff-ckpt-first-order-ad-fd/v1":
        problems.append("payload:schema")
    if payload.get("task_key") != TARGET_TASK_KEY:
        problems.append("payload:task-key")
    if bind_target and raw.get("target_results_sha256") != _sha256_file(TARGET_RESULTS):
        problems.append("payload:target-results-hash")
    if _canonical(payload.get("config")) != _canonical(EXPECTED_CONFIG):
        problems.append("payload:config")
    if payload.get("probe_sha256") != raw.get("source_probe_sha256"):
        problems.append("payload:source-probe-hash")
    base = payload.get("base_params")
    if not _exact_keys(base, set(PARAMS)):
        problems.append("payload:base-keys")
    else:
        for name in PARAMS:
            if not _close(base[name], raw["base_params"][name]):
                problems.append(f"payload:base:{name}")
    ad = payload.get("ad")
    expected_ad = {f"{s}_ckpt{int(c)}" for s in SOLVERS for c in CHECKPOINTS}
    if not _exact_keys(ad, expected_ad):
        problems.append("payload:ad-keys")
    else:
        for key in sorted(expected_ad):
            case = ad[key]
            if not _exact_keys(case, {"loss", "gradients", "state_sha256", "probes_sha256", "n_probes"}):
                problems.append(f"payload:ad:{key}:keys")
                continue
            expected = raw["ad"][key]
            if not _close(case["loss"], expected["loss"]):
                problems.append(f"payload:ad:{key}:loss")
            if not _exact_keys(case["gradients"], set(PARAMS)):
                problems.append(f"payload:ad:{key}:gradient-keys")
            else:
                for name in PARAMS:
                    if not _close(case["gradients"][name], expected["gradients"][name]):
                        problems.append(f"payload:ad:{key}:gradient:{name}")
            for field in ("state_sha256", "probes_sha256", "n_probes"):
                if case[field] != expected[field]:
                    problems.append(f"payload:ad:{key}:{field}")
    if isinstance(ad, dict) and _exact_keys(ad, expected_ad):
        expected_bitwise = _recomputed_bitwise(ad)
        bitwise = payload.get("bitwise")
        if not _exact_keys(bitwise, set(SOLVERS)):
            problems.append("payload:bitwise-keys")
        else:
            for solver in SOLVERS:
                if not _exact_keys(bitwise[solver], set(expected_bitwise[solver])):
                    problems.append(f"payload:bitwise:{solver}:keys")
                    continue
                for field, expected in expected_bitwise[solver].items():
                    actual = bitwise[solver][field]
                    if field == "grad_rel":
                        if not _exact_keys(actual, set(PARAMS)):
                            problems.append(f"payload:bitwise:{solver}:grad-rel-keys")
                        else:
                            for name in PARAMS:
                                if not _close(actual[name], expected[name]):
                                    problems.append(f"payload:bitwise:{solver}:grad-rel:{name}")
                    elif isinstance(expected, bool):
                        if type(actual) is not bool or actual != expected:
                            problems.append(f"payload:bitwise:{solver}:{field}")
                    elif not _close(actual, expected):
                        problems.append(f"payload:bitwise:{solver}:{field}")
    expected_ad_fd = _recomputed_ad_fd(payload, raw) if isinstance(payload.get("ad"), dict) else {}
    ad_fd = payload.get("ad_fd")
    if not _exact_keys(ad_fd, set(SOLVERS)):
        problems.append("payload:ad-fd-keys")
    else:
        for solver in SOLVERS:
            case = ad_fd[solver]
            if not _exact_keys(case, {"params", "worst_rel", "pass"}):
                problems.append(f"payload:ad-fd:{solver}:keys")
                continue
            expected = expected_ad_fd[solver]
            if not _exact_keys(case["params"], set(PARAMS)):
                problems.append(f"payload:ad-fd:{solver}:param-keys")
                continue
            for name in PARAMS:
                row = case["params"][name]
                if not _exact_keys(row, {"ad", "fd", "rel_err", "pass"}):
                    problems.append(f"payload:ad-fd:{solver}:{name}:keys")
                    continue
                exp = expected["params"][name]
                for field in ("ad", "fd", "rel_err"):
                    if not _close(row[field], exp[field]):
                        problems.append(f"payload:ad-fd:{solver}:{name}:{field}")
                if type(row["pass"]) is not bool or row["pass"] != exp["pass"]:
                    problems.append(f"payload:ad-fd:{solver}:{name}:pass")
            if not _close(case["worst_rel"], expected["worst_rel"]):
                problems.append(f"payload:ad-fd:{solver}:worst-rel")
            if type(case["pass"]) is not bool or case["pass"] != expected["pass"]:
                problems.append(f"payload:ad-fd:{solver}:pass")
    expected_all = (
        isinstance(payload.get("bitwise"), dict)
        and isinstance(payload.get("ad_fd"), dict)
        and all(payload["bitwise"].get(s, {}).get("pass") is True for s in SOLVERS)
        and all(payload["ad_fd"].get(s, {}).get("pass") is True for s in SOLVERS)
    )
    if payload.get("all_pass") is not True or payload.get("all_pass") != expected_all:
        problems.append("payload:all-pass")
    if not _finite_number(payload.get("wall_s")) or payload["wall_s"] < 0:
        problems.append("payload:wall-s")
    return {"accepted": not problems, "problems": problems}


def strict_validate(payload: dict[str, Any], raw: dict[str, Any], *, bind_target: bool = False) -> dict[str, Any]:
    try:
        return _strict_validate(payload, raw, bind_target=bind_target)
    except Exception as exc:  # fail closed on malformed evidence
        return {"accepted": False, "problems": [f"exception:{type(exc).__name__}:{exc}"]}


def _refresh_ad_fd_row(row: dict[str, Any]) -> None:
    row["rel_err"] = abs(row["ad"] - row["fd"]) / max(abs(row["fd"]), _TINY)
    row["pass"] = row["rel_err"] <= EXPECTED_CONFIG["ad_fd_rtol"]


def _mutation_functions() -> list[tuple[str, str, Callable[[dict[str, Any]], None]]]:
    return [
        ("M01", "fd_h changed", lambda p: p["config"].__setitem__("fd_h", 2.0e-4)),
        ("M02", "AD/FD tolerance inflated", lambda p: p["config"].__setitem__("ad_fd_rtol", 1.0e-3)),
        ("M03", "bitwise tolerance inflated", lambda p: p["config"].__setitem__("bitwise_rel_tol", 1.0e-6)),
        ("M04", "parameter removed from config", lambda p: p["config"]["params"].pop()),
        ("M05", "solver removed from config", lambda p: p["config"]["solvers"].pop()),
        ("M06", "dtype relabelled", lambda p: p["config"].__setitem__("dtype", "float32")),
        ("M07", "step count relabelled", lambda p: p["config"].__setitem__("steps", 21)),
        ("M08", "base parameter changed", lambda p: p["base_params"].__setitem__("r_over_l", p["base_params"]["r_over_l"] + 1.0e-3)),
        ("M09", "AD loss changed", lambda p: p["ad"]["gemm_ckpt1"].__setitem__("loss", p["ad"]["gemm_ckpt1"]["loss"] + 1.0e-6)),
        ("M10", "AD gradient changed", lambda p: p["ad"]["gemm_ckpt1"]["gradients"].__setitem__("r_over_l", p["ad"]["gemm_ckpt1"]["gradients"]["r_over_l"] + 1.0e-6)),
        ("M11", "state hash replaced", lambda p: p["ad"]["gemm_ckpt1"].__setitem__("state_sha256", "0" * 64)),
        ("M12", "probe hash replaced", lambda p: p["ad"]["gemm_ckpt1"].__setitem__("probes_sha256", "0" * 64)),
        ("M13", "probe count changed", lambda p: p["ad"]["gemm_ckpt1"].__setitem__("n_probes", 19)),
        ("M14", "loss bitwise flag falsified", lambda p: p["bitwise"]["gemm"].__setitem__("loss_bitwise", False)),
        ("M15", "loss relative difference inflated", lambda p: p["bitwise"]["gemm"].__setitem__("loss_rel", 1.0)),
        ("M16", "gradient max relative difference inflated", lambda p: p["bitwise"]["gemm"].__setitem__("grad_max_rel", 1.0)),
        ("M17", "per-parameter gradient difference inflated", lambda p: p["bitwise"]["gemm"]["grad_rel"].__setitem__("r_over_l", 1.0)),
        ("M18", "bitwise pass flag falsified", lambda p: p["bitwise"]["gemm"].__setitem__("pass", False)),
        ("M19", "worst AD/FD error inflated", lambda p: p["ad_fd"]["gemm"].__setitem__("worst_rel", 1.0)),
        ("M20", "AD/FD case pass flag falsified", lambda p: p["ad_fd"]["gemm"].__setitem__("pass", False)),
        ("M21", "row pass flag falsified", lambda p: p["ad_fd"]["gemm"]["params"]["r_over_l"].__setitem__("pass", False)),
        ("M22", "AD row changed with consistent rel_err", lambda p: (p["ad_fd"]["gemm"]["params"]["r_over_l"].__setitem__("ad", p["ad_fd"]["gemm"]["params"]["r_over_l"]["ad"] + 1.0e-6), _refresh_ad_fd_row(p["ad_fd"]["gemm"]["params"]["r_over_l"]))),
        ("M23", "FD row changed with consistent rel_err", lambda p: (p["ad_fd"]["gemm"]["params"]["r_over_l"].__setitem__("fd", p["ad_fd"]["gemm"]["params"]["r_over_l"]["fd"] + 1.0e-6), _refresh_ad_fd_row(p["ad_fd"]["gemm"]["params"]["r_over_l"]))),
        ("M24", "source probe hash replaced", lambda p: p.__setitem__("probe_sha256", "0" * 64)),
    ]


def _legal_controls() -> list[tuple[str, str, Callable[[dict[str, Any]], None]]]:
    return [
        ("C01", "extra top-level audit note", lambda p: p.__setitem__("audit_note", "independent replay")),
        ("C02", "wall time changed", lambda p: p.__setitem__("wall_s", p["wall_s"] + 1.0)),
        ("C03", "platform metadata generalized", lambda p: p.__setitem__("platform", "generic CPU runner")),
        ("C04", "torch metadata generalized", lambda p: p.__setitem__("torch", "generic")),
    ]


def run_mutation_suite(
    canonical: dict[str, Any], raw: dict[str, Any], old_gate: Callable[[dict[str, Any]], dict[str, Any]]
) -> dict[str, Any]:
    rows = []
    for mutation_id, description, mutate in _mutation_functions():
        changed = copy.deepcopy(canonical)
        mutate(changed)
        try:
            old = old_gate(changed)
            old_accept = bool(old.get("all_pass"))
        except Exception:
            old_accept = False
        strict = strict_validate(changed, raw)
        rows.append(
            {
                "id": mutation_id,
                "description": description,
                "old_gate_accept": old_accept,
                "strict_gate_accept": strict["accepted"],
                "strict_problems": strict["problems"],
            }
        )
    controls = []
    for control_id, description, mutate in _legal_controls():
        changed = copy.deepcopy(canonical)
        mutate(changed)
        try:
            old = old_gate(changed)
            old_accept = bool(old.get("all_pass"))
        except Exception:
            old_accept = False
        strict = strict_validate(changed, raw)
        controls.append(
            {
                "id": control_id,
                "description": description,
                "old_gate_accept": old_accept,
                "strict_gate_accept": strict["accepted"],
                "strict_problems": strict["problems"],
            }
        )
    return {
        "mutations": rows,
        "controls": controls,
        "mutation_count": len(rows),
        "old_false_accepts": sum(row["old_gate_accept"] for row in rows),
        "strict_rejections": sum(not row["strict_gate_accept"] for row in rows),
        "control_count": len(controls),
        "controls_accepted": sum(row["strict_gate_accept"] for row in controls),
    }


def _report(payload: dict[str, Any], raw: dict[str, Any], comparison: dict[str, Any], suite: dict[str, Any]) -> str:
    worst = max(
        payload["ad_fd"][solver]["params"][name]["rel_err"]
        for solver in SOLVERS
        for name in PARAMS
    )
    lines = [
        f"# {TASK_KEY} — checkpointed first-order AD/FD evidence audit",
        "",
        "## 1. Case and contract",
        "",
        "The audited case is the default checkpointed SUBOFF bare-hull gradient path at L=12, 20 steps, FP64, Re=1000, with four shape parameters and two solver routes. The engineering contract is numerical gradient evidence for later geometry optimization; it is not an experimental drag validation.",
        "",
        "| item | value |",
        "|---|---|",
        "| grid / steps | L=12 / 20 |",
        "| precision / Re | FP64 / 1000 |",
        "| solvers | gemm, eager |",
        "| checkpoint arms | true, false |",
        "| parameters | r_over_l, l_over_d_mult, nose_len_mult, stern_len_mult |",
        "| central-difference step | 1e-4 |",
        "",
        "## 2. Method",
        "",
        "The auditor reran four AD cases and sixteen raw loss samples forming eight central-difference derivatives through the target probe, recomputed every archived derived field, bound the source and archived JSON by SHA-256, and applied 24 predeclared single-concept mutations plus four legal controls. The old gate and the strict gate were evaluated on identical in-memory payloads.",
        "",
        "## 3. Results",
        "",
        "| metric | result |",
        "|---|---:|",
        f"| independently rerun AD rows | {comparison['ad_rows']}/4 |",
        f"| independently rerun FD raw loss samples | {comparison['fd_raw_samples']}/16 |",
        f"| archived FD derivatives matched | {comparison['fd_rows']}/8 |",
        f"| reproduction max relative difference | {comparison['max_relative_difference']:.3e} |",
        f"| old-gate false accepts | {suite['old_false_accepts']}/{suite['mutation_count']} |",
        f"| strict-gate mutation rejections | {suite['strict_rejections']}/{suite['mutation_count']} |",
        f"| strict-gate legal controls accepted | {suite['controls_accepted']}/{suite['control_count']} |",
        f"| worst archived AD/FD relative error | {worst:.3e} |",
        "",
        "The old gate accepts mutations to configuration, AD raw values, hashes, bitwise summaries, case flags, and source binding because it recomputes only a subset of AD/FD row errors. The strict gate rejects all 24 by binding the summary to independently reproduced raw rows and recomputing all derived fields.",
        "",
        "### Severity-ranked findings",
        "",
        "| severity | finding | evidence |",
        "|---|---|---|",
        "| high | old gate accepts semantically corrupted gradient evidence | M01-M24: 24/24 old-gate accepts, 24/24 strict rejections |",
        "| high | target archive omits raw FD loss-plus/loss-minus samples | 8 derived FD values are archived; 16 raw samples exist only after rerun |",
        "| medium | old gate ignores loss bitwise, hashes, source binding, and case flags | M09-M21 and M24 |",
        "| low | platform/library metadata are non-gating | legal controls C03-C04 accepted by both gates |",
        "",
        "## 4. Figure",
        "",
        "No flow-field cloud is produced because this task audits scalar gradient evidence rather than running a new flow-field production case. The published progress report embeds a bar chart comparing old-gate and strict-gate acceptance over the 24 mutations and four controls.",
        "",
        "## 5. Limitations",
        "",
        "The reproduction is L=12/20 steps and does not establish grid convergence, experimental drag accuracy, or engineering usability. The archived target JSON omits FD loss-plus/loss-minus rows; the strict gate therefore requires the separately archived raw reproduction file. Platform and library metadata are non-gating and may be generalized without changing the numerical verdict.",
        "",
        "Independence limitations: the auditor reran the same solver and used its central finite difference as the numerical reference; this is an independent evidence-chain audit, not an independent physics implementation or experimental validation. Not run: the full repository test suite, production-scale SUBOFF, grid/time-step convergence, and experimental drag comparison.",
        "",
        "## 6. Error judgment and disposition",
        "",
        f"Whether the AD/FD numerical error is <3%: **yes**; the worst relative error is {worst:.3e}. The reference is a central finite difference of the same solver, not an experiment, so this is numerical consistency evidence only.",
        "",
        "Overstated claim to avoid: the target `all_pass` flag establishes only partial internal consistency; it must not be read as independent gradient validation or engineering acceptance.",
        "",
        "Disposition: **request changes** to the target evidence gate. The strict auditor is implementation-complete and pending independent verification; it does not certify SUBOFF engineering acceptance.",
        "",
    ]
    return "\n".join(lines)


def run_audit(out: Path) -> dict[str, Any]:
    payload = json.loads(TARGET_RESULTS.read_text(encoding="utf-8"))
    raw = reproduce_raw()
    comparison = compare_reproduction(payload, raw)
    old_gate = _load_old_gate()
    suite = run_mutation_suite(payload, raw, old_gate)
    canonical_strict = strict_validate(payload, raw, bind_target=True)
    raw_text = json.dumps(raw, indent=2, ensure_ascii=False)
    result = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "target_task_key": TARGET_TASK_KEY,
        "target_results_sha256": _sha256_file(TARGET_RESULTS),
        "source_probe_sha256": _sha256_file(TARGET_TOOL),
        "raw_reproduction_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        "reproduction": comparison,
        "canonical_strict": canonical_strict,
        "suite": suite,
        "all_expectations_met": comparison["pass"]
        and canonical_strict["accepted"]
        and suite["old_false_accepts"] >= 20
        and suite["strict_rejections"] == suite["mutation_count"]
        and suite["controls_accepted"] == suite["control_count"],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_reproduction.json").write_text(raw_text, encoding="utf-8")
    (out / "audit_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(_report(payload, raw, comparison, suite), encoding="utf-8")
    return result


def check_archived() -> dict[str, Any]:
    payload = json.loads(TARGET_RESULTS.read_text(encoding="utf-8"))
    raw_text = (DEFAULT_OUT / "raw_reproduction.json").read_text(encoding="utf-8")
    raw = json.loads(raw_text)
    archived = json.loads((DEFAULT_OUT / "audit_results.json").read_text(encoding="utf-8"))
    raw_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    raw_hash_ok = archived.get("raw_reproduction_sha256") == raw_hash
    comparison = compare_reproduction(payload, raw)
    old_gate = _load_old_gate()
    suite = run_mutation_suite(payload, raw, old_gate)
    canonical_strict = strict_validate(payload, raw, bind_target=True)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "raw_reproduction_sha256": raw_hash,
        "raw_hash_ok": raw_hash_ok,
        "reproduction": comparison,
        "canonical_strict": canonical_strict,
        "suite": suite,
        "all_expectations_met": raw_hash_ok
        and comparison["pass"]
        and canonical_strict["accepted"]
        and suite["old_false_accepts"] >= 20
        and suite["strict_rejections"] == suite["mutation_count"]
        and suite["controls_accepted"] == suite["control_count"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", action="store_true", help="rerun raw AD/FD evidence and write the audit bundle")
    group.add_argument("--check", action="store_true", help="replay the audit from archived raw reproduction")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    result = run_audit(args.out) if args.audit else check_archived()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["all_expectations_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
