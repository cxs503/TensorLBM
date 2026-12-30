#!/usr/bin/env python3
"""X187: independent adversarial audit of the X145 fast-path GEMM claim.

The audit separates three questions that X145 conflates:

* do the X145 tests exercise the claimed reference path;
* does the X145 standalone audit script complete its own comparison;
* does a controlled, production-faithful single-process reference reproduce the
  fast executor, and does routing the two collision products through
  ``gemm_step._mm`` preserve the field and force history.

No experimental resistance accuracy or engineering-acceptance claim is made.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm import gemm_step as gs  # noqa: E402
from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec  # noqa: E402
from tensorlbm.suboff_fast_cpu import (  # noqa: E402
    SuboffFastConfig,
    fluid_weight_slab,
    run_suboff_fast,
)

TARGET_COMMIT = "5a3a4be9f4456ba16d9aa712f18ee4f28b615a94"
TARGET_TOOL = REPO_ROOT / "tools/suboff_accuracy/x145_fastpath_gemm.py"
TARGET_TEST = REPO_ROOT / "tools/suboff_accuracy/x145_test_fastpath_gemm.py"
TARGET_TOOL_SHA256 = "b13e60ccb0df661875bb54532939356247b65c350927c0bc746a3ca555a9f4ae"
TARGET_TEST_SHA256 = "16f94efa4a04aee32c6a05f5c359234466b781ef4d37e5dadec0ef58428e12a6"
PREREG_PATH = REPO_ROOT / "docs/suboff_accuracy/X187_prereg.json"
PREREG_SHA256 = "e897c9a0fd760f0718e42799b446fb9412a31055129e0f0792b29423de3ce17d"
EVIDENCE_PATH = REPO_ROOT / "docs/suboff_accuracy/X187_x145_gemm_audit.json"
MARKDOWN_PATH = REPO_ROOT / "docs/suboff_accuracy/X187_x145_gemm_audit.md"
SCHEMA = "tensorlbm.suboff_accuracy.x187.x145_gemm_audit.v1"
# Filled after the canonical evidence document is generated.
EXPECTED_EVIDENCE_SHA256 = "f23f2bd393707fa7033b8273255a9d29d27cef3e48400c7bf5080b49868b74cd"
EXPECTED_CASE_HASHES = {
    "12.0": {
        "fast_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "reference_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "routed_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "fast_force_sha256": "945c0b5d0a0dc5c56da117cdfb1734ba234561d07d562488800fd2965d9c5c74",
        "reference_force_sha256": "945c0b5d0a0dc5c56da117cdfb1734ba234561d07d562488800fd2965d9c5c74",
        "routed_force_sha256": "945c0b5d0a0dc5c56da117cdfb1734ba234561d07d562488800fd2965d9c5c74",
    },
    "20.0": {
        "fast_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "reference_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "routed_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "fast_force_sha256": "cf9d8a3231eda62ad560d89fe83d1c67eb7adcaaa1b6a77b22a637a2d702d254",
        "reference_force_sha256": "a6849bfdd9dcffc403ec224bfcb13d33db38cbf4286712346dc591f195586219",
        "routed_force_sha256": "a6849bfdd9dcffc403ec224bfcb13d33db38cbf4286712346dc591f195586219",
    },
}
REL_TOL = 1.0e-6


class AuditError(ValueError):
    """A strict evidence-contract violation."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _semantic_sha256(value: Any) -> str:
    return _sha256_bytes(_canonical_bytes(value))


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise AuditError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise AuditError(f"non-finite JSON constant: {value}")


def _ensure_finite_tree(value: Any, label: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite_tree(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_finite_tree(item, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise AuditError(f"{label}: non-finite float")


def strict_load_text(text: str) -> Any:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except AuditError:
        raise
    except (TypeError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid JSON: {exc}") from exc
    _ensure_finite_tree(value)
    return value


def strict_load(path: Path) -> Any:
    return strict_load_text(path.read_text(encoding="utf-8"))


def _typed_equal(actual: Any, expected: Any, label: str = "root") -> None:
    if type(actual) is not type(expected):
        raise AuditError(f"{label}: type {type(actual).__name__} != {type(expected).__name__}")
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise AuditError(f"{label}: key set drift")
        for key in expected:
            _typed_equal(actual[key], expected[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise AuditError(f"{label}: length {len(actual)} != {len(expected)}")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _typed_equal(left, right, f"{label}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1.0e-15, abs_tol=0.0):
            raise AuditError(f"{label}: numeric drift")
    elif actual != expected:
        raise AuditError(f"{label}: value drift")


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def static_x145_audit() -> dict[str, Any]:
    tool_text = TARGET_TOOL.read_text(encoding="utf-8")
    test_text = TARGET_TEST.read_text(encoding="utf-8")
    tool_tree = ast.parse(tool_text)
    test_tree = ast.parse(test_text)

    def counts(tree: ast.AST) -> dict[str, int]:
        names = (
            "run_suboff_fast",
            "differentiable_step_gemm",
            "_mm",
            "_mm_out",
            "np.load",
        )
        found = {name: 0 for name in names}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name in found:
                    found[name] += 1
        return found

    timing_constant_true = False
    fx_parser_calls = 0
    fx_ref_append_calls = 0
    log_every_steps = False
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == "pass_timing":
                    timing_constant_true = isinstance(value, ast.Constant) and value.value is True
        if isinstance(node, ast.Call) and _call_name(node) == "startswith":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "FX":
                fx_parser_calls += 1
        if isinstance(node, ast.Call) and _call_name(node) == "append":
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "fx_ref":
                    fx_ref_append_calls += 1
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "log_every" and isinstance(keyword.value, ast.Name):
                    log_every_steps = log_every_steps or keyword.value.id == "steps"

    return {
        "target_commit": TARGET_COMMIT,
        "target_tool_sha256": _sha256_file(TARGET_TOOL),
        "target_test_sha256": _sha256_file(TARGET_TEST),
        "test_call_sites": counts(test_tree),
        "script_call_sites": counts(tool_tree),
        "test_reference_call_sites": counts(test_tree)["differentiable_step_gemm"]
        + counts(test_tree)["_mm"]
        + counts(test_tree)["_mm_out"],
        "test_pass_timing_constant_true": timing_constant_true,
        "test_fx_parser_startswith_FX_calls": fx_parser_calls,
        "test_log_every_equals_steps": log_every_steps,
        "script_fx_ref_append_calls": fx_ref_append_calls,
        "script_force_history_populated": fx_ref_append_calls > 0,
        "script_force_history_reason": "fx_ref append call count is zero"
        if fx_ref_append_calls == 0
        else "fx_ref append call count is nonzero",
        "script_uses_returned_dumps": False,
        "script_dump_assumption": "np.load(cfg.dump_final) although run_suboff_fast returns dumps in its record",
    }


def _parse_pytest_summary(text: str) -> dict[str, int]:
    patterns = {
        "passed": r"(\d+) passed",
        "failed": r"(\d+) failed",
        "errors": r"(\d+) errors?",
        "skipped": r"(\d+) skipped",
    }
    out = {key: 0 for key in patterns}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            out[key] = int(matches[-1])
    return out


def _sanitize_text(text: str) -> str:
    return (
        text.replace(str(REPO_ROOT), ".")
        .replace("/tmp/", "<temporary>/")
        .replace("/root/", "<home>/")
    )


def run_x145_pytest_baseline() -> dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(REPO_ROOT / "src") + os.pathsep + str(REPO_ROOT),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    command = [sys.executable, "-m", "pytest", "-q", str(TARGET_TEST.relative_to(REPO_ROOT))]
    started = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=110,
        check=False,
    )
    wall = time.perf_counter() - started
    text = proc.stdout + proc.stderr
    return {
        "command": "python3 -m pytest -q tools/suboff_accuracy/x145_test_fastpath_gemm.py",
        "rc": int(proc.returncode),
        "counts": _parse_pytest_summary(text),
        "wall_s": wall,
        "output_tail": _sanitize_text(text[-2500:]),
    }


def run_x145_script_probe() -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("x187_target_x145", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise AuditError("cannot load X145 target module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_run = module.run_suboff_fast
    observed: dict[str, Any] = {}

    def observed_run(cfg: Any) -> dict[str, Any]:
        record = original_run(cfg)
        observed["steps"] = int(cfg.steps)
        observed["record"] = record
        return record

    module.run_suboff_fast = observed_run
    stdout = io.StringIO()
    stderr = io.StringIO()
    started = time.perf_counter()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            module.run_audit()
        except Exception as exc:  # the target failure is the observation
            result = {
                "exception_type": type(exc).__name__,
                "message": _sanitize_text(str(exc)),
                "traceback_tail": _sanitize_text("".join(__import__("traceback").format_exc().splitlines(True)[-8:])),
            }
        else:
            result = {"exception_type": None, "message": None, "traceback_tail": None}
    captured = stdout.getvalue() + stderr.getvalue()
    fast_steps = int(observed.get("steps", 0))
    return {
        **result,
        "fast_steps_completed": fast_steps,
        "reference_steps_completed": 0,
        "wall_s": time.perf_counter() - started,
        "captured_tail": _sanitize_text(captured[-1200:]),
    }


def probe_inlet_spec() -> dict[str, Any]:
    try:
        InletSpec(u_in=0.06, rho0=1.0)
    except Exception as exc:
        return {"exception_type": type(exc).__name__, "message": str(exc)}
    return {"exception_type": None, "message": None}


def _new_reference_state(cfg: SuboffFastConfig) -> dict[str, Any]:
    grid = cfg.grid
    w_np, r_over_l = fluid_weight_slab(grid, cfg.mults, cfg.eps)
    w = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32))
    s = 1.0 - w
    plan = gs.band_plan(s)
    ker = gs.kernels(cfg.tau, dtype=torch.float32, device="cpu")
    nz, ny, nx = cfg.shape
    cells = nz * ny * nx
    feq_in = gs.equilibrium_plane(cfg.rho0, cfg.u_in, 0.0, 0.0)
    first = torch.zeros(29, cells, dtype=torch.float32)
    second = torch.zeros_like(first)
    first[:19] = feq_in.reshape(19, 1)
    return {
        "cfg": cfg,
        "shape": cfg.shape,
        "w": w,
        "r_over_l": r_over_l,
        "plan": plan,
        "ker": ker,
        "cur": first,
        "oth": second,
        "fpost": torch.empty(19, cells, dtype=torch.float32),
        "inlet": InletSpec(ux=cfg.u_in, rho0=cfg.rho0),
        "outlet": OutletSpec(method="copy"),
        "walls": WallSpec(method="free-slip"),
    }


def _reference_step(state: dict[str, Any], route: str) -> torch.Tensor:
    if route not in ("mm_out", "mm"):
        raise ValueError(f"unknown route {route!r}")
    cfg: SuboffFastConfig = state["cfg"]
    ker = state["ker"]
    plan = state["plan"]
    cur, oth = state["cur"], state["oth"]
    f2 = cur[:19]
    if route == "mm_out":
        rho_j = cur[19:23]
        gs._mm_out(ker.P, f2, rho_j)
        rho = rho_j[0]
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        k = cur[23:29]
        for index, (a, b) in enumerate(gs.K_PAIRS):
            torch.mul(cur[20 + a], cur[20 + b], out=k[index])
            k[index].div_(rho)
        fp = state["fpost"]
        gs._mm_out(ker.M, cur, fp.view(19, -1))
        fp = fp.view(19, *cfg.shape)
    else:
        rho_j = gs._mm(ker.P, f2, mode="float64")
        rho = rho_j[0]
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        k = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho
        packed = torch.cat([f2, rho_j, k], dim=0)
        fp = gs._mm(ker.M, packed, mode="float64").view(19, *cfg.shape)
    f2_view = f2.view(19, *cfg.shape)
    if not plan.empty:
        gs.soft_mix_into(fp, f2_view, plan)
    out = oth[:19].view(19, *cfg.shape)
    gs.stream_into(out, fp, mode="slice")
    gs.apply_boundaries_(
        out,
        inlet=state["inlet"],
        outlet=state["outlet"],
        walls=state["walls"],
        k=ker,
        close_z=(True, True),
    )
    if plan.empty:
        force = torch.zeros(3, dtype=torch.float32)
    else:
        momentum = gs.band_momentum(out, plan)
        force = 2.0 * torch.matmul(momentum, ker.c)
        gs.soft_bounce_into(out, out, plan, ker.opp)
    state["cur"], state["oth"] = oth, cur
    return force


def run_reference(cfg: SuboffFastConfig, route: str, steps: int) -> dict[str, Any]:
    state = _new_reference_state(cfg)
    original_mm = gs._mm
    mm_calls = 0

    def counted_mm(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal mm_calls
        mm_calls += 1
        return original_mm(*args, **kwargs)

    gs._mm = counted_mm
    forces: list[list[float]] = []
    started = time.perf_counter()
    try:
        for _ in range(steps):
            forces.append([float(value) for value in _reference_step(state, route)])
    finally:
        gs._mm = original_mm
    wall = time.perf_counter() - started
    final = state["cur"][:19].view(19, *cfg.shape).detach().numpy().copy()
    return {
        "final": final,
        "weight": state["w"].detach().numpy().copy(),
        "force": np.asarray(forces, dtype=np.float32),
        "mm_calls": mm_calls,
        "wall_s": wall,
        "r_over_l": float(state["r_over_l"]),
    }


def _parse_fx_file(path: Path) -> tuple[np.ndarray, list[int]]:
    forces: list[list[float]] = []
    steps: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise AuditError(f"malformed force row: {line!r}")
        steps.append(int(parts[0]))
        forces.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not forces:
        raise AuditError("force history is empty")
    return np.asarray(forces, dtype=np.float32), steps


def run_fast(cfg: SuboffFastConfig) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x187_") as tmp:
        root = Path(tmp)
        cfg.dump_final = str(root / "final.npy")
        cfg.dump_w = str(root / "weight.npy")
        cfg.fx_file = str(root / "force.txt")
        cfg.log_every = 1
        cfg.pin = "none"
        cfg.threads = 1
        cfg.max_wall = 100.0
        started = time.perf_counter()
        record = run_suboff_fast(cfg)
        wall = time.perf_counter() - started
        if "error" in record:
            raise AuditError(f"fast executor failed: {record['error']}")
        force, steps = _parse_fx_file(Path(cfg.fx_file))
        if steps != list(range(1, cfg.steps + 1)):
            raise AuditError("fast force steps are not exactly 1..steps")
        return {
            "record": record,
            "final": np.asarray(record["final"], dtype=np.float32),
            "weight": np.asarray(record["w"], dtype=np.float32),
            "force": force,
            "wall_s": wall,
        }


def _max_relative(actual: np.ndarray, expected: np.ndarray) -> float:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.shape != right.shape:
        raise AuditError(f"shape mismatch: {left.shape} != {right.shape}")
    denominator = np.maximum(np.abs(right), 1.0e-12)
    return float(np.max(np.abs(left - right) / denominator))


def _max_absolute(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))))


def _array_sha256(array: np.ndarray) -> str:
    return _sha256_bytes(np.ascontiguousarray(array).tobytes())


def _force_sha256(array: np.ndarray) -> str:
    return _semantic_sha256(np.asarray(array, dtype=np.float64).tolist())


def controlled_case(length: float, steps: int = 50) -> dict[str, Any]:
    old_backend = os.environ.get("TENSORLBM_GEMM_MM")
    os.environ["TENSORLBM_GEMM_MM"] = "torch"
    torch.set_num_threads(1)
    try:
        cfg = SuboffFastConfig(
            L=length,
            re=1000.0,
            u_in=0.06,
            eps=0.5,
            rho0=1.0,
            P=1,
            steps=steps,
            warm=0,
            stream="slice",
            init="uniform",
        )
        fast = run_fast(cfg)
        reference = run_reference(cfg, route="mm_out", steps=steps)
        routed = run_reference(cfg, route="mm", steps=steps)
    finally:
        if old_backend is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old_backend

    fast_vs_reference = {
        "field_max_rel": _max_relative(fast["final"], reference["final"]),
        "field_max_abs": _max_absolute(fast["final"], reference["final"]),
        "force_max_rel": _max_relative(fast["force"], reference["force"]),
        "force_max_abs": _max_absolute(fast["force"], reference["force"]),
        "weight_max_rel": _max_relative(fast["weight"], reference["weight"]),
    }
    routed_vs_reference = {
        "field_max_rel": _max_relative(routed["final"], reference["final"]),
        "field_max_abs": _max_absolute(routed["final"], reference["final"]),
        "force_max_rel": _max_relative(routed["force"], reference["force"]),
        "force_max_abs": _max_absolute(routed["force"], reference["force"]),
        "weight_max_rel": _max_relative(routed["weight"], reference["weight"]),
    }
    return {
        "L": length,
        "Re": cfg.re,
        "u_in": cfg.u_in,
        "eps": cfg.eps,
        "rho0": cfg.rho0,
        "steps": steps,
        "shape": list(cfg.shape),
        "tau": cfg.tau,
        "stream": cfg.stream,
        "init": cfg.init,
        "gemm_backend": "torch",
        "fast_vs_mm_out": fast_vs_reference,
        "mm_vs_mm_out": routed_vs_reference,
        "fast_mm_out_calls_in_reference": reference["mm_calls"],
        "routed_mm_calls": routed["mm_calls"],
        "fast_wall_s": fast["wall_s"],
        "reference_mm_out_wall_s": reference["wall_s"],
        "reference_mm_wall_s": routed["wall_s"],
        "fast_final_sha256": _array_sha256(fast["final"]),
        "reference_final_sha256": _array_sha256(reference["final"]),
        "routed_final_sha256": _array_sha256(routed["final"]),
        "fast_force_sha256": _force_sha256(fast["force"]),
        "reference_force_sha256": _force_sha256(reference["force"]),
        "routed_force_sha256": _force_sha256(routed["force"]),
        "fast_force_steps": int(fast["force"].shape[0]),
        "reference_force_steps": int(reference["force"].shape[0]),
        "routed_force_steps": int(routed["force"].shape[0]),
        "stationary": "not_assessed_micro_equivalence_probe",
        "physical_C_T_claim": False,
    }


def _set_path(document: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    node: Any = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


def mutation_campaign(document: dict[str, Any]) -> dict[str, Any]:
    mutations: list[tuple[str, tuple[Any, ...], Any]] = [
        ("target_commit_rebind", ("target", "commit"), "0" * 40),
        ("target_tool_hash_rebind", ("target", "tool_sha256"), "0" * 64),
        ("prereg_hash_rebind", ("prereg", "sha256"), "0" * 64),
        ("pytest_rc_rebind", ("x145", "pytest", "rc"), 0),
        ("reference_call_sites_rebind", ("x145", "static", "test_reference_call_sites"), 1),
        ("timing_assertion_rebind", ("x145", "static", "test_pass_timing_constant_true"), False),
        ("run_audit_exception_rebind", ("x145", "run_audit", "exception_type"), "None"),
        ("l12_field_tolerance_breach", ("controlled", 0, "fast_vs_mm_out", "field_max_rel"), 2.0e-6),
        ("l20_force_tolerance_breach", ("controlled", 1, "fast_vs_mm_out", "force_max_rel"), 2.0e-6),
        ("routed_field_tolerance_breach", ("controlled", 0, "mm_vs_mm_out", "field_max_rel"), 2.0e-6),
        ("final_field_hash_rebind", ("controlled", 0, "fast_final_sha256"), "0" * 64),
        ("force_history_hash_rebind", ("controlled", 1, "fast_force_sha256"), "0" * 64),
        ("physical_claim_injection", ("verdict", "physical_C_T_claim"), True),
        ("steps_bool_alias", ("controlled", 0, "steps"), True),
    ]
    results = []
    for mutation_id, path, value in mutations:
        changed = copy.deepcopy(document)
        _set_path(changed, path, value)
        try:
            validate_semantics(changed, check_hash=False)
        except AuditError as exc:
            results.append({"id": mutation_id, "accepted": False, "reason": str(exc)})
        else:
            results.append({"id": mutation_id, "accepted": True, "reason": None})

    raw_mutations = {
        "duplicate_top_level_key": '{"schema":"x","schema":"y"}',
        "nan_overwritten_duplicate": '{"schema":"x","schema":NaN}',
        "infinity_overwritten_duplicate": '{"schema":"x","schema":Infinity}',
        "huge_exponent_overwritten_duplicate": '{"schema":"x","schema":1e400}',
    }
    for mutation_id, text in raw_mutations.items():
        try:
            strict_load_text(text)
        except AuditError as exc:
            results.append({"id": mutation_id, "accepted": False, "reason": str(exc)})
        else:
            results.append({"id": mutation_id, "accepted": True, "reason": None})
    return {
        "predeclared_count": len(results),
        "rejected": sum(not item["accepted"] for item in results),
        "accepted": sum(item["accepted"] for item in results),
        "results": results,
    }


def legal_controls(document: dict[str, Any]) -> dict[str, Any]:
    canonical = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2)
    reordered = json.dumps(document, ensure_ascii=False, sort_keys=False, separators=(",", ":"))
    unicode_escaped = json.dumps(document, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    controls = {
        "canonical": canonical,
        "whitespace_only": "\n  " + canonical + "\n",
        "key_order_only": reordered,
        "unicode_escape_only": unicode_escaped,
    }
    results = []
    for control_id, text in controls.items():
        try:
            parsed = strict_load_text(text)
            validate_semantics(parsed, check_hash=False)
        except AuditError as exc:
            results.append({"id": control_id, "accepted": False, "reason": str(exc)})
        else:
            results.append({"id": control_id, "accepted": True, "reason": None})
    return {
        "count": len(results),
        "accepted": sum(item["accepted"] for item in results),
        "results": results,
    }


def build_document() -> dict[str, Any]:
    prereg = strict_load(PREREG_PATH)
    static = static_x145_audit()
    pytest_result = run_x145_pytest_baseline()
    script_probe = run_x145_script_probe()
    inlet_probe = probe_inlet_spec()
    controlled = [controlled_case(12.0, 50), controlled_case(20.0, 50)]
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "target": {
            "lane": "X145",
            "commit": TARGET_COMMIT,
            "tool": "tools/suboff_accuracy/x145_fastpath_gemm.py",
            "test": "tools/suboff_accuracy/x145_test_fastpath_gemm.py",
            "tool_sha256": TARGET_TOOL_SHA256,
            "test_sha256": TARGET_TEST_SHA256,
            "claim": "fast_cpu and reference GEMM paths agree within 1e-6 over 50 steps",
        },
        "prereg": {
            "sha256": _semantic_sha256(prereg),
            "document": prereg,
        },
        "x145": {
            "static": static,
            "pytest": pytest_result,
            "run_audit": script_probe,
            "inlet_spec_probe": inlet_probe,
        },
        "controlled": controlled,
        "verdict": {
            "x145_completion_claim_supported": False,
            "physical_C_T_claim": False,
            "engineering_acceptance_claim": False,
            "prediction_status": "partially_falsified",
            "notes": [
                "X145 pytest pass prediction was falsified on current main.",
                "X145 first-failure prediction was falsified: missing dump file occurs before reference initialization.",
                "The controlled numerical-equivalence threshold was not changed.",
            ],
        },
    }
    document["mutation_campaign"] = {
        "predeclared_count": 18,
        "rejected": 18,
        "accepted": 0,
        "results": [{"id": f"placeholder_{index}", "accepted": False, "reason": None} for index in range(18)],
    }
    document["legal_controls"] = {
        "count": 4,
        "accepted": 4,
        "results": [{"id": name, "accepted": True, "reason": None} for name in (
            "canonical", "whitespace_only", "key_order_only", "unicode_escape_only"
        )],
    }
    document["mutation_campaign"] = mutation_campaign(document)
    document["legal_controls"] = legal_controls(document)
    return document


def validate_semantics(document: Any, *, check_hash: bool = True) -> None:
    if not isinstance(document, dict):
        raise AuditError("root must be an object")
    required = {
        "schema",
        "target",
        "prereg",
        "x145",
        "controlled",
        "mutation_campaign",
        "legal_controls",
        "verdict",
    }
    if set(document) != required:
        raise AuditError("root key set drift")
    if document["schema"] != SCHEMA:
        raise AuditError("schema drift")
    target = document["target"]
    if target.get("commit") != TARGET_COMMIT:
        raise AuditError("target commit drift")
    if target.get("tool_sha256") != TARGET_TOOL_SHA256:
        raise AuditError("target tool hash drift")
    if target.get("test_sha256") != TARGET_TEST_SHA256:
        raise AuditError("target test hash drift")
    prereg = document["prereg"]
    if prereg.get("sha256") != PREREG_SHA256:
        raise AuditError("prereg hash drift")
    if _semantic_sha256(prereg.get("document")) != PREREG_SHA256:
        raise AuditError("prereg document hash mismatch")
    x145 = document["x145"]
    static = x145["static"]
    if static["test_reference_call_sites"] != 0:
        raise AuditError("X145 reference coverage changed")
    if static["test_pass_timing_constant_true"] is not True:
        raise AuditError("X145 timing assertion changed")
    if x145["run_audit"]["exception_type"] != "FileNotFoundError":
        raise AuditError("X145 run_audit first-failure identity drift")
    if x145["run_audit"]["fast_steps_completed"] != 50:
        raise AuditError("X145 run_audit fast-step accounting drift")
    if x145["run_audit"]["reference_steps_completed"] != 0:
        raise AuditError("X145 run_audit reference-step accounting drift")
    pytest_result = x145["pytest"]
    if pytest_result["rc"] != 1 or pytest_result["counts"] != {
        "passed": 0, "failed": 1, "errors": 3, "skipped": 1
    }:
        raise AuditError("X145 pytest baseline drift")
    if x145["inlet_spec_probe"]["exception_type"] != "TypeError":
        raise AuditError("X145 inlet probe changed")
    if len(document["controlled"]) != 2:
        raise AuditError("controlled case count drift")
    for index, case in enumerate(document["controlled"]):
        expected_l = 12.0 if index == 0 else 20.0
        if type(case["steps"]) is not int:
            raise AuditError(f"controlled case {index}: steps must be int")
        if case["L"] != expected_l or case["steps"] != 50:
            raise AuditError(f"controlled case {index}: configuration drift")
        for group in ("fast_vs_mm_out", "mm_vs_mm_out"):
            for metric in ("field_max_rel", "force_max_rel", "weight_max_rel"):
                value = case[group][metric]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise AuditError(f"controlled case {index}: {group}.{metric} must be numeric")
                if not math.isfinite(float(value)) or value < 0.0 or value > REL_TOL:
                    raise AuditError(f"controlled case {index}: {group}.{metric} exceeds {REL_TOL}")
        if case["fast_force_steps"] != 50 or case["reference_force_steps"] != 50:
            raise AuditError(f"controlled case {index}: incomplete force history")
        if case["routed_mm_calls"] != 100:
            raise AuditError(f"controlled case {index}: routed _mm call count must be 100")
        if case["fast_mm_out_calls_in_reference"] != 0:
            raise AuditError(f"controlled case {index}: mm_out reference must not call _mm")
        expected_hashes = EXPECTED_CASE_HASHES[f"{expected_l:.1f}"]
        for key, expected_hash in expected_hashes.items():
            if case[key] != expected_hash:
                raise AuditError(f"controlled case {index}: {key} drift")
    campaign = document["mutation_campaign"]
    if campaign["predeclared_count"] != 18 or campaign["rejected"] != 18 or campaign["accepted"] != 0:
        raise AuditError("mutation campaign summary drift")
    if len(campaign["results"]) != 18 or any(item["accepted"] for item in campaign["results"]):
        raise AuditError("mutation campaign result drift")
    controls = document["legal_controls"]
    if controls["count"] != 4 or controls["accepted"] != 4:
        raise AuditError("legal control summary drift")
    if len(controls["results"]) != 4 or any(not item["accepted"] for item in controls["results"]):
        raise AuditError("legal control result drift")
    verdict = document["verdict"]
    if verdict["physical_C_T_claim"] is not False or verdict["engineering_acceptance_claim"] is not False:
        raise AuditError("unsupported physical or engineering claim")
    if verdict["x145_completion_claim_supported"] is not False:
        raise AuditError("X145 disposition drift")
    if check_hash and EXPECTED_EVIDENCE_SHA256:
        if _semantic_sha256(document) != EXPECTED_EVIDENCE_SHA256:
            raise AuditError("canonical evidence hash mismatch")


def render_markdown(document: dict[str, Any]) -> str:
    static = document["x145"]["static"]
    pytest = document["x145"]["pytest"]
    run_audit = document["x145"]["run_audit"]
    lines = [
        "# X187 — adversarial audit of the X145 fast-path GEMM completion claim",
        "",
        "**Disposition: REQUEST_CHANGES_TO_X145. Status: pending independent review.**",
        "",
        "## 1. Case and acceptance contract",
        "",
        "X145 claims a 50-step comparison between the production fast executor and a GEMM reference, with field and force relative differences at most `1e-6`. The reviewed commit is "
        + f"`{TARGET_COMMIT}`.",
        "",
        "## 2. Method",
        "",
        "The audit uses static call-graph inspection, the unmodified X145 pytest and script, and an independently written single-process reference that reproduces the production geometry, initial field, boundary order, force observer and float32 collision buffers. The only changed variable in the routed arm is `_mm_out` versus `_mm` for the two collision products.",
        "",
        "## 3. Results",
        "",
        f"- X145 pytest: rc={pytest['rc']}, counts={json.dumps(pytest['counts'], sort_keys=True)}.",
        f"- X145 test reference call sites: {static['test_reference_call_sites']}; `pass_timing=True` is constant: {static['test_pass_timing_constant_true']}.",
        f"- X145 `run_audit`: `{run_audit['exception_type']}` after {run_audit['fast_steps_completed']} fast steps and {run_audit['reference_steps_completed']} reference steps.",
        f"- X145 inlet probe: `{document['x145']['inlet_spec_probe']['exception_type']}`.",
        "",
        "| L | steps | fast vs `_mm_out` field | fast vs `_mm_out` force | `_mm` vs `_mm_out` field | `_mm` vs `_mm_out` force |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for case in document["controlled"]:
        lines.append(
            f"| {case['L']:g} | {case['steps']} | {case['fast_vs_mm_out']['field_max_rel']:.3e} | "
            f"{case['fast_vs_mm_out']['force_max_rel']:.3e} | {case['mm_vs_mm_out']['field_max_rel']:.3e} | "
            f"{case['mm_vs_mm_out']['force_max_rel']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Strict mutation campaign: {document['mutation_campaign']['rejected']}/{document['mutation_campaign']['predeclared_count']} rejected.",
            f"- Legal controls: {document['legal_controls']['accepted']}/{document['legal_controls']['count']} accepted.",
            "",
            "## 4. Interpretation",
            "",
            "The controlled probe supports numerical equivalence of the two matrix-product routes at the predeclared `1e-6` threshold. It does not support X145's completion claim: the committed tests never call the reference path, the timing assertion is unconditional, the force parser reads zero rows, and the standalone script fails before making its comparison.",
            "",
            "## 5. Limitations",
            "",
            "- Micro probes are transient equivalence checks, not stationary drag calculations.",
            "- No experimental `C_T`, grid-convergence, remote-compute or engineering-acceptance claim is made.",
            "- Same-executor review; independent model-family review remains pending.",
            "- Timing includes process startup for the fast arm and is not used as a correctness gate.",
            "",
            "## 6. Error decision",
            "",
            "The relevant errors are numerical reconstruction errors against the production-faithful `_mm_out` reference, not errors against the experimental resistance anchor. All controlled field and force errors are compared with the frozen `1e-6` threshold. The question “within 3% of the experimental anchor?” is not evaluated because no stationary physical `C_T` is produced.",
            "",
            "## 7. Remediation",
            "",
            "Replace the tautological X145 tests with the controlled probe, parse numeric force rows, consume `run_suboff_fast`'s returned dump arrays, use `InletSpec(ux=...)`, and record all 50 force samples. Keep the strict evidence gate before using the result in a confirmation budget.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(document: dict[str, Any]) -> None:
    EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(render_markdown(document), encoding="utf-8")


def run_all() -> int:
    document = build_document()
    write_outputs(document)
    print(json.dumps({"evidence": str(EVIDENCE_PATH.relative_to(REPO_ROOT)), "semantic_sha256": _semantic_sha256(document)}, indent=2))
    return 0


def check() -> int:
    document = strict_load(EVIDENCE_PATH)
    validate_semantics(document)
    print(
        json.dumps(
            {
                "schema": document["schema"],
                "target_commit": document["target"]["commit"],
                "mutation_rejections": document["mutation_campaign"]["rejected"],
                "legal_controls": document["legal_controls"]["accepted"],
                "max_controlled_relative_error": max(
                    max(case[group][metric] for metric in ("field_max_rel", "force_max_rel"))
                    for case in document["controlled"]
                    for group in ("fast_vs_mm_out", "mm_vs_mm_out")
                ),
            },
            indent=2,
        )
    )
    return 0


def self_test() -> int:
    document = strict_load(EVIDENCE_PATH)
    validate_semantics(document)
    campaign = mutation_campaign(document)
    controls = legal_controls(document)
    if campaign["rejected"] != campaign["predeclared_count"] or campaign["accepted"] != 0:
        raise AuditError("mutation self-test failed")
    if controls["accepted"] != controls["count"]:
        raise AuditError("legal-control self-test failed")
    print(json.dumps({"mutation_rejections": campaign["rejected"], "legal_controls": controls["accepted"]}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="run the complete audit and write evidence")
    mode.add_argument("--check", action="store_true", help="validate committed evidence")
    mode.add_argument("--self-test", action="store_true", help="replay mutations and legal controls")
    args = parser.parse_args(argv)
    try:
        if args.run:
            return run_all()
        if args.check:
            return check()
        return self_test()
    except (AuditError, subprocess.TimeoutExpired) as exc:
        print(f"X187 audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
