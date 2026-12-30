"""X205 adversarial audit of the X198 fast-path GEMM equivalence claim.

The target is an unmerged, read-only source snapshot.  This tool separates two
questions that the target conflates:

* do two collision matrix-product routes agree numerically on a production-
  faithful soft-geometry / boundary / force-observer chain?
* does the target's own test actually exercise that chain?

No physical drag coefficient is produced.  All solver runs are transient
micro-probes and are explicitly marked unstationary.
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
import traceback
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

TARGET_COMMIT = "de86feee2ebd5a177c480f875c618834db75183a"
TARGET_PATH = "tools/suboff_accuracy/x198_fastpath_gemm.py"
TARGET_SNAPSHOT_PATH = REPO_ROOT / "docs/suboff_accuracy/X205_x198_target_snapshot.json"
PREREG_PATH = REPO_ROOT / "docs/suboff_accuracy/X205_prereg.json"
TARGET_PYTEST_PATH = REPO_ROOT / "docs/suboff_accuracy/X205_target_pytest_replay.json"
EVIDENCE_PATH = REPO_ROOT / "docs/suboff_accuracy/X205_x198_fastpath_audit.json"
MARKDOWN_PATH = REPO_ROOT / "docs/suboff_accuracy/X205_x198_fastpath_audit.md"
SCHEMA = "tensorlbm.suboff_accuracy.x205.x198_fastpath_audit.v1"
REL_TOL = 1.0e-6
# Filled after the canonical evidence document is generated.
EXPECTED_EVIDENCE_SHA256 = "d62bb55c77d258e61a9312e837221dad0fc40e0914f65bfa0684f44584682544"
EXPECTED_CASE_HASHES = {
    "12.0": {
        "production_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "reference_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "routed_final_sha256": "a65b10f4615a1bf438541cfb95d3ede610e09f5cf04aef43836ab2f72cc93376",
        "production_weight_sha256": "0240d1956c6f727895bca72625b47218d19f38c0c74de1d02cb63f47f1b25cc3",
        "reference_weight_sha256": "0240d1956c6f727895bca72625b47218d19f38c0c74de1d02cb63f47f1b25cc3",
        "production_force_sha256": "759bcf4338e04ca7875a3bb3f0fa8d937edfcb9dc5304d46eb4123cf825a153c",
        "reference_force_sha256": "945c0b5d0a0dc5c56da117cdfb1734ba234561d07d562488800fd2965d9c5c74",
        "routed_force_sha256": "945c0b5d0a0dc5c56da117cdfb1734ba234561d07d562488800fd2965d9c5c74",
    },
    "20.0": {
        "production_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "reference_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "routed_final_sha256": "65069c943650afe9bff8b15d63feb00d61648115867f4d15ee7dc389992d411d",
        "production_weight_sha256": "49d930e04baa85a68e9f610d851e53127e888e3af99c4a1ac586b222d4bb666b",
        "reference_weight_sha256": "49d930e04baa85a68e9f610d851e53127e888e3af99c4a1ac586b222d4bb666b",
        "production_force_sha256": "42c58b5300f0b0ad0bfe62fa7bf2a53dbcd94e51f400e8999d45ff33e1f18c19",
        "reference_force_sha256": "a6849bfdd9dcffc403ec224bfcb13d33db38cbf4286712346dc591f195586219",
        "routed_force_sha256": "a6849bfdd9dcffc403ec224bfcb13d33db38cbf4286712346dc591f195586219",
    },
}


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


def load_target_source() -> tuple[dict[str, Any], str]:
    snapshot = strict_load(TARGET_SNAPSHOT_PATH)
    if snapshot.get("schema") != "tensorlbm.suboff_accuracy.x205.target_snapshot.v1":
        raise AuditError("unexpected target snapshot schema")
    if snapshot.get("target_commit") != TARGET_COMMIT:
        raise AuditError("target commit drift")
    if snapshot.get("target_path") != TARGET_PATH:
        raise AuditError("target path drift")
    source = snapshot.get("source")
    if not isinstance(source, str):
        raise AuditError("target source must be text")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != snapshot.get("source_sha256"):
        raise AuditError("target source hash mismatch")
    return snapshot, source


def static_target_audit(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    names = (
        "_mm",
        "_mm_out",
        "run_suboff_fast",
        "fluid_weight_slab",
        "band_plan",
        "soft_mix_into",
        "soft_bounce_into",
        "band_momentum",
        "soft_force",
        "apply_boundaries_",
        "differentiable_step_gemm",
        "drag_coefficient",
        "torch.mm",
    )
    counts = {name: 0 for name in names}
    test_functions: list[str] = []
    timing_assertions: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name == "mm" and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    name = "torch.mm"
            if name in counts:
                counts[name] += 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            test_functions.append(node.name)
            for child in ast.walk(node):
                if isinstance(child, ast.Assert):
                    text = ast.unparse(child.test)
                    if "dt > 0" in text or "dt>0" in text:
                        timing_assertions.append({"test": node.name, "assertion": text})
    return {
        "direct_call_counts": counts,
        "test_functions": test_functions,
        "test_count": len(test_functions),
        "timing_assertion_tautological": bool(timing_assertions),
        "timing_assertions": timing_assertions,
        "timing_assertion_reason": "only checks elapsed time is positive; no fast/reference ratio or threshold",
        "uses_suboff_grid_only_for_shape": counts["fluid_weight_slab"] == 0,
        "force_history_populated": counts["band_momentum"] + counts["soft_force"] > 0,
        "production_executor_reached": counts["run_suboff_fast"] > 0,
    }


def _load_target_module(source: str):
    with tempfile.TemporaryDirectory(prefix="x205_target_") as tmp:
        path = Path(tmp) / "x198_fastpath_gemm.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("x205_target_x198", path)
        if spec is None or spec.loader is None:
            raise AuditError("cannot load target module")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


@contextlib.contextmanager
def _patched_counters():
    names = (
        "_mm",
        "_mm_out",
        "band_plan",
        "soft_mix_into",
        "soft_bounce_into",
        "band_momentum",
        "apply_boundaries_",
        "differentiable_step_gemm",
    )
    counts = {name: 0 for name in names}
    originals = {name: getattr(gs, name) for name in names}

    def make_wrapper(name, original):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        return wrapper

    try:
        for name, original in originals.items():
            setattr(gs, name, make_wrapper(name, original))
        yield counts
    finally:
        for name, original in originals.items():
            setattr(gs, name, original)


def dynamic_target_probe(source: str, steps: int = 3) -> dict[str, Any]:
    if type(steps) is not int or steps <= 0:
        raise AuditError("steps must be a positive integer")
    torch.set_num_threads(1)
    module = _load_target_module(source)
    with _patched_counters() as counts:
        result = module.micro_benchmark(L=12.0, steps=steps)
    return {
        "L": 12.0,
        "steps": steps,
        "target_result": result,
        "runtime_call_counts": counts,
        "target_warmup_steps": 5,
        "expected_canonical_mm_calls": 2 * (steps + 5),
        "interpretation": "canonical collide_gemm reaches _mm indirectly; the target fast-path arm calls torch.mm directly",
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


def _sanitize_text(text: str, temporary: str | None = None) -> str:
    if temporary:
        text = text.replace(temporary, "<temporary>")
    return (
        text.replace(str(REPO_ROOT), ".")
        .replace("/tmp/", "<temporary>/")
        .replace("/root/", "<home>/")
    )


def run_target_pytest_replay(source: str) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SRC),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    with tempfile.TemporaryDirectory(prefix="x205_pytest_") as tmp:
        path = Path(tmp) / "x198_fastpath_gemm.py"
        path.write_text(source, encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-c",
            "/dev/null",
            "--rootdir",
            tmp,
            str(path),
        ]
        started = time.perf_counter()
        proc = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=118,
            check=False,
        )
        wall = time.perf_counter() - started
        text = _sanitize_text(proc.stdout + proc.stderr, tmp)
        display = "python3 -m pytest -q -c /dev/null --rootdir=<temporary> <temporary>/x198_fastpath_gemm.py"
    return {
        "command": display,
        "rc": int(proc.returncode),
        "counts": _parse_pytest_summary(text),
        "wall_s": wall,
        "output_tail": text[-3000:],
        "target_source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "note": "Full target pytest replay; -c /dev/null avoids the repository testpaths restriction for an external temporary module.",
    }


def load_target_pytest_replay(source_sha256: str) -> dict[str, Any]:
    replay = strict_load(TARGET_PYTEST_PATH)
    if replay.get("target_source_sha256") != source_sha256:
        raise AuditError("target pytest replay source hash drift")
    return replay


def _new_reference_state(cfg: SuboffFastConfig) -> dict[str, Any]:
    w_np, r_over_l = fluid_weight_slab(cfg.grid, cfg.mults, cfg.eps)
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
        raise AuditError(f"unknown route {route!r}")
    cfg: SuboffFastConfig = state["cfg"]
    ker = state["ker"]
    plan = state["plan"]
    cur, oth = state["cur"], state["oth"]
    f2 = cur[:19]
    rho_j = cur[19:23]
    k = cur[23:29]
    if route == "mm_out":
        gs._mm_out(ker.P, f2, rho_j)
    else:
        rho_j.copy_(gs._mm(ker.P, f2))
    rho = rho_j[0]
    for index, (a, b) in enumerate(gs.K_PAIRS):
        torch.mul(rho_j[1 + a], rho_j[1 + b], out=k[index])
        k[index].div_(rho)
    fpost = state["fpost"]
    if route == "mm_out":
        gs._mm_out(ker.M, cur, fpost.view(19, -1))
    else:
        fpost.view(19, -1).copy_(gs._mm(ker.M, cur))
    fp = fpost.view(19, *cfg.shape)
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

    def counted_mm(*args, **kwargs):
        nonlocal mm_calls
        mm_calls += 1
        return original_mm(*args, **kwargs)

    forces: list[list[float]] = []
    gs._mm = counted_mm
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
        "force": np.asarray(forces, dtype=np.float64),
        "mm_calls": mm_calls,
        "wall_s": wall,
        "r_over_l": float(state["r_over_l"]),
        "band_cells": int(state["plan"].s_bb.numel()) if not state["plan"].empty else 0,
    }


def _parse_force_file(path: Path, steps: int) -> np.ndarray:
    rows: list[list[float]] = []
    indices: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 4:
            raise AuditError(f"malformed force row: {line!r}")
        indices.append(int(parts[0]))
        rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if indices != list(range(1, steps + 1)):
        raise AuditError("force history does not contain exactly steps 1..N")
    return np.asarray(rows, dtype=np.float64)



@contextlib.contextmanager
def _redirect_process_fds():
    """Suppress spawned-worker stdout/stderr while preserving Python-level capture."""
    saved = [os.dup(1), os.dup(2)]
    sink = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(sink, 1)
        os.dup2(sink, 2)
        yield
    finally:
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        os.close(sink)

def run_production(cfg: SuboffFastConfig) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="x205_production_") as tmp:
        root = Path(tmp)
        cfg.fx_file = str(root / "force.txt")
        cfg.dump_final = str(root / "final.npy")
        cfg.dump_w = str(root / "weight.npy")
        cfg.log_every = 1
        cfg.max_wall = 100.0
        cfg.pin = "none"
        cfg.threads = 1
        stdout = io.StringIO()
        stderr = io.StringIO()
        started = time.perf_counter()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), _redirect_process_fds():
            record = run_suboff_fast(cfg)
        wall = time.perf_counter() - started
        if record.get("error"):
            raise AuditError(f"production executor failed: {record['error']}")
        force = _parse_force_file(Path(cfg.fx_file), cfg.steps)
        final = np.asarray(record["final"], dtype=np.float32)
        weight = np.asarray(record["w"], dtype=np.float32)
        return {
            "record": record,
            "final": final,
            "weight": weight,
            "force": force,
            "wall_s": wall,
            "r_over_l": float(record["r_over_l"]),
            "band_cells": int(record["bbox_cells"]),
            "captured_tail": _sanitize_text((stdout.getvalue() + stderr.getvalue())[-800:], tmp),
        }


def _max_relative(actual: np.ndarray, expected: np.ndarray) -> float:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.shape != right.shape:
        raise AuditError(f"shape mismatch: {left.shape} != {right.shape}")
    denominator = np.maximum(np.abs(right), 1.0e-12)
    return float(np.max(np.abs(left - right) / denominator))


def _max_absolute(actual: np.ndarray, expected: np.ndarray) -> float:
    left = np.asarray(actual, dtype=np.float64)
    right = np.asarray(expected, dtype=np.float64)
    if left.shape != right.shape:
        raise AuditError(f"shape mismatch: {left.shape} != {right.shape}")
    return float(np.max(np.abs(left - right)))


def _array_sha256(array: np.ndarray) -> str:
    return _sha256_bytes(np.ascontiguousarray(array).tobytes())


def _force_sha256(array: np.ndarray) -> str:
    return _semantic_sha256(np.asarray(array, dtype=np.float64).tolist())


def _comparison(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, float]:
    return {
        "field_max_rel": _max_relative(actual["final"], expected["final"]),
        "field_max_abs": _max_absolute(actual["final"], expected["final"]),
        "force_max_rel": _max_relative(actual["force"], expected["force"]),
        "force_max_abs": _max_absolute(actual["force"], expected["force"]),
        "weight_max_rel": _max_relative(actual["weight"], expected["weight"]),
    }


def controlled_case(length: float, steps: int = 50) -> dict[str, Any]:
    if type(steps) is not int or steps <= 0:
        raise AuditError("steps must be a positive integer")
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
        production = run_production(cfg)
        reference = run_reference(cfg, route="mm_out", steps=steps)
        routed = run_reference(cfg, route="mm", steps=steps)
    finally:
        if old_backend is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old_backend
    return {
        "L": float(length),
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
        "force_observer": "production band momentum post-stream/post-BC/pre-bounce-back",
        "ct_normalization": None,
        "stationary": False,
        "stationarity_reason": "micro equivalence probe: warmup=0, flow-through < 5, no CI95 assessment",
        "physical_C_T_claim": False,
        "band_cells": reference["band_cells"],
        "r_over_l": reference["r_over_l"],
        "production_vs_mm_out": _comparison(production, reference),
        "mm_vs_mm_out": _comparison(routed, reference),
        "production_mm_out_calls_in_reference": reference["mm_calls"],
        "routed_mm_calls": routed["mm_calls"],
        "production_wall_s": production["wall_s"],
        "reference_mm_out_wall_s": reference["wall_s"],
        "reference_mm_wall_s": routed["wall_s"],
        "production_final_sha256": _array_sha256(production["final"]),
        "reference_final_sha256": _array_sha256(reference["final"]),
        "routed_final_sha256": _array_sha256(routed["final"]),
        "production_weight_sha256": _array_sha256(production["weight"]),
        "reference_weight_sha256": _array_sha256(reference["weight"]),
        "production_force_sha256": _force_sha256(production["force"]),
        "reference_force_sha256": _force_sha256(reference["force"]),
        "routed_force_sha256": _force_sha256(routed["force"]),
        "production_force_steps": int(production["force"].shape[0]),
        "reference_force_steps": int(reference["force"].shape[0]),
        "routed_force_steps": int(routed["force"].shape[0]),
        "production_captured_tail": production["captured_tail"],
    }


def _set_path(document: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    node: Any = document
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


def _require_int(value: Any, label: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise AuditError(f"{label}: expected integer >= {minimum}")


def _require_float(value: Any, label: str, minimum: float = 0.0) -> None:
    if type(value) is not float or not math.isfinite(value) or value < minimum:
        raise AuditError(f"{label}: expected finite float >= {minimum}")


def validate_semantics(document: Any, *, check_hash: bool = True, check_campaigns: bool = True) -> None:
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise AuditError("unexpected evidence schema")
    required = {
        "schema",
        "target",
        "prereg",
        "scope",
        "static",
        "dynamic_target_probe",
        "target_pytest_replay",
        "controlled",
        "mutation_campaign",
        "legal_controls",
        "verdict",
        "resource_usage",
    }
    if set(document) != required:
        raise AuditError("top-level key set drift")
    target = document["target"]
    if target.get("commit") != TARGET_COMMIT or target.get("path") != TARGET_PATH:
        raise AuditError("target identity drift")
    snapshot, source = load_target_source()
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if target.get("source_sha256") != source_sha:
        raise AuditError("target source hash drift")
    if target.get("snapshot_sha256") != _sha256_file(TARGET_SNAPSHOT_PATH):
        raise AuditError("target snapshot file hash drift")
    prereg_hash = _sha256_file(PREREG_PATH)
    if document["prereg"].get("sha256") != prereg_hash:
        raise AuditError("prereg hash drift")
    static = document["static"]
    counts = static.get("direct_call_counts", {})
    for name in ("_mm", "_mm_out", "fluid_weight_slab", "band_plan", "soft_mix_into", "soft_bounce_into", "band_momentum", "apply_boundaries_", "run_suboff_fast"):
        if counts.get(name) != 0:
            raise AuditError(f"static coverage deficit not reproduced: {name}")
    if static.get("timing_assertion_tautological") is not True:
        raise AuditError("timing assertion must be identified as tautological")
    if static.get("force_history_populated") is not False:
        raise AuditError("target force-history coverage must be false")
    if static.get("production_executor_reached") is not False:
        raise AuditError("target production-executor coverage must be false")
    dynamic = document["dynamic_target_probe"]
    runtime = dynamic.get("runtime_call_counts", {})
    if runtime.get("_mm") != dynamic.get("expected_canonical_mm_calls"):
        raise AuditError("dynamic canonical _mm count mismatch")
    if dynamic.get("expected_canonical_mm_calls") != 2 * (dynamic.get("steps") + dynamic.get("target_warmup_steps")):
        raise AuditError("dynamic _mm count is not two per target step including warm-up")
    for name in ("_mm_out", "band_plan", "soft_mix_into", "soft_bounce_into", "band_momentum", "apply_boundaries_"):
        if runtime.get(name) != 0:
            raise AuditError(f"dynamic production semantic unexpectedly reached: {name}")
    replay = document["target_pytest_replay"]
    if replay.get("rc") != 0 or replay.get("counts") != {"passed": 6, "failed": 0, "errors": 0, "skipped": 0}:
        raise AuditError("target pytest replay does not show 6/6 passing")
    if replay.get("target_source_sha256") != source_sha:
        raise AuditError("target pytest replay source drift")
    cases = document["controlled"]
    if not isinstance(cases, list) or len(cases) != 2:
        raise AuditError("expected two controlled cases")
    if [case.get("L") for case in cases] != [12.0, 20.0]:
        raise AuditError("controlled L ladder drift")
    for case in cases:
        _require_int(case.get("steps"), "steps", 1)
        if case["steps"] != 50:
            raise AuditError("controlled case must use 50 steps")
        if case.get("stationary") is not False or case.get("physical_C_T_claim") is not False:
            raise AuditError("micro probe must not claim stationarity or physical C_T")
        if case.get("ct_normalization") is not None:
            raise AuditError("micro probe must not declare C_T normalization")
        for group in ("production_vs_mm_out", "mm_vs_mm_out"):
            metrics = case[group]
            for metric in ("field_max_rel", "force_max_rel", "weight_max_rel"):
                _require_float(metrics.get(metric), f"{group}.{metric}")
                if metrics[metric] > REL_TOL:
                    raise AuditError(f"{group}.{metric} exceeds {REL_TOL}")
        if case.get("production_mm_out_calls_in_reference") != 0:
            raise AuditError("mm_out reference must not call _mm")
        if case.get("routed_mm_calls") != 2 * case["steps"]:
            raise AuditError("routed _mm call count must be two per step")
        for key in ("production_force_steps", "reference_force_steps", "routed_force_steps"):
            if case.get(key) != case["steps"]:
                raise AuditError(f"{key} must equal steps")
        expected_hashes = EXPECTED_CASE_HASHES[f"{case['L']:.1f}"]
        for key, expected in expected_hashes.items():
            if not isinstance(case.get(key), str) or re.fullmatch(r"[0-9a-f]{64}", case[key]) is None:
                raise AuditError(f"{key} must be a sha256 hex string")
            if case[key] != expected:
                raise AuditError(f"{key} is not bound to the frozen run identity")
    if check_campaigns:
        mutation = document["mutation_campaign"]
        if mutation.get("rejected") != mutation.get("total") or mutation.get("total", 0) < 12:
            raise AuditError("mutation campaign must reject every mutation and include at least 12")
        if any(row.get("rejected") is not True for row in mutation.get("results", [])):
            raise AuditError("mutation campaign contains an accepted mutation")
        legal = document["legal_controls"]
        if legal.get("accepted") != legal.get("total") or legal.get("total", 0) < 4:
            raise AuditError("legal controls must all pass and include at least four")
        if any(row.get("accepted") is not True for row in legal.get("results", [])):
            raise AuditError("legal control campaign contains a rejection")
    verdict = document["verdict"]
    if verdict.get("physical_C_T_claim") is not False or verdict.get("engineering_acceptance") is not False:
        raise AuditError("verdict must not claim physical or engineering acceptance")
    if verdict.get("disposition") != "REQUEST_CHANGES_TO_X198":
        raise AuditError("disposition drift")
    usage = document["resource_usage"]
    if usage.get("remote_jobs") != 0 or usage.get("gpu_jobs") != 0 or usage.get("remote_node_hours") != 0.0:
        raise AuditError("resource usage must record zero remote/GPU work")
    if check_hash:
        _typed_equal(document["target"]["source_sha256"], source_sha, "target.source_sha256")


def mutation_campaign(document: dict[str, Any]) -> dict[str, Any]:
    mutations: list[tuple[str, tuple[Any, ...], Any]] = [
        ("target_commit_rebind", ("target", "commit"), "0" * 40),
        ("target_snapshot_hash_rebind", ("target", "snapshot_sha256"), "0" * 64),
        ("prereg_hash_rebind", ("prereg", "sha256"), "0" * 64),
        ("static_mm_count_rebind", ("static", "direct_call_counts", "_mm"), 1),
        ("dynamic_geometry_count_rebind", ("dynamic_target_probe", "runtime_call_counts", "band_plan"), 1),
        ("timing_flag_rebind", ("static", "timing_assertion_tautological"), False),
        ("target_pytest_rc_rebind", ("target_pytest_replay", "rc"), 1),
        ("l12_production_field_breach", ("controlled", 0, "production_vs_mm_out", "field_max_rel"), 2.0e-6),
        ("l12_production_force_breach", ("controlled", 0, "production_vs_mm_out", "force_max_rel"), 2.0e-6),
        ("l20_routed_field_breach", ("controlled", 1, "mm_vs_mm_out", "field_max_rel"), 2.0e-6),
        ("final_field_hash_rebind", ("controlled", 0, "routed_final_sha256"), "0" * 64),
        ("force_history_hash_rebind", ("controlled", 1, "routed_force_sha256"), "0" * 64),
        ("physical_claim_injection", ("verdict", "physical_C_T_claim"), True),
        ("steps_bool_alias", ("controlled", 0, "steps"), True),
        ("force_history_steps_mismatch", ("controlled", 1, "production_force_steps"), 49),
        ("routed_mm_calls_mismatch", ("controlled", 0, "routed_mm_calls"), 99),
        ("stationary_claim_injection", ("controlled", 1, "stationary"), True),
    ]
    results = []
    for mutation_id, path, value in mutations:
        changed = copy.deepcopy(document)
        _set_path(changed, path, value)
        try:
            validate_semantics(changed, check_hash=False, check_campaigns=False)
        except AuditError as exc:
            results.append({"id": mutation_id, "rejected": True, "reason": str(exc)})
        else:
            results.append({"id": mutation_id, "rejected": False, "reason": None})
    return {"total": len(results), "rejected": sum(row["rejected"] for row in results), "results": results}


def legal_controls(document: dict[str, Any]) -> dict[str, Any]:
    controls: list[tuple[str, tuple[Any, ...], Any]] = [
        ("target_pytest_wall_time_variation", ("target_pytest_replay", "wall_s"), document["target_pytest_replay"]["wall_s"] * 1.01),
        ("production_wall_time_variation", ("controlled", 0, "production_wall_s"), document["controlled"][0]["production_wall_s"] * 1.01),
        ("routed_wall_time_variation", ("controlled", 1, "reference_mm_wall_s"), document["controlled"][1]["reference_mm_wall_s"] * 1.01),
        ("tool_call_count_variation", ("resource_usage", "tool_calls"), document["resource_usage"]["tool_calls"] + 1),
    ]
    results = []
    for control_id, path, value in controls:
        changed = copy.deepcopy(document)
        _set_path(changed, path, value)
        try:
            validate_semantics(changed, check_hash=False, check_campaigns=False)
        except AuditError as exc:
            results.append({"id": control_id, "accepted": False, "reason": str(exc)})
        else:
            results.append({"id": control_id, "accepted": True, "reason": None})
    return {"total": len(results), "accepted": sum(row["accepted"] for row in results), "results": results}


def build_document() -> dict[str, Any]:
    snapshot, source = load_target_source()
    source_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    static = static_target_audit(source)
    dynamic = dynamic_target_probe(source, steps=3)
    replay = load_target_pytest_replay(source_sha)
    cases = [controlled_case(12.0, 50), controlled_case(20.0, 50)]
    document: dict[str, Any] = {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "path": TARGET_PATH,
            "source_sha256": source_sha,
            "snapshot_sha256": _sha256_file(TARGET_SNAPSHOT_PATH),
            "snapshot_captured_at": snapshot["captured_at"],
        },
        "prereg": {"path": "docs/suboff_accuracy/X205_prereg.json", "sha256": _sha256_file(PREREG_PATH)},
        "scope": {
            "question": "Does X198 exercise the production fast-path GEMM route, or only a periodic collision kernel?",
            "changed_variable": "only the two collision matrix products: _mm_out versus _mm",
            "controlled_variables": ["production geometry", "uniform initial field", "boundary order", "force observer", "dtype", "tau", "steps"],
            "threshold": REL_TOL,
            "remote_compute": False,
            "physical_C_T_claim": False,
        },
        "static": static,
        "dynamic_target_probe": dynamic,
        "target_pytest_replay": replay,
        "controlled": cases,
        "mutation_campaign": {"total": 0, "rejected": 0, "results": []},
        "legal_controls": {"total": 0, "accepted": 0, "results": []},
        "verdict": {
            "disposition": "REQUEST_CHANGES_TO_X198",
            "physical_C_T_claim": False,
            "engineering_acceptance": False,
            "independent_review": "pending",
            "summary": "X198 passes six periodic-kernel tests but does not exercise soft geometry, boundaries, force observation, or the production executor.",
        },
        "resource_usage": {
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "remote_node_hours": 0.0,
            "tool_calls": 1,
            "container_max_L": 20,
            "container_steps_per_case": 50,
        },
    }
    document["mutation_campaign"] = mutation_campaign(document)
    document["legal_controls"] = legal_controls(document)
    validate_semantics(document, check_hash=True)
    return document


def render_markdown(document: dict[str, Any]) -> str:
    static = document["static"]
    dynamic = document["dynamic_target_probe"]
    replay = document["target_pytest_replay"]
    lines = [
        "# X205 — adversarial audit of the X198 fast-path GEMM equivalence claim",
        "",
        "**Disposition: REQUEST_CHANGES_TO_X198. Status: pending independent review.**",
        "",
        "## 1. Case and acceptance contract",
        "",
        f"Reviewed commit: `{document['target']['commit']}`.  Target: `{document['target']['path']}`.",
        "The claim under review is that the target tests the production fast path through `gemm_step._mm` with bitwise/`1e-6` equivalence.  The audit separates operator equivalence from production-semantic coverage.",
        "",
        "## 2. Method",
        "",
        "The audit parses the exact target snapshot, replays its pytest, instruments runtime calls, and builds an independent single-process reference with the production soft geometry, initial field, boundary order, force observer, dtype and buffers.  The only changed variable in the routed arm is `_mm_out` versus `_mm` for the two collision products.  The actual production executor is a third arm.",
        "",
        "## 3. Results",
        "",
        f"- Target pytest: rc={replay['rc']}, counts={replay['counts']}, wall={replay['wall_s']:.3f} s.",
        f"- Target direct `_mm` call sites: {static['direct_call_counts']['_mm']}; direct `_mm_out`: {static['direct_call_counts']['_mm_out']}.",
        f"- Target direct soft-geometry/boundary/force call sites: fluid_weight={static['direct_call_counts']['fluid_weight_slab']}, band_plan={static['direct_call_counts']['band_plan']}, soft_mix={static['direct_call_counts']['soft_mix_into']}, soft_bounce={static['direct_call_counts']['soft_bounce_into']}, band_momentum={static['direct_call_counts']['band_momentum']}, boundaries={static['direct_call_counts']['apply_boundaries_']}.",
        f"- Target timing assertion is tautological: {static['timing_assertion_tautological']} ({static['timing_assertion_reason']}).",
        f"- Runtime target probe: `_mm`={dynamic['runtime_call_counts']['_mm']} (canonical arm only), `_mm_out`={dynamic['runtime_call_counts']['_mm_out']}, band_plan={dynamic['runtime_call_counts']['band_plan']}, boundaries={dynamic['runtime_call_counts']['apply_boundaries_']}, band_momentum={dynamic['runtime_call_counts']['band_momentum']}.",
        "",
        "| L | steps | production vs `_mm_out` field | production vs `_mm_out` force | `_mm` vs `_mm_out` field | `_mm` vs `_mm_out` force |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for case in document["controlled"]:
        lines.append(
            f"| {case['L']:g} | {case['steps']} | {case['production_vs_mm_out']['field_max_rel']:.3e} | "
            f"{case['production_vs_mm_out']['force_max_rel']:.3e} | {case['mm_vs_mm_out']['field_max_rel']:.3e} | "
            f"{case['mm_vs_mm_out']['force_max_rel']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"- Strict mutation campaign: {document['mutation_campaign']['rejected']}/{document['mutation_campaign']['total']} rejected.",
            f"- Legal controls: {document['legal_controls']['accepted']}/{document['legal_controls']['total']} accepted.",
            "- All controlled cases are **未定常**; no `C_T`, experimental-anchor error, grid-convergence or engineering-acceptance claim is made.",
            "",
            "## 4. Severity-ranked findings",
            "",
            "### X205-F1 HIGH — target does not exercise production semantics",
            "The target uses `SuboffGrid.big(L)` only for array shape.  It never constructs the hull weight, band plan, inlet/outlet/walls, band momentum or bounce-back.  Therefore a green target test cannot support a production fast-path equivalence claim.",
            "",
            "### X205-F2 HIGH — the claimed `_mm` wrapper is not the target fast-path arm",
            "The target fast-path function calls `torch.mm` directly.  `_mm` is reached only indirectly by the canonical `collide_gemm` arm.  The source contains zero direct `_mm` call sites, so the claimed wrapper is not implemented as described.",
            "",
            "### X205-F3 MEDIUM — timing assertion is tautological",
            "`test_timing_positive` asserts only that an elapsed-time difference is positive.  It does not compare the two arms, report a ratio, or enforce a performance threshold.",
            "",
            "### X205-F4 MEDIUM — no force history or stationarity evidence",
            "The target compares only final populations.  It has no force observer, no `C_T`, no warm-up/sampling split and no confidence interval.  The acceptance language about stationarity is unsupported.",
            "",
            "## 5. Checks not run and overstated claims",
            "",
            "- No remote compute, GPU, concurrency, permission, rollback or resource-exhaustion campaign.",
            "- No stationary physical `C_T`, experimental-anchor error, grid convergence or engineering acceptance.",
            "- The target's six passing tests are not treated as evidence of production coverage.",
            "- Timing is recorded for provenance only and is not used as a correctness or performance gate.",
            "",
            "## 6. Error decision",
            "",
            "The reported errors are numerical reconstruction errors against the production-faithful `_mm_out` reference, not errors against the experimental resistance anchor.  All controlled field and force errors are compared with the frozen `1e-6` threshold.  The question “within 3% of the experimental anchor?” is not evaluated because no stationary physical `C_T` is produced.",
            "",
            "## 7. Remediation",
            "",
            "Replace the target's periodic-only probe with the production-faithful three-arm comparison in this audit; call `_mm` explicitly in the routed arm; retain complete force histories; report stationarity as 未定常 for micro-probes; and keep the strict evidence gate before using the result in a confirmation budget.",
            "",
            "## 8. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x205_x198_fastpath_audit.py --check",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x205_x198_fastpath_audit.py --self-test",
            "PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x205_test_x198_fastpath_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(document: dict[str, Any]) -> None:
    EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    MARKDOWN_PATH.write_text(render_markdown(document), encoding="utf-8")


def validate_evidence_file() -> dict[str, Any]:
    document = strict_load(EVIDENCE_PATH)
    validate_semantics(document, check_hash=True)
    digest = _sha256_file(EVIDENCE_PATH)
    if digest != EXPECTED_EVIDENCE_SHA256:
        raise AuditError(f"evidence file hash drift: {digest}")
    return document


def check() -> int:
    document = validate_evidence_file()
    _, source = load_target_source()
    static = static_target_audit(source)
    _typed_equal(static, document["static"], "static")
    dynamic = dynamic_target_probe(source, steps=3)
    _typed_equal(dynamic["runtime_call_counts"], document["dynamic_target_probe"]["runtime_call_counts"], "dynamic")
    if dynamic["target_result"]["pass"] is not True:
        raise AuditError("target micro-benchmark no longer passes")
    mutations = mutation_campaign(document)
    controls = legal_controls(document)
    if mutations["rejected"] != mutations["total"] or controls["accepted"] != controls["total"]:
        raise AuditError("strict gate campaign failed")
    print(json.dumps({"status": "ok", "evidence_sha256": _sha256_file(EVIDENCE_PATH), "mutations_rejected": mutations["rejected"], "legal_controls_accepted": controls["accepted"]}, indent=2))
    return 0


def self_test() -> int:
    document = validate_evidence_file()
    mutations = mutation_campaign(document)
    controls = legal_controls(document)
    print(json.dumps({"mutations": mutations, "legal_controls": controls}, indent=2))
    return 0 if mutations["rejected"] == mutations["total"] and controls["accepted"] == controls["total"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="X205 X198 fast-path GEMM adversarial audit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="rebuild evidence and markdown")
    group.add_argument("--check", action="store_true", help="validate evidence and rerun fast probes")
    group.add_argument("--self-test", action="store_true", help="rerun mutation and legal-control campaigns")
    group.add_argument("--replay-target-pytest", action="store_true", help="rerun the full target pytest and archive the replay")
    args = parser.parse_args(argv)
    try:
        if args.replay_target_pytest:
            _, source = load_target_source()
            replay = run_target_pytest_replay(source)
            TARGET_PYTEST_PATH.write_text(json.dumps(replay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"rc": replay["rc"], "counts": replay["counts"], "wall_s": replay["wall_s"]}, indent=2))
            return 0 if replay["rc"] == 0 else 1
        if args.write:
            document = build_document()
            write_outputs(document)
            print(json.dumps({"evidence": str(EVIDENCE_PATH.relative_to(REPO_ROOT)), "sha256": _sha256_file(EVIDENCE_PATH), "mutations_rejected": document["mutation_campaign"]["rejected"], "legal_controls_accepted": document["legal_controls"]["accepted"]}, indent=2))
            return 0
        if args.self_test:
            return self_test()
        return check()
    except (AuditError, subprocess.TimeoutExpired) as exc:
        print(f"X205 audit error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
