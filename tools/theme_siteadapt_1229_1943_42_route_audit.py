#!/usr/bin/env python3
"""Independent adversarial audit of the merged production common-GEMM route.

The production SUBOFF fast path sends its two collision products through
``gemm_step._mm_out``.  The default ``torch`` arm must stay bitwise identical to
the direct ``torch.mm`` calls it replaced, and the opt-in ``smallk`` arm must not
change the drag history.  The run summary of the production CLI, however, only
records the *requested* dispatcher name, so a silent fallback still looks like a
kernel run.  This audit therefore

1. re-runs both arms with an interleaved A/B and repeated measurements
   (timing runs, no instrumentation),
2. re-runs both arms once more under a child-side probe that counts the
   *executed* kernel calls per collision product and observes the peak OS thread
   count of the worker (probe runs, never used for timing),
3. recomputes the field digests, the drag histories and their digests from the
   raw run outputs and reconciles them with the published evidence,
4. probes the dispatcher contract in-process (fallback surface, thread
   contract, autograd behaviour), and
5. writes one evidence JSON that ``theme_siteadapt_1229_1943_42_route_verify.py``
   checks against a fail-closed contract.

Nothing in the production sources is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from theme_siteadapt_1229_1943_42_route_verify import (  # noqa: E402
    PRODUCTION_PRODUCTS,
    ct_digest,
    max_rel_diff,
)

REPO = Path(__file__).resolve().parents[1]
MODULE = "tensorlbm.suboff_fast_cpu"
PROBE_CHILD = Path(__file__).resolve().parent / "theme_siteadapt_1229_1943_42_route_probe_child.py"
SOURCES = (
    "src/tensorlbm/gemm_step.py",
    "src/tensorlbm/suboff_fast_cpu.py",
    "src/tensorlbm/kernels/small_k_gemm.py",
    "src/tensorlbm/kernels/small_k_gemm.c",
)
PREFIX = "theme_siteadapt_1229_1943_42"


def _source_digests(root: Path) -> dict:
    return {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in SOURCES}


def _field_digest(path: Path) -> dict:
    array = np.load(path, allow_pickle=False)
    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        "finite": bool(np.isfinite(array).all()),
    }


def _drag_history(path: Path, record: dict) -> tuple[np.ndarray, dict]:
    """C_T history from the raw force file, with the normalisation constants recorded."""
    rows = np.loadtxt(path, ndmin=2)
    length = float(record["L"])
    u_in = float(record["u_in"])
    rho0 = float(record.get("rho0", 1.0))
    r_over_l = float(record["r_over_l"])
    area = math.pi * 2.0 * r_over_l * length * length
    denominator = 0.5 * rho0 * u_in * u_in * area
    ct = rows[:, 1] / denominator
    constants = {
        "L": length,
        "u_in": u_in,
        "rho0": rho0,
        "r_over_l": r_over_l,
        "reference_area": area,
        "denominator": denominator,
    }
    return np.column_stack((rows[:, 0], ct)), constants


def _product_label(r: int, k: int) -> str:
    for label, pr, pk in PRODUCTION_PRODUCTS:
        if (r, k) == (pr, pk):
            return label
    return "other"


def _cli_args(cfg: dict, final_path: Path, fx_path: Path, tag: str) -> list[str]:
    return [
        "--L",
        str(cfg["L"]),
        "--P",
        str(cfg.get("P", 1)),
        "--threads",
        str(cfg["threads"]),
        "--pin",
        "none",
        "--steps",
        str(cfg["steps"]),
        "--warm",
        str(cfg["warm"]),
        "--log-every",
        "1",
        "--dump-final",
        str(final_path),
        "--fx-file",
        str(fx_path),
        "--tag",
        tag,
    ]


def _run_cli(
    root: Path,
    work: Path,
    cfg: dict,
    backend: str,
    tag: str,
    probe_dir: Path | None,
    pair_id: str | None = None,
    order_in_pair: int | None = None,
) -> dict:
    final_path = work / (tag + "_final.npy")
    fx_path = work / (tag + "_fx.txt")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSORLBM_GEMM_MM"] = backend
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TENSORLBM_SMALL_K_THREADS",
    ):
        env.pop(var, None)  # the production driver decides the thread budget
    if probe_dir is not None:
        env["ROUTE_AUDIT_PROBE_DIR"] = str(probe_dir)
        cmd = [sys.executable, str(PROBE_CHILD), *_cli_args(cfg, final_path, fx_path, tag)]
    else:
        cmd = [sys.executable, "-m", MODULE, *_cli_args(cfg, final_path, fx_path, tag)]
    proc = subprocess.Popen(
        cmd, cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        stdout, stderr = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        return {
            "run_id": tag,
            "mode": "probe" if probe_dir is not None else "timing",
            "backend_requested": backend,
            "pair_id": pair_id,
            "order_in_pair": order_in_pair,
            "returncode": -1,
            "error": "timeout after 600 s",
            "kernel_calls": None,
            "threads_peak": None,
            "threads_first": None,
        }
    sres = [json.loads(line[5:]) for line in stdout.splitlines() if line.startswith("SRES ")]
    run = {
        "run_id": tag,
        "mode": "probe" if probe_dir is not None else "timing",
        "backend_requested": backend,
        "pair_id": pair_id,
        "order_in_pair": order_in_pair,
        "returncode": proc.returncode,
        "kernel_calls": None,
        "threads_peak": None,
        "threads_first": None,
    }
    if proc.returncode != 0 or len(sres) != 1 or "error" in sres[0]:
        run["error"] = (sres[0].get("error") if sres else stderr[-800:]) or "unknown failure"
        return run
    record = sres[0]
    ct, constants = _drag_history(fx_path, record)
    run.update(
        {
            "ms_per_step": record["ms_per_step"],
            "ms_min": record.get("ms_min"),
            "summary": {
                key: record[key]
                for key in (
                    "L",
                    "grid",
                    "n_cells",
                    "P",
                    "threads",
                    "pin",
                    "stream",
                    "init",
                    "gemm_backend",
                    "tau",
                    "u_in",
                    "re",
                    "warm",
                    "steps",
                    "finite",
                    "wall_s",
                )
                if key in record
            },
            "normalisation": constants,
            "field": _field_digest(final_path),
            "ct": ct.tolist(),
            "ct_sha256": ct_digest(ct),
        }
    )
    if probe_dir is not None:
        kernel: dict = {}
        threads_peak = None
        threads_first = None
        for probe_file in sorted(probe_dir.glob("probe_*.json")):
            try:
                probe = json.loads(probe_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if int(probe.get("ppid", -1)) != proc.pid:
                continue  # the driver process, not the worker
            for key, counts in (probe.get("kernel") or {}).items():
                shape = _parse_shape(key)
                if shape is None:
                    continue
                r, k, _n = shape
                entry = kernel.setdefault(
                    key,
                    {
                        "product": _product_label(r, k),
                        "R": r,
                        "K": k,
                        "calls": 0,
                        "used": 0,
                        "fallback": 0,
                    },
                )
                for field in ("calls", "used", "fallback"):
                    entry[field] += int(counts.get(field, 0))
            peak = probe.get("threads_max")
            if isinstance(peak, int) and (threads_peak is None or peak > threads_peak):
                threads_peak = peak
            if threads_first is None and isinstance(probe.get("threads_first"), int):
                threads_first = probe["threads_first"]
        run["kernel_calls"] = kernel
        run["threads_peak"] = threads_peak
        run["threads_first"] = threads_first
    return run


def _parse_shape(key: str):
    try:
        left, right = key.split("@")
        r, k = (int(v) for v in left.split("x"))
        k2, n = (int(v) for v in right.split("x"))
    except (ValueError, AttributeError):
        return None
    if k != k2:
        return None
    return r, k, n


def _timing_block(runs: list[dict]) -> dict:
    per_arm: dict[str, list[float]] = {}
    for run in runs:
        if run.get("mode") != "timing" or run.get("returncode") != 0:
            continue
        per_arm.setdefault(run["backend_requested"], []).append(float(run["ms_per_step"]))
    block: dict = {}
    for backend, values in per_arm.items():
        block[backend] = {
            "n": len(values),
            "median_ms": float(np.median(values)),
            "min_ms": float(min(values)),
            "max_ms": float(max(values)),
        }
    pairs: dict[str, dict] = {}
    for run in runs:
        if run.get("mode") != "timing" or run.get("returncode") != 0:
            continue
        pair_id = run.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            continue
        pairs.setdefault(pair_id, {})[run["backend_requested"]] = float(run["ms_per_step"])
    rows = []
    for pair_id in sorted(pairs):
        entry = pairs[pair_id]
        if "torch" in entry and "smallk" in entry and entry["smallk"] > 0:
            rows.append(
                {
                    "pair_id": pair_id,
                    "torch_ms": entry["torch"],
                    "smallk_ms": entry["smallk"],
                    "ratio": entry["torch"] / entry["smallk"],
                }
            )
    block["pairs"] = rows
    if rows:
        ratios = [row["ratio"] for row in rows]
        block["n_pairs"] = len(rows)
        block["paired_ratio_median"] = float(np.median(ratios))
        block["paired_smallk_faster"] = sum(1 for value in ratios if value > 1.0)
    if "torch" in per_arm and "smallk" in per_arm and per_arm["smallk"]:
        torch_values = per_arm["torch"]
        smallk_values = per_arm["smallk"]
        ratio = float(np.median(torch_values)) / float(np.median(smallk_values))
        disjoint = min(torch_values) > max(smallk_values)
        block["speedup_median_ratio"] = ratio
        block["ranges_disjoint"] = bool(disjoint)
        block["min_effect_ratio"] = 1.2
        block["speedup_supported"] = bool(disjoint and ratio >= block["min_effect_ratio"])
    return block


def _comparison(runs: list[dict], timing: dict) -> dict:
    fields = [run["field"]["sha256"] for run in runs if run.get("field")]
    cts = [np.asarray(run["ct"], dtype=np.float64) for run in runs if run.get("ct")]
    comparison = {
        "field_sha256_equal_all": len(set(fields)) == 1 if fields else None,
        "ct_sha256_equal_all": len({ct_digest(ct) for ct in cts}) == 1 if cts else None,
        "ct_max_rel_diff": None,
        "timing": timing,
    }
    if len(cts) > 1:
        reference = cts[0]
        comparison["ct_max_rel_diff"] = max(
            max_rel_diff(reference[:, 1], other[:, 1]) for other in cts[1:]
        )
    return comparison


def semantics_probe() -> list[dict]:
    """In-process probe of the dispatcher's fallback surface and autograd behaviour."""
    import torch

    from tensorlbm import gemm_step as gs
    from tensorlbm.kernels import small_k_gemm as k

    calls: list[dict] = []
    original = k.small_k_mm_out

    def counted(a, x, out):
        used = bool(original(a, x, out))
        calls.append({"R": int(a.shape[0]), "K": int(a.shape[1]), "N": int(x.shape[1]), "used": used})
        return used

    k.small_k_mm_out = counted
    previous = os.environ.get("TENSORLBM_GEMM_MM")
    cases: list[dict] = []

    def case(name: str, backend: str, fn, expect: str) -> None:
        calls.clear()
        os.environ["TENSORLBM_GEMM_MM"] = backend
        entry = {"case": name, "backend_requested": backend, "expected": expect}
        try:
            entry["detail"] = fn()
            entry["outcome"] = "ok"
        except Exception as exc:  # noqa: BLE001 - the outcome type is the evidence
            entry["outcome"] = "error"
            entry["error_type"] = type(exc).__name__
            entry["error"] = str(exc)[:200]
        entry["kernel_calls"] = list(calls)
        entry["kernel_used"] = sum(1 for c in calls if c["used"])
        cases.append(entry)

    def f32(r: int, kk: int, n: int):
        return torch.randn(r, kk, dtype=torch.float32), torch.randn(kk, n, dtype=torch.float32)

    def bitwise(a, x, out) -> dict:
        reference = torch.mm(a, x)
        return {"bitwise_equal_torch": bool(torch.equal(out, reference))}

    def run_shape_mismatch():
        a, x = f32(4, 19, 64)
        return gs._mm_out(a, x, torch.empty(4, 65))

    def run_illegal_backend():
        a, x = f32(4, 19, 64)
        return gs._mm_out(a, x, torch.empty(4, 64))

    def run_requires_grad_torch():
        a, x = f32(4, 19, 64)
        a.requires_grad_(True)
        return gs._mm_out(a, x, torch.empty(4, 64))

    def run_requires_grad_smallk():
        a, x = f32(4, 19, 64)
        a.requires_grad_(True)
        out = gs._mm_out(a, x, torch.empty(4, 64))
        return {
            "requires_grad": bool(out.requires_grad),
            "grad_fn": None if out.grad_fn is None else type(out.grad_fn).__name__,
        }

    def run_k_above_max():
        a, x = f32(4, 33, 64)
        out = gs._mm_out(a, x, torch.empty(4, 64))
        return bitwise(a, x, out)

    def run_r_above_max():
        a, x = f32(33, 19, 64)
        out = gs._mm_out(a, x, torch.empty(33, 64))
        return bitwise(a, x, out)

    def run_unsupported_dtype():
        a = torch.randn(4, 19, dtype=torch.bfloat16)
        x = torch.randn(19, 64, dtype=torch.bfloat16)
        out = gs._mm_out(a, x, torch.empty(4, 64, dtype=torch.bfloat16))
        return bitwise(a, x, out)

    def run_noncontiguous_out():
        a, x = f32(4, 19, 64)
        out = torch.empty(64, 4).t()
        gs._mm_out(a, x, out)
        return bitwise(a, x, out)

    def run_out_dtype_mismatch():
        a, x = f32(4, 19, 64)
        return gs._mm_out(a, x, torch.empty(4, 64, dtype=torch.float64))

    def run_mode_float32_forward():
        a = torch.randn(4, 19, dtype=torch.float64)
        x = torch.randn(19, 64, dtype=torch.float64)
        out = gs._mm_out(a, x, torch.empty(4, 64, dtype=torch.float64), mode="float32")
        return bitwise(a, x, out)

    def run_production_shapes():
        results = {}
        for dtype, name in ((torch.float32, "float32"), (torch.float64, "float64")):
            for r, kk in ((4, 19), (19, 29)):
                a = torch.randn(r, kk, dtype=dtype)
                x = torch.randn(kk, 4096, dtype=dtype)
                out = gs._mm_out(a, x, torch.empty(r, 4096, dtype=dtype))
                results["%s_%dx%d" % (name, r, kk)] = bitwise(a, x, out)
        return results

    case("out_shape_mismatch", "torch", run_shape_mismatch, "error")
    case("illegal_backend", "not-a-backend", run_illegal_backend, "error")
    case("requires_grad_torch", "torch", run_requires_grad_torch, "error")
    case("requires_grad_smallk", "smallk", run_requires_grad_smallk, "ok")
    case("K_above_max", "smallk", run_k_above_max, "ok")
    case("R_above_max", "smallk", run_r_above_max, "ok")
    case("unsupported_dtype", "smallk", run_unsupported_dtype, "ok")
    case("noncontiguous_out", "smallk", run_noncontiguous_out, "ok")
    case("out_dtype_mismatch", "smallk", run_out_dtype_mismatch, "error")
    case("mode_float32_forward", "smallk", run_mode_float32_forward, "ok")
    case("production_shapes_bitwise", "smallk", run_production_shapes, "ok")

    k.small_k_mm_out = original
    if previous is None:
        os.environ.pop("TENSORLBM_GEMM_MM", None)
    else:
        os.environ["TENSORLBM_GEMM_MM"] = previous
    return cases


def operator_micro_timing(threads: int, n_cells: int, reps: int) -> dict:
    """Descriptive operator-level A/B of the two production products.

    Both arms run in this process with the same thread budget; the samples are
    interleaved and only descriptive (no utilisation or efficiency claim).
    """
    import time

    import torch

    from tensorlbm.kernels import small_k_gemm as k

    torch.set_num_threads(threads)
    os.environ["TENSORLBM_SMALL_K_THREADS"] = str(threads)
    block: dict = {"threads": threads, "n_cells": n_cells, "repetitions": reps, "products": {}}
    for label, r, kk in PRODUCTION_PRODUCTS:
        torch.manual_seed(20241229 + r * 100 + kk)
        a = torch.randn(r, kk, dtype=torch.float32)
        x = torch.randn(kk, n_cells, dtype=torch.float32)
        out_torch = torch.empty(r, n_cells, dtype=torch.float32)
        out_kernel = torch.empty(r, n_cells, dtype=torch.float32)
        for _ in range(3):  # warm-up of both arms
            torch.mm(a, x, out=out_torch)
            k.small_k_mm_out(a, x, out_kernel)
        samples = {"torch": [], "smallk": []}
        for rep in range(reps):
            order = ("torch", "smallk") if rep % 2 == 0 else ("smallk", "torch")
            for backend in order:
                if backend == "torch":
                    start = time.perf_counter()
                    torch.mm(a, x, out=out_torch)
                    samples["torch"].append((time.perf_counter() - start) * 1000.0)
                else:
                    start = time.perf_counter()
                    used = k.small_k_mm_out(a, x, out_kernel)
                    samples["smallk"].append((time.perf_counter() - start) * 1000.0)
                    if not used:
                        block.setdefault("kernel_unavailable", []).append(label)
        entry = {
            "shape": "%dx%d@%dx%d" % (r, kk, kk, n_cells),
            "bitwise_equal": bool(torch.equal(out_torch, out_kernel)),
        }
        for backend, values in samples.items():
            rounded = [round(v, 6) for v in values]
            entry[backend] = {
                "samples_ms": rounded,
                "median_ms": round(float(np.median(rounded)), 6),
                "min_ms": round(float(min(rounded)), 6),
                "max_ms": round(float(max(rounded)), 6),
            }
        entry["ratio_median"] = round(
            float(np.median(entry["torch"]["samples_ms"]))
            / float(np.median(entry["smallk"]["samples_ms"])),
            6,
        )
        block["products"][label] = entry
    return block


def _recompute_published(result: dict) -> dict:
    arms = result.get("arms", [])
    fields = [arm["field"]["sha256"] for arm in arms if arm.get("field")]
    cts = [np.asarray(arm["ct"], dtype=np.float64) for arm in arms if arm.get("ct")]
    recomputed = {
        "field_sha256_equal": len(set(fields)) == 1 if fields else None,
        "ct_sha256_equal": len({ct_digest(ct) for ct in cts}) == 1 if cts else None,
        "ct_max_rel_diff": None,
        "ct_digests_match_stored": all(
            arm.get("ct_sha256") == ct_digest(np.asarray(arm["ct"], dtype=np.float64))
            for arm in arms
            if arm.get("ct")
        ),
    }
    if len(cts) > 1:
        recomputed["ct_max_rel_diff"] = max(
            max_rel_diff(cts[0][:, 1], other[:, 1]) for other in cts[1:]
        )
    stored = result.get("comparison", {})
    recomputed["stored_claims"] = stored
    recomputed["claims_match_recomputation"] = (
        stored.get("field_sha256_equal") == recomputed["field_sha256_equal"]
        and stored.get("ct_sha256_equal") == recomputed["ct_sha256_equal"]
        and (
            recomputed["ct_max_rel_diff"] is None
            or abs(float(stored.get("ct_max_rel_diff", -1)) - recomputed["ct_max_rel_diff"]) <= 1e-15
        )
    )
    return recomputed


def reconcile(result_path: Path, baseline_path: Path | None, evidence: dict) -> dict:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    block = {"published_result": {"path": result_path.name, **_recompute_published(result)}}
    if baseline_path is not None and baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        block["published_baseline"] = {"path": baseline_path.name, **_recompute_published(baseline)}
        block["published_baseline"]["baseline_claims_in_result"] = result.get("baseline")

    published_by_backend = {arm["backend"]: arm for arm in result.get("arms", [])}
    mine: dict = {}
    for arm in evidence["arms"]:
        backend = arm["backend_requested"]
        reference = published_by_backend.get(backend)
        if reference is None:
            continue
        entries = []
        for run in arm["runs"]:
            if run.get("returncode") != 0 or not run.get("field"):
                continue
            entries.append(
                {
                    "run_id": run["run_id"],
                    "field_sha256_equal": run["field"]["sha256"] == reference["field"]["sha256"],
                    "ct_sha256_equal": run["ct_sha256"] == reference["ct_sha256"],
                    "ct_max_rel_diff_vs_published": max_rel_diff(
                        np.asarray(run["ct"], dtype=np.float64)[:, 1],
                        np.asarray(reference["ct"], dtype=np.float64)[:, 1],
                    ),
                }
            )
        mine[backend] = entries
    block["my_runs_vs_published"] = mine

    published_timing = {
        backend: arm.get("summary", {}).get("ms_per_step")
        for backend, arm in published_by_backend.items()
    }
    block["published_timing_ms_per_step"] = published_timing
    if published_timing.get("torch") and published_timing.get("smallk"):
        block["published_speedup_ratio"] = float(published_timing["torch"]) / float(
            published_timing["smallk"]
        )
    block["my_timing"] = evidence["comparison"]["timing"]

    digests = {}
    for rel, claimed in (result.get("source_sha256") or {}).items():
        path = REPO / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        digests[rel] = {"published": claimed, "tree": actual, "match": claimed == actual}
    block["source_digest_status"] = digests
    return block


def fallback_hunt(work: Path, cfg: dict, n_runs: int, stage: str) -> dict:
    """Repeat instrumented runs of the opt-in arm to look for intermittent fallbacks.

    Timing runs are uninstrumented, so a slow run cannot be told apart from a run
    in which the dispatcher silently fell back.  This hunt repeats the instrumented
    arm and records the executed kernel counts next to the step time.
    """
    rows = []
    for index in range(n_runs):
        probe_dir = work / ("hunt_%s_%d" % (stage, index + 1))
        probe_dir.mkdir(parents=True, exist_ok=True)
        run = _run_cli(
            REPO, work, cfg, "smallk", "%s-hunt-%s-%d" % (PREFIX, stage, index + 1), probe_dir
        )
        calls = run.get("kernel_calls") or {}
        totals = {
            field: sum(int(entry.get(field, 0)) for entry in calls.values())
            for field in ("calls", "used", "fallback")
        }
        rows.append(
            {
                "run_id": run["run_id"],
                "returncode": run["returncode"],
                "ms_per_step": run.get("ms_per_step"),
                "ms_min": run.get("ms_min"),
                "threads_peak": run.get("threads_peak"),
                "kernel_totals": totals,
                "products": sorted(calls),
                "field_sha256": (run.get("field") or {}).get("sha256"),
            }
        )
    times = [row["ms_per_step"] for row in rows if isinstance(row["ms_per_step"], (int, float))]
    return {
        "schema": "theme-siteadapt-route-fallback-hunt/1",
        "task_key": "theme-siteadapt-1229-1943-42",
        "config": {
            "L": cfg["L"],
            "P": cfg.get("P", 1),
            "threads": cfg["threads"],
            "steps": cfg["steps"],
            "warm": cfg["warm"],
            "runs": n_runs,
        },
        "runs": rows,
        "summary": {
            "n_runs": len(rows),
            "n_failed": sum(1 for row in rows if row["returncode"] != 0),
            "n_with_fallback": sum(1 for row in rows if row["kernel_totals"]["fallback"] > 0),
            "n_without_kernel": sum(1 for row in rows if row["kernel_totals"]["used"] == 0),
            "ms_median": float(np.median(times)) if times else None,
            "ms_min": float(min(times)) if times else None,
            "ms_max": float(max(times)) if times else None,
        },
    }


def build_evidence(
    cfg: dict,
    runs: list[dict],
    semantics: list[dict],
    kernel_info: dict,
    micro: dict | None = None,
) -> dict:
    timing = _timing_block(runs)
    arms = []
    for backend in ("torch", "smallk"):
        arms.append(
            {
                "backend_requested": backend,
                "runs": [run for run in runs if run["backend_requested"] == backend],
            }
        )
    return {
        "schema": "theme-siteadapt-route-audit/1",
        "task_key": "theme-siteadapt-1229-1943-42",
        "source_sha256": _source_digests(REPO),
        "kernel_build_info": kernel_info,
        "config": {
            "L": cfg["L"],
            "P": cfg.get("P", 1),
            "threads": cfg["threads"],
            "pin": "none",
            "steps": cfg["steps"],
            "warm": cfg["warm"],
            "repetitions": sum(
                1
                for run in runs
                if run.get("mode") == "timing" and run.get("backend_requested") == "torch"
            ),
        },
        "products": [{"label": label, "R": r, "K": k} for label, r, k in PRODUCTION_PRODUCTS],
        "arms": arms,
        "comparison": _comparison(runs, timing),
        "semantics": semantics,
        "operator_micro_timing": micro,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="audited evidence JSON")
    parser.add_argument("--hunt", type=int, default=0, help="instrumented repeats of the opt-in arm")
    parser.add_argument("--hunt-out", type=Path, help="fallback-hunt JSON")
    parser.add_argument(
        "--hunt-append", action="store_true", help="append to an existing hunt file"
    )
    parser.add_argument("--L", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warm", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--published-baseline", type=Path)
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--skip-semantics", action="store_true")
    parser.add_argument("--skip-micro", action="store_true")
    parser.add_argument("--micro-reps", type=int, default=15)
    parser.add_argument("--stage", default="s1", help="label of this measurement stage")
    parser.add_argument(
        "--extend",
        type=Path,
        help="existing evidence JSON whose runs are kept (staged execution)",
    )
    args = parser.parse_args(argv)
    if args.steps < 1 or args.warm < 0 or args.threads < 1 or args.reps < 1:
        parser.error("steps >= 1, warm >= 0, threads >= 1 and reps >= 1 are required")
    if args.out is None and args.hunt_out is None:
        parser.error("--out and/or --hunt-out is required")
    if args.hunt and args.hunt_out is None:
        parser.error("--hunt requires --hunt-out")

    cfg = {
        "L": args.L,
        "steps": args.steps,
        "warm": args.warm,
        "threads": args.threads,
        "reps": args.reps,
        "P": 1,
    }

    from tensorlbm.kernels import small_k_gemm as k

    kernel_info = dict(k.build_info())
    kernel_info["max_k"] = int(k.MAX_K)
    kernel_info["max_r"] = int(k.MAX_R)
    kernel_info["supported_dtypes"] = sorted(str(dtype).replace("torch.", "") for dtype in k._DTYPES)

    previous: dict = {}
    if args.extend is not None:
        previous = json.loads(args.extend.read_text(encoding="utf-8"))
    runs: list[dict] = []
    for arm in previous.get("arms", []):
        runs.extend(run for run in arm.get("runs", []) if isinstance(run, dict))
    with tempfile.TemporaryDirectory(prefix=PREFIX + "_") as tmp:
        work = Path(tmp)
        if not args.skip_timing:
            for backend in ("torch", "smallk"):  # discarded warm-up of both arms
                _run_cli(
                    REPO,
                    work,
                    cfg,
                    backend,
                    "%s-warmup-%s-%s" % (PREFIX, args.stage, backend),
                    None,
                )
            for rep in range(args.reps):
                order = ("torch", "smallk") if rep % 2 == 0 else ("smallk", "torch")
                for position, backend in enumerate(order):
                    runs.append(
                        _run_cli(
                            REPO,
                            work,
                            cfg,
                            backend,
                            "%s-timing-%s-%s-%d" % (PREFIX, args.stage, backend, rep + 1),
                            None,
                            pair_id="%s-r%d" % (args.stage, rep + 1),
                            order_in_pair=position,
                        )
                    )
        if not args.skip_probe:
            for backend in ("torch", "smallk"):
                probe_dir = work / ("probe_" + backend)
                probe_dir.mkdir(parents=True, exist_ok=True)
                runs.append(
                    _run_cli(
                        REPO,
                        work,
                        cfg,
                        backend,
                        "%s-probe-%s-%s" % (PREFIX, args.stage, backend),
                        probe_dir,
                    )
                )

    if args.hunt and args.hunt_out is not None:
        with tempfile.TemporaryDirectory(prefix=PREFIX + "_hunt_") as tmp:
            hunt = fallback_hunt(Path(tmp), cfg, args.hunt, args.stage)
        if args.hunt_append and args.hunt_out.is_file():
            previous_hunt = json.loads(args.hunt_out.read_text(encoding="utf-8"))
            rows = list(previous_hunt.get("runs", [])) + hunt["runs"]
            times = [
                row["ms_per_step"]
                for row in rows
                if isinstance(row["ms_per_step"], (int, float))
            ]
            hunt = {
                "schema": hunt["schema"],
                "task_key": hunt["task_key"],
                "config": dict(hunt["config"], runs=len(rows)),
                "runs": rows,
                "summary": {
                    "n_runs": len(rows),
                    "n_failed": sum(1 for row in rows if row["returncode"] != 0),
                    "n_with_fallback": sum(
                        1 for row in rows if row["kernel_totals"]["fallback"] > 0
                    ),
                    "n_without_kernel": sum(
                        1 for row in rows if row["kernel_totals"]["used"] == 0
                    ),
                    "ms_median": float(np.median(times)) if times else None,
                    "ms_min": float(min(times)) if times else None,
                    "ms_max": float(max(times)) if times else None,
                },
            }
        args.hunt_out.parent.mkdir(parents=True, exist_ok=True)
        args.hunt_out.write_text(json.dumps(hunt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "HUNT", "out": str(args.hunt_out), "summary": hunt["summary"]}, sort_keys=True))
        if args.out is None:
            return 0

    semantics = previous.get("semantics", []) if args.skip_semantics else semantics_probe()
    micro = previous.get("operator_micro_timing") if args.skip_micro else None
    if not args.skip_micro:
        n_cells = None
        for run in runs:  # noqa: B007 - first run that reports the cell count
            summary = run.get("summary") or {}
            if summary.get("n_cells"):
                n_cells = int(summary["n_cells"])
                break
        micro = operator_micro_timing(args.threads, n_cells or 211680, max(1, args.micro_reps))
    evidence = build_evidence(cfg, runs, semantics, kernel_info, micro)
    if args.published is not None:
        evidence["published_reconciliation"] = reconcile(
            args.published, args.published_baseline, evidence
        )
    if args.out is None:
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "WRITTEN",
                "out": str(args.out),
                "runs": len(runs),
                "timing": evidence["comparison"]["timing"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
