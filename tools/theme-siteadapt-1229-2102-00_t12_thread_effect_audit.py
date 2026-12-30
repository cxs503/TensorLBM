#!/usr/bin/env python3
"""Independent adversarial audit of the merged T12 thread-scaling evidence.

The published T12 artefact (``benchmarks/theme_siteadapt_t12_thread_scale.py``
plus ``docs/theme_siteadapt_t12_thread_scale_evidence.json``) reports a single
run of a thread-count sweep together with a "full-core penalty ratio".  The
companion report audit states that it establishes *internal* report
consistency only, and explicitly does not establish that the benchmark was
CPU-affinity bound, that a thread count is optimal on another machine, or
that a performance difference is statistically significant.

This tool closes those three gaps with an instrumented re-measurement:

1. **effective threads** - every arm (thread count) is re-run in its own
   subprocess and records ``torch.get_num_threads()``, the peak number of OS
   threads seen in ``/proc/self/status`` while a guaranteed-parallel probe
   runs, and the process CPU-time / wall-time ratio (effective parallelism);
2. **CPU quota / affinity** - the affinity-mask size and any cgroup CPU quota
   are recorded, because a quota below the affinity size would turn the
   "full-core" arm into a throttling artefact instead of thread thrash;
3. **reproducibility** - the sweep is repeated over several rounds in a
   randomised complete-block design (round = block, arm order shuffled inside
   the block), so the per-round full-core penalty ratio and the per-round
   recommended thread count can be compared across independent rounds.

Every derived number in the report is recomputed from the raw samples by
:func:`validate_report`, which fails closed on any structural, numerical or
verdict inconsistency.  ``--self-test`` mutates a valid report in a set of
predeclared ways and requires every mutation to be rejected.

The workloads are *not* re-implemented here: the worker imports the published
benchmark module and swaps only its timing helper for an instrumented one, so
tensor construction, seeds, shapes and kernels stay identical by
construction.  The report records the SHA-256 of the benchmark file it was
bound to.

Predeclared verdicts (fixed before any measurement was taken):

* ``A1`` every arm really ran with the requested thread count - the torch
  thread count equals the requested one and the peak OS thread count during
  the parallel probe is at least ``min(requested, allowed_cores)``;
* ``A2`` no CPU quota throttling - ``cpu_quota_cpus`` is unlimited or at
  least ``allowed_cores``, and the largest tested thread count does not
  exceed ``allowed_cores``;
* ``A3`` the full-core penalty reproduces - for every workload the penalty
  ratio recomputed from raw samples is strictly above 1.0 in *every* round;
* ``A4`` the recommendation is stable - for every workload the modal
  recommended thread count covers at least 2/3 of the rounds.

``A5`` (fresh/published penalty ratio inside the predeclared reproduction band
``[1/4, 4]``) and ``A6`` (static findings about the published artefact and
the guide text) are reported but do not gate the overall verdict.

Post-hoc additions (computed from the same raw data, added after the first
measurement and therefore *not* predeclared): the recommendation margins and
noise-floor block, the penalty curve by thread count, the probe effective
parallelism block, the "published argmin is inside its own noise" finding and
the probe-saturation finding.  They are labelled as such in the report.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCHEMA = "tensorlbm.siteadapt.t12.thread_effect_audit.v1"
BENCH_SCHEMA = "tensorlbm.siteadapt.t12.thread_scale.v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLISHED = "docs/theme_siteadapt_t12_thread_scale_evidence.json"
DEFAULT_GUIDE = "docs/theme_siteadapt_t12_thread_numa_guide.md"
DEFAULT_BENCH = "benchmarks/theme_siteadapt_t12_thread_scale.py"
DEFAULT_ROUNDS = 4
DEFAULT_REPEATS = 5
DEFAULT_WARMUP = 2
DEFAULT_SEED = 20261230
PROBE_ELEMENTS = 1 << 23
REPRO_BAND = (0.25, 4.0)
MODAL_SHARE_MIN = 2.0 / 3.0
FLOAT_TOL = 1e-12
GUIDE_RANGE_ROUNDING = 0.05  # the guide quotes penalty ratios to one decimal
WORKER_TIMEOUT_S = 300.0
HEX64 = re.compile(r"^[0-9a-f]{64}$")
GUIDE_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)x\s+to\s+(\d+(?:\.\d+)?)x")
INSTRUMENTATION_FIELDS = (
    "allowed_cores",
    "cpu_quota_cpus",
    "loadavg",
    "effective_threads",
    "os_threads",
)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:  # pragma: no cover - defensive
        return path.name


def _git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    value = proc.stdout.strip()
    if proc.returncode == 0 and len(value) == 40 and all(c in "0123456789abcdef" for c in value):
        return value
    return None


def _read_os_threads() -> int:
    """Number of OS threads of this process, or ``-1`` when unavailable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Threads:"):
                    return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return -1
    return -1


def _allowed_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (OSError, AttributeError):  # pragma: no cover - platform dependent
        return os.cpu_count() or 1


def _cpu_quota_cpus() -> float | None:
    """cgroup CPU quota in CPUs, or ``None`` when unlimited/unavailable."""
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if len(raw) == 2 and raw[0] != "max":
            quota, period = float(raw[0]), float(raw[1])
            if quota > 0 and period > 0:
                return quota / period
            return None
        if len(raw) == 2 and raw[0] == "max":
            return None
    except (OSError, ValueError):
        pass
    try:
        quota = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8"))
        period = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if quota <= 0 or period <= 0:
        return None
    return quota / period


def _loadavg() -> list[float] | None:
    try:
        return [float(v) for v in os.getloadavg()]
    except (OSError, AttributeError):  # pragma: no cover - platform dependent
        return None


def _env_thread_vars() -> dict[str, str | None]:
    return {
        key: os.environ.get(key)
        for key in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES")
    }


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def _stats(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": _median(samples),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
    }


def _effective_parallelism(samples: list[float], cpu_ms: list[float]) -> float:
    wall = _median(samples)
    if wall <= 0:
        raise ValueError("median wall time must be positive")
    return _median(cpu_ms) / wall


# --------------------------------------------------------------------------
# published artefact
# --------------------------------------------------------------------------
def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _validate_published(published: dict[str, Any]) -> None:
    if published.get("schema") != BENCH_SCHEMA:
        raise ValueError(f"unexpected published schema: {published.get('schema')!r}")
    threads = published.get("threads")
    if (
        not isinstance(threads, list)
        or not threads
        or not all(_is_int(t) and int(t) >= 1 for t in threads)
    ):
        raise ValueError("published threads must be a non-empty list of positive integers")
    if len({int(t) for t in threads}) != len(threads):
        raise ValueError("published threads must be unique")
    for section in ("gemm", "step"):
        entries = published.get(section)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"published {section} must be a non-empty list")
        for entry in entries:
            rows = entry.get("rows")
            if not isinstance(rows, list) or len(rows) != len(threads):
                raise ValueError(f"published {section} rows must match the thread list")
            for row in rows:
                samples = row.get("samples_ms")
                if not isinstance(samples, list) or not samples:
                    raise ValueError("published rows must carry raw samples")
                if not all(_is_finite(s) and float(s) > 0 for s in samples):
                    raise ValueError("published samples must be positive finite numbers")
                if not _is_int(row.get("threads")):
                    raise ValueError("published row threads must be an integer")


def _workload_specs(published: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for entry in published["gemm"]:
        shape = entry.get("shape")
        if not (
            isinstance(shape, list)
            and len(shape) == 3
            and all(_is_int(v) and int(v) >= 1 for v in shape)
        ):
            raise ValueError("published gemm shape must be three positive integers")
        m, k, n = (int(v) for v in shape)
        specs.append({"key": f"gemm:{m}x{k}x{n}", "kind": "gemm", "shape": [m, k, n]})
    for entry in published["step"]:
        grid = entry.get("grid")
        cells = entry.get("cells")
        if not (_is_int(grid) and int(grid) >= 1):
            raise ValueError("published step grid must be a positive integer")
        if not (_is_int(cells) and int(cells) == int(grid) ** 3):
            raise ValueError("published step cells must equal grid**3")
        specs.append(
            {
                "key": f"step:grid={int(grid)}",
                "kind": "step",
                "grid": int(grid),
                "cells": int(cells),
            }
        )
    keys = [spec["key"] for spec in specs]
    if len(set(keys)) != len(keys):
        raise ValueError("published workload keys must be unique")
    return specs


def _published_block(
    published: dict[str, Any], specs: list[dict[str, Any]], sha256: str
) -> dict[str, Any]:
    """Recompute the published medians / recommendations from its raw samples."""
    per_workload: dict[str, Any] = {}
    max_rel_err = 0.0
    consistent = True
    for spec in specs:
        if spec["kind"] == "gemm":
            entry = next(e for e in published["gemm"] if list(e["shape"]) == spec["shape"])
        else:
            entry = next(e for e in published["step"] if int(e["grid"]) == spec["grid"])
        rows = sorted(entry["rows"], key=lambda r: int(r["threads"]))
        medians: dict[str, float] = {}
        for row in rows:
            samples = [float(s) for s in row["samples_ms"]]
            recomputed = _median(samples)
            stored = float(row["median_ms"])
            rel = abs(recomputed - stored) / max(abs(stored), 1e-30)
            max_rel_err = max(max_rel_err, rel)
            if rel > FLOAT_TOL:
                consistent = False
            medians[str(int(row["threads"]))] = recomputed
        best = min(rows, key=lambda r: medians[str(int(r["threads"]))])
        full = max(rows, key=lambda r: int(r["threads"]))
        best_median = medians[str(int(best["threads"]))]
        full_median = medians[str(int(full["threads"]))]
        ratio = full_median / best_median
        rec = entry.get("recommended")
        if not isinstance(rec, dict):
            raise ValueError("published recommended block must be a dict")
        stored_ratio = rec.get("full_core_penalty_ratio")
        stored_threads = rec.get("recommended_threads")
        if _is_finite(stored_ratio):
            rel = abs(float(stored_ratio) - ratio) / max(abs(float(stored_ratio)), 1e-30)
            max_rel_err = max(max_rel_err, rel)
            if rel > FLOAT_TOL:
                consistent = False
        else:
            consistent = False
        if not (_is_int(stored_threads) and int(stored_threads) == int(best["threads"])):
            consistent = False
        ordered = sorted(medians.items(), key=lambda kv: kv[1])
        runner_up = ordered[1] if len(ordered) > 1 else None
        runner_up_ratio = (
            float(runner_up[1]) / best_median if runner_up is not None else None
        )
        sample_spreads: list[float] = []
        for row in rows:
            samples = [float(v) for v in row["samples_ms"]]
            if min(samples) > 0:
                sample_spreads.append(max(samples) / min(samples))
        spread_median = _median(sample_spreads) if sample_spreads else None
        spread_max = max(sample_spreads) if sample_spreads else None
        per_workload[spec["key"]] = {
            "runner_up_threads": int(runner_up[0]) if runner_up is not None else None,
            "runner_up_ratio": runner_up_ratio,
            "within_arm_sample_spread_median": spread_median,
            "within_arm_sample_spread_max": spread_max,
            "argmin_is_noise_dominated": bool(
                spread_median is not None
                and runner_up_ratio is not None
                and spread_median >= runner_up_ratio
            ),
            "median_ms_by_threads": medians,
            "recomputed_recommended_threads": int(best["threads"]),
            "recomputed_penalty_ratio": ratio,
            "stored_recommended_threads": int(stored_threads) if _is_int(stored_threads) else None,
            "stored_penalty_ratio": float(stored_ratio) if _is_finite(stored_ratio) else None,
        }
    return {
        "sha256": sha256,
        "threads": [int(t) for t in published["threads"]],
        "repeats": published.get("repeats"),
        "warmup": published.get("warmup"),
        "seed": published.get("seed"),
        "machine_class": published.get("machine_class"),
        "internal_consistency": {
            "consistent": consistent,
            "max_relative_error": max_rel_err,
        },
        "per_workload": per_workload,
    }


def _guide_range(guide_text: str) -> list[float] | None:
    """Headline penalty range quoted in the guide's guidance section."""
    marker = guide_text.find("## Guidance")
    if marker < 0:
        return None
    section = guide_text[marker:]
    end = section.find("\n## ")
    if end > 0:
        section = section[:end]
    match = GUIDE_RANGE_RE.search(section)
    if not match:
        return None
    low, high = float(match.group(1)), float(match.group(2))
    if not (low > 0 and high >= low):
        return None
    return [low, high]


# --------------------------------------------------------------------------
# instrumented worker
# --------------------------------------------------------------------------
def _load_bench_module() -> Any:
    path = ROOT / DEFAULT_BENCH
    spec = importlib.util.spec_from_file_location("t12_thread_scale_bench", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError("cannot load the published benchmark module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "SCHEMA_VERSION", None) != BENCH_SCHEMA:
        raise RuntimeError("published benchmark schema changed; this audit is not bound to it")
    measure = getattr(module, "_measure", None)
    if measure is None:
        raise RuntimeError("published benchmark does not expose a timing helper")
    params = list(inspect.signature(measure).parameters)
    if params[:3] != ["fn", "repeats", "warmup"]:
        raise RuntimeError("published timing helper signature changed")
    return module


class _ThreadSampler:
    """Polls the process OS-thread count and keeps the maximum."""

    def __init__(self, interval_s: float = 0.001) -> None:
        self._interval = interval_s
        self._stop = threading.Event()
        self.peak = -1
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            value = _read_os_threads()
            if value > self.peak:
                self.peak = value
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def _worker_main(
    threads: int,
    repeats: int,
    warmup: int,
    seed: int,
    published_path: Path,
    out_path: Path,
) -> int:
    published = _load_json(published_path)
    _validate_published(published)
    specs = _workload_specs(published)
    bench = _load_bench_module()
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    torch.set_num_threads(threads)
    torch_num_threads = int(torch.get_num_threads())
    interop = int(torch.get_num_interop_threads())
    machine_class = str(bench._machine_class())
    bench_sha = _sha256(ROOT / DEFAULT_BENCH)

    side: dict[str, list[float]] = {"cpu_ms": []}

    def instrumented(fn: Callable[[], None], rep: int, warm: int) -> list[float]:
        for _ in range(warm):
            fn()
        samples: list[float] = []
        cpus: list[float] = []
        for _ in range(rep):
            cpu0 = time.process_time()
            wall0 = time.perf_counter()
            fn()
            wall1 = time.perf_counter()
            cpu1 = time.process_time()
            samples.append((wall1 - wall0) * 1e3)
            cpus.append((cpu1 - cpu0) * 1e3)
        side["cpu_ms"] = cpus
        return samples

    bench._measure = instrumented

    probe_x = torch.randn(PROBE_ELEMENTS, dtype=torch.float64)
    probe_y = torch.empty_like(probe_x)

    def probe() -> None:
        torch.mul(probe_x, 1.5, out=probe_y)

    sampler = _ThreadSampler()
    sampler.start()
    before = _read_os_threads()
    probe_samples = instrumented(probe, repeats, warmup)
    probe_cpus = list(side["cpu_ms"])
    peak = max(sampler.peak, _read_os_threads())
    sampler.stop()
    after = _read_os_threads()

    workloads: list[dict[str, Any]] = []
    for spec in specs:
        if spec["kind"] == "gemm":
            row = bench._run_gemm_shape(tuple(spec["shape"]), threads, repeats, warmup, seed)
        else:
            row = bench._run_step_grid(int(spec["grid"]), threads, repeats, warmup, seed)
        samples = [float(v) for v in row["samples_ms"]]
        cpus = [float(v) for v in side["cpu_ms"]]
        entry: dict[str, Any] = {"key": spec["key"], "kind": spec["kind"]}
        if spec["kind"] == "gemm":
            entry["shape"] = list(spec["shape"])
        else:
            entry["grid"] = int(spec["grid"])
            entry["cells"] = int(spec["cells"])
        entry.update(_stats(samples))
        entry["samples_ms"] = samples
        entry["cpu_ms"] = cpus
        entry["effective_parallelism"] = _effective_parallelism(samples, cpus)
        workloads.append(entry)

    loadavg = _loadavg()
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "role": "worker",
        "requested_threads": threads,
        "torch_num_threads": torch_num_threads,
        "torch_num_interop_threads": interop,
        "machine_class": machine_class,
        "benchmark_sha256": bench_sha,
        "os_threads_before_probe": before,
        "os_threads_peak": peak,
        "os_threads_after_probe": after,
        "loadavg_1m": loadavg[0] if loadavg else None,
        "env": _env_thread_vars(),
        "probe": {
            "elements": PROBE_ELEMENTS,
            **_stats(probe_samples),
            "samples_ms": probe_samples,
            "cpu_ms": probe_cpus,
            "effective_parallelism": _effective_parallelism(probe_samples, probe_cpus),
        },
        "workloads": workloads,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------
# parent: run the randomised complete-block sweep
# --------------------------------------------------------------------------
def _run_worker(
    threads: int,
    repeats: int,
    warmup: int,
    seed: int,
    published_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(threads),
            "--repeats",
            str(repeats),
            "--warmup",
            str(warmup),
            "--seed",
            str(seed),
            "--published",
            str(published_path),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=WORKER_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker for threads={threads} failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()[-400:]}"
        )
    payload = _load_json(out_path)
    if payload.get("schema") != SCHEMA or payload.get("role") != "worker":
        raise ValueError("worker payload has an unexpected schema or role")
    return payload


def run_audit(
    *,
    threads: list[int] | None,
    rounds: int,
    repeats: int,
    warmup: int,
    seed: int,
    published_path: Path,
    guide_path: Path,
    max_duration_s: float | None = None,
) -> dict[str, Any]:
    published = _load_json(published_path)
    _validate_published(published)
    specs = _workload_specs(published)
    guide_text = guide_path.read_text(encoding="utf-8")

    allowed = _allowed_cores()
    if threads is None:
        thread_list = [int(t) for t in published["threads"] if int(t) <= allowed]
        dropped = [int(t) for t in published["threads"] if int(t) > allowed]
        threads_source = "published"
    else:
        thread_list = [int(t) for t in threads]
        dropped = []
        threads_source = "override"
    if not thread_list:
        raise ValueError("no usable thread counts")

    rng = random.Random(seed)
    start = time.perf_counter()
    arms: list[dict[str, Any]] = []
    machine_class: str | None = None
    bench_sha: str | None = None
    with tempfile.TemporaryDirectory(prefix="t12_effect_") as tmp:
        tmp_dir = Path(tmp)
        for round_index in range(rounds):
            order = list(thread_list)
            rng.shuffle(order)
            for order_index, count in enumerate(order):
                out_path = tmp_dir / f"r{round_index}_t{count}.json"
                payload = _run_worker(
                    count, repeats, warmup, seed, published_path, out_path
                )
                if machine_class is None:
                    machine_class = str(payload["machine_class"])
                    bench_sha = str(payload["benchmark_sha256"])
                elif str(payload["machine_class"]) != machine_class:
                    raise ValueError("workers disagree on the machine class")
                elif str(payload["benchmark_sha256"]) != bench_sha:
                    raise ValueError("workers disagree on the benchmark digest")
                arm = {k: v for k, v in payload.items() if k not in ("schema", "role")}
                arm["round"] = round_index
                arm["order_index"] = order_index
                arms.append(arm)
                elapsed = time.perf_counter() - start
                if max_duration_s is not None and elapsed > max_duration_s:
                    raise RuntimeError(
                        f"audit exceeded {max_duration_s:.1f}s budget (took {elapsed:.1f}s)"
                    )
    if machine_class is None or bench_sha is None:  # pragma: no cover - defensive
        raise RuntimeError("no arms were measured")

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "machine_class": machine_class,
        "git_sha": _git_sha(),
        "benchmark_path": DEFAULT_BENCH,
        "benchmark_sha256": bench_sha,
        "benchmark_schema": BENCH_SCHEMA,
        "published_evidence_path": _rel(published_path),
        "published_evidence_sha256": _sha256(published_path),
        "guide_path": _rel(guide_path),
        "guide_sha256": _sha256(guide_path),
        "threads": thread_list,
        "threads_source": threads_source,
        "dropped_threads": dropped,
        "rounds": rounds,
        "repeats": repeats,
        "warmup": warmup,
        "seed": seed,
        "allowed_cores": allowed,
        "cpu_quota_cpus": _cpu_quota_cpus(),
        "os_thread_counting": _read_os_threads() >= 0,
        "loadavg_start": _loadavg(),
        "env": _env_thread_vars(),
        "probe_elements": PROBE_ELEMENTS,
        "duration_s": time.perf_counter() - start,
        "arms": arms,
    }
    report["derived"] = compute_derived(report, published, guide_text)
    validate_report(report, published_path=published_path, guide_path=guide_path)
    return report


# --------------------------------------------------------------------------
# derived quantities (recomputed from the raw samples)
# --------------------------------------------------------------------------
def compute_derived(
    report: dict[str, Any], published: dict[str, Any], guide_text: str
) -> dict[str, Any]:
    specs = _workload_specs(published)
    threads = [int(t) for t in report["threads"]]
    rounds = int(report["rounds"])
    allowed = int(report["allowed_cores"])
    quota = report["cpu_quota_cpus"]
    arms = report["arms"]
    published_block = _published_block(
        published, specs, str(report["published_evidence_sha256"])
    )

    per_round: list[dict[str, Any]] = []
    for round_index in range(rounds):
        arms_r = [a for a in arms if int(a["round"]) == round_index]
        entries: list[dict[str, Any]] = []
        for spec in specs:
            rows: list[dict[str, Any]] = []
            for arm in sorted(arms_r, key=lambda a: int(a["requested_threads"])):
                workload = next(w for w in arm["workloads"] if w["key"] == spec["key"])
                rows.append(
                    {
                        "threads": int(arm["requested_threads"]),
                        "median_ms": float(workload["median_ms"]),
                        "min_ms": float(workload["min_ms"]),
                        "max_ms": float(workload["max_ms"]),
                        "effective_parallelism": float(workload["effective_parallelism"]),
                    }
                )
            best = min(rows, key=lambda r: r["median_ms"])
            full = max(rows, key=lambda r: r["threads"])
            ordered = sorted(rows, key=lambda r: r["median_ms"])
            runner_up = ordered[1] if len(ordered) > 1 else None
            published_rec = int(
                published_block["per_workload"][spec["key"]]["recomputed_recommended_threads"]
            )
            published_row = next((r for r in rows if int(r["threads"]) == published_rec), None)
            entries.append(
                {
                    "key": spec["key"],
                    "rows": rows,
                    "recommended": {
                        "recommended_threads": int(best["threads"]),
                        "best_median_ms": float(best["median_ms"]),
                        "full_core_threads": int(full["threads"]),
                        "full_core_median_ms": float(full["median_ms"]),
                        "full_core_penalty_ratio": float(full["median_ms"]) / float(best["median_ms"]),
                    },
                    "runner_up_threads": int(runner_up["threads"]) if runner_up else None,
                    "runner_up_median_ms": float(runner_up["median_ms"]) if runner_up else None,
                    "runner_up_ratio": (
                        float(runner_up["median_ms"]) / float(best["median_ms"])
                        if runner_up
                        else None
                    ),
                    "published_rec_threads": published_rec,
                    "published_rec_median_ms": (
                        float(published_row["median_ms"]) if published_row else None
                    ),
                    "published_rec_ratio": (
                        float(published_row["median_ms"]) / float(best["median_ms"])
                        if published_row
                        else None
                    ),
                }
            )
        per_round.append({"round": round_index, "workloads": entries})

    # A1 - effective threads -------------------------------------------------
    counting = bool(report["os_thread_counting"])
    violations: list[dict[str, Any]] = []
    min_margin: int | None = None
    for arm in arms:
        requested = int(arm["requested_threads"])
        required = min(requested, allowed)
        peak = int(arm["os_threads_peak"])
        torch_threads = int(arm["torch_num_threads"])
        if counting:
            margin = peak - required
            if min_margin is None or margin < min_margin:
                min_margin = margin
        if torch_threads != requested or (counting and peak < required):
            violations.append(
                {
                    "round": int(arm["round"]),
                    "threads": requested,
                    "torch_num_threads": torch_threads,
                    "os_threads_peak": peak,
                    "required_peak": required,
                }
            )
    a1 = {
        "passed": (not violations) and counting,
        "inconclusive": not counting,
        "arms_checked": len(arms),
        "violations": violations,
        "min_peak_margin": min_margin,
    }

    # A2 - no CPU quota throttling -----------------------------------------
    max_threads = max(threads)
    quota_ok = quota is None or float(quota) >= allowed
    threads_ok = max_threads <= allowed
    a2 = {
        "passed": bool(quota_ok and threads_ok),
        "allowed_cores": allowed,
        "cpu_quota_cpus": quota,
        "max_threads": max_threads,
        "quota_ok": bool(quota_ok),
        "threads_within_affinity": bool(threads_ok),
    }

    # A3 - penalty ratio reproduces in every round --------------------------
    a3_per: dict[str, Any] = {}
    a3_pass = True
    for spec in specs:
        ratios = [
            float(
                next(x for x in entry["workloads"] if x["key"] == spec["key"])[
                    "recommended"
                ]["full_core_penalty_ratio"]
            )
            for entry in per_round
        ]
        above = sum(1 for value in ratios if value > 1.0)
        mean = sum(ratios) / len(ratios)
        variance = sum((value - mean) ** 2 for value in ratios) / len(ratios)
        a3_per[spec["key"]] = {
            "ratios": ratios,
            "min": min(ratios),
            "median": _median(ratios),
            "max": max(ratios),
            "stdev": math.sqrt(variance),
            "cv": math.sqrt(variance) / mean if mean > 0 else None,
            "rounds_above_one": above,
            "rounds_ratio_ge_2": sum(1 for value in ratios if value >= 2.0),
        }
        if above != rounds:
            a3_pass = False
    a3 = {"passed": a3_pass, "rounds": rounds, "per_workload": a3_per}

    # A4 - recommendation stability ----------------------------------------
    a4_per: dict[str, Any] = {}
    a4_pass = True
    for spec in specs:
        recommended = [
            int(
                next(x for x in entry["workloads"] if x["key"] == spec["key"])[
                    "recommended"
                ]["recommended_threads"]
            )
            for entry in per_round
        ]
        counts: dict[int, int] = {}
        for value in recommended:
            counts[value] = counts.get(value, 0) + 1
        modal = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        share = counts[modal] / rounds
        a4_per[spec["key"]] = {
            "recommended_per_round": recommended,
            "modal_threads": modal,
            "modal_share": share,
        }
        if share + FLOAT_TOL < MODAL_SHARE_MIN:
            a4_pass = False
    a4 = {"passed": a4_pass, "threshold": MODAL_SHARE_MIN, "per_workload": a4_per}

    recommendation_margins: dict[str, Any] = {}
    noise_floor: dict[str, Any] = {}
    for spec in specs:
        key = spec["key"]
        per_round_entries = [
            next(x for x in entry["workloads"] if x["key"] == key) for entry in per_round
        ]
        runner_up_ratios = [
            float(item["runner_up_ratio"])
            for item in per_round_entries
            if item["runner_up_ratio"] is not None
        ]
        published_ratios_round = [
            float(item["published_rec_ratio"])
            for item in per_round_entries
            if item["published_rec_ratio"] is not None
        ]
        recommendation_margins[key] = {
            "runner_up_ratio_per_round": runner_up_ratios,
            "runner_up_ratio_min": min(runner_up_ratios) if runner_up_ratios else None,
            "runner_up_ratio_median": _median(runner_up_ratios) if runner_up_ratios else None,
            "runner_up_ratio_max": max(runner_up_ratios) if runner_up_ratios else None,
            "published_rec_ratio_per_round": published_ratios_round,
            "published_rec_ratio_min": (
                min(published_ratios_round) if published_ratios_round else None
            ),
            "published_rec_ratio_median": (
                _median(published_ratios_round) if published_ratios_round else None
            ),
            "published_rec_ratio_max": (
                max(published_ratios_round) if published_ratios_round else None
            ),
        }
        by_threads: dict[int, list[float]] = {}
        for item in per_round_entries:
            for row in item["rows"]:
                by_threads.setdefault(int(row["threads"]), []).append(float(row["median_ms"]))
        spreads = {
            str(count): (max(values) / min(values) if min(values) > 0 else None)
            for count, values in sorted(by_threads.items())
        }
        spread_values = [value for value in spreads.values() if value is not None]
        sample_spreads_fresh: list[float] = []
        for arm in arms:
            workload = next((w for w in arm["workloads"] if w["key"] == key), None)
            if workload is not None:
                values = [float(v) for v in workload["samples_ms"]]
                if min(values) > 0:
                    sample_spreads_fresh.append(max(values) / min(values))
        noise_floor[key] = {
            "within_round_sample_spread_median": (
                _median(sample_spreads_fresh) if sample_spreads_fresh else None
            ),
            "within_arm_spread_by_threads": spreads,
            "within_arm_spread_median": _median(spread_values) if spread_values else None,
            "within_arm_spread_max": max(spread_values) if spread_values else None,
            "between_arm_margin_median": (
                recommendation_margins[key]["runner_up_ratio_median"]
            ),
            "argmin_is_noise_dominated": (
                bool(
                    spread_values
                    and recommendation_margins[key]["runner_up_ratio_median"] is not None
                    and _median(spread_values)
                    >= float(recommendation_margins[key]["runner_up_ratio_median"])
                )
            ),
        }

    penalty_by_threads: dict[str, Any] = {}
    for spec in specs:
        key = spec["key"]
        per_round_entries = [
            next(x for x in entry["workloads"] if x["key"] == key) for entry in per_round
        ]
        curve: dict[str, Any] = {}
        for count in threads:
            values = []
            for item in per_round_entries:
                row = next((r for r in item["rows"] if int(r["threads"]) == int(count)), None)
                if row is not None:
                    values.append(
                        float(row["median_ms"]) / float(item["recommended"]["best_median_ms"])
                    )
            curve[str(int(count))] = _median(values) if values else None
        penalty_by_threads[key] = curve

    probe_by_threads: dict[str, Any] = {}
    for count in threads:
        values = [
            float(arm["probe"]["effective_parallelism"])
            for arm in arms
            if int(arm["requested_threads"]) == int(count)
        ]
        probe_by_threads[str(int(count))] = _median(values) if values else None
    probe_at_max = probe_by_threads.get(str(max(threads)))
    probe_saturated = bool(
        probe_at_max is not None and float(probe_at_max) < 0.8 * max(threads)
    )
    probe_parallelism = {
        "by_threads": probe_by_threads,
        "at_max_threads": probe_at_max,
        "max_threads": max(threads),
        "saturated": probe_saturated,
    }

    overall = "PASS" if (a1["passed"] and a2["passed"] and a3_pass and a4_pass) else "FAIL"
    if not counting:
        overall = "INCONCLUSIVE"

    a5_per: dict[str, Any] = {}
    for spec in specs:
        published_ratio = float(
            published_block["per_workload"][spec["key"]]["recomputed_penalty_ratio"]
        )
        fresh_ratio = float(a3_per[spec["key"]]["median"])
        ratio_of_ratios = fresh_ratio / published_ratio
        a5_per[spec["key"]] = {
            "published_penalty_ratio": published_ratio,
            "fresh_median_penalty_ratio": fresh_ratio,
            "fresh_over_published": ratio_of_ratios,
            "inside_band": bool(REPRO_BAND[0] <= ratio_of_ratios <= REPRO_BAND[1]),
        }

    loads = [float(a["loadavg_1m"]) for a in arms if a["loadavg_1m"] is not None]
    findings: list[dict[str, Any]] = []
    missing = [field for field in INSTRUMENTATION_FIELDS if field not in published]
    findings.append(
        {
            "id": "A6-published-missing-instrumentation",
            "severity": "moderate" if missing else "informational",
            "missing_fields": missing,
            "summary": (
                f"published evidence omits {len(missing)} of "
                f"{len(INSTRUMENTATION_FIELDS)} instrumentation fields "
                "(effective threads, affinity size, CPU quota, load)"
            ),
        }
    )
    consistency = published_block["internal_consistency"]
    findings.append(
        {
            "id": "A6-published-internal-consistency",
            "severity": "informational" if consistency["consistent"] else "material",
            "consistent": bool(consistency["consistent"]),
            "max_relative_error": float(consistency["max_relative_error"]),
            "summary": (
                "published medians, recommendation and penalty ratio recompute "
                "from the published raw samples"
                if consistency["consistent"]
                else "published derived values do not recompute from the published raw samples"
            ),
        }
    )
    published_ratios = {
        spec["key"]: float(
            published_block["per_workload"][spec["key"]]["recomputed_penalty_ratio"]
        )
        for spec in specs
    }
    guide_range = _guide_range(guide_text)
    if guide_range is None:
        findings.append(
            {
                "id": "A6-guide-headline-range",
                "severity": "moderate",
                "range": None,
                "published_ratios": published_ratios,
                "uncovered": [],
                "summary": "no headline penalty range found in the guide guidance section",
            }
        )
    else:
        uncovered = [
            key
            for key, value in published_ratios.items()
            if not (
                guide_range[0] - GUIDE_RANGE_ROUNDING
                <= value
                <= guide_range[1] + GUIDE_RANGE_ROUNDING
            )
        ]
        findings.append(
            {
                "id": "A6-guide-headline-range",
                "severity": "moderate" if uncovered else "informational",
                "range": guide_range,
                "published_ratios": published_ratios,
                "uncovered": uncovered,
                "summary": (
                    f"guide headline range {guide_range[0]}x-{guide_range[1]}x covers "
                    f"{len(published_ratios) - len(uncovered)} of {len(published_ratios)} "
                    "published workloads"
                ),
            }
        )
    published_max = max(int(t) for t in published["threads"])
    comparable = max(threads) == published_max
    findings.append(
        {
            "id": "A5-reproduction-band",
            "severity": "informational",
            "band": [REPRO_BAND[0], REPRO_BAND[1]],
            "comparable": comparable,
            "full_core_threads": max(threads),
            "published_full_core_threads": published_max,
            "per_workload": a5_per,
            "summary": (
                "fresh median penalty ratio over the published penalty ratio, "
                "against the predeclared reproduction band"
                + (
                    ""
                    if comparable
                    else "; the largest tested thread count differs from the "
                    "published one, so this comparison is not like for like"
                )
            ),
        }
    )
    dominated = [
        key
        for key, value in published_block["per_workload"].items()
        if value["argmin_is_noise_dominated"]
    ]
    findings.append(
        {
            "id": "A6-published-argmin-noise",
            "severity": "material" if dominated else "informational",
            "dominated_workloads": dominated,
            "summary": (
                "the published argmin sits inside its own measurement noise for "
                f"{len(dominated)} of {len(specs)} workloads (within-arm sample spread "
                ">= best-versus-runner-up margin)"
            ),
        }
    )
    findings.append(
        {
            "id": "posthoc-probe-parallelism",
            "severity": "moderate" if probe_saturated else "informational",
            "saturated": probe_saturated,
            "probe_parallelism_at_max_threads": probe_at_max,
            "max_threads": max(threads),
            "loadavg_1m_median": _median(loads) if loads else None,
            "summary": (
                f"the parallel probe reached an effective parallelism of "
                f"{probe_at_max if probe_at_max is None else round(float(probe_at_max), 1)} "
                f"at {max(threads)} threads, so the arms did not have {max(threads)} "
                "cores of effective CPU; the full-core penalty therefore mixes "
                "intra-process thread contention with contention from other work "
                "on the runner"
            ),
        }
    )
    material = [finding["id"] for finding in findings if finding["severity"] == "material"]

    arm_summary = [
        {
            "round": int(arm["round"]),
            "order_index": int(arm["order_index"]),
            "threads": int(arm["requested_threads"]),
            "torch_num_threads": int(arm["torch_num_threads"]),
            "os_threads_peak": int(arm["os_threads_peak"]),
            "probe_median_ms": float(arm["probe"]["median_ms"]),
            "probe_effective_parallelism": float(arm["probe"]["effective_parallelism"]),
            "loadavg_1m": arm["loadavg_1m"],
        }
        for arm in sorted(arms, key=lambda a: (int(a["round"]), int(a["requested_threads"])))
    ]

    return {
        "workload_keys": [spec["key"] for spec in specs],
        "per_round": per_round,
        "arm_summary": arm_summary,
        "loadavg_1m": {
            "min": min(loads) if loads else None,
            "median": _median(loads) if loads else None,
            "max": max(loads) if loads else None,
        },
        "verdicts": {
            "A1_effective_threads": a1,
            "A2_no_quota_throttle": a2,
            "A3_penalty_reproducible": a3,
            "A4_recommendation_stable": a4,
            "overall": overall,
        },
        "published": published_block,
        "recommendation_margins": recommendation_margins,
        "noise_floor": noise_floor,
        "penalty_by_threads": penalty_by_threads,
        "probe_parallelism": probe_parallelism,
        "findings": findings,
        "material_findings": material,
    }


# --------------------------------------------------------------------------
# fail-closed validation
# --------------------------------------------------------------------------
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _benchmark_digest_matches(expected: object) -> bool:
    """Accept the current benchmark or an immutable historical snapshot.

    Thread-effect evidence is bound to the exact source that produced it.
    Later contract fixes must not invalidate that historical measurement, so
    a matching snapshot may satisfy the digest while new runs remain bound to
    the current benchmark path.
    """
    if not isinstance(expected, str):
        return False
    current = ROOT / DEFAULT_BENCH
    if _sha256(current) == expected:
        return True
    for snapshot in ROOT.glob("benchmarks/theme_siteadapt_*_t12_thread_scale_*.py"):
        if snapshot.resolve() == current.resolve():
            continue
        if _sha256(snapshot) == expected:
            return True
    return False


def _validate_series(entry: dict[str, Any], repeats: int, label: str) -> None:
    samples = entry.get("samples_ms")
    cpus = entry.get("cpu_ms")
    _require(
        isinstance(samples, list) and len(samples) == repeats,
        f"{label}: samples_ms must hold {repeats} values",
    )
    _require(
        all(_is_finite(v) and float(v) > 0 for v in samples),
        f"{label}: samples must be positive finite numbers",
    )
    _require(
        isinstance(cpus, list) and len(cpus) == repeats,
        f"{label}: cpu_ms must hold {repeats} values",
    )
    _require(
        all(_is_finite(v) and float(v) >= 0 for v in cpus),
        f"{label}: cpu_ms must be non-negative finite numbers",
    )
    sample_values = [float(v) for v in samples]
    cpu_values = [float(v) for v in cpus]
    for key, value in _stats(sample_values).items():
        stored = entry.get(key)
        _require(
            _is_finite(stored)
            and abs(float(stored) - value) <= FLOAT_TOL * max(1.0, abs(value)),
            f"{label}: {key} does not match the samples",
        )
    expected = _effective_parallelism(sample_values, cpu_values)
    stored_par = entry.get("effective_parallelism")
    _require(
        _is_finite(stored_par)
        and abs(float(stored_par) - expected) <= FLOAT_TOL * max(1.0, abs(expected)),
        f"{label}: effective_parallelism does not match the samples",
    )


def _validate_raw(report: dict[str, Any], specs: list[dict[str, Any]]) -> None:
    _require(report.get("schema") == SCHEMA, f"unexpected schema: {report.get('schema')!r}")
    _require(report.get("benchmark_schema") == BENCH_SCHEMA, "unexpected benchmark schema")
    threads = report.get("threads")
    _require(
        isinstance(threads, list)
        and threads
        and all(_is_int(t) and int(t) >= 1 for t in threads),
        "threads must be a non-empty list of positive integers",
    )
    _require(len({int(t) for t in threads}) == len(threads), "threads must be unique")
    rounds = report.get("rounds")
    repeats = report.get("repeats")
    warmup = report.get("warmup")
    _require(_is_int(rounds) and int(rounds) >= 1, "rounds must be a positive integer")
    _require(_is_int(repeats) and int(repeats) >= 1, "repeats must be a positive integer")
    _require(_is_int(warmup) and int(warmup) >= 0, "warmup must be a non-negative integer")
    _require(_is_int(report.get("seed")), "seed must be an integer")
    allowed = report.get("allowed_cores")
    _require(_is_int(allowed) and int(allowed) >= 1, "allowed_cores must be a positive integer")
    quota = report.get("cpu_quota_cpus")
    _require(
        quota is None or (_is_finite(quota) and float(quota) > 0),
        "cpu_quota_cpus must be null or a positive finite number",
    )
    _require(isinstance(report.get("os_thread_counting"), bool), "os_thread_counting must be a bool")
    loadavg = report.get("loadavg_start")
    _require(
        loadavg is None
        or (isinstance(loadavg, list) and len(loadavg) == 3 and all(_is_finite(v) for v in loadavg)),
        "loadavg_start must be null or three finite numbers",
    )
    for field in ("benchmark_sha256", "published_evidence_sha256", "guide_sha256"):
        value = report.get(field)
        _require(
            isinstance(value, str) and bool(HEX64.match(value)),
            f"{field} must be a 64 character hex digest",
        )
    _require(report.get("benchmark_path") == DEFAULT_BENCH, "benchmark_path must be the published benchmark")
    _require(
        report.get("threads_source") in ("published", "override"),
        "threads_source must be 'published' or 'override'",
    )
    dropped = report.get("dropped_threads")
    _require(
        isinstance(dropped, list) and all(_is_int(t) and int(t) >= 1 for t in dropped),
        "dropped_threads must be a list of positive integers",
    )
    _require(
        report.get("threads_source") != "override" or not dropped,
        "an override thread list cannot drop published thread counts",
    )
    _require(
        report.get("probe_elements") == PROBE_ELEMENTS,
        "probe_elements must equal the predeclared probe size",
    )
    _require(
        _is_finite(report.get("duration_s")) and float(report["duration_s"]) >= 0,
        "duration_s must be a non-negative finite number",
    )
    machine_class = report.get("machine_class")
    _require(machine_class in ("arm64", "x86-64", "other"), "machine_class must be a generic family")
    env = report.get("env")
    _require(
        isinstance(env, dict)
        and set(env) == {"OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES"}
        and all(v is None or isinstance(v, str) for v in env.values()),
        "env must record the three thread environment variables",
    )

    arms = report.get("arms")
    _require(isinstance(arms, list), "arms must be a list")
    _require(
        len(arms) == int(rounds) * len(threads),
        f"arms must hold {int(rounds) * len(threads)} entries",
    )
    seen: set[tuple[int, int]] = set()
    orders: dict[int, list[int]] = {}
    counting = bool(report["os_thread_counting"])
    for index, arm in enumerate(arms):
        label = f"arms[{index}]"
        _require(isinstance(arm, dict), f"{label} must be an object")
        round_index = arm.get("round")
        requested = arm.get("requested_threads")
        _require(_is_int(round_index) and 0 <= int(round_index) < int(rounds), f"{label}: bad round")
        _require(
            _is_int(requested) and int(requested) in [int(t) for t in threads],
            f"{label}: requested_threads must be one of the declared thread counts",
        )
        pair = (int(round_index), int(requested))
        _require(pair not in seen, f"{label}: duplicate round/thread pair {pair}")
        seen.add(pair)
        order_index = arm.get("order_index")
        _require(_is_int(order_index) and int(order_index) >= 0, f"{label}: bad order_index")
        orders.setdefault(int(round_index), []).append(int(order_index))
        _require(
            _is_int(arm.get("torch_num_threads")) and int(arm["torch_num_threads"]) >= 1,
            f"{label}: torch_num_threads must be a positive integer",
        )
        _require(
            _is_int(arm.get("torch_num_interop_threads")) and int(arm["torch_num_interop_threads"]) >= 1,
            f"{label}: torch_num_interop_threads must be a positive integer",
        )
        for field in ("os_threads_before_probe", "os_threads_peak", "os_threads_after_probe"):
            value = arm.get(field)
            _require(_is_int(value) and int(value) >= -1, f"{label}: {field} must be an integer >= -1")
            if counting:
                _require(int(value) >= 1, f"{label}: {field} must be positive when thread counting works")
            else:
                _require(int(value) == -1, f"{label}: {field} must be -1 when thread counting is unavailable")
        load_value = arm.get("loadavg_1m")
        _require(
            load_value is None or _is_finite(load_value),
            f"{label}: loadavg_1m must be null or a finite number",
        )
        _require(arm.get("machine_class") == machine_class, f"{label}: machine_class disagrees")
        _require(
            arm.get("benchmark_sha256") == report["benchmark_sha256"],
            f"{label}: benchmark digest disagrees",
        )
        arm_env = arm.get("env")
        _require(arm_env == env, f"{label}: env disagrees with the report")
        probe = arm.get("probe")
        _require(isinstance(probe, dict), f"{label}: probe must be an object")
        _require(
            _is_int(probe.get("elements")) and int(probe["elements"]) == PROBE_ELEMENTS,
            f"{label}: probe elements must equal the predeclared probe size",
        )
        _validate_series(probe, int(repeats), f"{label}.probe")
        workloads = arm.get("workloads")
        _require(isinstance(workloads, list), f"{label}: workloads must be a list")
        _require(
            [w.get("key") for w in workloads] == [spec["key"] for spec in specs],
            f"{label}: workload keys must match the published workload order",
        )
        for workload, spec in zip(workloads, specs):
            _require(workload.get("kind") == spec["kind"], f"{label}: workload kind mismatch")
            if spec["kind"] == "gemm":
                _require(workload.get("shape") == spec["shape"], f"{label}: workload shape mismatch")
            else:
                _require(
                    workload.get("grid") == spec["grid"] and workload.get("cells") == spec["cells"],
                    f"{label}: workload grid mismatch",
                )
            _validate_series(workload, int(repeats), f"{label}.{spec['key']}")
    for round_index in range(int(rounds)):
        _require(
            sorted(orders.get(round_index, [])) == list(range(len(threads))),
            f"round {round_index}: order_index must be a permutation of the arm positions",
        )


def _assert_close(left: Any, right: Any, path: str = "derived") -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError(f"{path}: key mismatch {sorted(set(left) ^ set(right))}")
        for key in sorted(left):
            _assert_close(left[key], right[key], f"{path}.{key}")
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise ValueError(f"{path}: length {len(left)} != {len(right)}")
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_close(a, b, f"{path}[{index}]")
        return
    if isinstance(left, bool) or isinstance(right, bool):
        if left is not right:
            raise ValueError(f"{path}: {left!r} != {right!r}")
        return
    if (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and _is_finite(left)
        and _is_finite(right)
    ):
        if abs(float(left) - float(right)) > FLOAT_TOL * max(1.0, abs(float(right))):
            raise ValueError(f"{path}: {left!r} != {right!r}")
        return
    if left != right:
        raise ValueError(f"{path}: {left!r} != {right!r}")


def validate_report(
    report: dict[str, Any],
    *,
    published_path: Path,
    guide_path: Path,
) -> dict[str, Any]:
    """Recompute every derived value and fail closed on any inconsistency."""
    _require(isinstance(report, dict), "report must be an object")
    published = _load_json(published_path)
    _validate_published(published)
    specs = _workload_specs(published)
    _require(
        _sha256(published_path) == report.get("published_evidence_sha256"),
        "published evidence digest does not match the file on disk",
    )
    _require(
        _sha256(guide_path) == report.get("guide_sha256"),
        "guide digest does not match the file on disk",
    )
    _require(
        _benchmark_digest_matches(report.get("benchmark_sha256")),
        "benchmark digest does not match the current file or an immutable snapshot",
    )
    _validate_raw(report, specs)
    guide_text = guide_path.read_text(encoding="utf-8")
    recomputed = compute_derived(report, published, guide_text)
    _require("derived" in report, "report has no derived block")
    _assert_close(report["derived"], recomputed)
    return recomputed


# --------------------------------------------------------------------------
# predeclared mutation self-test
# --------------------------------------------------------------------------
def _mutations() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def sample_value_changed(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["samples_ms"][0] *= 1.5

    def samples_short(rep: dict[str, Any]) -> None:
        del rep["arms"][0]["workloads"][0]["samples_ms"][-1]

    def sample_negative(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["samples_ms"][0] = -1.0

    def sample_nan(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["samples_ms"][0] = float("nan")

    def median_changed(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["median_ms"] *= 1.01

    def cpu_ms_negative(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["cpu_ms"][0] = -0.5

    def effective_parallelism_changed(rep: dict[str, Any]) -> None:
        rep["arms"][0]["workloads"][0]["effective_parallelism"] += 1.0

    def probe_sample_changed(rep: dict[str, Any]) -> None:
        rep["arms"][0]["probe"]["samples_ms"][0] *= 2.0

    def recommended_threads_changed(rep: dict[str, Any]) -> None:
        block = rep["derived"]["per_round"][0]["workloads"][0]["recommended"]
        current = int(block["recommended_threads"])
        options = [int(t) for t in rep["threads"] if int(t) != current]
        block["recommended_threads"] = options[0]

    def penalty_ratio_changed(rep: dict[str, Any]) -> None:
        rep["derived"]["per_round"][0]["workloads"][0]["recommended"][
            "full_core_penalty_ratio"
        ] *= 1.05

    def verdict_a3_flipped(rep: dict[str, Any]) -> None:
        block = rep["derived"]["verdicts"]["A3_penalty_reproducible"]
        block["passed"] = not bool(block["passed"])

    def overall_verdict_flipped(rep: dict[str, Any]) -> None:
        block = rep["derived"]["verdicts"]
        block["overall"] = "FAIL" if block["overall"] == "PASS" else "PASS"

    def os_threads_peak_lowered(rep: dict[str, Any]) -> None:
        rep["arms"][0]["os_threads_peak"] = 1

    def quota_below_cores(rep: dict[str, Any]) -> None:
        rep["cpu_quota_cpus"] = 1.0

    def duplicate_arm(rep: dict[str, Any]) -> None:
        rep["arms"].append(copy.deepcopy(rep["arms"][0]))

    def missing_arm(rep: dict[str, Any]) -> None:
        del rep["arms"][0]

    def threads_list_altered(rep: dict[str, Any]) -> None:
        rep["threads"] = list(rep["threads"]) + [max(int(t) for t in rep["threads"]) + 1]

    def threads_bool(rep: dict[str, Any]) -> None:
        rep["threads"][0] = True

    def rounds_mismatch(rep: dict[str, Any]) -> None:
        rep["rounds"] = int(rep["rounds"]) + 1

    def order_index_duplicated(rep: dict[str, Any]) -> None:
        rep["arms"][0]["order_index"] = rep["arms"][1]["order_index"]

    def published_sha256_bad(rep: dict[str, Any]) -> None:
        rep["published_evidence_sha256"] = "0" * 64

    def benchmark_sha256_bad(rep: dict[str, Any]) -> None:
        rep["benchmark_sha256"] = "0" * 64

    def guide_sha256_bad(rep: dict[str, Any]) -> None:
        rep["guide_sha256"] = "0" * 64

    def derived_key_removed(rep: dict[str, Any]) -> None:
        del rep["derived"]["verdicts"]["A1_effective_threads"]

    def workload_key_swapped(rep: dict[str, Any]) -> None:
        first, second = rep["arms"][0]["workloads"][0], rep["arms"][0]["workloads"][1]
        first["key"], second["key"] = second["key"], first["key"]

    def loadavg_nan(rep: dict[str, Any]) -> None:
        rep["arms"][0]["loadavg_1m"] = float("nan")

    def dropped_threads_with_override(rep: dict[str, Any]) -> None:
        rep["threads_source"] = "override"
        rep["dropped_threads"] = [1]

    return [
        ("sample_value_changed", sample_value_changed),
        ("samples_short", samples_short),
        ("sample_negative", sample_negative),
        ("sample_nan", sample_nan),
        ("median_changed", median_changed),
        ("cpu_ms_negative", cpu_ms_negative),
        ("effective_parallelism_changed", effective_parallelism_changed),
        ("probe_sample_changed", probe_sample_changed),
        ("recommended_threads_changed", recommended_threads_changed),
        ("penalty_ratio_changed", penalty_ratio_changed),
        ("verdict_a3_flipped", verdict_a3_flipped),
        ("overall_verdict_flipped", overall_verdict_flipped),
        ("os_threads_peak_lowered", os_threads_peak_lowered),
        ("quota_below_cores", quota_below_cores),
        ("duplicate_arm", duplicate_arm),
        ("missing_arm", missing_arm),
        ("threads_list_altered", threads_list_altered),
        ("threads_bool", threads_bool),
        ("rounds_mismatch", rounds_mismatch),
        ("order_index_duplicated", order_index_duplicated),
        ("published_sha256_bad", published_sha256_bad),
        ("benchmark_sha256_bad", benchmark_sha256_bad),
        ("guide_sha256_bad", guide_sha256_bad),
        ("derived_key_removed", derived_key_removed),
        ("workload_key_swapped", workload_key_swapped),
        ("loadavg_nan", loadavg_nan),
        ("dropped_threads_with_override", dropped_threads_with_override),
    ]


def self_test(
    report: dict[str, Any],
    *,
    published_path: Path,
    guide_path: Path,
) -> dict[str, Any]:
    """Mutate a valid report in every predeclared way; all must be rejected."""
    validate_report(report, published_path=published_path, guide_path=guide_path)
    if len(report["threads"]) < 2 or int(report["rounds"]) < 2:
        raise ValueError("self-test needs at least two thread counts and two rounds")
    results: list[dict[str, str]] = []
    rejected = 0
    survived = 0
    crashes = 0
    for name, mutate in _mutations():
        mutated = copy.deepcopy(report)
        mutate(mutated)
        try:
            validate_report(mutated, published_path=published_path, guide_path=guide_path)
        except ValueError as exc:
            rejected += 1
            results.append({"mutation": name, "verdict": "REJECTED", "reason": str(exc)[:160]})
        except Exception as exc:  # noqa: BLE001 - a crash is a self-test failure
            crashes += 1
            results.append(
                {
                    "mutation": name,
                    "verdict": "CRASH",
                    "reason": f"{type(exc).__name__}: {exc}"[:160],
                }
            )
        else:
            survived += 1
            results.append({"mutation": name, "verdict": "SURVIVED", "reason": ""})
    return {
        "mutations": len(results),
        "rejected": rejected,
        "survived": survived,
        "crashes": crashes,
        "results": results,
    }


# --------------------------------------------------------------------------
# markdown rendering (all numbers injected from the report)
# --------------------------------------------------------------------------
def _fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    derived = report["derived"]
    verdicts = derived["verdicts"]
    a1 = verdicts["A1_effective_threads"]
    a2 = verdicts["A2_no_quota_throttle"]
    a3 = verdicts["A3_penalty_reproducible"]
    a4 = verdicts["A4_recommendation_stable"]
    lines: list[str] = []
    lines.append("# T12 thread-effect audit (independent instrumented re-measurement)")
    lines.append("")
    lines.append(f"- overall verdict: **{verdicts['overall']}**")
    lines.append(f"- machine class: `{report['machine_class']}`")
    lines.append(
        f"- rounds: {report['rounds']} (randomised complete block), repeats: "
        f"{report['repeats']}, warmup: {report['warmup']}, seed: {report['seed']}"
    )
    lines.append(
        f"- thread counts: {', '.join(str(t) for t in report['threads'])} "
        f"(source: {report['threads_source']})"
    )
    lines.append(
        f"- allowed cores: {report['allowed_cores']}, CPU quota: {_fmt(report['cpu_quota_cpus'])}"
    )
    load = derived["loadavg_1m"]
    lines.append(
        f"- 1-minute load during the arms: min {_fmt(load['min'])} / median "
        f"{_fmt(load['median'])} / max {_fmt(load['max'])}"
    )
    lines.append(
        f"- published evidence: `{report['published_evidence_path']}` "
        f"(sha256 `{report['published_evidence_sha256'][:16]}...`)"
    )
    lines.append("")
    lines.append("## Predeclared verdicts")
    lines.append("")
    lines.append("| check | result | evidence |")
    lines.append("|---|---|---|")
    lines.append(
        f"| A1 effective threads | {'PASS' if a1['passed'] else ('INCONCLUSIVE' if a1['inconclusive'] else 'FAIL')} | "
        f"{a1['arms_checked']} arms, {len(a1['violations'])} violations, "
        f"min peak margin {_fmt(a1['min_peak_margin'])} |"
    )
    lines.append(
        f"| A2 no CPU quota throttling | {'PASS' if a2['passed'] else 'FAIL'} | "
        f"quota {_fmt(a2['cpu_quota_cpus'])}, allowed {a2['allowed_cores']}, "
        f"max threads {a2['max_threads']} |"
    )
    lines.append(
        f"| A3 penalty reproduces | {'PASS' if a3['passed'] else 'FAIL'} | "
        f"rounds with ratio > 1: "
        + ", ".join(
            f"{key} {value['rounds_above_one']}/{a3['rounds']}"
            for key, value in a3["per_workload"].items()
        )
        + " |"
    )
    lines.append(
        f"| A4 recommendation stable | {'PASS' if a4['passed'] else 'FAIL'} | "
        f"modal share >= {_fmt(a4['threshold'], 3)}: "
        + ", ".join(
            f"{key} {_fmt(value['modal_share'], 3)}"
            for key, value in a4["per_workload"].items()
        )
        + " |"
    )
    lines.append("")
    lines.append("## Per-workload reproducibility")
    lines.append("")
    lines.append(
        "| workload | published ratio | fresh min | fresh median | fresh max | CV | "
        "modal rec (share) | published rec |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
    published_block = derived["published"]["per_workload"]
    for key in derived["workload_keys"]:
        fresh = a3["per_workload"][key]
        stable = a4["per_workload"][key]
        pub = published_block[key]
        lines.append(
            f"| {key} | {_fmt(pub['recomputed_penalty_ratio'])} | {_fmt(fresh['min'])} | "
            f"{_fmt(fresh['median'])} | {_fmt(fresh['max'])} | {_fmt(fresh['cv'], 3)} | "
            f"{stable['modal_threads']} ({_fmt(stable['modal_share'], 3)}) | "
            f"{_fmt(pub['recomputed_recommended_threads'])} |"
        )
    lines.append("")
    lines.append("## Recommendation stability and noise floor")
    lines.append("")
    lines.append(
        "| workload | fresh rec per round | published rec | published-rec cost "
        "(min/median/max) | runner-up margin (median) | within-arm spread "
        "(median/max) | argmin noise-dominated |"
    )
    lines.append("|---|---|---|---|---:|---:|---|")
    for key in derived["workload_keys"]:
        stable = a4["per_workload"][key]
        margins = derived["recommendation_margins"][key]
        noise = derived["noise_floor"][key]
        lines.append(
            f"| {key} | {', '.join(str(v) for v in stable['recommended_per_round'])} | "
            f"{published_block[key]['recomputed_recommended_threads']} | "
            f"{_fmt(margins['published_rec_ratio_min'], 3)}/"
            f"{_fmt(margins['published_rec_ratio_median'], 3)}/"
            f"{_fmt(margins['published_rec_ratio_max'], 3)} | "
            f"{_fmt(margins['runner_up_ratio_median'], 3)} | "
            f"{_fmt(noise['within_arm_spread_median'], 3)}/"
            f"{_fmt(noise['within_arm_spread_max'], 3)} | "
            f"{_fmt(noise['argmin_is_noise_dominated'])} |"
        )
    lines.append("")
    lines.append("Published evidence, recomputed from its own samples:")
    lines.append("")
    lines.append(
        "| workload | published best | published runner-up | margin | within-arm "
        "sample spread (median/max) | argmin noise-dominated |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for key in derived["workload_keys"]:
        pub = published_block[key]
        lines.append(
            f"| {key} | {pub['recomputed_recommended_threads']} | "
            f"{_fmt(pub['runner_up_threads'])} | {_fmt(pub['runner_up_ratio'], 3)} | "
            f"{_fmt(pub['within_arm_sample_spread_median'], 3)}/"
            f"{_fmt(pub['within_arm_sample_spread_max'], 3)} | "
            f"{_fmt(pub['argmin_is_noise_dominated'])} |"
        )
    lines.append("")
    lines.append("## Penalty curve (median over rounds, relative to the best arm)")
    lines.append("")
    header = " | ".join(str(t) for t in report["threads"])
    lines.append(f"| workload | {header} |")
    lines.append("|---" * (len(report["threads"]) + 1) + "|")
    for key in derived["workload_keys"]:
        curve = derived["penalty_by_threads"][key]
        cells = " | ".join(_fmt(curve.get(str(t)), 3) for t in report["threads"])
        lines.append(f"| {key} | {cells} |")
    lines.append("")
    probe = derived["probe_parallelism"]
    lines.append(
        f"- probe effective parallelism at {probe['max_threads']} threads: "
        f"{_fmt(probe['at_max_threads'], 3)} (saturated: {_fmt(probe['saturated'])})"
    )
    lines.append("")
    lines.append("## Arm instrumentation")
    lines.append("")
    lines.append(
        "| round | threads | torch threads | OS thread peak | probe median ms | "
        "probe parallelism | load |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for arm in derived["arm_summary"]:
        lines.append(
            f"| {arm['round']} | {arm['threads']} | {arm['torch_num_threads']} | "
            f"{arm['os_threads_peak']} | {_fmt(arm['probe_median_ms'])} | "
            f"{_fmt(arm['probe_effective_parallelism'], 3)} | {_fmt(arm['loadavg_1m'], 3)} |"
        )
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    for finding in derived["findings"]:
        lines.append(f"- **{finding['id']}** ({finding['severity']}): {finding['summary']}")
        if finding["id"] == "A6-guide-headline-range" and finding.get("range"):
            lines.append(
                f"  - range {_fmt(finding['range'][0])}x-{_fmt(finding['range'][1])}x, "
                f"uncovered workloads: {', '.join(finding['uncovered']) or 'none'}"
            )
        if finding["id"] == "A5-reproduction-band":
            for key, value in finding["per_workload"].items():
                lines.append(
                    f"  - {key}: fresh/published {_fmt(value['fresh_over_published'], 3)} "
                    f"(inside band: {_fmt(value['inside_band'])})"
                )
    a5_finding = next(f for f in derived["findings"] if f["id"] == "A5-reproduction-band")
    lines.append("")
    lines.append("## Interpretation limits")
    lines.append("")
    lines.append(
        "- the re-measurement runs on the runner that produced this report; the "
        "published table was produced on its own runner and the absolute medians "
        "are not expected to match"
    )
    lines.append(
        "- the penalty ratio is a ratio of medians of a small sample; the CV column "
        "reports round-to-round spread, not a formal significance test"
    )
    lines.append(
        "- A3 can only fail when the largest tested thread count is also the fastest "
        "arm (or ties with it), because the ratio is defined against the best arm"
    )
    lines.append(
        "- every timed sample additionally reads the process CPU clock twice, which "
        "adds a sub-microsecond overhead the published benchmark does not pay"
    )
    lines.append(
        "- the OS thread peak includes the sampler thread itself and is measured "
        "during the parallel probe, not during the workloads"
    )
    lines.append(
        "- arms are subprocesses, so the thread pool is created inside each arm; "
        "the probe is measured before the workloads and the OS thread peak is "
        "sampled during the probe only"
    )
    lines.append(
        f"- the largest tested thread count is {a5_finding['full_core_threads']}; the "
        f"published table uses {a5_finding['published_full_core_threads']}"
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="T12 thread-effect audit")
    parser.add_argument("--published", type=Path, default=ROOT / DEFAULT_PUBLISHED)
    parser.add_argument("--guide", type=Path, default=ROOT / DEFAULT_GUIDE)
    parser.add_argument("--threads", type=int, nargs="+", default=None)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    parser.add_argument("--max-duration-s", type=float, default=None)
    parser.add_argument("--worker", type=int, default=None)
    parser.add_argument("--validate", type=Path, default=None)
    parser.add_argument("--self-test", dest="self_test", type=Path, default=None)
    parser.add_argument(
        "--recompute",
        type=Path,
        default=None,
        help="recompute the derived block of an existing report without re-measuring",
    )
    args = parser.parse_args()

    if args.worker is not None:
        if args.out is None:
            raise SystemExit("--worker requires --out")
        return _worker_main(
            args.worker, args.repeats, args.warmup, args.seed, args.published, args.out
        )
    if args.validate is not None:
        derived = validate_report(
            _load_json(args.validate), published_path=args.published, guide_path=args.guide
        )
        print(
            json.dumps(
                {
                    "validated": True,
                    "overall": derived["verdicts"]["overall"],
                    "material_findings": derived["material_findings"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    if args.recompute is not None:
        report = _load_json(args.recompute)
        published = _load_json(args.published)
        _validate_published(published)
        guide_text = args.guide.read_text(encoding="utf-8")
        report["derived"] = compute_derived(report, published, guide_text)
        validate_report(report, published_path=args.published, guide_path=args.guide)
        text = json.dumps(report, indent=2, ensure_ascii=False)
        if args.out is not None:
            args.out.write_text(text, encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            print(text)
        if args.md_out is not None:
            args.md_out.write_text(render_markdown(report), encoding="utf-8")
            print(f"wrote {args.md_out}")
        return 0
    if args.self_test is not None:
        summary = self_test(
            _load_json(args.self_test),
            published_path=args.published,
            guide_path=args.guide,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary["survived"] == 0 and summary["crashes"] == 0 else 1

    report = run_audit(
        threads=args.threads,
        rounds=args.rounds,
        repeats=args.repeats,
        warmup=args.warmup,
        seed=args.seed,
        published_path=args.published,
        guide_path=args.guide,
        max_duration_s=args.max_duration_s,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)
    if args.md_out is not None:
        args.md_out.write_text(render_markdown(report), encoding="utf-8")
        print(f"wrote {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
