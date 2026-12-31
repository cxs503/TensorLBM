"""Independent adversarial audit of the merged AD micro benchmark (AD_APP / T13-audit).

Subject (read-only for this audit; never modified by it):

* ``examples/theme-adapp-1231-1231-59_ad_micro_bench.py`` -- the benchmark script
* ``tests/test_theme_adapp_1231_1231_59_ad_micro_bench.py`` -- its 4 tests
* ``docs/schemas/ad_micro_bench_result.json`` -- the declared result schema
* ``docs/evidence/ad_micro_bench/theme-adapp-1231-1231-59_result.json`` -- the committed result

The audit re-runs the subject, measures what the subject does not measure (whole-script
wall clock, process peak RSS), checks whether the declared schema is enforced anywhere,
and drives a pre-declared mutation matrix through the subject's gate to see whether the
gate is fail-closed.  Every mutation is a runtime monkeypatch inside this process; no
repository file is changed.  A hardened gate is included as a remediation demonstrator;
it is *not* wired into the subject and is not a CI gate.

Run from the repository root (each part writes one JSON fragment into ``--out``)::

    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py repro --out docs/theme-adapp-1231-1450-03
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py coldstart --out docs/theme-adapp-1231-1450-03 --n 7
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py schema --out docs/theme-adapp-1231-1450-03
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py ladder --out docs/theme-adapp-1231-1450-03
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py kink --out docs/theme-adapp-1231-1450-03 --n 81
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py mutation --out docs/theme-adapp-1231-1450-03 --id M3
    PYTHONPATH=src python3 tools/theme-adapp-1231-1450-03_micro_bench_audit.py merge --out docs/theme-adapp-1231-1450-03
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "examples" / "theme-adapp-1231-1231-59_ad_micro_bench.py"
TEST_PATH = ROOT / "tests" / "test_theme_adapp_1231_1231_59_ad_micro_bench.py"
SCHEMA_PATH = ROOT / "docs" / "schemas" / "ad_micro_bench_result.json"
RESULT_PATH = ROOT / "docs" / "evidence" / "ad_micro_bench" / "theme-adapp-1231-1231-59_result.json"

PARAM = "l_over_d_mult"
NUMERIC_KEYS = ("cd", "ad_grad", "fd_grad", "rel_err")
TIMING_KEYS = ("forward_s", "backward_s", "total_s")
DEFAULTS = {
    "L": 12.0,
    "n_steps": 10,
    "re": 1000.0,
    "u_in": 0.06,
    "rho0": 1.0,
    "dtype": "float64",
    "device": "cpu",
    "fd_h": 1e-3,
    "rel_err_max": 1e-4,
}
# Pre-declared pin tolerance of the hardened gate (relative), chosen so that legitimate
# last-bit variation across thread counts / BLAS builds stays inside the band while a
# common-mode defect (normalisation, viscosity, force functional) is far outside it.
PIN_RTOL = 1e-9
PIN_ATOL = 1e-12
WALL_LIMIT_S = 10.0
LADDER_H = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-6)
LADDER_H_FOURTH = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
# The audit caps itself at this many intra-op threads (resource discipline of the audit).
AUDIT_THREADS = 8
THREAD_SWEEP = (AUDIT_THREADS, 1, 2, 4)


# --------------------------------------------------------------------------- helpers
def load_bench() -> Any:
    """Import the subject benchmark script as a module (no file is changed)."""
    spec = importlib.util.spec_from_file_location("ad_micro_bench_subject", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def committed_result() -> dict:
    return json.loads(RESULT_PATH.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_minimal(doc: Any, schema: dict) -> list[str]:
    """Dependency-free validator for the subset of JSON Schema used by the subject.

    Supports ``type`` (object/string/number/integer/boolean/array), ``required``,
    ``properties``, ``additionalProperties: false``, ``enum``, ``minimum`` and
    ``exclusiveMinimum`` -- everything the subject schema and the hardened schema use.
    """
    errors: list[str] = []
    expected = schema.get("type")
    if expected == "object" and not isinstance(doc, dict):
        return [f"root: expected object, got {type(doc).__name__}"]
    if expected == "number" and not _is_number(doc):
        return [f"expected number, got {type(doc).__name__}"]
    if expected == "integer" and not (isinstance(doc, int) and not isinstance(doc, bool)):
        return [f"expected integer, got {type(doc).__name__}"]
    if expected == "string" and not isinstance(doc, str):
        return [f"expected string, got {type(doc).__name__}"]
    if expected == "boolean" and not isinstance(doc, bool):
        return [f"expected boolean, got {type(doc).__name__}"]
    if expected == "array" and not isinstance(doc, list):
        return [f"expected array, got {type(doc).__name__}"]
    if "enum" in schema and doc not in schema["enum"]:
        errors.append(f"value {doc!r} not in enum {schema['enum']!r}")
    if _is_number(doc):
        if "minimum" in schema and doc < schema["minimum"]:
            errors.append(f"value {doc!r} below minimum {schema['minimum']!r}")
        if "exclusiveMinimum" in schema and doc <= schema["exclusiveMinimum"]:
            errors.append(f"value {doc!r} not above exclusiveMinimum {schema['exclusiveMinimum']!r}")
    if isinstance(doc, dict):
        for key in schema.get("required", []):
            if key not in doc:
                errors.append(f"missing required property {key!r}")
        props = schema.get("properties", {})
        for key, value in doc.items():
            if key in props:
                for sub in validate_minimal(value, props[key]):
                    errors.append(f"{key}: {sub}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"additional property {key!r} is not allowed")
    if isinstance(doc, list) and "items" in schema:
        for idx, value in enumerate(doc):
            for sub in validate_minimal(value, schema["items"]):
                errors.append(f"[{idx}]: {sub}")
    return errors


def strict_schema() -> dict:
    """The subject schema hardened: closed object, numeric bounds, measured fields required."""
    base = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    schema = copy.deepcopy(base)
    schema["additionalProperties"] = False
    bounds = {
        "L": {"exclusiveMinimum": 0},
        "n_steps": {"minimum": 1},
        "re": {"exclusiveMinimum": 0},
        "u_in": {"exclusiveMinimum": 0},
        "rho0": {"exclusiveMinimum": 0},
        "fd_h": {"exclusiveMinimum": 0},
        "rel_err_max": {"exclusiveMinimum": 0},
        "forward_s": {"minimum": 0},
        "backward_s": {"minimum": 0},
        "total_s": {"exclusiveMinimum": 0},
        "rel_err": {"minimum": 0},
    }
    for key, extra in bounds.items():
        schema["properties"][key].update(extra)
    schema["properties"].update(
        {
            "grad_is_none": {"type": "boolean"},
            "mults_used_fd": {"type": "array", "items": {"type": "string"}},
            "wall_full_s": {"type": "number", "exclusiveMinimum": 0},
            "peak_rss_kb": {"type": "number", "exclusiveMinimum": 0},
        }
    )
    schema["required"] = list(base["required"]) + [
        "grad_is_none",
        "mults_used_fd",
        "wall_full_s",
        "peak_rss_kb",
    ]
    return schema


def hardened_verdict(
    record: dict,
    *,
    pinned: dict | None,
    wall_s: float,
    peak_rss_kb: float | None,
) -> dict:
    """Remediation demonstrator: a gate that is closed against the subject's blind spots.

    ``pinned=None`` skips the pinned-value checks (used for a case that has no committed
    baseline, e.g. a non-default multiplier set); every skipped check is reported.
    """
    checks: dict[str, bool] = {}
    checks["rel_err_below_threshold"] = bool(record["rel_err"] < record["rel_err_max"])
    checks["gradient_present_and_nonzero"] = bool(
        (not record["grad_is_none"]) and record["ad_grad"] != 0.0
    )
    if pinned is not None:
        for key in ("cd", "ad_grad", "fd_grad"):
            tol = PIN_RTOL * max(abs(pinned[key]), 1e-12) + PIN_ATOL
            checks[f"pinned_{key}"] = bool(abs(record[key] - pinned[key]) <= tol)
    checks["strict_schema"] = len(validate_minimal(record, strict_schema())) == 0
    checks["wall_le_limit"] = bool(wall_s <= WALL_LIMIT_S)
    checks["peak_rss_recorded"] = bool(peak_rss_kb is not None and peak_rss_kb > 0)
    return {
        "verdict": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "failed": sorted(k for k, ok in checks.items() if not ok),
        "pinned_skipped": pinned is None,
    }


def hardened_run(bench: Any, *, mults: dict | None = None, **overrides: Any) -> dict:
    """The subject's measurement, with the FD reference built from the *same* geometry.

    Differences from the subject's ``run_micro_bench``: the FD path keeps every multiplier
    of the AD geometry, a missing gradient is reported instead of raising, and the record
    carries the fields the hardened schema requires.
    """
    kw = dict(DEFAULTS)
    kw.update(overrides)
    cfg = bench.SuboffAdConfig(
        L=kw["L"],
        n_steps=kw["n_steps"],
        re=kw["re"],
        u_in=kw["u_in"],
        rho0=kw["rho0"],
        device=kw["device"],
        dtype=kw["dtype"],
        checkpoint=True,
        mults=dict(mults or {}),
    )
    t0 = time.perf_counter()
    geom = bench.SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = bench.suboff_bare_hull_rollout(geom, cfg)
    loss = bench.suboff_drag_loss(run, cfg)
    forward_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    loss.backward()
    backward_s = time.perf_counter() - t1
    grad = getattr(geom.params, PARAM).grad
    grad_is_none = grad is None
    ad_grad = 0.0 if grad_is_none else float(grad.detach().item())
    cd = float(loss.detach().item())
    h = kw["fd_h"]
    base = dict(cfg.mults)
    cd_plus = bench._cd_for({**base, PARAM: 1.0 + h}, cfg)
    cd_minus = bench._cd_for({**base, PARAM: 1.0 - h}, cfg)
    fd_grad = (cd_plus - cd_minus) / (2.0 * h)
    rel_err = abs(ad_grad - fd_grad) / max(abs(ad_grad), 1e-30)
    record = {
        "case": "ad_micro_bench",
        "L": kw["L"],
        "n_steps": kw["n_steps"],
        "re": kw["re"],
        "u_in": kw["u_in"],
        "rho0": kw["rho0"],
        "dtype": kw["dtype"],
        "device": kw["device"],
        "fd_h": h,
        "rel_err_max": kw["rel_err_max"],
        "forward_s": forward_s,
        "backward_s": backward_s,
        "total_s": forward_s + backward_s,
        "cd": cd,
        "ad_grad": ad_grad,
        "fd_grad": fd_grad,
        "rel_err": rel_err,
        "verdict": "PASS" if rel_err < kw["rel_err_max"] else "FAIL",
        "grad_is_none": grad_is_none,
        "mults_used_fd": sorted(base),
        "wall_full_s": 0.0,  # filled by the caller (whole-run wall clock)
        "peak_rss_kb": 0.0,  # filled by the caller (process peak)
    }
    return record


# --------------------------------------------------------------------------- parts
def part_repro(args: argparse.Namespace) -> None:
    bench = load_bench()
    committed = committed_result()
    default_threads = torch.get_num_threads()
    rows = []
    # Every thread count is explicit: the audit caps itself at AUDIT_THREADS intra-op
    # threads and never runs at the runner's default thread count.
    for threads in THREAD_SWEEP:
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        rec = bench.run_micro_bench()
        wall = time.perf_counter() - t0
        rows.append(
            {
                "threads": torch.get_num_threads(),
                "function_wall_s": wall,
                "verdict": rec["verdict"],
                "values": {k: rec[k] for k in NUMERIC_KEYS},
                "timing": {k: rec[k] for k in TIMING_KEYS},
                "bitwise_equal_to_committed": {
                    k: repr(rec[k]) == repr(committed[k]) for k in NUMERIC_KEYS
                },
                "rel_diff_vs_committed": {
                    k: abs(rec[k] - committed[k]) / max(abs(committed[k]), 1e-300)
                    for k in NUMERIC_KEYS
                },
            }
        )
    torch.set_num_threads(default_threads)
    payload = {
        "part": "repro",
        "committed": {k: committed[k] for k in NUMERIC_KEYS},
        "committed_timing": {k: committed[k] for k in TIMING_KEYS},
        "threads_at_part_start": default_threads,
        "logical_cpus": os.cpu_count(),
        "torch_version": torch.__version__,
        "rows": rows,
    }
    write_json(Path(args.out) / "repro.json", payload)
    print("repro rows:", len(rows))


def _run_subject_script(out_json: Path, env_extra: dict[str, str]) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.update(env_extra)
    cmd = [sys.executable, str(BENCH_PATH.relative_to(ROOT)), "--out", str(out_json)]
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        _, status, ru = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
        proc.returncode = os.waitstatus_to_exitcode(status)
        fo.seek(0)
        fe.seek(0)
        stdout = fo.read().decode("utf-8", "replace")
        stderr = fe.read().decode("utf-8", "replace")
    parsed = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    return {
        "wall_s": wall,
        "rc": proc.returncode,
        "maxrss_kb": ru.ru_maxrss,
        "user_s": ru.ru_utime,
        "sys_s": ru.ru_stime,
        "total_s": parsed.get("total_s"),
        "forward_s": parsed.get("forward_s"),
        "backward_s": parsed.get("backward_s"),
        "verdict": parsed.get("verdict"),
        "rel_err": parsed.get("rel_err"),
        "stdout_tail": stdout.strip().splitlines()[-1:] if stdout.strip() else [],
        "stderr_tail": stderr.strip().splitlines()[-1:] if stderr.strip() else [],
    }


def _run_import_baseline(env_extra: dict[str, str]) -> dict:
    """Process peak RSS of importing the subject's dependencies only (no rollout)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.update(env_extra)
    code = (
        "import resource, sys; sys.path.insert(0, 'src'); "
        "import torch, tensorlbm.suboff_ad; "
        "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"
    )
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        t0 = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=fo, stderr=fe, env=env)
        _, status, ru = os.wait4(proc.pid, 0)
        wall = time.perf_counter() - t0
        proc.returncode = os.waitstatus_to_exitcode(status)
        fo.seek(0)
        tail = fo.read().decode("utf-8", "replace").strip().splitlines()[-1:]
    return {"wall_s": wall, "rc": proc.returncode, "maxrss_kb": ru.ru_maxrss, "stdout_tail": tail}


def _summarise_runs(runs: list[dict]) -> dict:
    walls = sorted(r["wall_s"] for r in runs)
    totals = sorted(r["total_s"] for r in runs if r["total_s"] is not None)
    rss = sorted(r["maxrss_kb"] for r in runs)

    def stats(values: list[float]) -> dict:
        if not values:
            return {"n": 0}
        return {
            "n": len(values),
            "min": values[0],
            "median": statistics.median(values),
            "max": values[-1],
        }

    return {
        "n_runs": len(runs),
        "all_rc_zero": all(r["rc"] == 0 for r in runs),
        "wall_s": stats(walls),
        "total_s": stats(totals),
        "maxrss_kb": stats(rss),
        "wall_all_le_limit": all(w <= WALL_LIMIT_S for w in walls),
        "total_s_all_le_limit": all(t <= WALL_LIMIT_S for t in totals),
        "fd_and_import_overhead_s_median": (
            statistics.median(walls) - statistics.median(totals) if totals else None
        ),
    }


def part_coldstart(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    thread_sets = [int(t) for t in args.threads.split(",") if t.strip()]
    groups = {}
    with tempfile.TemporaryDirectory() as tmp:
        for idx, threads in enumerate(thread_sets):
            env_extra = {"OMP_NUM_THREADS": str(threads)}
            # the first entry is the primary group (audit thread cap) and gets --n runs
            n = args.n if idx == 0 else args.n_threads
            baseline = _run_import_baseline(env_extra)
            runs = []
            for i in range(n):
                runs.append(_run_subject_script(Path(tmp) / f"run_{threads}_{i}.json", env_extra))
            key = f"threads_{threads}"
            summary = _summarise_runs(runs)
            summary["import_baseline_maxrss_kb"] = baseline["maxrss_kb"]
            summary["rollout_own_rss_kb_median"] = (
                summary["maxrss_kb"]["median"] - baseline["maxrss_kb"]
            )
            groups[key] = {
                "omp_num_threads": threads,
                "primary": idx == 0,
                "runs": runs,
                "summary": summary,
                "import_baseline": baseline,
            }
    for key, group in groups.items():
        payload = {
            "part": "coldstart",
            "command": "python examples/theme-adapp-1231-1231-59_ad_micro_bench.py --out <tmp>",
            "thread_cap_note": "every run sets OMP_NUM_THREADS explicitly; the first group is the audit thread cap",
            "wall_limit_s": WALL_LIMIT_S,
            "group": key,
            "omp_num_threads": group["omp_num_threads"],
            "primary": group["primary"],
            "runs": group["runs"],
            "summary": group["summary"],
            "import_baseline": group["import_baseline"],
        }
        write_json(Path(args.out) / ("coldstart_" + key + ".json"), payload)
        s = group["summary"]
        print(
            key,
            "wall",
            s["wall_s"],
            "total_s",
            s["total_s"],
            "rss_kb",
            s["maxrss_kb"],
            "baseline_kb",
            s["import_baseline_maxrss_kb"],
        )


def part_schema(args: argparse.Namespace) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    committed = committed_result()
    props = schema.get("properties", {})
    bench_text = BENCH_PATH.read_text(encoding="utf-8")
    test_text = TEST_PATH.read_text(encoding="utf-8")
    schema_name = SCHEMA_PATH.name
    references = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix not in (".py", ".md", ".json", ".txt", ".yml", ".yaml", ".toml", ".cfg"):
            continue
        try:
            if path.stat().st_size > 1_000_000:
                continue
            if schema_name in path.read_text(encoding="utf-8", errors="ignore"):
                references.append(str(path.relative_to(ROOT)))
        except OSError:
            continue
    static = {
        "schema_file": str(SCHEMA_PATH.relative_to(ROOT)),
        "additionalProperties": schema.get("additionalProperties", "absent"),
        "numeric_properties": sorted(k for k, v in props.items() if v.get("type") in ("number", "integer")),
        "numeric_properties_without_bounds": sorted(
            k
            for k, v in props.items()
            if v.get("type") in ("number", "integer")
            and not any(b in v for b in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"))
        ),
        "schema_referenced_by_subject_script": schema_name in bench_text,
        "schema_referenced_by_subject_test": schema_name in test_text,
        "validator_import_in_subject_script": "jsonschema" in bench_text,
        "validator_import_in_subject_test": "jsonschema" in test_text,
        "repo_files_referencing_schema": references,
        "committed_result_errors": validate_minimal(committed, schema),
    }
    invalid_docs = {
        "extra_property_peak_rss_mb": {**committed, "peak_rss_mb": 123.0},
        "wrong_type_n_steps_string": {**committed, "n_steps": "10"},
        "negative_total_s": {**committed, "total_s": -1.0},
        "illegal_verdict_OK": {**committed, "verdict": "OK"},
    }
    required = schema["required"]
    probes = {}
    for name, doc in invalid_docs.items():
        errors = validate_minimal(doc, schema)
        probes[name] = {
            "schema_errors": errors,
            "schema_accepts": len(errors) == 0,
            "subject_test_key_presence_accepts": all(k in doc for k in required),
            "subject_script_validates_output": static["schema_referenced_by_subject_script"],
        }
    strict = strict_schema()
    strict_probes = {
        name: {
            "strict_schema_errors": validate_minimal(doc, strict),
            "strict_schema_accepts": len(validate_minimal(doc, strict)) == 0,
        }
        for name, doc in invalid_docs.items()
    }
    control = {
        **committed,
        "grad_is_none": False,
        "mults_used_fd": [],
        "wall_full_s": 1.0,
        "peak_rss_kb": 1.0,
    }
    payload = {
        "part": "schema",
        "static": static,
        "probes": probes,
        "strict_probes": strict_probes,
        "strict_schema_accepts_control": len(validate_minimal(control, strict)) == 0,
        "strict_schema_control_errors": validate_minimal(control, strict),
    }
    write_json(Path(args.out) / "schema.json", payload)
    print("schema probes:", {k: v["schema_accepts"] for k, v in probes.items()})


def part_ladder(args: argparse.Namespace) -> None:
    bench = load_bench()
    cfg = bench.SuboffAdConfig(
        L=DEFAULTS["L"],
        n_steps=DEFAULTS["n_steps"],
        re=DEFAULTS["re"],
        u_in=DEFAULTS["u_in"],
        rho0=DEFAULTS["rho0"],
        device=DEFAULTS["device"],
        dtype=DEFAULTS["dtype"],
        checkpoint=True,
    )
    geom = bench.SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = bench.suboff_bare_hull_rollout(geom, cfg)
    loss = bench.suboff_drag_loss(run, cfg)
    loss.backward()
    ad_grad = float(getattr(geom.params, PARAM).grad.detach().item())
    cd = float(loss.detach().item())
    rows = []
    for h in LADDER_H:
        cp = bench._cd_for({PARAM: 1.0 + h}, cfg)
        cm = bench._cd_for({PARAM: 1.0 - h}, cfg)
        fd2 = (cp - cm) / (2.0 * h)
        row = {
            "h": h,
            "cd_plus": cp,
            "cd_minus": cm,
            "fd2": fd2,
            "rel_err_fd2": abs(ad_grad - fd2) / abs(ad_grad),
            "abs_err_fd2": abs(ad_grad - fd2),
        }
        if h in LADDER_H_FOURTH:
            c2p = bench._cd_for({PARAM: 1.0 + 2.0 * h}, cfg)
            c2m = bench._cd_for({PARAM: 1.0 - 2.0 * h}, cfg)
            fd4 = (-c2p + 8.0 * cp - 8.0 * cm + c2m) / (12.0 * h)
            row["fd4"] = fd4
            row["rel_err_fd4"] = abs(ad_grad - fd4) / abs(ad_grad)
            row["abs_err_fd4"] = abs(ad_grad - fd4)
        rows.append(row)

    def slope(hs: list[float], errs: list[float]) -> float | None:
        if len(hs) < 2 or any(e <= 0 for e in errs):
            return None
        xs = [math.log(h) for h in hs]
        ys = [math.log(e) for e in errs]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        return sxy / sxx if sxx > 0 else None

    big = [r for r in rows if r["h"] >= 1e-2]
    big4 = [r for r in rows if "fd4" in r and r["h"] >= 1e-2]
    # Post-hoc range (declared as such): the pre-declared h >= 1e-2 window turns out to be
    # outside the asymptotic regime, so the order is also fitted over 3e-3 >= h >= 3e-4.
    asym = [r for r in rows if 3e-4 <= r["h"] <= 3e-3]
    asym4 = [r for r in rows if "fd4" in r and r["h"] <= 3e-3]
    best = min(rows, key=lambda r: r["rel_err_fd2"])
    best4 = min((r for r in rows if "fd4" in r), key=lambda r: r["rel_err_fd4"])
    at_gate_h = next(r for r in rows if r["h"] == DEFAULTS["fd_h"])
    payload = {
        "part": "ladder",
        "cd": cd,
        "ad_grad": ad_grad,
        "fd_h_of_subject": DEFAULTS["fd_h"],
        "rel_err_max_of_subject": DEFAULTS["rel_err_max"],
        "rows": rows,
        "slope_abs_err_fd2_h_ge_1e-2": slope([r["h"] for r in big], [r["abs_err_fd2"] for r in big]),
        "slope_abs_err_fd4_h_ge_1e-2": slope(
            [r["h"] for r in big4], [r["abs_err_fd4"] for r in big4]
        ),
        "slope_abs_err_fd2_asymptotic_3e-4_to_3e-3": slope(
            [r["h"] for r in asym], [r["abs_err_fd2"] for r in asym]
        ),
        "slope_abs_err_fd4_asymptotic_1e-3_to_3e-3": slope(
            [r["h"] for r in asym4], [r["abs_err_fd4"] for r in asym4]
        ),
        "slope_fit_note": "h >= 1e-2 is the pre-declared window; 3e-4..3e-3 is a post-hoc asymptotic window",
        "best_fd2": {"h": best["h"], "rel_err": best["rel_err_fd2"], "fd2": best["fd2"]},
        "best_fd4": {"h": best4["h"], "rel_err": best4["rel_err_fd4"], "fd4": best4["fd4"]},
        "rel_err_at_subject_h": at_gate_h["rel_err_fd2"],
        "gate_margin_at_subject_h": DEFAULTS["rel_err_max"] / at_gate_h["rel_err_fd2"],
        "gate_margin_at_best_h": DEFAULTS["rel_err_max"] / best["rel_err_fd2"],
    }
    write_json(Path(args.out) / "ladder.json", payload)
    print("ladder best:", payload["best_fd2"], "slope2:", payload["slope_abs_err_fd2_h_ge_1e-2"])


def part_kink(args: argparse.Namespace) -> None:
    """Is the drag objective smooth in the shape parameter at this resolution?

    A fine forward sweep of ``l_over_d_mult`` (no backward, no FD stencil) with divided
    differences of the window-mean drag.  A smooth objective gives divided differences that
    approach the AD gradient linearly in the sweep step; kinks (piecewise-smooth SDF /
    band-plan geometry) give spikes that do not shrink with the step.
    """
    import tensorlbm.suboff_ad as sa
    from tensorlbm.gemm_step import band_plan

    bench = load_bench()
    cfg = bench.SuboffAdConfig(
        L=DEFAULTS["L"],
        n_steps=DEFAULTS["n_steps"],
        re=DEFAULTS["re"],
        u_in=DEFAULTS["u_in"],
        rho0=DEFAULTS["rho0"],
        device=DEFAULTS["device"],
        dtype=DEFAULTS["dtype"],
        checkpoint=True,
    )
    geom = bench.SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = bench.suboff_bare_hull_rollout(geom, cfg)
    loss = bench.suboff_drag_loss(run, cfg)
    loss.backward()
    ad_grad = float(getattr(geom.params, PARAM).grad.detach().item())

    # geometry resolution diagnostic at the nominal parameter
    with torch.no_grad():
        w0 = geom.fluid_weight(cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device=torch.device(cfg.device))
        s0 = (1.0 - w0).detach()
        plan0 = band_plan(s0)
    geometry = {
        "grid": [cfg.grid.nz, cfg.grid.ny, cfg.grid.nx],
        "solid_weight_max": float(s0.max()),
        "cells_solid_gt_half": int((s0 > 0.5).sum()),
        "cells_solid_gt_0": int((s0 > 0).sum()),
        "band_plan_bb": [[sl.start, sl.stop] for sl in plan0.bb] if plan0.bb is not None else None,
        "band_plan_full": bool(plan0.full),
    }

    n = args.n
    half = args.half
    xs = [1.0 + half * (-1.0 + 2.0 * i / (n - 1)) for i in range(n)]
    cds = [bench._cd_for({PARAM: x}, cfg) for x in xs]
    step = xs[1] - xs[0]
    slopes = [(cds[i + 1] - cds[i]) / step for i in range(n - 1)]
    rel_dev = [abs(s - ad_grad) / abs(ad_grad) for s in slopes]
    second = [
        (slopes[i + 1] - slopes[i]) / step for i in range(len(slopes) - 1)
    ]
    central = [(cds[i + 1] - cds[i - 1]) / (2.0 * step) for i in range(1, n - 1)]
    central_rel_dev = [abs(c - ad_grad) / abs(ad_grad) for c in central]
    mid = (n - 1) // 2
    abs_second = sorted(abs(v) for v in second)
    smooth_ratio = abs_second[-1] / abs_second[len(abs_second) // 2] if abs_second else None
    payload = {
        "part": "kink",
        "param": PARAM,
        "n_points": n,
        "half_width": half,
        "step": step,
        "ad_grad": ad_grad,
        "xs": xs,
        "cd": cds,
        "divided_difference_slopes": slopes,
        "rel_dev_from_ad": rel_dev,
        "slope_min": min(slopes),
        "slope_max": max(slopes),
        "slope_median": statistics.median(slopes),
        "rel_dev_max": max(rel_dev),
        "rel_dev_median": statistics.median(rel_dev),
        "n_intervals_rel_dev_gt_1e-3": sum(1 for d in rel_dev if d > 1e-3),
        "n_intervals_rel_dev_gt_1e-2": sum(1 for d in rel_dev if d > 1e-2),
        "second_divided_difference_absmax": max(abs(v) for v in second),
        "second_divided_difference_median": statistics.median(abs_second),
        "second_divided_difference_max_over_median": smooth_ratio,
        "central_difference_at_nominal": central[mid - 1],
        "central_rel_dev_at_nominal": central_rel_dev[mid - 1],
        "central_rel_dev_max": max(central_rel_dev),
        "central_rel_dev_median": statistics.median(central_rel_dev),
        "reading": (
            "forward divided differences deviate from the AD gradient by the curvature term "
            "(f''/2)*step; central differences and the bounded second-difference ratio are the "
            "smoothness evidence, a kink would show as a second-difference spike"
        ),
        "geometry": geometry,
    }
    write_json(Path(args.out) / "kink.json", payload)
    print(
        "kink: step",
        step,
        "rel_dev max/median",
        payload["rel_dev_max"],
        payload["rel_dev_median"],
        "intervals>1e-3:",
        payload["n_intervals_rel_dev_gt_1e-3"],
        "s_max",
        geometry["solid_weight_max"],
    )


class _Patch:
    """Minimal attribute patch list with restore (no repository file is touched)."""

    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any, bool]] = []

    def set(self, obj: Any, name: str, value: Any) -> None:
        had = hasattr(obj, name)
        old = getattr(obj, name, None)
        setattr(obj, name, value)
        self._undo.append((obj, name, old, had))

    def restore(self) -> None:
        for obj, name, old, had in reversed(self._undo):
            if had:
                setattr(obj, name, old)
            else:
                delattr(obj, name)


MUTATIONS = {
    "M0": ("control", "no mutation"),
    "M1": ("common-mode", "drag normalisation multiplied by 2 (the missing-q*L^2 defect class)"),
    "M2": ("common-mode", "Reynolds number 5 % off (relaxation time changes in both paths)"),
    "M3": ("common-mode", "force functional uses the squared solid weight"),
    "M4": ("ad-only", "AD path detaches the solid weight of the loss (direct geometry term lost)"),
    "M5": ("ad-only", "AD path relaxation time offset by 1e-3"),
    "M6": ("fd-reference", "non-default multiplier set; the subject FD path drops the multiplier"),
    "M7": ("zero-gradient", "weight field decoupled from the shape parameters"),
}


def _apply_mutation(bench: Any, sa: Any, mid: str) -> _Patch:
    patch = _Patch()
    calls = {"n": 0}
    if mid == "M0":
        return patch
    if mid == "M1":
        orig = sa.SuboffAdConfig.drag_coefficient

        def scaled(self, fx, *, r_over_l=None):
            return 2.0 * orig(self, fx, r_over_l=r_over_l)

        patch.set(sa.SuboffAdConfig, "drag_coefficient", scaled)
        return patch
    if mid == "M2":
        orig_cfg = bench.SuboffAdConfig

        def cfg_re(*a, **kw):
            kw = dict(kw)
            kw["re"] = float(kw.get("re", 1000.0)) * 1.05
            return orig_cfg(*a, **kw)

        patch.set(bench, "SuboffAdConfig", cfg_re)
        return patch
    if mid == "M3":
        orig_force = sa.obstacle_force

        def force_sq(f_probe, mask):
            return orig_force(f_probe, mask * mask)

        patch.set(sa, "obstacle_force", force_sq)
        return patch
    if mid == "M4":
        orig_rollout = bench.suboff_bare_hull_rollout

        def rollout_detach(geom, cfg, **kw):
            run = orig_rollout(geom, cfg, **kw)
            calls["n"] += 1
            if calls["n"] == 1:
                return sa.SuboffAdResult(run.f, run.probes, run.weight.detach(), run.r_over_l)
            return run

        patch.set(bench, "suboff_bare_hull_rollout", rollout_detach)
        return patch
    if mid == "M5":
        orig_cfg = bench.SuboffAdConfig
        orig_rollout = bench.suboff_bare_hull_rollout

        class CfgTau(orig_cfg):  # type: ignore[misc, valid-type]
            def __post_init__(self):
                super().__post_init__()
                self._tau_offset = 0.0

            @property
            def tau(self):
                return super().tau + self._tau_offset

        def rollout_tau(geom, cfg, **kw):
            cfg._tau_offset = 1e-3 if calls["n"] == 0 else 0.0
            try:
                return orig_rollout(geom, cfg, **kw)
            finally:
                calls["n"] += 1
                cfg._tau_offset = 0.0

        patch.set(bench, "SuboffAdConfig", CfgTau)
        patch.set(bench, "suboff_bare_hull_rollout", rollout_tau)
        return patch
    if mid == "M6":
        return patch
    if mid == "M7":
        orig_fw = sa.SuboffAdGeometry.fluid_weight
        const: dict[str, Any] = {"w": None}

        def fw_const(self, nz=None, ny=None, nx=None, *, dtype=None, device=None):
            if const["w"] is None:
                base = sa.SuboffAdGeometry(
                    self.grid,
                    None,
                    epsilon=self.epsilon,
                    device=self.device,
                    dtype=self.dtype,
                    weight_dtype=self.weight_dtype,
                )
                const["w"] = orig_fw(base, nz, ny, nx, dtype=dtype, device=device).detach()
            return const["w"]

        patch.set(sa.SuboffAdGeometry, "fluid_weight", fw_const)
        return patch
    raise SystemExit(f"unknown mutation id {mid}")


def _audited_m6(bench: Any, mults: dict) -> dict:
    """The subject's AD/FD arithmetic applied to a config with a non-default multiplier."""
    cfg = bench.SuboffAdConfig(
        L=DEFAULTS["L"],
        n_steps=DEFAULTS["n_steps"],
        re=DEFAULTS["re"],
        u_in=DEFAULTS["u_in"],
        rho0=DEFAULTS["rho0"],
        device=DEFAULTS["device"],
        dtype=DEFAULTS["dtype"],
        checkpoint=True,
        mults=dict(mults),
    )
    geom = bench.SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
    run = bench.suboff_bare_hull_rollout(geom, cfg)
    loss = bench.suboff_drag_loss(run, cfg)
    loss.backward()
    ad_grad = float(getattr(geom.params, PARAM).grad.detach().item())
    cd = float(loss.detach().item())
    h = DEFAULTS["fd_h"]
    fd_subject = (
        bench._cd_for({PARAM: 1.0 + h}, cfg) - bench._cd_for({PARAM: 1.0 - h}, cfg)
    ) / (2.0 * h)
    fd_corrected = (
        bench._cd_for({**cfg.mults, PARAM: 1.0 + h}, cfg)
        - bench._cd_for({**cfg.mults, PARAM: 1.0 - h}, cfg)
    ) / (2.0 * h)
    rel_subject = abs(ad_grad - fd_subject) / max(abs(ad_grad), 1e-30)
    rel_corrected = abs(ad_grad - fd_corrected) / max(abs(ad_grad), 1e-30)
    return {
        "cd": cd,
        "ad_grad": ad_grad,
        "fd_grad_subject_path": fd_subject,
        "fd_grad_corrected": fd_corrected,
        "rel_err_subject_path": rel_subject,
        "rel_err_corrected": rel_corrected,
        "verdict_subject_rule": "PASS" if rel_subject < DEFAULTS["rel_err_max"] else "FAIL",
        "verdict_corrected_rule": "PASS" if rel_corrected < DEFAULTS["rel_err_max"] else "FAIL",
    }


def part_mutation(args: argparse.Namespace) -> None:
    """Run ONE runner (audited gate or hardened gate) of one mutation in its own process.

    The two runners are separate processes on purpose: the AD-only mutations are stateful
    (they act on the first rollout call only), and a separate process gives each runner its
    own process peak RSS.
    """
    import tensorlbm.suboff_ad as sa

    bench = load_bench()
    committed = committed_result()
    pinned = {k: committed[k] for k in ("cd", "ad_grad", "fd_grad")}
    mid = args.id
    kind, description = MUTATIONS[mid]
    mults = {"nose_len_mult": 1.1} if mid == "M6" else None
    patch = _apply_mutation(bench, sa, mid)
    result: dict[str, Any]
    try:
        t0 = time.perf_counter()
        try:
            if args.runner == "audited":
                if mid == "M6":
                    result = {
                        "mode": "subject arithmetic on a non-default config",
                        **_audited_m6(bench, mults),
                    }
                else:
                    rec = bench.run_micro_bench()
                    result = {
                        "mode": "subject run_micro_bench()",
                        "verdict": rec["verdict"],
                        "values": {k: rec[k] for k in NUMERIC_KEYS},
                        "timing": {k: rec[k] for k in TIMING_KEYS},
                    }
            else:
                record = hardened_run(bench, mults=mults)
                result = {"mode": "hardened_run()", "record": record}
            result["error"] = None
        except Exception as exc:  # noqa: BLE001 -- the crash mode is itself a finding
            result = {
                "mode": "subject run_micro_bench()" if args.runner == "audited" else "hardened_run()",
                "verdict": None,
                "error": {"type": type(exc).__name__, "message": str(exc)[:300]},
            }
        wall = time.perf_counter() - t0
    finally:
        patch.restore()
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    payload: dict[str, Any] = {
        "part": "mutation",
        "id": mid,
        "kind": kind,
        "description": description,
        "mults": mults,
        "runner": args.runner,
        "result": result,
        "wall_s": wall,
        "process_peak_rss_kb": peak,
        "threads": torch.get_num_threads(),
    }
    if args.runner == "hardened" and result.get("error") is None:
        record = result["record"]
        record["wall_full_s"] = wall
        record["peak_rss_kb"] = peak
        payload["gate"] = hardened_verdict(
            record,
            pinned=None if mid == "M6" else pinned,
            wall_s=wall,
            peak_rss_kb=peak,
        )
    write_json(Path(args.out) / ("mutation_" + mid + "_" + args.runner + ".json"), payload)
    if args.runner == "audited":
        out = result.get("verdict")
        if out is None:
            out = result.get("verdict_subject_rule")
        if out is None and result.get("error"):
            out = "CRASH:" + result["error"]["type"]
    else:
        out = payload["gate"]["verdict"] if "gate" in payload else "ERROR"
    print(mid, args.runner, "->", out)


def part_pytest(args: argparse.Namespace) -> None:
    """Run a test file as a subprocess and record the machine-parsed outcome."""
    targets = {
        "subject": TEST_PATH,
        "audit": ROOT / "tests" / "test_theme-adapp-1231-1450-03_micro_bench_audit.py",
    }
    target = targets[args.target]
    cmd = [sys.executable, "-m", "pytest", "-q", str(target.relative_to(ROOT))]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    counts = {}
    for key in ("passed", "failed", "skipped", "error", "errors", "xfailed", "xpassed"):
        match = re.search(r"(\d+) " + key, out)
        if match:
            counts[key] = int(match.group(1))
    lines = [line for line in out.strip().splitlines() if line.strip()]
    payload = {
        "part": "pytest",
        "target": args.target,
        "test_file": str(target.relative_to(ROOT)),
        "command": "python -m pytest -q " + str(target.relative_to(ROOT)),
        "rc": proc.returncode,
        "wall_s": wall,
        "counts": counts,
        "summary_line": lines[-1] if lines else "",
        "tail": lines[-8:],
        "threads": torch.get_num_threads(),
    }
    write_json(Path(args.out) / ("pytest_" + args.target + ".json"), payload)
    print(args.target, "rc", proc.returncode, counts, payload["summary_line"])


def part_merge(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    parts: dict[str, Any] = {}
    for name in ("repro", "schema", "ladder", "kink"):
        pass
    for name in ("pytest_subject", "pytest_audit"):
        path = out_dir / (name + ".json")
        if path.exists():
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
    for name in ("repro", "schema", "ladder", "kink"):
        path = out_dir / (name + ".json")
        if path.exists():
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
    coldstart = {}
    for path in sorted(out_dir.glob("coldstart_*.json")):
        group = json.loads(path.read_text(encoding="utf-8"))
        coldstart[group["group"]] = group
    if coldstart:
        parts["coldstart"] = coldstart
    mutations = {}
    for mid in MUTATIONS:
        entry = {"id": mid, "kind": MUTATIONS[mid][0], "description": MUTATIONS[mid][1]}
        for runner in ("audited", "hardened"):
            path = out_dir / ("mutation_" + mid + "_" + runner + ".json")
            if path.exists():
                entry[runner] = json.loads(path.read_text(encoding="utf-8"))
        mutations[mid] = entry
    parts["mutations"] = mutations
    parts["meta"] = {
        "task_key": "theme-adapp-1231-1450-03",
        "subject_commit": args.subject_commit,
        "pin_rtol": PIN_RTOL,
        "pin_atol": PIN_ATOL,
        "wall_limit_s": WALL_LIMIT_S,
    }
    write_json(out_dir / "audit_results.json", parts)
    print("merged parts:", sorted(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "part",
        choices=["repro", "coldstart", "schema", "ladder", "kink", "mutation", "pytest", "merge"],
    )
    parser.add_argument("--target", choices=["subject", "audit"], default="subject")
    parser.add_argument("--out", required=True)
    parser.add_argument("--id", default="M0")
    parser.add_argument("--runner", choices=["audited", "hardened"], default="audited")
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--n-threads", type=int, default=3)
    parser.add_argument("--half", type=float, default=1e-2)
    parser.add_argument("--threads", default="8,1,2")
    parser.add_argument("--subject-commit", default="293999c15")
    args = parser.parse_args()
    torch.set_num_threads(AUDIT_THREADS)
    dispatch: dict[str, Callable[[argparse.Namespace], None]] = {
        "repro": part_repro,
        "coldstart": part_coldstart,
        "schema": part_schema,
        "ladder": part_ladder,
        "kink": part_kink,
        "pytest": part_pytest,
        "mutation": part_mutation,
        "merge": part_merge,
    }
    dispatch[args.part](args)


if __name__ == "__main__":
    main()
