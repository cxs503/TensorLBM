#!/usr/bin/env python3
"""Independent fail-closed audit of the three-column ledger of the fast-path benchmark.

The single-node fast-path benchmark harness (``benchmarks/suboff_fast_cpu_node.py``)
emits a three-column compute ledger (utilization / effective_efficiency / waste) next to
its throughput numbers.  This module audits that ledger **independently**: it re-derives
every column from the raw per-repeat fields, applies the semantic contract of the
canonical ledger module (``tools/theme-siteadapt-1230-0416-37_three_col_ledger.py``),
and rejects -- fail closed -- any record whose stored columns cannot be reproduced or
leave the unit interval.

Two layers of verdict are produced:

``blocking``
    Contract violations that make the stored ledger unusable (missing / mistyped /
    non-finite raw fields, stored column != recomputed column, ``effective_efficiency``
    outside ``[0, 1]`` -- which silently yields a *negative* waste --, broken closure,
    negative useful window, inconsistent CPU accounting, malformed JSON).  Any blocking
    reason rejects the record.

``advisory``
    Semantic gaps that do not make the arithmetic wrong but make the column
    incomparable or non-canonical: the two columns use different wall denominators,
    the effective-efficiency numerator covers CPU outside the useful window, the
    denominator is the affinity mask rather than a requested core count, no queue wait
    is recorded, and the solver reports its wall/setup times at 0.1 s granularity.
    Advisory findings are quantified where a phase probe measurement is available.

A phase probe (``--probe``) runs the solver directly, polls the CPU time of the whole
child process tree at ~50 Hz and timestamps the solver's step lines, so the CPU spent
*inside* the stepping window can be separated from interpreter start, setup and
teardown.  That yields a canonical ledger for the same run and a measured deviation
against the harness columns.

Zero site information: no site / CPU / node / account / path / queue names.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

TASK_KEY = "theme-siteadapt-1231-1240-61"
SCHEMA = "tensorlbm.fastpath-ledger-audit/1"
PROBE_SCHEMA = "tensorlbm.fastpath-ledger-phase-probe/1"

REPO = Path(__file__).resolve().parents[1]
CANONICAL_PATH = REPO / "tools" / "theme-siteadapt-1230-0416-37_three_col_ledger.py"

# Stored columns are rounded to 4 decimals by the producer; CPU seconds to 3.
_COL_TOL = 1.0e-4
_CPU_TOL = 1.5e-3

CODE_INVALID_JSON = "INVALID_JSON"
CODE_SCHEMA = "SCHEMA"
CODE_MISSING_FIELD = "MISSING_FIELD"
CODE_BAD_TYPE = "BAD_TYPE"
CODE_NON_FINITE = "NON_FINITE"
CODE_COLUMN_MISMATCH = "COLUMN_MISMATCH"
CODE_CPU_SPLIT = "CPU_SPLIT"
CODE_EFF_RANGE = "EFF_RANGE"
CODE_WASTE_RANGE = "WASTE_RANGE"
CODE_UTIL_RANGE = "UTIL_RANGE"
CODE_CLOSURE = "CLOSURE"
CODE_NEGATIVE_USEFUL = "NEGATIVE_USEFUL_WINDOW"
CODE_BAD_CORES = "BAD_CORES"
CODE_SUMMARY = "SUMMARY"

ADV_DENOMINATOR_MISMATCH = "ADV_DENOMINATOR_MISMATCH"
ADV_NUMERATOR_SCOPE = "ADV_NUMERATOR_SCOPE"
ADV_AFFINITY_DENOMINATOR = "ADV_AFFINITY_DENOMINATOR"
ADV_MISSING_WAITED = "ADV_MISSING_WAITED_S"
ADV_ROUNDING = "ADV_ROUNDING_GRANULARITY"
ADV_CANONICAL_UNAVAILABLE = "ADV_CANONICAL_UNAVAILABLE"


# --------------------------------------------------------------------------- #
# strict JSON
# --------------------------------------------------------------------------- #
def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json_strict(path: str | Path) -> Any:
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def _load_canonical():
    spec = importlib.util.spec_from_file_location("_canonical_ledger", CANONICAL_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError("canonical ledger module not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


# --------------------------------------------------------------------------- #
# independent recomputation
# --------------------------------------------------------------------------- #
def recompute_columns(rep: dict) -> dict[str, float]:
    """Re-derive the three columns from the raw fields of one repeat."""
    wall_ext = float(rep["wall_external_s"])
    cpu_total = float(rep["cpu_total_s"])
    n_allowed = float(rep["node_snapshot"]["n_cpus_allowed"])
    sres = rep["sres"]
    sres_wall = float(sres["wall_s"])
    setup = float(sres["setup_s_max"])
    useful = max(0.0, sres_wall - setup)
    eff = cpu_total / (wall_ext * n_allowed) if wall_ext > 0 and n_allowed > 0 else float("nan")
    util = useful / sres_wall if sres_wall > 0 else 0.0
    return {
        "utilization": util,
        "effective_efficiency": eff,
        "waste": 1.0 - eff,
        "useful_s": useful,
        "core_budget_s": wall_ext * n_allowed,
    }


def _check_field(rep: dict, path: str, reasons: list[str], *, positive: bool = False) -> Any:
    node: Any = rep
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            reasons.append(f"{CODE_MISSING_FIELD}: {path}")
            return None
        node = node[part]
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        reasons.append(f"{CODE_BAD_TYPE}: {path} must be a real number, got {type(node).__name__}")
        return None
    if not math.isfinite(float(node)):
        reasons.append(f"{CODE_NON_FINITE}: {path}")
        return None
    if positive and float(node) <= 0.0:
        reasons.append(f"{CODE_BAD_TYPE}: {path} must be > 0, got {node!r}")
        return None
    return node


def audit_repeat(rep: Any, index: int) -> dict[str, Any]:
    """Audit one successful repeat.  Returns blocking reasons + advisory findings."""
    blocking: list[str] = []
    advisory: list[dict[str, Any]] = []
    if not isinstance(rep, dict):
        return {
            "index": index,
            "ok": False,
            "blocking": [f"{CODE_BAD_TYPE}: repeat must be an object"],
            "advisory": [],
            "measurements": {},
        }

    for path in (
        "wall_external_s",
        "cpu_user_s",
        "cpu_sys_s",
        "cpu_total_s",
        "node_snapshot.n_cpus_allowed",
        "sres.wall_s",
        "sres.setup_s_max",
    ):
        _check_field(rep, path, blocking, positive=path.endswith(("wall_external_s", "wall_s")))

    n_allowed_raw = rep.get("node_snapshot", {}).get("n_cpus_allowed") if isinstance(rep.get("node_snapshot"), dict) else None
    if n_allowed_raw is not None and (isinstance(n_allowed_raw, bool) or not isinstance(n_allowed_raw, int)):
        blocking.append(f"{CODE_BAD_CORES}: n_cpus_allowed must be an int, got {type(n_allowed_raw).__name__}")
    elif n_allowed_raw is not None and n_allowed_raw < 1:
        blocking.append(f"{CODE_BAD_CORES}: n_cpus_allowed must be >= 1, got {n_allowed_raw}")

    stored: dict[str, Any] = {}
    for col in ("utilization", "effective_efficiency", "waste"):
        value = rep.get(col)
        if value is None:
            blocking.append(f"{CODE_MISSING_FIELD}: {col}")
        elif not _is_number(value):
            blocking.append(f"{CODE_BAD_TYPE}: {col} must be a finite real number, got {value!r}")
        else:
            stored[col] = float(value)

    measurements: dict[str, Any] = {}
    if blocking:
        return {"index": index, "ok": False, "blocking": blocking, "advisory": advisory, "measurements": measurements}

    wall_ext = float(rep["wall_external_s"])
    cpu_total = float(rep["cpu_total_s"])
    cpu_user = float(rep["cpu_user_s"])
    cpu_sys = float(rep["cpu_sys_s"])
    n_allowed = int(rep["node_snapshot"]["n_cpus_allowed"])
    sres_wall = float(rep["sres"]["wall_s"])
    setup = float(rep["sres"]["setup_s_max"])

    if abs(cpu_total - (cpu_user + cpu_sys)) > _CPU_TOL:
        blocking.append(
            f"{CODE_CPU_SPLIT}: cpu_total_s={cpu_total} != cpu_user_s+cpu_sys_s={cpu_user + cpu_sys}"
        )

    recomputed = recompute_columns(rep)
    measurements["recomputed"] = {k: round(v, 6) for k, v in recomputed.items()}
    measurements["stored"] = {k: round(v, 6) for k, v in stored.items()}
    for col in ("utilization", "effective_efficiency", "waste"):
        delta = stored[col] - recomputed[col]
        measurements.setdefault("delta", {})[col] = round(delta, 8)
        if abs(delta) > _COL_TOL:
            blocking.append(
                f"{CODE_COLUMN_MISMATCH}: stored {col}={stored[col]!r} != recomputed {recomputed[col]!r}"
            )

    if setup > sres_wall + 1e-9:
        blocking.append(
            f"{CODE_NEGATIVE_USEFUL}: setup_s_max={setup} exceeds sres.wall_s={sres_wall}"
        )
    if not (0.0 <= recomputed["utilization"] <= 1.0 + 1e-12):
        blocking.append(f"{CODE_UTIL_RANGE}: utilization={recomputed['utilization']!r} outside [0,1]")
    if not (0.0 <= recomputed["effective_efficiency"] <= 1.0 + 1e-12):
        blocking.append(
            f"{CODE_EFF_RANGE}: effective_efficiency={recomputed['effective_efficiency']!r} outside [0,1] "
            "(a value above 1 turns the waste column negative)"
        )
    if not (0.0 <= recomputed["waste"] <= 1.0 + 1e-12):
        blocking.append(f"{CODE_WASTE_RANGE}: waste={recomputed['waste']!r} outside [0,1]")
    if abs((stored["effective_efficiency"] + stored["waste"]) - 1.0) > _COL_TOL:
        blocking.append(
            f"{CODE_CLOSURE}: effective_efficiency+waste={stored['effective_efficiency'] + stored['waste']!r} != 1"
        )

    # ---- advisory (semantic) findings -----------------------------------
    wall_gap = wall_ext - sres_wall
    advisory.append(
        {
            "code": ADV_DENOMINATOR_MISMATCH,
            "detail": (
                "utilization divides by the solver-internal wall while effective_efficiency divides "
                "by the external wall of the subprocess"
            ),
            "wall_external_s": round(wall_ext, 3),
            "sres_wall_s": round(sres_wall, 3),
            "wall_gap_s": round(wall_gap, 3),
            "wall_gap_fraction": round(wall_gap / wall_ext, 4) if wall_ext > 0 else None,
        }
    )
    useful_s = recomputed["useful_s"]
    advisory.append(
        {
            "code": ADV_NUMERATOR_SCOPE,
            "detail": (
                "cpu_total_s covers the whole external wall (interpreter start, imports, setup, "
                "teardown, barrier busy-wait) while utilization's numerator excludes setup"
            ),
            "useful_s": round(useful_s, 3),
            "cpu_total_s": round(cpu_total, 3),
            "cpu_outside_useful_window_upper_bound_s": round(
                max(0.0, cpu_total - n_allowed * useful_s), 3
            ),
        }
    )
    advisory.append(
        {
            "code": ADV_AFFINITY_DENOMINATOR,
            "detail": (
                "the core denominator is the affinity mask of the harness process, not a requested "
                "core count; the same computation reports a different column when the harness is "
                "launched with a narrower mask"
            ),
            "n_cpus_allowed": n_allowed,
            "requested_cores_recorded": "requested_cores" in rep,
        }
    )
    advisory.append(
        {
            "code": ADV_MISSING_WAITED,
            "detail": "no queue wait is recorded, so the canonical waited_s/wall_s pair is unavailable",
            "waited_s_recorded": "waited_s" in rep,
        }
    )
    # 0.1 s granularity of the solver's own wall / setup fields.
    u = recomputed["utilization"]
    if sres_wall > 0:
        bound = 0.05 * (1.0 + u) / sres_wall
    else:
        bound = float("inf")
    advisory.append(
        {
            "code": ADV_ROUNDING,
            "detail": "sres.wall_s and sres.setup_s_max are reported at 0.1 s granularity",
            "utilization_abs_error_bound": round(bound, 6),
        }
    )

    # ---- canonical ledger attempt ---------------------------------------
    canonical = _canonical_attempt(rep, n_allowed, wall_ext, useful_s, cpu_total)
    advisory.append(canonical)

    return {
        "index": index,
        "ok": not blocking,
        "blocking": blocking,
        "advisory": advisory,
        "measurements": measurements,
    }


def _canonical_attempt(
    rep: dict, n_allowed: int, wall_ext: float, useful_s: float, cpu_total: float
) -> dict[str, Any]:
    try:
        canonical = _load_canonical()
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "code": ADV_CANONICAL_UNAVAILABLE,
            "detail": f"canonical module unavailable: {type(exc).__name__}",
        }
    waited = rep.get("waited_s", None)
    try:
        ledger = canonical.compute_three_col_ledger(
            requested_cores=n_allowed,
            waited_s=waited,
            wall_s=wall_ext,
            useful_s=useful_s,
            useful_core_s=cpu_total,
        )
    except canonical.LedgerContractError as exc:
        return {
            "code": ADV_CANONICAL_UNAVAILABLE,
            "detail": "canonical ledger cannot be computed from the stored raw fields",
            "reasons": list(exc.reasons),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "code": ADV_CANONICAL_UNAVAILABLE,
            "detail": f"canonical ledger raised {type(exc).__name__}",
        }
    return {
        "code": ADV_CANONICAL_UNAVAILABLE,
        "detail": "canonical ledger computed with the harness numerator (upper bound)",
        "ledger": {
            "utilization": round(ledger["utilization"], 6),
            "effective_efficiency": round(ledger["effective_efficiency"], 6),
            "waste": round(ledger["waste"], 6),
        },
    }


def audit_record(record: Any) -> dict[str, Any]:
    """Audit a whole benchmark record (fail closed)."""
    blocking: list[str] = []
    if not isinstance(record, dict):
        return {
            "schema": SCHEMA,
            "task_key": TASK_KEY,
            "ok": False,
            "blocking": [f"{CODE_BAD_TYPE}: record must be a JSON object"],
            "repeats": [],
        }
    if record.get("schema") != "tensorlbm-suboff-fast-cpu-node-bench/1":
        blocking.append(f"{CODE_SCHEMA}: unexpected schema {record.get('schema')!r}")
    repeats = record.get("repeats")
    if not isinstance(repeats, list) or not repeats:
        blocking.append(f"{CODE_SCHEMA}: repeats must be a non-empty list")
        repeats = []

    audited: list[dict[str, Any]] = []
    for index, rep in enumerate(repeats):
        if isinstance(rep, dict) and ("error" in rep or "sres" not in rep):
            continue  # failed repeats carry no ledger; the harness marks them
        audited.append(audit_repeat(rep, index))
        blocking.extend(f"repeat[{index}] {reason}" for reason in audited[-1]["blocking"])

    summary = record.get("summary")
    if isinstance(summary, dict):
        for col in ("utilization", "effective_efficiency", "waste"):
            entry = summary.get(col)
            if not isinstance(entry, dict) or not _is_number(entry.get("mean")):
                blocking.append(f"{CODE_SUMMARY}: summary[{col}] missing a finite mean")
    elif summary is not None:
        blocking.append(f"{CODE_SUMMARY}: summary must be an object")

    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "ok": not blocking,
        "blocking": blocking,
        "repeats": audited,
        "n_repeats_audited": len(audited),
    }


# --------------------------------------------------------------------------- #
# phase probe (measured CPU inside / outside the stepping window)
# --------------------------------------------------------------------------- #
def _read_stat(pid: int) -> tuple[int, int, int, int, int] | None:
    try:
        raw = Path("/proc/%d/stat" % pid).read_text()
    except OSError:
        return None
    try:
        rest = raw[raw.rindex(")") + 2 :].split()
        ppid = int(rest[1])
        utime = int(rest[11])
        stime = int(rest[12])
        cutime = int(rest[13])
        cstime = int(rest[14])
    except (ValueError, IndexError):
        return None
    return ppid, utime, stime, cutime, cstime


def _iter_tree(root_pid: int):
    """Yield ``(pid, stat)`` for a process and its descendants.

    Descendants are discovered through ``/proc/<pid>/task/<tid>/children`` so the walk costs a
    few hundred microseconds instead of a full ``/proc`` scan (a busy host can expose tens of
    thousands of unrelated processes, which would make a full scan far slower than the poll
    interval and would distort the measured wall clock).
    """
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        st = _read_stat(pid)
        if st is None:
            continue
        yield pid, st
        try:
            task_dirs = list(Path("/proc/%d/task" % pid).iterdir())
        except OSError:
            continue
        for tdir in task_dirs:
            try:
                txt = (tdir / "children").read_text()
            except OSError:
                continue
            for token in txt.split():
                try:
                    stack.append(int(token))
                except ValueError:
                    continue


def tree_cpu_seconds(root_pid: int) -> tuple[float, int]:
    """CPU seconds (user+sys, live processes + their reaped children) of a process tree."""
    ticks = float(os.sysconf("SC_CLK_TCK"))
    total = 0
    count = 0
    for _pid, st in _iter_tree(root_pid):
        total += st[1] + st[2] + st[3] + st[4]
        count += 1
    return total / ticks, count


def probe_phases(
    cmd: list[str],
    *,
    cwd: str | Path,
    env: dict[str, str],
    poll_s: float = 0.02,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run the solver, poll the child-tree CPU and timestamp its step lines."""
    import resource

    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_launch = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    t_spawn = time.perf_counter()
    lines: list[tuple[float, str]] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append((time.perf_counter(), line.rstrip("\n")))

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()

    samples: list[tuple[float, float, int]] = []
    first_seen: float | None = None
    while proc.poll() is None:
        now = time.perf_counter()
        cpu, nproc = tree_cpu_seconds(proc.pid)
        if first_seen is None and nproc > 0:
            first_seen = now
        samples.append((now, cpu, nproc))
        if now - t_launch > timeout_s:
            try:
                os.killpg(proc.pid, 9)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            break
        time.sleep(poll_s)
    rc = proc.wait()
    thread.join(timeout=5.0)
    t_end = time.perf_counter()

    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    # delta of the *child* accounting of this process: the absolute value is cumulative over the
    # lifetime of the caller and would silently include earlier children.
    rusage_total = float(
        (ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime)
    )

    fx: list[tuple[float, int]] = []
    for t, ln in lines:
        if ln.startswith("FX step="):
            try:
                fx.append((t, int(ln.split("step=")[1].split()[0])))
            except (IndexError, ValueError):
                continue
    steps_logged = len(fx)
    sres_line = next((ln for _, ln in lines if ln.startswith("SRES ")), None)
    sres = None
    if sres_line is not None:
        try:
            sres = json.loads(sres_line[5:])
        except ValueError:
            sres = None

    def cpu_at(t: float) -> float:
        if not samples:
            return 0.0
        if t <= samples[0][0]:
            return samples[0][1]
        for (t0, c0, _), (t1, c1, _) in zip(samples, samples[1:]):
            if t0 <= t <= t1:
                if t1 == t0:
                    return c1
                return c0 + (c1 - c0) * (t - t0) / (t1 - t0)
        return samples[-1][1]

    window = None
    if steps_logged >= 2 and fx[-1][1] > fx[0][1]:
        t_first, s_first = fx[0]
        t_last, s_last = fx[-1]
        per_step = (t_last - t_first) / float(s_last - s_first)
        # the first logged line is emitted at the end of step s_first
        t_win_start = t_first - per_step * s_first
        t_win_end = t_last
        cpu_start = cpu_at(t_win_start)
        cpu_end = cpu_at(t_win_end)
        window = {
            "t_start": t_win_start - t_launch,
            "t_end": t_win_end - t_launch,
            "wall_s": t_win_end - t_win_start,
            "cpu_core_s": cpu_end - cpu_start,
            "per_step_s": per_step,
            "steps_logged": steps_logged,
            "first_step_index": s_first,
            "last_step_index": s_last,
            "cpu_before_s": cpu_start - samples[0][1] if samples else None,
            "cpu_after_s": samples[-1][1] - cpu_end if samples else None,
        }

    return {
        "schema": PROBE_SCHEMA,
        "task_key": TASK_KEY,
        "returncode": rc,
        "n_cpus_allowed": len(os.sched_getaffinity(0)),
        "waited_s": (first_seen - t_launch) if first_seen is not None else None,
        "wall_s": t_end - t_launch,
        "spawn_to_first_sample_s": (first_seen - t_spawn) if first_seen is not None else None,
        "poll_s": poll_s,
        "n_samples": len(samples),
        "tree_cpu_final_s": samples[-1][1] if samples else None,
        "rusage_children_delta_s": rusage_total,
        "max_processes": max((n for _, _, n in samples), default=0),
        "stepping_window": window,
        "sres": sres,
        "n_fx_lines": steps_logged,
    }


def canonical_from_probe(probe: dict, requested_cores: int) -> dict[str, Any]:
    """Canonical three-column ledger of one probed run."""
    canonical = _load_canonical()
    window = probe.get("stepping_window")
    if not window:
        return {"ok": False, "reasons": ["no stepping window measured"]}
    waited = probe.get("waited_s")
    try:
        ledger = canonical.compute_three_col_ledger(
            requested_cores=requested_cores,
            waited_s=waited if waited is not None else 0.0,
            wall_s=float(probe["wall_s"]),
            useful_s=float(window["wall_s"]),
            useful_core_s=float(window["cpu_core_s"]),
        )
    except canonical.LedgerContractError as exc:
        return {"ok": False, "reasons": list(exc.reasons)}
    return {
        "ok": True,
        "ledger": {
            "requested_cores": ledger["requested_cores"],
            "waited_s": round(ledger["waited_s"], 4),
            "wall_s": round(ledger["wall_s"], 4),
            "useful_s": round(ledger["useful_s"], 4),
            "useful_core_s": round(ledger["useful_core_s"], 4),
            "utilization": round(ledger["utilization"], 6),
            "effective_efficiency": round(ledger["effective_efficiency"], 6),
            "waste": round(ledger["waste"], 6),
        },
        "waited_s_provenance": "measured launch-to-first-observed-child delay of a local run (no queue)",
    }


# --------------------------------------------------------------------------- #
# probe driver + comparison against the harness columns
# --------------------------------------------------------------------------- #
def _load_harness():
    path = REPO / "benchmarks" / "suboff_fast_cpu_node.py"
    spec = importlib.util.spec_from_file_location("_fast_cpu_harness", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise RuntimeError("benchmark harness not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_solver_command(argv: list[str], fx_file: str) -> tuple[list[str], dict[str, str]]:
    """Solver command + environment identical to the benchmark harness."""
    harness = _load_harness()
    args = harness.build_parser().parse_args(argv)
    cmd = harness.solver_command(args, fx_file)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return cmd, env


def harness_equivalent_columns(probe: dict) -> dict[str, Any]:
    """The three columns the harness would report for this very run."""
    sres = probe.get("sres") or {}
    sres_wall = float(sres.get("wall_s", 0.0) or 0.0)
    setup = float(sres.get("setup_s_max", 0.0) or 0.0)
    wall_ext = float(probe["wall_s"])
    cpu_total = float(probe["rusage_children_delta_s"])
    n_allowed = int(probe["n_cpus_allowed"])
    useful = max(0.0, sres_wall - setup)
    eff = cpu_total / (wall_ext * n_allowed) if wall_ext > 0 and n_allowed > 0 else float("nan")
    util = useful / sres_wall if sres_wall > 0 else 0.0
    return {
        "utilization": round(util, 6),
        "effective_efficiency": round(eff, 6),
        "waste": round(1.0 - eff, 6),
        "useful_s": round(useful, 4),
        "cpu_total_s": round(cpu_total, 4),
        "wall_external_s": round(wall_ext, 4),
        "sres_wall_s": round(sres_wall, 4),
        "setup_s_max": round(setup, 4),
        "n_cpus_allowed": n_allowed,
    }


def compare_with_probe(probe: dict, requested_cores: int | None = None) -> dict[str, Any]:
    """Same-run deviation between the harness columns and a probed canonical ledger."""
    cores = int(requested_cores if requested_cores is not None else probe["n_cpus_allowed"])
    canonical = canonical_from_probe(probe, cores)
    out: dict[str, Any] = {
        "schema": "tensorlbm.fastpath-ledger-probe-comparison/1",
        "task_key": TASK_KEY,
        "requested_cores": cores,
        "canonical": canonical,
        "harness_equivalent": harness_equivalent_columns(probe),
    }
    if not canonical.get("ok"):
        return out
    led = canonical["ledger"]
    heq = out["harness_equivalent"]
    window = probe["stepping_window"]
    cpu_total = float(probe["rusage_children_delta_s"])
    cpu_in = float(window["cpu_core_s"])
    out["delta_harness_minus_canonical"] = {
        "utilization": round(heq["utilization"] - led["utilization"], 6),
        "effective_efficiency": round(heq["effective_efficiency"] - led["effective_efficiency"], 6),
        "waste": round(heq["waste"] - led["waste"], 6),
    }
    out["ratio_harness_over_canonical"] = {
        "utilization": round(heq["utilization"] / led["utilization"], 4) if led["utilization"] else None,
        "effective_efficiency": round(
            heq["effective_efficiency"] / led["effective_efficiency"], 4
        )
        if led["effective_efficiency"]
        else None,
    }
    out["cpu_decomposition"] = {
        "cpu_total_s": round(cpu_total, 4),
        "cpu_in_stepping_window_s": round(cpu_in, 4),
        "cpu_before_stepping_window_s": round(float(window.get("cpu_before_s") or 0.0), 4),
        "cpu_after_stepping_window_s": round(float(window.get("cpu_after_s") or 0.0), 4),
        "cpu_outside_fraction": round(1.0 - cpu_in / cpu_total, 4) if cpu_total > 0 else None,
        "mean_cores_in_stepping_window": round(cpu_in / float(window["wall_s"]), 3)
        if float(window["wall_s"]) > 0
        else None,
        "poll_interval_s": probe.get("poll_s"),
        "n_samples": probe.get("n_samples"),
        "polled_vs_rusage_cpu_s": [
            probe.get("tree_cpu_final_s"),
            round(cpu_total, 4),
        ],
    }
    return out


# --------------------------------------------------------------------------- #
# mutation self-test
# --------------------------------------------------------------------------- #
def legitimate_record() -> dict[str, Any]:
    """A synthetic record that satisfies the arithmetic contract (mutation base only)."""
    wall_ext, cpu_user, cpu_sys, n_allowed = 100.0, 400.0, 10.0, 64
    sres_wall, setup = 90.0, 10.0
    cpu_total = cpu_user + cpu_sys
    eff = round(cpu_total / (wall_ext * n_allowed), 4)
    util = round((sres_wall - setup) / sres_wall, 4)
    rep = {
        "repeat": 1,
        "returncode": 0,
        "wall_external_s": wall_ext,
        "cpu_user_s": cpu_user,
        "cpu_sys_s": cpu_sys,
        "cpu_total_s": cpu_total,
        "node_snapshot": {"n_cpus_allowed": n_allowed},
        "sres": {"wall_s": sres_wall, "setup_s_max": setup, "finite": True},
        "utilization": util,
        "effective_efficiency": eff,
        "waste": round(1.0 - eff, 4),
    }
    return {
        "schema": "tensorlbm-suboff-fast-cpu-node-bench/1",
        "repeats": [rep],
        "summary": {
            "utilization": {"mean": util},
            "effective_efficiency": {"mean": eff},
            "waste": {"mean": round(1.0 - eff, 4)},
        },
    }


def mutations(record: dict) -> dict[str, Any]:
    """Named semantic / malformed mutations of a legitimate record."""
    import copy

    out: dict[str, Any] = {}

    def mut(name: str, fn) -> None:
        rec = copy.deepcopy(record)
        fn(rec)
        out[name] = rec

    mut("missing_wall_external", lambda r: r["repeats"][0].pop("wall_external_s"))
    mut("missing_cpu_total", lambda r: r["repeats"][0].pop("cpu_total_s"))
    mut("missing_stored_waste", lambda r: r["repeats"][0].pop("waste"))
    mut("string_number", lambda r: r["repeats"][0].__setitem__("cpu_total_s", "410.0"))
    mut("bool_number", lambda r: r["repeats"][0].__setitem__("wall_external_s", True))
    mut("non_finite_cpu", lambda r: r["repeats"][0].__setitem__("cpu_total_s", float("inf")))
    mut("stored_utilization_drift", lambda r: r["repeats"][0].__setitem__("utilization", 0.5))
    mut("stored_eff_drift", lambda r: r["repeats"][0].__setitem__("effective_efficiency", 0.5))
    mut("stored_waste_drift", lambda r: r["repeats"][0].__setitem__("waste", 0.5))
    mut("eff_above_one_negative_waste", lambda r: r["repeats"][0].update(
        {"cpu_total_s": 100.0 * 64 * 1.5, "cpu_user_s": 100.0 * 64 * 1.5, "cpu_sys_s": 0.0,
         "effective_efficiency": 1.5, "waste": -0.5}))
    mut("negative_waste_only", lambda r: r["repeats"][0].__setitem__("waste", -0.25))
    mut("closure_broken", lambda r: r["repeats"][0].__setitem__("waste", 0.9))
    mut("setup_exceeds_wall", lambda r: r["repeats"][0]["sres"].__setitem__("setup_s_max", 95.0))
    mut("cpu_split_inconsistent", lambda r: r["repeats"][0].__setitem__("cpu_sys_s", 200.0))
    mut("zero_cores", lambda r: r["repeats"][0]["node_snapshot"].__setitem__("n_cpus_allowed", 0))
    mut("float_cores", lambda r: r["repeats"][0]["node_snapshot"].__setitem__("n_cpus_allowed", 64.0))
    mut("schema_mismatch", lambda r: r.__setitem__("schema", "something-else/9"))
    mut("repeats_not_list", lambda r: r.__setitem__("repeats", {"a": 1}))
    mut("summary_missing_column", lambda r: r["summary"].pop("waste"))
    mut("utilization_out_of_range", lambda r: r["repeats"][0]["sres"].__setitem__("wall_s", 5.0))
    return out


def selftest() -> dict[str, Any]:
    base = legitimate_record()
    base_result = audit_record(base)
    results: dict[str, Any] = {"legitimate_accepted": bool(base_result["ok"]), "mutations": {}}
    for name, rec in mutations(base).items():
        try:
            res = audit_record(rec)
            results["mutations"][name] = {
                "rejected": not res["ok"],
                "reasons": res["blocking"][:2],
            }
        except Exception as exc:  # pragma: no cover - must never happen
            results["mutations"][name] = {"rejected": False, "crash": type(exc).__name__}
    n = len(results["mutations"])
    n_rej = sum(1 for v in results["mutations"].values() if v.get("rejected"))
    n_crash = sum(1 for v in results["mutations"].values() if "crash" in v)
    results["n_mutations"] = n
    results["n_rejected"] = n_rej
    results["n_crashes"] = n_crash
    results["ok"] = bool(base_result["ok"]) and n_rej == n and n_crash == 0
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--audit", metavar="JSON", help="audit a benchmark record JSON")
    parser.add_argument("--selftest", action="store_true", help="run the mutation self-test")
    parser.add_argument("--probe", metavar="ARGV", help="run the phase probe with harness-style solver arguments")
    parser.add_argument("--probe-out", metavar="JSON", help="write the probe result here")
    parser.add_argument("--compare-probe", metavar="JSON", help="probe JSON to turn into a same-run comparison")
    parser.add_argument("--requested-cores", type=int, default=None, help="core denominator of the comparison")
    parser.add_argument("--out", metavar="JSON", help="write the audit / self-test result here")
    args = parser.parse_args(argv)

    if args.probe:
        import shlex

        cmd, env = build_solver_command(shlex.split(args.probe), "")
        probe = probe_phases(cmd, cwd=REPO, env=env)
        probe["command"] = [c if not c.startswith("/") else "<path>" for c in cmd]
        text = json.dumps(probe, indent=2, sort_keys=False)
        if args.probe_out:
            Path(args.probe_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.probe_out).write_text(text + "\n", encoding="utf-8")
        print(text[:3000])
        return 0 if probe.get("returncode") == 0 else 1

    if args.compare_probe:
        probe = load_json_strict(args.compare_probe)
        result = compare_with_probe(probe, args.requested_cores)
        text = json.dumps(result, indent=2, sort_keys=False)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text[:3000])
        return 0 if result.get("canonical", {}).get("ok") else 1

    if args.selftest:
        result = selftest()
    elif args.audit:
        try:
            record = load_json_strict(args.audit)
        except (OSError, UnicodeError, ValueError) as exc:
            result = {
                "schema": SCHEMA,
                "task_key": TASK_KEY,
                "ok": False,
                "blocking": [f"{CODE_INVALID_JSON}: {type(exc).__name__}: {exc}"],
                "repeats": [],
            }
        else:
            result = audit_record(record)
    else:
        parser.print_help()
        return 2

    text = json.dumps(result, indent=2, sort_keys=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text[:3000])
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(_main())
