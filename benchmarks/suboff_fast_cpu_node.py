#!/usr/bin/env python3
"""Single-node, full-core benchmark harness for :mod:`tensorlbm.suboff_fast_cpu`.

Runs the CLI ``python -m tensorlbm.suboff_fast_cpu`` one or more times back to back on the node
it is launched on, parses the ``SRES {...}`` summary line of every run, samples the node state
(cores allowed by the affinity mask, NUMA domains, load average, per-domain free memory) at the
start of each repeat, and accounts the CPU time (user + sys) of the child process tree so that a
CPU-time utilisation can be reported next to the wall-clock throughput.

What is measured (all from the solver's own ``SRES`` record, nothing typed by hand):

* ``ms_per_step`` (mean step time over ``--steps``), ``ms_min`` (fastest single step),
  ``mlups`` (lattice site updates per second), ``setup_s`` (import + geometry + allocation),
  ``wall_s`` (whole solver process), ``finite`` (state stayed finite);
* external wall clock of the solver subprocess, and CPU time of the child process tree
  (``resource.getrusage(RUSAGE_CHILDREN)`` deltas, so spawned workers are included);
* ``cpu_util`` = CPU seconds / (external wall seconds x allowed cores) and ``mean_cores`` =
  CPU seconds / external wall seconds.

Usage (generic; P and the thread count come from arguments or from the NUMA layout of the node)::

    python benchmarks/suboff_fast_cpu_node.py --L 240 --steps 2000 --warm 20 --init rest \
        --repeats 2 --max-wall 3600 --node-label node-A --out bench_node-a.json

``--P`` defaults to the number of NUMA domains that hold at least one core of the current
affinity mask, and ``--threads`` defaults to *unset* (the solver then picks its own default, one
NUMA domain's cores minus two); pass ``--threads N`` to pin it explicitly.
``--max-wall`` bounds each repeat independently.  On expiry the solver process group and any
adopted escaped descendants are terminated, partial output is retained, and the repeat is
recorded as a failure with return code 124.  Omitting the option preserves the historical unbounded driver path.

Node identity is deliberately not recorded: the JSON carries only an operator-supplied label and
numeric node signatures (core count, domain count, load, free memory).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = "tensorlbm-suboff-fast-cpu-node-bench/1"
SRES_FIELDS = ("mlups", "ms_per_step", "ms_min", "setup_s_max", "wall_s", "finite")
REQUIRED_SRES_FIELDS = SRES_FIELDS + (
    "tag",
    "L",
    "grid",
    "n_cells",
    "P",
    "pin",
    "stream",
    "init",
    "threads",
    "warm",
    "steps",
    "u_in",
    "re",
    "eps",
    "fx_last",
    "fx_mean_tail",
)


# --------------------------------------------------------------------------- #
# node layout / state (generic: sysfs NUMA nodes, /proc/meminfo, loadavg)
# --------------------------------------------------------------------------- #
def _parse_cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def numa_layout() -> dict:
    """NUMA domains of this node and how many of their cores the affinity mask allows.

    Returns ``{"domains": [{"node": k, "cpus_total": n, "cpus_allowed": m}, ...],
    "cpus_allowed_total": m_total, "cpus_total": n_total, "source": ...}``.  Falls back to a
    single domain covering the affinity mask when sysfs NUMA information is unavailable."""
    allowed = sorted(os.sched_getaffinity(0))
    allowed_set = set(allowed)
    domains: list[dict] = []
    root = Path("/sys/devices/system/node")
    if root.is_dir():
        for p in sorted(root.glob("node[0-9]*/cpulist"), key=lambda q: int(q.parent.name[4:])):
            try:
                cpus = _parse_cpulist(p.read_text())
            except OSError:
                continue
            if not cpus:
                continue
            n_allowed = sum(1 for c in cpus if c in allowed_set)
            domains.append(
                {
                    "node": int(p.parent.name[4:]),
                    "cpus_total": len(cpus),
                    "cpus_allowed": n_allowed,
                }
            )
    source = "sysfs"
    if not domains:
        domains = [{"node": 0, "cpus_total": len(allowed), "cpus_allowed": len(allowed)}]
        source = "affinity-only"
    active = [d for d in domains if d["cpus_allowed"] > 0]
    return {
        "domains": domains,
        "domains_with_allowed_cpus": len(active),
        "cpus_allowed_total": len(allowed),
        "cpus_total": sum(d["cpus_total"] for d in domains),
        "source": source,
    }


def _meminfo_kb() -> dict:
    out: dict = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable", "MemFree"):
                out[key + "_kb"] = int(rest.split()[0])
    except OSError:
        pass
    return out


def node_snapshot() -> dict:
    """Numeric node state at one instant (no host name, no paths)."""
    layout = numa_layout()
    free_kb: dict[str, int] = {}
    for d in layout["domains"]:
        p = Path("/sys/devices/system/node/node%d/meminfo" % d["node"])
        try:
            for line in p.read_text().splitlines():
                if "MemFree" in line:
                    free_kb["node%d_free_kb" % d["node"]] = int(line.split()[-2])
                    break
        except OSError:
            pass
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = float("nan")
    snap = {
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_cpus_allowed": layout["cpus_allowed_total"],
        "n_cpus_node": layout["cpus_total"],
        "n_numa_domains": layout["domains_with_allowed_cpus"],
        "n_numa_domains_node": len(layout["domains"]),
        "numa_source": layout["source"],
        "cpus_allowed_per_domain": [d["cpus_allowed"] for d in layout["domains"]],
        "cpus_total_per_domain": [d["cpus_total"] for d in layout["domains"]],
        "load1": round(load1, 3),
        "load5": round(load5, 3),
        "load15": round(load15, 3),
        "mem": _meminfo_kb(),
        "domain_free_kb": free_kb,
    }
    return snap


# --------------------------------------------------------------------------- #
# solver invocation
# --------------------------------------------------------------------------- #
def solver_command(args, fx_file: str) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(args.L),
        "--P",
        str(args.P),
        "--steps",
        str(args.steps),
        "--warm",
        str(args.warm),
        "--init",
        args.init,
        "--re",
        str(args.re),
        "--u-in",
        str(args.u_in),
        "--eps",
        str(args.eps),
        "--log-every",
        str(args.log_every),
        "--pin",
        args.pin,
        "--stream",
        args.stream,
        "--tag",
        "%s_r" % args.tag if args.tag else "",
    ]
    if args.threads is not None and args.threads > 0:
        cmd += ["--threads", str(args.threads)]
    if fx_file:
        cmd += ["--fx-file", fx_file]
    return cmd


def _positive_seconds(value: object) -> float:
    """Return a finite positive wall-clock budget or reject it without coercion."""
    if isinstance(value, bool):
        raise ValueError("max-wall must be a finite positive number of seconds")
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max-wall must be a finite positive number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("max-wall must be a finite positive number of seconds")
    return seconds


def _argparse_positive_seconds(value: str) -> float:
    try:
        return _positive_seconds(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _terminate_process_group(
    proc: subprocess.Popen, protected_pids: set[int] | None = None
) -> None:
    """Terminate a timed-out solver and every worker in its process group."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass
        # The direct child may have exited while a worker ignored SIGTERM.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
        if protected_pids is not None:
            _terminate_child_processes(protected_pids | {proc.pid})
        return
    proc.terminate()
    try:
        proc.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=0.5)
    if protected_pids is not None:
        _terminate_child_processes(protected_pids | {proc.pid})


def _partial_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


_PR_SET_CHILD_SUBREAPER = 36
_PR_GET_CHILD_SUBREAPER = 37


@contextmanager
def _child_subreaper():
    """Temporarily adopt orphaned descendants on Linux.

    A solver worker can start a new session and leave the process group
    created for the benchmark child.  As a subreaper, this driver adopts such
    workers when their parent exits, so timeout cleanup can kill them
    explicitly instead of leaving them behind with the output pipes open.
    """
    if os.name != "posix" or not Path("/proc/self/task").is_dir():
        yield False
        return
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        prctl = libc.prctl
    except AttributeError:
        yield False
        return
    prctl.restype = ctypes.c_int
    previous = ctypes.c_int()
    if prctl(_PR_GET_CHILD_SUBREAPER, ctypes.byref(previous), 0, 0, 0) != 0:
        yield False
        return
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        yield False
        return
    try:
        yield True
    finally:
        prctl(_PR_SET_CHILD_SUBREAPER, previous.value, 0, 0, 0)


def _child_pids() -> set[int]:
    """Return direct children of every thread in this process."""
    root = Path("/proc/%d/task" % os.getpid())
    try:
        tasks = list(root.iterdir())
    except OSError:
        return set()
    children: set[int] = set()
    for task in tasks:
        try:
            values = (task / "children").read_text(encoding="utf-8").split()
        except OSError:
            continue
        for value in values:
            try:
                children.add(int(value))
            except ValueError:
                continue
    return children


def _terminate_child_processes(protected_pids: set[int]) -> None:
    """Kill and reap newly adopted descendants without unbounded waiting."""
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        children = _child_pids() - protected_pids
        if not children:
            return
        for pid in children:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid in children:
            try:
                os.waitpid(pid, os.WNOHANG)
            except (ChildProcessError, OSError):
                pass
        time.sleep(0.01)


def _run_solver(
    cmd: list[str], *, cwd: Path, env: dict[str, str], max_wall_s: float | None
) -> tuple[str, str, int, bool]:
    """Run one solver, returning stdout, stderr, return code, and timeout flag."""
    if max_wall_s is None:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return completed.stdout, completed.stderr, completed.returncode, False

    protected_children = _child_pids()
    with _child_subreaper() as subreaper_enabled:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=(os.name == "posix"),
        )
        try:
            stdout, stderr = proc.communicate(timeout=max_wall_s)
            if subreaper_enabled:
                _terminate_child_processes(protected_children | {proc.pid})
            return stdout, stderr, proc.returncode, False
        except subprocess.TimeoutExpired:
            _terminate_process_group(
                proc, protected_children if subreaper_enabled else None
            )
            try:
                stdout, stderr = proc.communicate(timeout=1.0)
            except subprocess.TimeoutExpired as exc:
                # Never turn a solver deadline into another unbounded driver wait.
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                stdout = _partial_text(exc.output)
                stderr = _partial_text(exc.stderr)
            return stdout, stderr, 124, True


def _json_object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate SRES key: {key}")
        obj[key] = value
    return obj


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _finite_sres_number(record: dict, key: str, *, positive: bool) -> float:
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"SRES {key} must be a finite {qualifier} number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"SRES {key} must be a finite {qualifier} number") from exc
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"SRES {key} must be a finite {qualifier} number")
    return number


def _finite_sres_value(record: dict, key: str) -> float:
    value = record[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"SRES {key} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"SRES {key} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"SRES {key} must be a finite number")
    return number


def parse_sres(stdout: str, expected: dict | None = None) -> dict:
    """Parse exactly one final ``SRES`` object and enforce the evidence contract.

    Solver stdout may contain progress lines before the summary, but it must
    contain exactly one JSON object prefixed by ``SRES `` followed by a final
    ``SDONE`` line.  Duplicate keys, non-finite numbers, missing fields,
    solver error records and configuration mismatches fail closed.
    """
    if not isinstance(stdout, str):
        raise ValueError("solver stdout must be text")
    records: list[dict] = []
    done = False
    last_nonempty = ""
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if done:
            raise ValueError("non-empty output follows SDONE")
        last_nonempty = stripped
        if stripped.startswith("SRES "):
            try:
                record = json.loads(
                    stripped[5:],
                    object_pairs_hook=_json_object_without_duplicate_keys,
                    parse_constant=_reject_json_constant,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid SRES JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError("SRES payload must be a JSON object")
            records.append(record)
        elif stripped == "SDONE":
            done = True
    if len(records) != 1:
        raise ValueError(f"expected exactly one SRES record, found {len(records)}")
    if not done or last_nonempty != "SDONE":
        raise ValueError("missing final SDONE line")

    record = records[0]
    if "error" in record:
        raise ValueError("SRES record reports a solver error")
    missing = [key for key in REQUIRED_SRES_FIELDS if key not in record]
    if missing:
        raise ValueError("SRES missing required fields: " + ", ".join(missing))

    for key in ("L", "u_in", "re", "eps", "ms_per_step", "ms_min", "mlups", "wall_s"):
        _finite_sres_number(record, key, positive=True)
    _finite_sres_number(record, "setup_s_max", positive=False)

    for key in ("P", "steps", "n_cells"):
        value = record[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"SRES {key} must be a positive integer")
    warm = record["warm"]
    if not isinstance(warm, int) or isinstance(warm, bool) or warm < 0:
        raise ValueError("SRES warm must be a non-negative integer")

    grid = record["grid"]
    if (
        not isinstance(grid, list)
        or len(grid) != 3
        or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in grid)
    ):
        raise ValueError("SRES grid must contain three positive integers")
    if math.prod(grid) != record["n_cells"]:
        raise ValueError("SRES grid product does not match n_cells")

    threads = record["threads"]
    if (
        not isinstance(threads, list)
        or not threads
        or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in threads)
        or len(set(threads)) != len(threads)
    ):
        raise ValueError("SRES threads must be a non-empty list of unique positive integers")
    if record["finite"] is not True:
        raise ValueError("SRES finite must be true")
    for key in ("pin", "stream", "init", "tag"):
        if not isinstance(record[key], str):
            raise ValueError(f"SRES {key} must be a string")
    for key in ("fx_last", "fx_mean_tail"):
        value = record[key]
        if value is not None:
            _finite_sres_value(record, key)

    if expected is not None:
        if not isinstance(expected, dict):
            raise ValueError("expected SRES configuration must be a dict")
        for key, expected_value in expected.items():
            if key not in record:
                raise ValueError(f"SRES missing expected configuration field: {key}")
            if record[key] != expected_value:
                raise ValueError(
                    f"SRES configuration mismatch for {key}: "
                    f"expected {expected_value!r}, got {record[key]!r}"
                )
    return record


def _sanitize(text: str, needles: list[str]) -> str:
    for n in needles:
        if n:
            text = text.replace(n, "<path>")
    return text


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _rusage_cpu() -> tuple[float, float]:
    import resource

    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime), float(ru.ru_stime)


def _write_json(result: dict, path: Path) -> None:
    """Atomic write so a killed run never leaves a half-written record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)


def ledger_provenance(n_cpus_allowed: int) -> dict:
    """Machine-readable provenance of the three ledger columns of one repeat.

    The columns are deliberately *not* the canonical ledger of
    ``tools/theme-siteadapt-1230-0416-37_three_col_ledger.py``: they are derived from the
    fields this harness already measures, so the provenance is recorded next to the numbers
    instead of being left implicit.  ``canonical_ledger_computable`` is ``False`` because no
    queue wait is recorded and the useful core-time is not separated from the CPU spent
    outside the stepping window.
    """
    return {
        "utilization_numerator": "sres.wall_s - sres.setup_s_max",
        "utilization_denominator": "sres.wall_s",
        "effective_efficiency_numerator": (
            "cpu_total_s (user+sys of the child tree over the whole external wall, including "
            "interpreter start, imports, setup, teardown and barrier busy-wait)"
        ),
        "effective_efficiency_denominator": "wall_external_s * n_cpus_allowed",
        "core_denominator": "affinity mask of the harness process (not a requested core count)",
        "core_denominator_value": int(n_cpus_allowed),
        "waited_s": None,
        "canonical_ledger_computable": False,
    }


def ledger_violations(
    *,
    utilization: float,
    effective_efficiency: float,
    waste: float,
    sres_wall_s: float,
    sres_setup_s: float,
) -> list[str]:
    """Fail-closed flags for the three-column ledger of one repeat.

    An empty list means the stored columns are internally consistent.  A non-empty list
    marks a record whose ledger must not be quoted: the most important case is an
    ``effective_efficiency`` above 1 (CPU accounting exceeding the allowed core-time), which
    would silently turn the waste column negative.
    """
    out: list[str] = []
    if not (0.0 <= effective_efficiency <= 1.0):
        out.append("EFFECTIVE_EFFICIENCY_OUT_OF_UNIT_INTERVAL")
    if not (0.0 <= waste <= 1.0):
        out.append("WASTE_OUT_OF_UNIT_INTERVAL")
    if not (0.0 <= utilization <= 1.0):
        out.append("UTILIZATION_OUT_OF_UNIT_INTERVAL")
    if abs((effective_efficiency + waste) - 1.0) > 2e-4:
        out.append("CLOSURE_BROKEN")
    if not (sres_wall_s > 0.0):
        out.append("NON_POSITIVE_SOLVER_WALL")
    elif sres_setup_s > sres_wall_s:
        out.append("NEGATIVE_USEFUL_WINDOW")
    return out


def ledger_denominator_audit(
    *,
    cpu_user_s: float,
    cpu_sys_s: float,
    cpu_total_s: float,
    wall_external_s: float,
    n_cpus_allowed: int,
    cpu_util: float,
    tol: float = 2e-3,
) -> list[str]:
    """Independent re-derivation of the cpu_util denominator chain.

    ``ledger_violations`` only checks the ledger's internal contract (unit
    intervals and the eff + waste closure).  For a self-produced record the
    closure holds *by construction* (``effective_efficiency = cpu_util`` and
    ``waste = 1 - cpu_util``), so a systematic error in ``cpu_util`` -- a
    formula or accounting bug that keeps the value inside [0, 1] -- passes the
    gate silently.  This audit re-derives the two quantities from the
    separately-stored primitives and flags a mismatch:

    * ``CPU_TOTAL_COMPONENT_MISMATCH`` -- ``cpu_user_s + cpu_sys_s`` disagrees
      with the stored ``cpu_total_s`` (a double-counted or dropped component);
    * ``CPU_UTIL_DENOMINATOR_MISMATCH`` -- ``cpu_total_s / (wall_external_s *
      n_cpus_allowed)`` disagrees with the stored ``cpu_util`` (a wrong
      numerator, denominator or core count).

    The tolerance absorbs the per-field rounding of the stored primitives
    (three decimals for the times, four for the ratio) without masking a real
    error: a factor-of-two denominator bug moves the ratio by O(0.5), far
    above ``tol``.  Degenerate inputs (non-positive wall or core count) are
    left to ``ledger_violations`` and yield no flag here.
    """
    if not (wall_external_s > 0.0) or not (n_cpus_allowed > 0):
        return []
    out: list[str] = []
    if abs((cpu_user_s + cpu_sys_s) - cpu_total_s) > tol:
        out.append("CPU_TOTAL_COMPONENT_MISMATCH")
    cpu_util_re = cpu_total_s / (wall_external_s * n_cpus_allowed)
    if abs(cpu_util_re - cpu_util) > tol:
        out.append("CPU_UTIL_DENOMINATOR_MISMATCH")
    return out


def run_repeat(args, repeat_idx: int, work_dir: Path, repo_root: Path) -> dict:
    max_wall_s = getattr(args, "max_wall_s", None)
    if max_wall_s is not None:
        max_wall_s = _positive_seconds(max_wall_s)
    fx_file = str(work_dir / ("fx_r%d.txt" % (repeat_idx + 1)))
    cmd = solver_command(args, fx_file)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "src"), str(repo_root)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if args.threads is not None and args.threads > 0:
        t = str(args.threads)
        env["OMP_NUM_THREADS"] = t
        env["MKL_NUM_THREADS"] = t
        env["OPENBLAS_NUM_THREADS"] = t
    snap = node_snapshot()
    u0, s0 = _rusage_cpu()
    t0 = time.perf_counter()
    stdout, stderr, returncode, timed_out = _run_solver(
        cmd, cwd=repo_root, env=env, max_wall_s=max_wall_s
    )
    wall_ext = time.perf_counter() - t0
    u1, s1 = _rusage_cpu()
    rec: dict = {
        "repeat": repeat_idx + 1,
        "node_snapshot": snap,
        "returncode": returncode,
        "wall_external_s": round(wall_ext, 3),
        "cpu_user_s": round(u1 - u0, 3),
        "cpu_sys_s": round(s1 - s0, 3),
        "cpu_total_s": round((u1 - u0) + (s1 - s0), 3),
    }
    n_allowed = max(1, int(snap["n_cpus_allowed"]))
    rec["cpu_util"] = round(rec["cpu_total_s"] / (wall_ext * n_allowed), 4)
    rec["mean_cores"] = round(rec["cpu_total_s"] / wall_ext, 2)
    rec["fx_file_rows"] = 0
    if os.path.exists(fx_file):
        with open(fx_file) as fh:
            rec["fx_file_rows"] = sum(1 for _ in fh)
    if timed_out:
        rec["timed_out"] = True
        rec["error"] = "wall timeout after %.3f s" % max_wall_s
        rec["stdout_tail"] = _sanitize("\n".join(stdout.splitlines()[-12:]), [str(repo_root)])
        rec["stderr_tail"] = _sanitize("\n".join(stderr.splitlines()[-12:]), [str(repo_root)])
        return rec
    expected_sres = {
        "L": args.L,
        "P": args.P,
        "steps": args.steps,
        "warm": args.warm,
        "init": args.init,
        "pin": args.pin,
        "stream": args.stream,
        "re": args.re,
        "u_in": args.u_in,
        "eps": args.eps,
        "tag": "%s_r" % args.tag if args.tag else "",
    }
    try:
        sres = parse_sres(stdout, expected=expected_sres)
    except ValueError as exc:
        rec["error"] = str(exc)
        rec["stdout_tail"] = _sanitize("\n".join(stdout.splitlines()[-12:]), [str(repo_root)])
        rec["stderr_tail"] = _sanitize("\n".join(stderr.splitlines()[-12:]), [str(repo_root)])
        return rec
    rec["sres"] = sres
    rec["sres_fields_present"] = all(k in sres for k in SRES_FIELDS)
    # Three-column ledger (utilization / effective_efficiency / waste): the
    # board's performance-claim accounting.  utilization = fraction of the
    # solver's own wall time spent on stepping (not setup); effective_efficiency
    # = the already-reported cpu_util (requested core-time actually used);
    # waste = 1 - effective_efficiency.
    _sres_wall = float(sres.get("wall_s", 0.0) or 0.0)
    _sres_setup = float(sres.get("setup_s_max", 0.0) or 0.0)
    _useful_s = max(0.0, _sres_wall - _sres_setup)
    rec["utilization"] = round(_useful_s / _sres_wall if _sres_wall > 0 else 0.0, 4)
    rec["effective_efficiency"] = rec["cpu_util"]
    rec["waste"] = round(1.0 - rec["cpu_util"], 4)
    # Provenance + fail-closed flags: a ledger that violates its own contract is marked
    # instead of being quoted silently.
    rec["ledger_provenance"] = ledger_provenance(n_allowed)
    rec["ledger_violations"] = ledger_violations(
        utilization=rec["utilization"],
        effective_efficiency=rec["effective_efficiency"],
        waste=rec["waste"],
        sres_wall_s=_sres_wall,
        sres_setup_s=_sres_setup,
    )
    # Independent denominator re-derivation: closes the blind spot where a
    # systematically-wrong cpu_util (a formula or accounting bug that keeps the
    # value inside [0, 1]) still satisfies the internal contract above and is
    # passed silently.  The audit re-derives cpu_total and cpu_util from the
    # separately-stored primitives and flags any mismatch.
    rec["ledger_denominator_audit"] = ledger_denominator_audit(
        cpu_user_s=rec["cpu_user_s"],
        cpu_sys_s=rec["cpu_sys_s"],
        cpu_total_s=rec["cpu_total_s"],
        wall_external_s=rec["wall_external_s"],
        n_cpus_allowed=n_allowed,
        cpu_util=rec["cpu_util"],
    )
    rec["ledger_violations"] = list(
        dict.fromkeys(rec["ledger_violations"] + rec["ledger_denominator_audit"])
    )
    if returncode != 0 or "error" in sres:
        rec["error"] = "solver rc=%d" % returncode
        rec["stderr_tail"] = _sanitize("\n".join(stderr.splitlines()[-12:]), [str(repo_root)])
    return rec


def summarize(repeats: list[dict]) -> dict:
    """Mean / min / max / range of the headline quantities over the successful repeats."""
    ok = [r for r in repeats if "sres" in r and "error" not in r]
    out: dict = {"n_repeats": len(repeats), "n_ok": len(ok)}
    if not ok:
        out["error"] = "no successful repeat"
        return out

    def stat(key, fn):
        vals: list[float] = []
        for r in ok:
            try:
                vals.append(float(fn(r)))
            except (KeyError, TypeError):
                # A repeat that carries no value for this quantity (for example a record
                # produced before the ledger columns existed) is skipped, never fabricated:
                # the entry stays empty and the record is flagged as incomplete below.
                continue
        if not vals:
            out[key] = {
                "mean": None,
                "min": None,
                "max": None,
                "range": None,
                "range_pct": None,
                "values": [],
                "missing": True,
            }
            return
        mean = sum(vals) / len(vals)
        out[key] = {
            "mean": round(mean, 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "range": round(max(vals) - min(vals), 4),
            "range_pct": round(100.0 * (max(vals) - min(vals)) / mean, 3) if mean else None,
            "values": [round(v, 4) for v in vals],
            "missing": False,
        }

    stat("ms_per_step", lambda r: r["sres"]["ms_per_step"])
    stat("ms_min", lambda r: r["sres"]["ms_min"])
    stat("mlups", lambda r: r["sres"]["mlups"])
    stat("setup_s", lambda r: r["sres"]["setup_s_max"])
    stat("wall_s", lambda r: r["sres"]["wall_s"])
    stat("wall_external_s", lambda r: r["wall_external_s"])
    stat("cpu_total_s", lambda r: r["cpu_total_s"])
    stat("cpu_util", lambda r: r["cpu_util"])
    stat("mean_cores", lambda r: r["mean_cores"])
    stat("utilization", lambda r: r["utilization"])
    stat("effective_efficiency", lambda r: r["effective_efficiency"])
    stat("waste", lambda r: r["waste"])
    out["ledger_violations"] = sorted(
        {v for r in ok for v in r.get("ledger_violations", [])}
    )
    out["ledger_columns_complete"] = all(
        all(col in r for col in ("utilization", "effective_efficiency", "waste")) for r in ok
    )
    out["ledger_clean"] = (not out["ledger_violations"]) and out["ledger_columns_complete"]
    out["all_finite"] = all(bool(r["sres"].get("finite")) for r in ok)
    out["threads"] = sorted({int(r["sres"].get("threads", [0])[0]) for r in ok})
    out["n_cells"] = ok[0]["sres"].get("n_cells")
    out["grid"] = ok[0]["sres"].get("grid")
    out["fx_last"] = [r["sres"].get("fx_last") for r in ok]
    out["fx_mean_tail"] = [r["sres"].get("fx_mean_tail") for r in ok]
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--L", type=float, default=240.0)
    ap.add_argument(
        "--P", type=int, default=0, help="rank count; 0 = NUMA domains with allowed cpus"
    )
    ap.add_argument(
        "--threads", type=int, default=None, help="torch threads per rank; omit = solver default"
    )
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--init", default="rest", choices=["rest", "uniform"])
    ap.add_argument("--re", type=float, default=1000.0)
    ap.add_argument("--u-in", dest="u_in", type=float, default=0.06)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--log-every", dest="log_every", type=int, default=100)
    ap.add_argument("--pin", default="numa")
    ap.add_argument("--stream", default="slice")
    ap.add_argument("--repeats", type=int, default=1, help="back-to-back repeats in this process")
    ap.add_argument(
        "--max-wall",
        dest="max_wall_s",
        type=_argparse_positive_seconds,
        default=None,
        help="per-repeat wall-clock limit in seconds; omit for the historical unbounded path",
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--node-label", dest="node_label", default="node-X")
    ap.add_argument("--out", default="", help="write the result JSON here")
    ap.add_argument(
        "--work-dir", default="", help="keep per-repeat fx files here (default: temp dir)"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    layout = numa_layout()
    if not args.P:
        args.P = max(1, int(layout["domains_with_allowed_cpus"]))
    if not args.tag:
        args.tag = "bench"
    tmp_env = None
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_env = tempfile.TemporaryDirectory(prefix="suboff_fast_node_")
        work_dir = Path(tmp_env.name)
    src = repo_root / "src" / "tensorlbm" / "suboff_fast_cpu.py"
    result: dict = {
        "schema": SCHEMA,
        "started_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "node_label": args.node_label,
        "config": {
            "L": args.L,
            "P": args.P,
            "threads_arg": args.threads,
            "steps": args.steps,
            "warm": args.warm,
            "init": args.init,
            "re": args.re,
            "u_in": args.u_in,
            "eps": args.eps,
            "log_every": args.log_every,
            "pin": args.pin,
            "stream": args.stream,
            "repeats": args.repeats,
            "max_wall_s": args.max_wall_s,
            "tag": args.tag,
        },
        "solver": {
            "module": "tensorlbm.suboff_fast_cpu",
            "source_sha256": _sha256(src) if src.exists() else "",
        },
        "node_start": node_snapshot(),
        "command_template": [
            "<python>" if tok.endswith("python") or tok.endswith("python3") else tok
            for tok in solver_command(args, "<fx-file>")
        ],
        "repeats": [],
    }
    result["command_template"][0] = "python"
    for i in range(args.repeats):
        try:
            result["repeats"].append(run_repeat(args, i, work_dir, repo_root))
        except Exception as exc:  # noqa: BLE001 - recorded verbatim, the loop continues
            result["repeats"].append(
                {"repeat": i + 1, "error": "%s: %s" % (type(exc).__name__, exc)}
            )
        # Incremental flush after every repeat: a wall-clock kill keeps the completed repeats.
        result["summary"] = summarize(result["repeats"])
        result["complete"] = False
        if args.out:
            _write_json(result, Path(args.out))
    result["summary"] = summarize(result["repeats"])
    result["complete"] = True
    result["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = json.dumps(result, indent=2, sort_keys=False)
    if args.out:
        _write_json(result, Path(args.out))
    s = result["summary"]
    if "ms_per_step" in s:
        print(
            "BENCH node=%s L=%g P=%d steps=%d reps=%d/%d ms_per_step=%.3f (%.3f..%.3f) "
            "mlups=%.1f cpu_util=%.3f mean_cores=%.1f all_finite=%s"
            % (
                args.node_label,
                args.L,
                args.P,
                args.steps,
                s["n_ok"],
                s["n_repeats"],
                s["ms_per_step"]["mean"],
                s["ms_per_step"]["min"],
                s["ms_per_step"]["max"],
                s["mlups"]["mean"],
                s["cpu_util"]["mean"],
                s["mean_cores"]["mean"],
                s["all_finite"],
            ),
            flush=True,
        )
    else:
        print("BENCH node=%s FAILED %s" % (args.node_label, s.get("error", "unknown")), flush=True)
    if tmp_env is not None:
        shutil.rmtree(tmp_env.name, ignore_errors=True)
    return 0 if s.get("n_ok") == s.get("n_repeats") and s.get("all_finite") is True else 1


if __name__ == "__main__":
    sys.exit(main())
