"""Audit actual GEMM backend use in the SUBOFF production fast paths.

The production summary records the requested ``TENSORLBM_GEMM_MM`` value.  That
value alone cannot prove that the optional small-K kernel ran: the dispatcher
is allowed to fall back to torch.  This probe instruments fresh spawned workers
at both the Python dispatch boundary and the native kernel entry point, captures
the final population field and force history, and validates the resulting
evidence bundle.

Run the experiment::

    PYTHONPATH=src python tools/theme_siteadapt_1230_0044_44_production_gemm_provenance.py --out docs/evidence.json

Validate a committed bundle and rerun all predeclared mutations::

    PYTHONPATH=src python tools/theme_siteadapt_1230_0044_44_production_gemm_provenance.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TASK_KEY = "theme-siteadapt-1230-0044-44"
SCHEMA = "tensorlbm.production_gemm_provenance/v1"
PROBE_ACTIVE_ENV = "TENSORLBM_THEME_GEMM_PROBE_ACTIVE"
PROBE_LOG_ENV = "TENSORLBM_THEME_GEMM_PROBE_LOG"
PROBE_WORKER_KIND_ENV = "TENSORLBM_THEME_GEMM_PROBE_WORKER_KIND"
PROBE_STATE_DIR_ENV = "TENSORLBM_THEME_GEMM_PROBE_STATE_DIR"
PROBE_WORKER_LOG_ENV = "TENSORLBM_THEME_GEMM_PROBE_WORKER_LOG"
L = 20.0
STEPS = 3
WARM = 1
THREADS = 2
REL_TOL = 1e-12
MUTATION_NAMES = (
    "missing_cpu_smallk_arm",
    "swapped_smallk_request",
    "zero_native_calls",
    "inflate_torch_native",
    "native_failure_hidden",
    "worker_pid_missing",
    "nonfinite_force",
    "short_force_history",
    "final_error_over_tol",
    "force_error_over_tol",
    "disabled_claim_accepted",
    "disabled_native_inflated",
    "wrong_task_key",
    "wrong_steps",
    "missing_mutation_result",
    "false_pass_with_errors",
    "state_hash_changed",
    "dispatch_count_wrong",
    "raw_native_event_removed",
)


def _append_json_line(path: str | Path, record: dict) -> None:
    """Append one small JSON record atomically enough for concurrent workers."""
    data = (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _install_launch_probe() -> None:
    """Install probes only in fresh workers spawned by this script.

    Spawn re-imports the main module.  The parent sets the activation variables
    only after its own top-level code has run, so the instrumentation is active
    in workers without importing the optional kernel in the orchestrator.
    """
    if os.environ.get(PROBE_ACTIVE_ENV) != "1":
        return
    log = os.environ.get(PROBE_LOG_ENV)
    if not log:
        raise RuntimeError("probe log environment is missing")

    from tensorlbm.kernels import small_k_gemm as sk

    if not getattr(sk._launch, "_theme_gemm_probe", False):
        original_launch = sk._launch

        def launch(A, X, out):  # noqa: ANN001 - torch tensor contract is checked downstream
            ok = original_launch(A, X, out)
            _append_json_line(
                log,
                {
                    "event": "dispatch",
                    "pid": os.getpid(),
                    "ok": bool(ok),
                    "a_shape": list(A.shape) if hasattr(A, "shape") else None,
                    "x_shape": list(X.shape) if hasattr(X, "shape") else None,
                    "out_shape": list(out.shape) if hasattr(out, "shape") else None,
                },
            )
            return ok

        launch._theme_gemm_probe = True  # type: ignore[attr-defined]
        sk._launch = launch

    lib = sk.library()
    if lib is None:
        return

    for suffix in sorted(set(sk._DTYPES.values())):
        name = "skgemm_" + suffix
        original = getattr(lib, name)
        if getattr(original, "_theme_gemm_probe", False):
            continue

        def native(*args, _original=original, _suffix=suffix):  # noqa: ANN002, ANN003
            r, k, n, threads = (int(value) for value in args[3:7])
            _append_json_line(
                log,
                {
                    "event": "native_call",
                    "pid": os.getpid(),
                    "suffix": _suffix,
                    "R": r,
                    "K": k,
                    "N": n,
                    "threads": threads,
                },
            )
            rc = int(_original(*args))
            _append_json_line(
                log,
                {
                    "event": "native_return",
                    "pid": os.getpid(),
                    "suffix": _suffix,
                    "R": r,
                    "K": k,
                    "N": n,
                    "threads": threads,
                    "rc": rc,
                },
            )
            return rc

        native._theme_gemm_probe = True  # type: ignore[attr-defined]
        setattr(lib, name, native)


_install_launch_probe()


def _capture_worker(original, state_dir: str, worker_log: str, rank, cfg, *args):  # noqa: ANN001
    """Picklable worker wrapper that captures state/history before result queuing."""
    state_dir = Path(state_dir)
    state_path = state_dir / f"rank{rank}.npy"
    meta_path = state_dir / f"rank{rank}.json"
    code = original.__code__
    _append_json_line(worker_log, {"event": "worker_start", "pid": os.getpid(), "rank": rank})

    def profile(frame, event, arg):  # noqa: ANN001
        # The parent may terminate a worker immediately after Queue.put returns.
        # Capture from the caller at the put call, before the result is visible.
        if event != "call" or frame.f_code.co_name != "put":
            return
        caller = frame.f_back
        if caller is None or caller.f_code is not code:
            return
        _append_json_line(
            worker_log,
            {"event": "profile_capture", "pid": os.getpid(), "rank": rank},
        )
        cur = caller.f_locals.get("cur")
        hist = caller.f_locals.get("hist")
        if cur is not None:
            kind = os.environ[PROBE_WORKER_KIND_ENV]
            nzl = cfg.shape[0] if kind == "cpu" else cfg.slab_of(rank)[1]
            state = cur[:19].detach().cpu().numpy().reshape(
                19, nzl, cfg.shape[1], cfg.shape[2]
            )
            np.save(state_path, state)
        if hist is not None:
            meta = {
                "rank": rank,
                "force_history": [
                    [int(step), float(fx), float(fy), float(fz)] for step, fx, fy, fz in hist
                ],
                "r_over_l": float(caller.f_locals.get("r_over_l", float("nan"))),
            }
            meta_path.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        return original(rank, cfg, *args)
    finally:
        sys.setprofile(previous)
        _append_json_line(
            worker_log,
            {"event": "wrapper_exit", "pid": os.getpid(), "rank": rank},
        )


_CPU_WORKER_ORIGINAL = None
_DIST_WORKER_ORIGINAL = None


def _capture_cpu_worker(rank, cfg, *args):  # noqa: ANN001
    return _capture_worker(
        _CPU_WORKER_ORIGINAL,
        os.environ[PROBE_STATE_DIR_ENV],
        os.environ[PROBE_WORKER_LOG_ENV],
        rank,
        cfg,
        *args,
    )


def _capture_dist_worker(rank, cfg, *args):  # noqa: ANN001
    return _capture_worker(
        _DIST_WORKER_ORIGINAL,
        os.environ[PROBE_STATE_DIR_ENV],
        os.environ[PROBE_WORKER_LOG_ENV],
        rank,
        cfg,
        *args,
    )


def _install_worker_probe() -> None:
    """Install a picklable top-level worker wrapper in parent and spawned child."""
    global _CPU_WORKER_ORIGINAL, _DIST_WORKER_ORIGINAL
    kind = os.environ.get(PROBE_WORKER_KIND_ENV)
    if kind == "cpu":
        import tensorlbm.suboff_fast_cpu as module

        if getattr(module._worker, "_theme_worker_probe", False):
            return
        _CPU_WORKER_ORIGINAL = module._worker
        module._worker = _capture_cpu_worker
        module._worker._theme_worker_probe = True  # type: ignore[attr-defined]
    elif kind == "dist":
        import tensorlbm.suboff_fast_dist as module

        if getattr(module._worker, "_theme_worker_probe", False):
            return
        _DIST_WORKER_ORIGINAL = module._worker
        module._worker = _capture_dist_worker
        module._worker._theme_worker_probe = True  # type: ignore[attr-defined]


def _restore_worker_probe(module) -> None:
    if getattr(module._worker, "_theme_worker_probe", False):
        module._worker = _CPU_WORKER_ORIGINAL if module.__name__.endswith("suboff_fast_cpu") else _DIST_WORKER_ORIGINAL


_install_worker_probe()


@contextmanager
def _environment(values: dict[str, str | None]):
    old = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha256_array(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _sha256_json(record: dict) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()



def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _subject_hashes() -> dict[str, str]:
    return {
        name: _sha256_file(SRC / "tensorlbm" / name)
        for name in (
            "suboff_fast_cpu.py",
            "suboff_fast_dist.py",
            "gemm_step.py",
            "kernels/small_k_gemm.py",
        )
    }


def _run_id(source_commit: str, tool_sha256: str, config: dict) -> str:
    return _sha256_json(
        {"source_commit": source_commit, "tool_sha256": tool_sha256, "config": config}
    )[:16]

def _relative_error(actual: np.ndarray, reference: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: {actual.shape} != {reference.shape}")
    scale = max(1e-30, float(np.max(np.abs(reference))))
    return float(np.max(np.abs(actual - reference)) / scale)


def _backend_claim_errors(arm: dict) -> list[str]:
    errors: list[str] = []
    requested = arm.get("requested_backend")
    actual = arm.get("actual_backend")
    if requested == "smallk" and int(arm.get("native_launch_calls", -1)) <= 0:
        errors.append("requested smallk but no native kernel launch was observed")
    if requested == "torch" and int(arm.get("native_launch_calls", 0)) > 0:
        errors.append("requested torch but native small-K launches were observed")
    if actual in ("smallk", "smallk+torch") and int(arm.get("native_successes", -1)) != int(
        arm.get("native_launch_calls", -2)
    ):
        errors.append("actual smallk has failed or missing native returns")
    return errors


def _assemble_state(state_dir: Path, cfg, solver: str, workers: int) -> np.ndarray:
    full = np.empty((19,) + tuple(cfg.shape), dtype=np.float32)
    for rank in range(workers):
        local = np.load(state_dir / f"rank{rank}.npy")
        if solver == "cpu":
            z0, nzl = 0, cfg.shape[0]
        else:
            z0, nzl = cfg.slab_of(rank)
        expected = (19, nzl, cfg.shape[1], cfg.shape[2])
        if local.shape != expected:
            raise RuntimeError(f"rank {rank} state shape {local.shape} != {expected}")
        full[:, z0 : z0 + nzl] = local
    return full


def _run_arm(solver: str, backend: str, *, disabled: bool = False) -> tuple[dict, np.ndarray, np.ndarray]:
    if solver not in ("cpu", "dist") or backend not in ("torch", "smallk"):
        raise ValueError("unsupported arm")
    with tempfile.TemporaryDirectory(prefix="tensorlbm_gemm_probe_") as tmp:
        root = Path(tmp)
        state_dir = root / "state"
        state_dir.mkdir()
        probe_log = root / "launch.jsonl"
        worker_log = root / "workers.jsonl"
        env = {
            PROBE_ACTIVE_ENV: "1",
            PROBE_LOG_ENV: str(probe_log),
            PROBE_WORKER_KIND_ENV: solver,
            PROBE_STATE_DIR_ENV: str(state_dir),
            PROBE_WORKER_LOG_ENV: str(worker_log),
            "TENSORLBM_GEMM_MM": backend,
            "TENSORLBM_SMALL_K_GEMM": "0" if disabled else "1",
            "OMP_NUM_THREADS": None,
            "OPENBLAS_NUM_THREADS": None,
            "MKL_NUM_THREADS": None,
        }
        if solver == "cpu":
            import tensorlbm.suboff_fast_cpu as module

            cfg = module.SuboffFastConfig(
                L=L,
                steps=STEPS,
                warm=WARM,
                P=1,
                threads=THREADS,
                pin="none",
                init="uniform",
                log_every=1,
                tag=f"probe_cpu_{os.getpid()}",
            )
            with _environment(env):
                _install_worker_probe()
                try:
                    rec = module.run_suboff_fast(cfg)
                finally:
                    _restore_worker_probe(module)
            workers = 1
        else:
            import tensorlbm.suboff_fast_dist as module

            cfg = module.SuboffFastDistConfig(
                L=L,
                steps=STEPS,
                warm=WARM,
                n_nodes=1,
                p_local=2,
                node=0,
                threads=THREADS,
                pin="none",
                init="uniform",
                log_every=1,
                nstrip=2,
                tag=f"probe_dist_{os.getpid()}",
            )
            with _environment(env):
                _install_worker_probe()
                try:
                    rec = module.run_suboff_fast_dist(cfg, out_dir=str(root / "out"))
                finally:
                    _restore_worker_probe(module)
                    import torch.distributed as distributed

                    if distributed.is_initialized():
                        distributed.destroy_process_group()
            workers = 2

        if "error" in rec:
            raise RuntimeError(f"{solver} arm failed: {rec['error']}")
        if solver == "dist" and rec.get("dead"):
            raise RuntimeError(f"distributed arm failed: {rec['dead']}")
        if solver == "dist" and any(item[1] is None for item in rec["workers"]):
            raise RuntimeError("distributed worker reported an error")

        events = _read_jsonl(probe_log)
        worker_events = _read_jsonl(worker_log)
        try:
            state = _assemble_state(state_dir, cfg, solver, workers)
            meta = json.loads((state_dir / "rank0.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"state capture failed for {solver}/{backend}: files={sorted(p.name for p in state_dir.iterdir())} "
                f"worker_events={worker_events}"
            ) from exc
        history = np.asarray(meta["force_history"], dtype=np.float64)
        if history.shape != (STEPS, 4):
            raise RuntimeError(f"force history shape {history.shape} != {(STEPS, 4)}")
        if not np.isfinite(state).all() or not np.isfinite(history).all():
            raise RuntimeError("non-finite state or force history")

        dispatch = [event for event in events if event["event"] == "dispatch"]
        native_calls = [event for event in events if event["event"] == "native_call"]
        native_returns = [event for event in events if event["event"] == "native_return"]
        native_successes = sum(event["rc"] == 0 for event in native_returns)
        native_failures = sum(event["rc"] != 0 for event in native_returns)
        worker_pids = sorted(
            {int(event["pid"]) for event in worker_events if event["event"] == "worker_start"}
        )
        native_by_pid = Counter(int(event["pid"]) for event in native_calls)
        dispatch_by_pid = Counter(int(event["pid"]) for event in dispatch)
        shape_counts = Counter(
            (event["suffix"], event["R"], event["K"], event["N"], event["threads"])
            for event in native_calls
        )
        if backend == "torch":
            actual = "torch"
        elif native_calls and native_successes == len(native_calls) == len(native_returns):
            actual = "smallk" if len(native_calls) == len(dispatch) else "smallk+torch"
        elif native_calls:
            actual = "smallk_with_failures"
        else:
            actual = "torch_fallback"

        if solver == "cpu":
            sres_finite = bool(rec.get("finite"))
            force_last_matches = bool(history[-1, 1] == rec.get("fx_last"))
            sres_backend = rec.get("gemm_backend")
        else:
            sres_finite = bool(all(item[9] for item in rec["workers"]))
            worker0 = next(item for item in rec["workers"] if item[0] == 0)
            force_last_matches = bool(history[-1, 1] == worker0[12][-1][1])
            sres_backend = None

        arm = {
            "solver": solver,
            "requested_backend": backend,
            "actual_backend": actual,
            "small_k_disabled": bool(disabled),
            "expected_workers": workers,
            "worker_pids": worker_pids,
            "dispatch_attempts": len(dispatch),
            "dispatch_attempts_by_pid": {str(k): v for k, v in sorted(dispatch_by_pid.items())},
            "native_launch_calls": len(native_calls),
            "fallback_dispatches": len(dispatch) - len(native_calls),
            "native_successes": int(native_successes),
            "native_failures": int(native_failures),
            "native_calls_by_pid": {str(k): v for k, v in sorted(native_by_pid.items())},
            "native_shape_counts": [
                {
                    "suffix": key[0],
                    "R": key[1],
                    "K": key[2],
                    "N": key[3],
                    "threads": key[4],
                    "count": value,
                }
                for key, value in sorted(shape_counts.items())
            ],
            "force_history": history.tolist(),
            "force_history_sha256": _sha256_array(history),
            "force_last_matches_sres": force_last_matches,
            "final_state_shape": list(state.shape),
            "final_state_dtype": str(state.dtype),
            "final_state_sha256": _sha256_array(state),
            "final_state_min": float(state.min()),
            "final_state_max": float(state.max()),
            "sres_finite": sres_finite,
            "sres_gemm_backend": sres_backend,
            "events": events,
            "worker_events": worker_events,
        }
        arm["final_state_commitment"] = _sha256_json(
            {
                "shape": arm["final_state_shape"],
                "dtype": arm["final_state_dtype"],
                "sha256": arm["final_state_sha256"],
                "min": arm["final_state_min"],
                "max": arm["final_state_max"],
            }
        )
        arm["force_history_commitment"] = _sha256_json(
            {
                "shape": list(history.shape),
                "sha256": arm["force_history_sha256"],
            }
        )
        arm["backend_claim_errors"] = _backend_claim_errors(arm)
        return arm, state, history


def apply_mutation(evidence: dict, name: str) -> dict:
    """Apply one predeclared evidence mutation to a deep copy."""
    if name not in MUTATION_NAMES:
        raise KeyError(name)
    mutated = copy.deepcopy(evidence)
    arms = mutated["arms"]
    if name == "missing_cpu_smallk_arm":
        del arms["cpu_smallk"]
    elif name == "swapped_smallk_request":
        arms["cpu_smallk"]["requested_backend"] = "torch"
    elif name == "zero_native_calls":
        arms["cpu_smallk"]["native_launch_calls"] = 0
    elif name == "inflate_torch_native":
        arms["cpu_torch"]["native_launch_calls"] = 1
    elif name == "native_failure_hidden":
        arms["cpu_smallk"]["native_failures"] = 1
    elif name == "worker_pid_missing":
        arms["dist_smallk"]["worker_pids"] = []
    elif name == "nonfinite_force":
        arms["cpu_torch"]["force_history"][0][1] = float("nan")
    elif name == "short_force_history":
        arms["dist_torch"]["force_history"].pop()
    elif name == "final_error_over_tol":
        mutated["comparisons"]["cpu"]["final_state_max_rel"] = REL_TOL * 10
    elif name == "force_error_over_tol":
        mutated["comparisons"]["dist"]["force_history_max_rel"] = REL_TOL * 10
    elif name == "disabled_claim_accepted":
        mutated["disabled_smallk"]["strict_gate_rejected"] = False
    elif name == "disabled_native_inflated":
        mutated["disabled_smallk"]["native_launch_calls"] = 1
    elif name == "wrong_task_key":
        mutated["task_key"] = "wrong"
    elif name == "wrong_steps":
        mutated["config"]["steps"] = STEPS + 1
    elif name == "missing_mutation_result":
        if mutated.get("mutations"):
            mutated["mutations"].pop()
    elif name == "false_pass_with_errors":
        mutated["validation_errors"] = ["injected"]
        mutated["verdict"] = "PASS"
    elif name == "state_hash_changed":
        arms["cpu_smallk"]["final_state_sha256"] = "0" * 64
    elif name == "dispatch_count_wrong":
        arms["dist_smallk"]["dispatch_attempts"] = 0
    elif name == "raw_native_event_removed":
        events = arms["cpu_smallk"]["events"]
        index = next(i for i, event in enumerate(events) if event["event"] == "native_call")
        events.pop(index)
    return mutated


def validate_evidence(evidence: dict) -> list[str]:
    """Return all contract violations; an empty list is the only passing result."""
    errors: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    require(evidence.get("schema") == SCHEMA, "schema mismatch")
    require(evidence.get("task_key") == TASK_KEY, "task key mismatch")
    provenance = evidence.get("provenance", {})
    source_commit = provenance.get("source_commit", "")
    tool_sha256 = provenance.get("tool_sha256", "")
    require(len(source_commit) == 40, "source commit missing")
    require(tool_sha256 == _sha256_file(Path(__file__)), "tool hash mismatch")
    require(provenance.get("subject_sha256") == _subject_hashes(), "subject hash mismatch")
    config = evidence.get("config", {})
    require(config.get("L") == L, "L mismatch")
    require(config.get("steps") == STEPS, "steps mismatch")
    require(config.get("warm") == WARM, "warm mismatch")
    require(config.get("threads") == THREADS, "threads mismatch")
    require(config.get("rel_tol") == REL_TOL, "relative tolerance mismatch")
    require(
        provenance.get("run_id") == _run_id(source_commit, tool_sha256, config),
        "run identity mismatch",
    )

    arms = evidence.get("arms", {})
    expected_arms = {"cpu_torch", "cpu_smallk", "dist_torch", "dist_smallk"}
    require(set(arms) == expected_arms, "arm set mismatch")
    for name in sorted(expected_arms & set(arms)):
        arm = arms[name]
        solver, backend = name.split("_", 1)
        workers = 1 if solver == "cpu" else 2
        expected_calls = 2 * (WARM + STEPS) * workers
        require(arm.get("solver") == solver, f"{name}: solver mismatch")
        require(arm.get("requested_backend") == backend, f"{name}: requested backend mismatch")
        require(arm.get("expected_workers") == workers, f"{name}: worker count mismatch")
        require(arm.get("small_k_disabled") is False, f"{name}: kernel disable flag mismatch")
        require(len(arm.get("worker_pids", [])) == workers, f"{name}: worker pid evidence missing")
        require(arm.get("force_last_matches_sres") is True, f"{name}: force/SRES mismatch")
        require(arm.get("sres_finite") is True, f"{name}: SRES non-finite")
        events = arm.get("events", [])
        dispatch = [event for event in events if event.get("event") == "dispatch"]
        native_calls = [event for event in events if event.get("event") == "native_call"]
        native_returns = [event for event in events if event.get("event") == "native_return"]
        require(len(dispatch) == arm.get("dispatch_attempts"), f"{name}: raw dispatch count mismatch")
        raw_dispatch_by_pid = Counter(int(event["pid"]) for event in dispatch)
        require(
            {str(k): v for k, v in sorted(raw_dispatch_by_pid.items())}
            == arm.get("dispatch_attempts_by_pid"),
            f"{name}: raw dispatch pid counts mismatch",
        )
        require(
            len(dispatch) - len(native_calls) == arm.get("fallback_dispatches"),
            f"{name}: raw fallback count mismatch",
        )
        require(
            len(native_calls) == arm.get("native_launch_calls"),
            f"{name}: raw native call count mismatch",
        )
        require(
            sum(event.get("rc") == 0 for event in native_returns) == arm.get("native_successes"),
            f"{name}: raw native success count mismatch",
        )
        require(
            sum(event.get("rc") != 0 for event in native_returns) == arm.get("native_failures"),
            f"{name}: raw native failure count mismatch",
        )
        raw_native_by_pid = Counter(int(event["pid"]) for event in native_calls)
        require(
            {str(k): v for k, v in sorted(raw_native_by_pid.items())}
            == arm.get("native_calls_by_pid"),
            f"{name}: raw native pid counts mismatch",
        )
        worker_events = arm.get("worker_events", [])
        raw_worker_pids = sorted(
            {int(event["pid"]) for event in worker_events if event.get("event") == "worker_start"}
        )
        require(raw_worker_pids == arm.get("worker_pids"), f"{name}: raw worker pids mismatch")
        raw_shapes = Counter(
            (event["suffix"], event["R"], event["K"], event["N"], event["threads"])
            for event in native_calls
        )
        raw_shape_rows = [
            {
                "suffix": key[0],
                "R": key[1],
                "K": key[2],
                "N": key[3],
                "threads": key[4],
                "count": value,
            }
            for key, value in sorted(raw_shapes.items())
        ]
        require(raw_shape_rows == arm.get("native_shape_counts"), f"{name}: raw shape counts mismatch")
        require(
            len(arm.get("final_state_sha256", "")) == 64,
            f"{name}: final state hash missing",
        )
        state_commitment = _sha256_json(
            {
                "shape": arm.get("final_state_shape"),
                "dtype": arm.get("final_state_dtype"),
                "sha256": arm.get("final_state_sha256"),
                "min": arm.get("final_state_min"),
                "max": arm.get("final_state_max"),
            }
        )
        require(
            arm.get("final_state_commitment") == state_commitment,
            f"{name}: final state commitment mismatch",
        )
        history = np.asarray(arm.get("force_history", []), dtype=np.float64)
        require(history.shape == (STEPS, 4), f"{name}: force history shape mismatch")
        if history.shape == (STEPS, 4):
            require(bool(np.isfinite(history).all()), f"{name}: force history non-finite")
            force_commitment = _sha256_json(
                {
                    "shape": list(history.shape),
                    "sha256": arm.get("force_history_sha256"),
                }
            )
            require(
                arm.get("force_history_commitment") == force_commitment,
                f"{name}: force history commitment mismatch",
            )
        if backend == "torch":
            require(arm.get("actual_backend") == "torch", f"{name}: actual backend mismatch")
            require(arm.get("dispatch_attempts") == 0, f"{name}: unexpected dispatch")
            require(arm.get("native_launch_calls") == 0, f"{name}: unexpected native launch")
            require(arm.get("fallback_dispatches") == 0, f"{name}: unexpected fallback")
        else:
            require(
                arm.get("actual_backend") == "smallk+torch",
                f"{name}: actual backend mismatch",
            )
            require(
                arm.get("dispatch_attempts") == expected_calls,
                f"{name}: dispatch count mismatch",
            )
            require(
                arm.get("native_launch_calls") == (WARM + STEPS) * workers,
                f"{name}: native launch count mismatch",
            )
            require(
                arm.get("fallback_dispatches") == (WARM + STEPS) * workers,
                f"{name}: fallback dispatch count mismatch",
            )
            require(
                arm.get("native_successes") == (WARM + STEPS) * workers,
                f"{name}: native success count mismatch",
            )
            require(arm.get("native_failures") == 0, f"{name}: native failures present")
            by_pid = arm.get("native_calls_by_pid", {})
            require(len(by_pid) == workers, f"{name}: native pid coverage mismatch")
            require(
                all(int(value) == (WARM + STEPS) for value in by_pid.values()),
                f"{name}: per-worker native count mismatch",
            )
            shape_pairs = {(row["R"], row["K"]) for row in arm.get("native_shape_counts", [])}
            require(shape_pairs == {(19, 29)}, f"{name}: native production GEMM shape mismatch")
        require(not arm.get("backend_claim_errors"), f"{name}: backend claim errors")

    comparisons = evidence.get("comparisons", {})
    require(set(comparisons) == {"cpu", "dist"}, "comparison set mismatch")
    for solver in ("cpu", "dist"):
        row = comparisons.get(solver, {})
        require(
            float(row.get("final_state_max_rel", math.inf)) <= REL_TOL,
            f"{solver}: final state error exceeds tolerance",
        )
        require(
            float(row.get("force_history_max_rel", math.inf)) <= REL_TOL,
            f"{solver}: force history error exceeds tolerance",
        )

    disabled = evidence.get("disabled_smallk", {})
    require(disabled.get("requested_backend") == "smallk", "disabled: request mismatch")
    require(disabled.get("small_k_disabled") is True, "disabled: disable flag mismatch")
    require(disabled.get("actual_backend") == "torch_fallback", "disabled: fallback not identified")
    require(disabled.get("native_launch_calls") == 0, "disabled: native launch must be zero")
    require(
        disabled.get("dispatch_attempts") == 2 * (WARM + STEPS),
        "disabled: dispatch attempts missing",
    )
    disabled_events = disabled.get("events", [])
    require(
        sum(event.get("event") == "dispatch" for event in disabled_events)
        == disabled.get("dispatch_attempts"),
        "disabled: raw dispatch count mismatch",
    )
    require(
        sum(event.get("event") == "native_call" for event in disabled_events) == 0,
        "disabled: raw native call must be zero",
    )
    require(
        sum(
            event.get("event") == "worker_start"
            for event in disabled.get("worker_events", [])
        )
        == 1,
        "disabled: raw worker evidence missing",
    )
    require(disabled.get("sres_gemm_backend") == "smallk", "disabled: false SRES provenance absent")
    require(bool(disabled.get("backend_claim_errors")), "disabled: claim error not exposed")
    require(disabled.get("strict_gate_rejected") is True, "disabled: strict gate did not reject")

    mutations = evidence.get("mutations", [])
    require(
        [row.get("name") for row in mutations] == list(MUTATION_NAMES),
        "mutation result set/order mismatch",
    )
    require(all(row.get("rejected") is True for row in mutations), "mutation was not rejected")
    require(evidence.get("validation_errors") == [], "validation errors present")
    require(evidence.get("verdict") == "PASS", "verdict is not PASS")
    return errors


def run_mutation_self_test(evidence: dict) -> list[dict]:
    results = []
    for name in MUTATION_NAMES:
        candidate = apply_mutation(evidence, name)
        errors = validate_evidence(candidate)
        results.append({"name": name, "rejected": bool(errors), "error_count": len(errors)})
    return results


def run_experiment() -> dict:
    arms: dict[str, dict] = {}
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for solver in ("cpu", "dist"):
        for backend in ("torch", "smallk"):
            name = f"{solver}_{backend}"
            arm, state, history = _run_arm(solver, backend)
            arms[name] = arm
            arrays[name] = (state, history)

    disabled, _, _ = _run_arm("cpu", "smallk", disabled=True)
    disabled["strict_gate_rejected"] = bool(disabled["backend_claim_errors"])

    comparisons = {}
    for solver in ("cpu", "dist"):
        ref_state, ref_history = arrays[f"{solver}_torch"]
        got_state, got_history = arrays[f"{solver}_smallk"]
        comparisons[solver] = {
            "final_state_max_rel": _relative_error(got_state, ref_state),
            "final_state_bitwise": bool(np.array_equal(got_state, ref_state)),
            "force_history_max_rel": _relative_error(got_history, ref_history),
            "force_history_bitwise": bool(np.array_equal(got_history, ref_history)),
        }

    evidence = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "L": L,
            "steps": STEPS,
            "warm": WARM,
            "threads": THREADS,
            "pin": "none",
            "init": "uniform",
            "log_every": 1,
            "rel_tol": REL_TOL,
            "relative_error_definition": "max(abs(actual-reference))/max(1e-30,max(abs(reference)))",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": __import__("torch").__version__,
        },
        "provenance": {
            "source_commit": _source_commit(),
            "tool_sha256": _sha256_file(Path(__file__)),
            "subject_sha256": _subject_hashes(),
        },
        "arms": arms,
        "comparisons": comparisons,
        "disabled_smallk": disabled,
    }
    evidence["provenance"]["run_id"] = _run_id(
        evidence["provenance"]["source_commit"],
        evidence["provenance"]["tool_sha256"],
        evidence["config"],
    )
    evidence["mutations"] = []
    evidence["mutations"] = run_mutation_self_test(evidence)
    evidence["validation_errors"] = []
    evidence["verdict"] = "PASS"
    evidence["validation_errors"] = validate_evidence(evidence)
    evidence["verdict"] = "PASS" if not evidence["validation_errors"] else "FAIL"
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="")
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--evidence",
        default=str(
            REPO
            / "docs"
            / f"{TASK_KEY.replace('-', '_')}_production_gemm_provenance_evidence.json"
        ),
    )
    args = parser.parse_args(argv)
    if args.check:
        evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
        errors = validate_evidence(evidence)
        mutations = run_mutation_self_test(evidence)
        rejected = sum(row["rejected"] for row in mutations)
        print(
            json.dumps(
                {
                    "verdict": "PASS" if not errors and rejected == len(mutations) else "FAIL",
                    "validation_errors": errors,
                    "mutations_rejected": rejected,
                    "mutations_total": len(mutations),
                },
                indent=2,
            )
        )
        return 0 if not errors and rejected == len(mutations) else 1

    evidence = run_experiment()
    out = Path(args.out or args.evidence)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(out),
                "verdict": evidence["verdict"],
                "validation_errors": evidence["validation_errors"],
                "mutations_rejected": sum(row["rejected"] for row in evidence["mutations"]),
                "mutations_total": len(evidence["mutations"]),
                "comparisons": evidence["comparisons"],
            },
            indent=2,
        )
    )
    return 0 if evidence["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
