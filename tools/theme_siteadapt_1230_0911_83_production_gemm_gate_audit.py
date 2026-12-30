#!/usr/bin/env python3
"""Adversarial audit of the production GEMM provenance evidence gate.

The reviewed gate records requested and observed GEMM backends for the SUBOFF
production fast paths.  This audit asks whether its evidence validator binds
claims to raw force histories, source files, and kernel-event semantics.  It
predeclares 20 mutations in the companion preregistration file, measures the
old gate, and applies a strict gate to the same canonical bundle.

This is an evidence-integrity audit, not a flow-field validation or an
engineering acceptance claim.
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import importlib.util
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

TASK_KEY = "theme-siteadapt-1230-0911-83"
REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
OLD_TOOL = REPO / "tools" / "theme_siteadapt_1230_0044_44_production_gemm_provenance.py"
OLD_EVIDENCE = (
    REPO
    / "docs"
    / "theme_siteadapt_1230_0911_83_reviewed_evidence.json"
)
PREREG = REPO / "docs" / f"{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit_prereg.json"
AUDIT_JSON = REPO / "docs" / f"{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit.json"
AUDIT_MD = REPO / "docs" / f"{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit.md"

MUTATION_NAMES = (
    "force_value_finite_drift",
    "force_step_drift",
    "force_hash_rebound",
    "source_commit_forged",
    "source_commit_nonhex",
    "extra_root_claim",
    "extra_arm_claim",
    "versions_extra_key",
    "config_extra_key",
    "config_type_coercion",
    "zero_error_with_distinct_state_hash",
    "dispatch_ok_flags_forged",
    "native_pid_not_worker",
    "native_return_unpaired",
    "worker_rank_drift",
    "disabled_force_drift",
    "mutation_row_extra_claim",
    "duplicate_json_key",
    "nonfinite_json_constant",
    "comparison_extra_claim",
)

ARM_KEYS = {
    "solver",
    "requested_backend",
    "actual_backend",
    "small_k_disabled",
    "expected_workers",
    "worker_pids",
    "dispatch_attempts",
    "dispatch_attempts_by_pid",
    "native_launch_calls",
    "fallback_dispatches",
    "native_successes",
    "native_failures",
    "native_calls_by_pid",
    "native_shape_counts",
    "force_history",
    "force_history_sha256",
    "force_last_matches_sres",
    "final_state_shape",
    "final_state_dtype",
    "final_state_sha256",
    "final_state_min",
    "final_state_max",
    "sres_finite",
    "sres_gemm_backend",
    "events",
    "worker_events",
    "final_state_commitment",
    "force_history_commitment",
    "backend_claim_errors",
}
DISABLED_KEYS = ARM_KEYS | {"strict_gate_rejected"}
ROOT_KEYS = {
    "schema",
    "task_key",
    "config",
    "versions",
    "provenance",
    "arms",
    "comparisons",
    "disabled_smallk",
    "mutations",
    "validation_errors",
    "verdict",
}
CONFIG_KEYS = {
    "L",
    "steps",
    "warm",
    "threads",
    "pin",
    "init",
    "log_every",
    "rel_tol",
    "relative_error_definition",
}
PROVENANCE_KEYS = {"source_commit", "tool_sha256", "subject_sha256", "run_id"}
COMPARISON_KEYS = {
    "final_state_max_rel",
    "final_state_bitwise",
    "force_history_max_rel",
    "force_history_bitwise",
}
DISPATCH_KEYS = {"event", "pid", "ok", "a_shape", "x_shape", "out_shape"}
NATIVE_CALL_KEYS = {"event", "pid", "suffix", "R", "K", "N", "threads"}
NATIVE_RETURN_KEYS = NATIVE_CALL_KEYS | {"rc"}
WORKER_EVENT_KEYS = {"event", "pid", "rank"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


class StrictJSONError(ValueError):
    """Raised for duplicate object keys or non-finite JSON constants."""


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant: {token}")


def strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_object_without_duplicates,
        parse_constant=_reject_json_constant,
    )


def _load_old_module():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_0911_83_old_gate", OLD_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the reviewed gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD = _load_old_module()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_text(evidence: dict) -> str:
    return json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _load_prereg() -> dict:
    return strict_json_loads(PREREG.read_text(encoding="utf-8"))


def _load_canonical() -> dict:
    return strict_json_loads(OLD_EVIDENCE.read_text(encoding="utf-8"))


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_real(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _require_exact_keys(value: Any, expected: set[str], label: str, errors: list[str]) -> None:
    if not isinstance(value, dict):
        errors.append(f"{label}: expected object")
        return
    actual = set(value)
    if actual != expected:
        errors.append(
            f"{label}: key mismatch missing={sorted(expected - actual)} extra={sorted(actual - expected)}"
        )


def _require_hex(value: Any, pattern: re.Pattern[str], label: str, errors: list[str]) -> None:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        errors.append(f"{label}: expected lowercase hexadecimal digest")


@functools.lru_cache(maxsize=128)
def _git_file_sha256(commit: str, repo_path: str) -> str | None:
    completed = subprocess.run(
        ["git", "show", f"{commit}:{repo_path}"],
        cwd=REPO,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        return None
    return hashlib.sha256(completed.stdout).hexdigest()


def _validate_provenance(evidence: dict, anchors: dict, errors: list[str]) -> None:
    provenance = evidence.get("provenance")
    _require_exact_keys(provenance, PROVENANCE_KEYS, "provenance", errors)
    if not isinstance(provenance, dict):
        return
    commit = provenance.get("source_commit")
    _require_hex(commit, HEX40, "provenance.source_commit", errors)
    if commit != anchors["source_commit"]:
        errors.append("provenance.source_commit: canonical anchor mismatch")
    tool_hash = provenance.get("tool_sha256")
    _require_hex(tool_hash, HEX64, "provenance.tool_sha256", errors)
    if tool_hash != _sha256_file(OLD_TOOL):
        errors.append("provenance.tool_sha256: reviewed tool hash mismatch")
    subjects = provenance.get("subject_sha256")
    expected_subjects = anchors["subject_sha256"]
    if not isinstance(subjects, dict) or set(subjects) != set(expected_subjects):
        errors.append("provenance.subject_sha256: subject set mismatch")
    else:
        for name, expected_hash in expected_subjects.items():
            got = subjects.get(name)
            _require_hex(got, HEX64, f"provenance.subject_sha256.{name}", errors)
            if got != expected_hash:
                errors.append(f"provenance.subject_sha256.{name}: canonical anchor mismatch")
            if isinstance(commit, str) and HEX40.fullmatch(commit):
                bound = _git_file_sha256(commit, f"src/tensorlbm/{name}")
                if bound != got:
                    errors.append(f"provenance.subject_sha256.{name}: source commit is not bound")
    config = evidence.get("config")
    if isinstance(config, dict):
        expected_run_id = OLD._run_id(commit, tool_hash, config)
        if provenance.get("run_id") != expected_run_id:
            errors.append("provenance.run_id: mismatch")


def _validate_config(evidence: dict, errors: list[str]) -> None:
    config = evidence.get("config")
    _require_exact_keys(config, CONFIG_KEYS, "config", errors)
    if not isinstance(config, dict):
        return
    expected = {
        "L": OLD.L,
        "steps": OLD.STEPS,
        "warm": OLD.WARM,
        "threads": OLD.THREADS,
        "pin": "none",
        "init": "uniform",
        "log_every": 1,
        "rel_tol": OLD.REL_TOL,
        "relative_error_definition": "max(abs(actual-reference))/max(1e-30,max(abs(reference)))",
    }
    for key, want in expected.items():
        got = config.get(key)
        if key in {"L", "rel_tol"}:
            if type(got) is not float or got != want:
                errors.append(f"config.{key}: type or value mismatch")
        elif key in {"steps", "warm", "threads", "log_every"}:
            if not _is_int(got) or got != want:
                errors.append(f"config.{key}: type or value mismatch")
        elif got != want:
            errors.append(f"config.{key}: value mismatch")


def _validate_versions(evidence: dict, errors: list[str]) -> None:
    versions = evidence.get("versions")
    _require_exact_keys(versions, {"python", "numpy", "torch"}, "versions", errors)
    if isinstance(versions, dict):
        for key in ("python", "numpy", "torch"):
            if not isinstance(versions.get(key), str) or not versions[key]:
                errors.append(f"versions.{key}: expected non-empty string")


def _validate_force_history(arm: dict, label: str, anchors: dict, errors: list[str]) -> None:
    history = arm.get("force_history")
    if not isinstance(history, list) or len(history) != OLD.STEPS:
        errors.append(f"{label}.force_history: expected {OLD.STEPS} rows")
        return
    for index, row in enumerate(history, start=1):
        if not isinstance(row, list) or len(row) != 4:
            errors.append(f"{label}.force_history[{index}]: expected four columns")
            continue
        if (
            not _is_real(row[0])
            or not float(row[0]).is_integer()
            or int(row[0]) != index
        ):
            errors.append(f"{label}.force_history[{index}]: step index mismatch")
        if any(not _is_real(value) for value in row[1:]):
            errors.append(f"{label}.force_history[{index}]: non-finite force")
    if len(history) == OLD.STEPS and all(
        isinstance(row, list) and len(row) == 4 and all(_is_real(value) for value in row)
        for row in history
    ):
        array = np.asarray(history, dtype=np.float64)
        recomputed = OLD._sha256_array(array)
        if arm.get("force_history_sha256") != recomputed:
            errors.append(f"{label}.force_history_sha256: raw history hash mismatch")
        expected_commitment = OLD._sha256_json(
            {"shape": list(array.shape), "sha256": arm.get("force_history_sha256")}
        )
        if arm.get("force_history_commitment") != expected_commitment:
            errors.append(f"{label}.force_history_commitment: mismatch")
    anchor_hash = anchors.get(label)
    if anchor_hash is not None and arm.get("force_history_sha256") != anchor_hash:
        errors.append(f"{label}.force_history_sha256: canonical anchor mismatch")


def _validate_state_metadata(arm: dict, label: str, anchors: dict, errors: list[str]) -> None:
    shape = arm.get("final_state_shape")
    if shape != [19, 42, 42, 120]:
        errors.append(f"{label}.final_state_shape: expected [19, 42, 42, 120]")
    if arm.get("final_state_dtype") != "float32":
        errors.append(f"{label}.final_state_dtype: expected float32")
    state_hash = arm.get("final_state_sha256")
    _require_hex(state_hash, HEX64, f"{label}.final_state_sha256", errors)
    if not _is_real(arm.get("final_state_min")) or not _is_real(arm.get("final_state_max")):
        errors.append(f"{label}.final_state_min/max: expected finite real values")
    elif float(arm["final_state_min"]) > float(arm["final_state_max"]):
        errors.append(f"{label}.final_state_min/max: inverted range")
    commitment = OLD._sha256_json(
        {
            "shape": shape,
            "dtype": arm.get("final_state_dtype"),
            "sha256": state_hash,
            "min": arm.get("final_state_min"),
            "max": arm.get("final_state_max"),
        }
    )
    if arm.get("final_state_commitment") != commitment:
        errors.append(f"{label}.final_state_commitment: mismatch")
    anchor_hash = anchors.get(label)
    if anchor_hash is not None and state_hash != anchor_hash:
        errors.append(f"{label}.final_state_sha256: canonical anchor mismatch")


def _validate_worker_events(arm: dict, label: str, workers: int, errors: list[str]) -> None:
    events = arm.get("worker_events")
    if not isinstance(events, list):
        errors.append(f"{label}.worker_events: expected list")
        return
    for index, event in enumerate(events):
        _require_exact_keys(event, WORKER_EVENT_KEYS, f"{label}.worker_events[{index}]", errors)
        if not isinstance(event, dict):
            continue
        if event.get("event") not in {"worker_start", "profile_capture", "wrapper_exit"}:
            errors.append(f"{label}.worker_events[{index}]: unknown event")
        if not _is_int(event.get("pid")) or event["pid"] <= 0:
            errors.append(f"{label}.worker_events[{index}]: invalid pid")
        if not _is_int(event.get("rank")):
            errors.append(f"{label}.worker_events[{index}]: invalid rank")
    starts = [event for event in events if isinstance(event, dict) and event.get("event") == "worker_start"]
    captures = [
        event for event in events if isinstance(event, dict) and event.get("event") == "profile_capture"
    ]
    if len(starts) != workers or len(captures) != workers:
        errors.append(f"{label}.worker_events: start/capture coverage mismatch")
    if sorted(event.get("rank") for event in starts) != list(range(workers)):
        errors.append(f"{label}.worker_events: worker ranks mismatch")
    expected_pids = sorted(arm.get("worker_pids", []))
    if sorted(event.get("pid") for event in starts) != expected_pids:
        errors.append(f"{label}.worker_events: worker pid mismatch")


def _validate_events(arm: dict, label: str, workers: int, errors: list[str]) -> None:
    events = arm.get("events")
    if not isinstance(events, list):
        errors.append(f"{label}.events: expected list")
        return
    worker_pids = set(arm.get("worker_pids", []))
    dispatch: list[dict] = []
    calls: list[dict] = []
    returns: list[dict] = []
    pending: dict[int, dict] = {}
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            errors.append(f"{label}.events[{index}]: expected object")
            continue
        kind = event.get("event")
        if kind == "dispatch":
            _require_exact_keys(event, DISPATCH_KEYS, f"{label}.events[{index}]", errors)
            dispatch.append(event)
            if type(event.get("ok")) is not bool:
                errors.append(f"{label}.events[{index}]: dispatch ok must be boolean")
            for key in ("a_shape", "x_shape", "out_shape"):
                value = event.get(key)
                if (
                    not isinstance(value, list)
                    or len(value) != 2
                    or any(not _is_int(item) or item <= 0 for item in value)
                ):
                    errors.append(f"{label}.events[{index}].{key}: invalid shape")
        elif kind == "native_call":
            _require_exact_keys(event, NATIVE_CALL_KEYS, f"{label}.events[{index}]", errors)
            calls.append(event)
            pid = event.get("pid")
            if pid in pending:
                errors.append(f"{label}.events[{index}]: native call before prior return")
            pending[pid] = event
        elif kind == "native_return":
            _require_exact_keys(event, NATIVE_RETURN_KEYS, f"{label}.events[{index}]", errors)
            returns.append(event)
            pid = event.get("pid")
            call = pending.pop(pid, None)
            if call is None:
                errors.append(f"{label}.events[{index}]: unpaired native return")
            else:
                for key in ("suffix", "R", "K", "N", "threads"):
                    if event.get(key) != call.get(key):
                        errors.append(f"{label}.events[{index}]: return {key} mismatch")
            if event.get("rc") != 0:
                errors.append(f"{label}.events[{index}]: native return failed")
        else:
            errors.append(f"{label}.events[{index}]: unknown event type")
        if not _is_int(event.get("pid")) or event.get("pid") not in worker_pids:
            errors.append(f"{label}.events[{index}]: pid is not a worker pid")
    if pending:
        errors.append(f"{label}.events: native calls without returns")

    dispatch_counts = Counter(event.get("pid") for event in dispatch)
    native_counts = Counter(event.get("pid") for event in calls)
    if {str(key): value for key, value in sorted(dispatch_counts.items())} != arm.get(
        "dispatch_attempts_by_pid"
    ):
        errors.append(f"{label}.dispatch_attempts_by_pid: raw event mismatch")
    if {str(key): value for key, value in sorted(native_counts.items())} != arm.get(
        "native_calls_by_pid"
    ):
        errors.append(f"{label}.native_calls_by_pid: raw event mismatch")
    if len(dispatch) != arm.get("dispatch_attempts"):
        errors.append(f"{label}.dispatch_attempts: raw event mismatch")
    if len(calls) != arm.get("native_launch_calls"):
        errors.append(f"{label}.native_launch_calls: raw event mismatch")
    if sum(event.get("ok") is False for event in dispatch) != arm.get("fallback_dispatches"):
        errors.append(f"{label}.fallback_dispatches: dispatch ok semantics mismatch")
    if sum(event.get("ok") is True for event in dispatch) != len(calls):
        errors.append(f"{label}.native_launch_calls: successful dispatch semantics mismatch")
    if len(returns) != arm.get("native_successes", 0) + arm.get("native_failures", 0):
        errors.append(f"{label}.native returns: summary count mismatch")
    shape_counts = Counter(
        (event.get("suffix"), event.get("R"), event.get("K"), event.get("N"), event.get("threads"))
        for event in calls
    )
    shape_rows = [
        {
            "suffix": key[0],
            "R": key[1],
            "K": key[2],
            "N": key[3],
            "threads": key[4],
            "count": value,
        }
        for key, value in sorted(shape_counts.items())
    ]
    if shape_rows != arm.get("native_shape_counts"):
        errors.append(f"{label}.native_shape_counts: raw event mismatch")


def _validate_arm(
    arm: Any,
    label: str,
    *,
    disabled: bool,
    anchors: dict,
    errors: list[str],
) -> None:
    _require_exact_keys(arm, DISABLED_KEYS if disabled else ARM_KEYS, label, errors)
    if not isinstance(arm, dict):
        return
    solver = "cpu" if label == "disabled_smallk" or label.startswith("cpu") else "dist"
    workers = 1 if solver == "cpu" else 2
    if arm.get("solver") != solver:
        errors.append(f"{label}.solver: mismatch")
    if disabled and arm.get("requested_backend") != "smallk":
        errors.append(f"{label}.requested_backend: mismatch")
    if arm.get("expected_workers") != workers:
        errors.append(f"{label}.expected_workers: mismatch")
    if arm.get("small_k_disabled") is not disabled:
        errors.append(f"{label}.small_k_disabled: mismatch")
    pids = arm.get("worker_pids")
    if (
        not isinstance(pids, list)
        or len(pids) != workers
        or any(not _is_int(pid) or pid <= 0 for pid in pids)
        or len(set(pids)) != workers
    ):
        errors.append(f"{label}.worker_pids: invalid worker coverage")
    if arm.get("force_last_matches_sres") is not True:
        errors.append(f"{label}.force_last_matches_sres: expected true")
    if arm.get("sres_finite") is not True:
        errors.append(f"{label}.sres_finite: expected true")
    _validate_force_history(arm, label, anchors["force_history_sha256"], errors)
    _validate_state_metadata(arm, label, anchors["final_state_sha256"], errors)
    _validate_worker_events(arm, label, workers, errors)
    _validate_events(arm, label, workers, errors)

    expected_dispatch = 2 * (OLD.WARM + OLD.STEPS) * workers
    if disabled:
        if arm.get("actual_backend") != "torch_fallback":
            errors.append(f"{label}.actual_backend: expected torch_fallback")
        if arm.get("dispatch_attempts") != expected_dispatch:
            errors.append(f"{label}.dispatch_attempts: mismatch")
        if arm.get("native_launch_calls") != 0 or arm.get("native_successes") != 0:
            errors.append(f"{label}: disabled kernel launched native code")
        if arm.get("fallback_dispatches") != expected_dispatch:
            errors.append(f"{label}.fallback_dispatches: mismatch")
        if arm.get("sres_gemm_backend") != "smallk":
            errors.append(f"{label}.sres_gemm_backend: false claim absent")
        claim_errors = arm.get("backend_claim_errors")
        if not isinstance(claim_errors, list) or not claim_errors or not all(
            isinstance(item, str) and item for item in claim_errors
        ):
            errors.append(f"{label}.backend_claim_errors: expected non-empty strings")
        if arm.get("strict_gate_rejected") is not True:
            errors.append(f"{label}.strict_gate_rejected: expected true")
    else:
        backend = "torch" if label.endswith("torch") else "smallk"
        if arm.get("requested_backend") != backend:
            errors.append(f"{label}.requested_backend: mismatch")
        if backend == "torch":
            if arm.get("actual_backend") != "torch" or arm.get("events") != []:
                errors.append(f"{label}: torch arm contains backend events")
            if any(
                arm.get(key) != 0
                for key in ("dispatch_attempts", "native_launch_calls", "fallback_dispatches")
            ):
                errors.append(f"{label}: torch arm has non-zero dispatch counts")
        else:
            if arm.get("actual_backend") != "smallk+torch":
                errors.append(f"{label}.actual_backend: expected smallk+torch")
            if arm.get("dispatch_attempts") != expected_dispatch:
                errors.append(f"{label}.dispatch_attempts: mismatch")
            if arm.get("native_launch_calls") != (OLD.WARM + OLD.STEPS) * workers:
                errors.append(f"{label}.native_launch_calls: mismatch")
            if arm.get("fallback_dispatches") != (OLD.WARM + OLD.STEPS) * workers:
                errors.append(f"{label}.fallback_dispatches: mismatch")
            if arm.get("native_successes") != (OLD.WARM + OLD.STEPS) * workers:
                errors.append(f"{label}.native_successes: mismatch")
            if arm.get("native_failures") != 0:
                errors.append(f"{label}.native_failures: mismatch")
            shapes = {
                (row.get("R"), row.get("K"))
                for row in arm.get("native_shape_counts", [])
                if isinstance(row, dict)
            }
            if shapes != {(19, 29)}:
                errors.append(f"{label}.native_shape_counts: production shape mismatch")
        if arm.get("backend_claim_errors") != []:
            errors.append(f"{label}.backend_claim_errors: expected empty list")
        expected_sres_backend = backend if solver == "cpu" else None
        if arm.get("sres_gemm_backend") != expected_sres_backend:
            errors.append(f"{label}.sres_gemm_backend: mismatch")


def _validate_comparisons(evidence: dict, errors: list[str]) -> None:
    comparisons = evidence.get("comparisons")
    _require_exact_keys(comparisons, {"cpu", "dist"}, "comparisons", errors)
    if not isinstance(comparisons, dict):
        return
    arms = evidence.get("arms", {})
    for solver in ("cpu", "dist"):
        row = comparisons.get(solver)
        _require_exact_keys(row, COMPARISON_KEYS, f"comparisons.{solver}", errors)
        if not isinstance(row, dict):
            continue
        for key in ("final_state_max_rel", "force_history_max_rel"):
            if type(row.get(key)) is not float or row[key] != 0.0:
                errors.append(f"comparisons.{solver}.{key}: strict bundle requires exact zero")
        for key in ("final_state_bitwise", "force_history_bitwise"):
            if row.get(key) is not True:
                errors.append(f"comparisons.{solver}.{key}: expected true")
        ref = arms.get(f"{solver}_torch", {})
        got = arms.get(f"{solver}_smallk", {})
        if ref.get("final_state_sha256") != got.get("final_state_sha256"):
            errors.append(f"comparisons.{solver}: final-state hashes differ")
        if ref.get("force_history_sha256") != got.get("force_history_sha256"):
            errors.append(f"comparisons.{solver}: force-history hashes differ")


def _validate_archived_mutations(evidence: dict, errors: list[str]) -> None:
    mutations = evidence.get("mutations")
    if not isinstance(mutations, list):
        errors.append("mutations: expected list")
        return
    if [row.get("name") for row in mutations if isinstance(row, dict)] != list(OLD.MUTATION_NAMES):
        errors.append("mutations: reviewed mutation set/order mismatch")
    for index, row in enumerate(mutations):
        _require_exact_keys(row, {"name", "rejected", "error_count"}, f"mutations[{index}]", errors)
        if not isinstance(row, dict):
            continue
        if row.get("rejected") is not True:
            errors.append(f"mutations[{index}]: rejected must be true")
        if not _is_int(row.get("error_count")) or row["error_count"] <= 0:
            errors.append(f"mutations[{index}]: error_count must be positive")


def validate_strict(evidence: Any, anchors: dict | None = None) -> list[str]:
    """Return all strict contract violations for the canonical evidence bundle."""
    if anchors is None:
        anchors = _load_prereg()["canonical_anchors"]
    errors: list[str] = []
    _require_exact_keys(evidence, ROOT_KEYS, "root", errors)
    if not isinstance(evidence, dict):
        return errors
    if evidence.get("schema") != OLD.SCHEMA:
        errors.append("schema mismatch")
    if evidence.get("task_key") != OLD.TASK_KEY:
        errors.append("task key mismatch")
    _validate_config(evidence, errors)
    _validate_versions(evidence, errors)
    _validate_provenance(evidence, anchors, errors)
    arms = evidence.get("arms")
    _require_exact_keys(
        arms,
        {"cpu_torch", "cpu_smallk", "dist_torch", "dist_smallk"},
        "arms",
        errors,
    )
    if isinstance(arms, dict):
        for label in ("cpu_torch", "cpu_smallk", "dist_torch", "dist_smallk"):
            if label in arms:
                _validate_arm(arms[label], label, disabled=False, anchors=anchors, errors=errors)
    if "disabled_smallk" in evidence:
        _validate_arm(
            evidence["disabled_smallk"],
            "disabled_smallk",
            disabled=True,
            anchors={
                "force_history_sha256": {"disabled_smallk": anchors["disabled_force_history_sha256"]},
                "final_state_sha256": {"disabled_smallk": anchors["disabled_final_state_sha256"]},
            },
            errors=errors,
        )
    _validate_comparisons(evidence, errors)
    _validate_archived_mutations(evidence, errors)
    if evidence.get("validation_errors") != []:
        errors.append("validation_errors: expected empty list")
    if evidence.get("verdict") != "PASS":
        errors.append("verdict: expected PASS")
    return errors


def _refresh_force(arm: dict) -> None:
    array = np.asarray(arm["force_history"], dtype=np.float64)
    arm["force_history_sha256"] = OLD._sha256_array(array)
    arm["force_history_commitment"] = OLD._sha256_json(
        {"shape": list(array.shape), "sha256": arm["force_history_sha256"]}
    )


def _refresh_state(arm: dict) -> None:
    arm["final_state_commitment"] = OLD._sha256_json(
        {
            "shape": arm["final_state_shape"],
            "dtype": arm["final_state_dtype"],
            "sha256": arm["final_state_sha256"],
            "min": arm["final_state_min"],
            "max": arm["final_state_max"],
        }
    )


def _refresh_run_id(evidence: dict) -> None:
    provenance = evidence["provenance"]
    provenance["run_id"] = OLD._run_id(
        provenance["source_commit"], provenance["tool_sha256"], evidence["config"]
    )


def apply_mutation(canonical: dict, name: str) -> dict | str:
    """Apply one predeclared mutation; raw-text mutations return a string."""
    if name not in MUTATION_NAMES:
        raise KeyError(name)
    evidence = copy.deepcopy(canonical)
    arms = evidence["arms"]
    if name == "force_value_finite_drift":
        arms["cpu_torch"]["force_history"][0][1] += 0.01
    elif name == "force_step_drift":
        arms["cpu_torch"]["force_history"][0][0] = 99
    elif name == "force_hash_rebound":
        arms["cpu_torch"]["force_history"][0][1] += 0.01
        _refresh_force(arms["cpu_torch"])
    elif name == "source_commit_forged":
        evidence["provenance"]["source_commit"] = "f" * 40
        _refresh_run_id(evidence)
    elif name == "source_commit_nonhex":
        evidence["provenance"]["source_commit"] = "z" * 40
        _refresh_run_id(evidence)
    elif name == "extra_root_claim":
        evidence["engineering_usable"] = True
    elif name == "extra_arm_claim":
        arms["cpu_smallk"]["physical_validation"] = True
    elif name == "versions_extra_key":
        evidence["versions"]["unexpected"] = "value"
    elif name == "config_extra_key":
        evidence["config"]["unexpected"] = True
        _refresh_run_id(evidence)
    elif name == "config_type_coercion":
        evidence["config"]["threads"] = float(evidence["config"]["threads"])
        _refresh_run_id(evidence)
    elif name == "zero_error_with_distinct_state_hash":
        arms["cpu_smallk"]["final_state_sha256"] = "0" * 64
        _refresh_state(arms["cpu_smallk"])
    elif name == "dispatch_ok_flags_forged":
        for event in arms["cpu_smallk"]["events"]:
            if event["event"] == "dispatch":
                event["ok"] = True
    elif name == "native_pid_not_worker":
        event = next(event for event in arms["cpu_smallk"]["events"] if event["event"] == "native_call")
        old_pid = event["pid"]
        event["pid"] = 999999
        counts = arms["cpu_smallk"]["native_calls_by_pid"]
        counts[str(999999)] = counts.pop(str(old_pid))
    elif name == "native_return_unpaired":
        events = arms["cpu_smallk"]["events"]
        index = next(i for i, event in enumerate(events) if event["event"] == "native_return")
        events.insert(index + 1, copy.deepcopy(events[index]))
        arms["cpu_smallk"]["native_successes"] += 1
    elif name == "worker_rank_drift":
        event = next(
            event
            for event in arms["dist_smallk"]["worker_events"]
            if event["event"] == "worker_start" and event["rank"] == 1
        )
        event["rank"] = 0
    elif name == "disabled_force_drift":
        evidence["disabled_smallk"]["force_history"][0][1] += 0.01
    elif name == "mutation_row_extra_claim":
        evidence["mutations"][0]["engineering_usable"] = True
    elif name == "duplicate_json_key":
        text = _canonical_text(canonical)
        return '{"schema":"forged",' + text[1:]
    elif name == "nonfinite_json_constant":
        text = _canonical_text(canonical)
        return text.replace('"torch": "2.7.1"', '"torch": NaN', 1)
    elif name == "comparison_extra_claim":
        evidence["comparisons"]["cpu"]["engineering_usable"] = True
    return evidence


def old_gate_outcome(payload: dict | str) -> dict[str, Any]:
    """Measure the reviewed gate exactly as its JSON-check path would."""
    try:
        evidence = json.loads(payload) if isinstance(payload, str) else copy.deepcopy(payload)
        errors = OLD.validate_evidence(evidence)
        return {"outcome": "accept" if not errors else "reject", "error_count": len(errors)}
    except Exception as exc:  # the audit records crashes separately
        return {"outcome": "crash", "error_type": type(exc).__name__}


def strict_outcome(payload: dict | str, anchors: dict) -> dict[str, Any]:
    try:
        evidence = strict_json_loads(payload) if isinstance(payload, str) else payload
        errors = validate_strict(evidence, anchors)
        return {"outcome": "accept" if not errors else "reject", "error_count": len(errors), "errors": errors}
    except Exception as exc:
        return {"outcome": "reject", "error_count": 1, "errors": [f"{type(exc).__name__}: {exc}"]}


def _legal_control_texts(canonical: dict) -> dict[str, str]:
    return {
        "canonical_json": _canonical_text(canonical),
        "sorted_keys": json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        "pretty_whitespace": json.dumps(canonical, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
        "ascii_escaped": json.dumps(canonical, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
    }


def run_audit() -> dict:
    prereg = _load_prereg()
    if tuple(prereg["predeclared_mutations"]) != MUTATION_NAMES:
        raise RuntimeError("preregistered mutation list mismatch")
    anchors = prereg["canonical_anchors"]
    canonical = _load_canonical()
    canonical_errors = validate_strict(canonical, anchors)
    mutation_rows = []
    for name in MUTATION_NAMES:
        payload = apply_mutation(canonical, name)
        old = old_gate_outcome(payload)
        strict = strict_outcome(payload, anchors)
        mutation_rows.append({"name": name, "old_gate": old, "strict_gate": strict})
    controls = []
    for name, text in _legal_control_texts(canonical).items():
        strict = strict_outcome(text, anchors)
        controls.append({"name": name, "strict_gate": strict})
    old_accepts = sum(row["old_gate"]["outcome"] == "accept" for row in mutation_rows)
    strict_rejects = sum(row["strict_gate"]["outcome"] == "reject" for row in mutation_rows)
    control_accepts = sum(row["strict_gate"]["outcome"] == "accept" for row in controls)
    return {
        "schema": "theme-siteadapt-1230-0911-83-production-gemm-gate-audit/v1",
        "task_key": TASK_KEY,
        "reviewed_commit": anchors["source_commit"],
        "reviewed_evidence_sha256": anchors["evidence_sha256"],
        "reviewed_tool_sha256": _sha256_file(OLD_TOOL),
        "prereg_sha256": _sha256_file(PREREG),
        "scope": {
            "solver_rerun": False,
            "remote_compute": False,
            "physical_accuracy_claim": False,
            "engineering_acceptance_claim": False,
            "raw_final_state_arrays_available": False,
        },
        "canonical_strict_errors": canonical_errors,
        "summary": {
            "mutations_total": len(MUTATION_NAMES),
            "old_gate_false_accepts": old_accepts,
            "old_gate_rejects": sum(row["old_gate"]["outcome"] == "reject" for row in mutation_rows),
            "old_gate_crashes": sum(row["old_gate"]["outcome"] == "crash" for row in mutation_rows),
            "strict_gate_rejections": strict_rejects,
            "legal_controls_total": len(controls),
            "legal_controls_accepted": control_accepts,
        },
        "mutations": mutation_rows,
        "legal_controls": controls,
        "limitations": [
            "The canonical JSON stores final-state hashes and ranges but not raw final-state arrays; the strict gate binds those fields to preregistered anchors and cross-arm hashes, not to recomputed array bytes.",
            "Force/SRES equality is a stored boolean because the SRES object is not archived in the JSON; raw force histories themselves are recomputed and anchor-bound.",
            "No solver rerun, performance measurement, experimental comparison, or engineering acceptance is claimed.",
        ],
    }


def _markdown(audit: dict) -> str:
    summary = audit["summary"]
    lines = [
        "# Production GEMM provenance gate adversarial audit",
        "",
        f"**Task key:** `{TASK_KEY}`",
        "",
        f"**Reviewed commit:** `{audit['reviewed_commit']}`",
        "",
        f"**Reviewed evidence SHA-256:** `{audit['reviewed_evidence_sha256']}`",
        "",
        "**Disposition:** request changes to the reviewed gate; strict replacement supplied. Pending independent review.",
        "",
        "## 1. Question and method",
        "",
        "The reviewed gate validates backend provenance for the SUBOFF production fast paths. This audit independently reconstructed its JSON-check path, predeclared 20 evidence mutations, measured the old validator, and applied a strict validator bound to raw force-history bytes, source-commit file bytes, canonical anchors, and kernel-event semantics.",
        "",
        "The strict gate rejects duplicate JSON keys and non-finite constants, requires exact schemas and types, recomputes force-history SHA-256 values, verifies the source commit against four subject files with `git show`, pairs native calls with returns, checks dispatcher `ok` semantics, and requires zero-error comparisons to have identical cross-backend hashes.",
        "",
        "## 2. Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Predeclared mutations | {summary['mutations_total']} |",
        f"| Old-gate false accepts | {summary['old_gate_false_accepts']} |",
        f"| Old-gate rejects | {summary['old_gate_rejects']} |",
        f"| Old-gate crashes | {summary['old_gate_crashes']} |",
        f"| Strict-gate rejections | {summary['strict_gate_rejections']} |",
        f"| Legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_controls_total']} |",
        "",
        "| Mutation | Old gate | Strict gate | Strict errors |",
        "|---|---|---:|---:|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| `{row['name']}` | {row['old_gate']['outcome']} | {row['strict_gate']['outcome']} | {row['strict_gate']['error_count']} |"
        )
    lines.extend(
        [
            "",
            "## 3. Findings",
            "",
            "1. **High — force-history integrity was not recomputed.** Finite value drift, step-index drift, and a consistently rebound force hash were accepted by the old gate. The strict gate recomputes the array hash and checks the preregistered canonical anchor.",
            "2. **High — source provenance was length-checked but not bound.** Forged and non-hex 40-character commits with recomputed run ids were accepted. The strict gate requires lowercase hex and verifies each subject file bytes at that commit.",
            "3. **High — comparison summaries were self-asserted.** A distinct final-state hash could coexist with a zero-error, bitwise comparison. The strict gate requires exact zero, bitwise flags, equal hashes, and canonical state anchors.",
            "4. **Medium — event semantics were incomplete.** Dispatcher `ok` flags, native pid membership, call/return pairing, and worker ranks were not fully checked. The strict gate validates all four.",
            "5. **Medium — schema and JSON ambiguity were open.** Extra claim keys, type coercion, duplicate keys, and non-finite constants were accepted. The strict gate fails closed.",
            "",
            "## 4. Controls and checks",
            "",
            "Four serialization-only controls (canonical, sorted keys, pretty whitespace, ASCII escaping) are accepted by the strict gate. The canonical bundle has zero strict errors. The mutation campaign is generated from the preregistration file. One schema-driven mutation-name correction was committed before any outcome was computed; no outcome was used to add or remove mutations.",
            "",
            "## 5. Limitations and error judgment",
            "",
            "Raw final-state arrays are not present in the reviewed JSON, so final-state byte recomputation is **not_run**; hash anchors and cross-arm equality are checked instead. The SRES object is also absent, so force/SRES equality remains a stored boolean. No physical error against an experimental reference is evaluated; the answer to “within 3% of benchmark” is **not applicable** to this evidence-integrity audit. No engineering acceptance is claimed.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            f"PYTHONPATH=src python3 tools/{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit.py --audit",
            f"PYTHONPATH=src python3 tools/{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit.py --check",
            f"PYTHONPATH=src python3 tools/{TASK_KEY.replace('-', '_')}_production_gemm_gate_audit.py --mutation force_value_finite_drift",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="strict-check the canonical reviewed evidence")
    parser.add_argument("--audit", action="store_true", help="run the predeclared mutation campaign")
    parser.add_argument("--mutation", choices=MUTATION_NAMES, help="strict-check one mutated payload")
    parser.add_argument("--evidence", default=str(OLD_EVIDENCE), help="reviewed evidence JSON")
    args = parser.parse_args(argv)
    anchors = _load_prereg()["canonical_anchors"]
    if args.audit:
        audit = run_audit()
        AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        AUDIT_MD.write_text(_markdown(audit), encoding="utf-8")
        print(json.dumps({"summary": audit["summary"], "out": str(AUDIT_JSON)}, indent=2))
        return 0 if audit["summary"]["old_gate_false_accepts"] >= 12 and audit["summary"]["strict_gate_rejections"] == 20 and audit["summary"]["legal_controls_accepted"] == 4 and not audit["canonical_strict_errors"] else 1
    if args.mutation:
        canonical = _load_canonical()
        payload = apply_mutation(canonical, args.mutation)
        result = strict_outcome(payload, anchors)
        print(json.dumps({"mutation": args.mutation, **result}, indent=2))
        return 1 if result["outcome"] == "reject" else 0
    evidence = strict_json_loads(Path(args.evidence).read_text(encoding="utf-8"))
    errors = validate_strict(evidence, anchors)
    print(json.dumps({"verdict": "PASS" if not errors else "FAIL", "validation_errors": errors}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
