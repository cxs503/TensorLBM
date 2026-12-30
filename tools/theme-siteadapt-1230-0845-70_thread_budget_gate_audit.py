#!/usr/bin/env python3
"""Independent adversarial audit of the SUBOFF fast-CPU thread-budget evidence gate.

The merged pre-launch thread-budget gate records 8 over-subscribed configurations (must fail
closed with ``ValueError`` before any shared memory or worker starts) and 4 valid configurations
(must stay finite and bitwise stable against a pre-fix baseline) under a two-CPU affinity, and
the merged checker ``tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py``
adjudicates the evidence file.

This module is an independent re-implementation of the adjudication with two abilities:

* ``check_strict`` recomputes every summary field from the per-result records, rejects
  duplicate JSON keys, non-finite numbers, type coercion (``True`` / ``1.0`` / ``"0"`` standing
  in for counts and flags), missing or duplicated result ids, self-asserted force drift, budget
  fields that are not bound to the declared case contract, and a ``source_commit`` that is not
  a repository commit carrying the exact solver and audit-tool blobs of this worktree;
* ``run_mutation_matrix`` applies a predeclared set of evidence mutations to the merged
  evidence file and records, for each mutation, whether the merged checker accepts it
  (false accept), rejects it, or crashes, next to the strict gate verdict.

``run_probes`` replays the 12 configurations itself (independent subprocess driver under
``taskset``) and writes a replay evidence file in the same schema, so the strict gate can also
adjudicate the replay: the replay must reject 8/8 invalid configurations, run 4/4 valid ones
finite, and match the archived per-case force values bitwise.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable

SCHEMA = "suboff-fast-cpu-thread-budget-audit-v1"
AFFINITY_CPUS = 2
L = 4
STEPS = 1
WARM = 0
FX_REL_TOLERANCE = 1.0e-12
MIN_BASELINE = 1.0e-12
TIMEOUT_S = 60

MERGED_AUDIT_TOOL = "tools/theme-siteadapt-1230-0727-15_suboff_thread_budget_audit.py"
SOLVER_SOURCE = "src/tensorlbm/suboff_fast_cpu.py"

INVALID_CASES = [
    {"id": "p1_none_t3", "P": 1, "threads": 3, "pin": "none"},
    {"id": "p1_numa_t3", "P": 1, "threads": 3, "pin": "numa"},
    {"id": "p2_none_t2", "P": 2, "threads": 2, "pin": "none"},
    {"id": "p2_numa_t2", "P": 2, "threads": 2, "pin": "numa"},
    {"id": "p3_none_t1", "P": 3, "threads": 1, "pin": "none"},
    {"id": "p3_numa_t1", "P": 3, "threads": 1, "pin": "numa"},
    {"id": "p1_none_t4", "P": 1, "threads": 4, "pin": "none"},
    {"id": "p2_none_t3", "P": 2, "threads": 3, "pin": "none"},
]
VALID_CASES = [
    {"id": "p1_none_t1", "P": 1, "threads": 1, "pin": "none"},
    {"id": "p1_none_t2", "P": 1, "threads": 2, "pin": "none"},
    {"id": "p2_none_t1", "P": 2, "threads": 1, "pin": "none"},
    {"id": "p2_none_auto", "P": 2, "threads": 0, "pin": "none"},
]
BY_ID = {case["id"]: case for case in INVALID_CASES + VALID_CASES}

EXPECTED_CONTRACT = {
    "L": L,
    "steps": STEPS,
    "warm": WARM,
    "invalid": INVALID_CASES,
    "valid": VALID_CASES,
    "fx_rel_tolerance": FX_REL_TOLERANCE,
}

BUDGET_KEYS = (
    "requested",
    "allowed_per_rank",
    "effective",
    "affinity_cpus",
    "ranks",
    "placement",
    "total_allowed_cpus",
)


# --------------------------------------------------------------------------- #
# strict JSON loading
# --------------------------------------------------------------------------- #
def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key: %r" % (key,))
        out[key] = value
    return out


def _reject_constant(token: str) -> float:
    raise ValueError("non-finite JSON constant: %s" % token)


def load_strict_json(text: str) -> Any:
    """Parse JSON rejecting duplicate object keys and non-finite constants."""
    return json.loads(
        text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant
    )


# --------------------------------------------------------------------------- #
# git provenance helpers
# --------------------------------------------------------------------------- #
def _git(args: list[str], repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo_root, text=True, capture_output=True, timeout=30, check=False
    )


def git_hash_object(path: Path) -> str | None:
    if not path.is_file():
        return None
    done = _git(["hash-object", str(path)], path.parent)
    value = done.stdout.strip()
    return value if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None


def git_commit_exists(sha: str, repo_root: Path) -> bool:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return False
    return _git(["cat-file", "-e", sha + "^{commit}"], repo_root).returncode == 0


def git_blob_at(sha: str, relpath: str, repo_root: Path) -> str | None:
    done = _git(["rev-parse", "%s:%s" % (sha, relpath)], repo_root)
    value = done.stdout.strip()
    return value if done.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None


# --------------------------------------------------------------------------- #
# small strict predicates
# --------------------------------------------------------------------------- #
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def expected_budget(case: dict, affinity_cpus: int, effective: int | None = None) -> dict:
    """Recompute the affinity-placement budget the solver must record for ``case``."""
    ranks = case["P"]
    allowed = affinity_cpus // ranks
    automatic = max(1, allowed)
    effective_value = effective if effective is not None else (case["threads"] or automatic)
    return {
        "requested": case["threads"],
        "allowed_per_rank": allowed,
        "effective": effective_value,
        "affinity_cpus": affinity_cpus,
        "ranks": ranks,
        "placement": "affinity",
        "total_allowed_cpus": affinity_cpus,
    }


def _relative_delta(left: float, right: float) -> float:
    return abs(left - right) / max(MIN_BASELINE, abs(right))


# --------------------------------------------------------------------------- #
# strict gate
# --------------------------------------------------------------------------- #
def check_strict_doc(
    doc: Any,
    *,
    repo_root: Path | None = None,
    require_git: bool = True,
) -> list[str]:
    """Return the list of strict-gate violations of an evidence document (empty = accepted)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["evidence root must be a JSON object"]
    if doc.get("schema") != SCHEMA:
        errors.append("schema mismatch")

    generated = doc.get("generated_at")
    if not isinstance(generated, str) or not generated.strip():
        errors.append("generated_at must be a non-empty string")

    cpus = doc.get("affinity_cpu_ids")
    if (
        not isinstance(cpus, list)
        or len(cpus) != AFFINITY_CPUS
        or not all(_is_int(value) and value >= 0 for value in cpus)
        or len(set(cpus)) != AFFINITY_CPUS
    ):
        errors.append("affinity_cpu_ids must be two distinct non-negative integers")
        cpus = None

    contract = doc.get("case_contract")
    if not isinstance(contract, dict):
        errors.append("case_contract must be an object")
    else:
        for key, value in EXPECTED_CONTRACT.items():
            if key not in contract:
                errors.append("case_contract missing %s" % key)
            elif key in ("L", "steps", "warm"):
                if not (_is_int(contract[key]) and contract[key] == value):
                    errors.append("case_contract.%s must be integer %d" % (key, value))
            elif key == "fx_rel_tolerance":
                if not (_is_finite_real(contract[key]) and float(contract[key]) == value):
                    errors.append("case_contract.fx_rel_tolerance must be %g" % value)
            else:
                if contract[key] != value:
                    errors.append("case_contract.%s differs from the declared case list" % key)
        extra = set(contract) - set(EXPECTED_CONTRACT)
        if extra:
            errors.append("case_contract has unexpected keys: %s" % sorted(extra))

    source_commit = doc.get("source_commit")
    if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        errors.append("source_commit must be a full lowercase hexadecimal SHA")
        source_commit = None
    elif require_git and repo_root is not None:
        if not git_commit_exists(source_commit, repo_root):
            errors.append("source_commit is not a commit in this repository")
        else:
            for relpath in (SOLVER_SOURCE, MERGED_AUDIT_TOOL):
                want = git_hash_object(repo_root / relpath)
                got = git_blob_at(source_commit, relpath, repo_root)
                if want is None or got != want:
                    errors.append(
                        "%s blob at source_commit does not match the worktree (%s != %s)"
                        % (relpath, got, want)
                    )

    results = doc.get("results")
    if not isinstance(results, list):
        errors.append("results must be a list")
        results = []

    seen: dict[str, int] = {}
    recomputed_delta: list[float] = []
    counts = {
        "affinity_cpus": 0,
        "invalid_total": 0,
        "invalid_accepted": 0,
        "invalid_rejected_value_error": 0,
        "invalid_oversubscribed": 0,
        "valid_total": 0,
        "valid_accepted": 0,
        "valid_finite": 0,
    }
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            errors.append("results[%d] must be an object" % index)
            continue
        case_id = result.get("id")
        if not isinstance(case_id, str) or case_id not in BY_ID:
            errors.append("results[%d]: unknown or non-string id %r" % (index, case_id))
            continue
        seen[case_id] = seen.get(case_id, 0) + 1
        case = BY_ID[case_id]
        invalid = case in INVALID_CASES
        tag = case_id

        if not _is_int(result.get("P")) or result["P"] != case["P"]:
            errors.append("%s: P must be integer %d" % (tag, case["P"]))
        if not _is_int(result.get("requested_threads")) or result["requested_threads"] != case["threads"]:
            errors.append("%s: requested_threads must be integer %d" % (tag, case["threads"]))
        if result.get("pin") != case["pin"]:
            errors.append("%s: pin must be %r" % (tag, case["pin"]))
        for flag in ("accepted", "rejected_value_error", "oversubscribed"):
            if not _is_bool(result.get(flag)):
                errors.append("%s: %s must be a JSON boolean" % (tag, flag))
        returncode = result.get("returncode")
        if not _is_int(returncode):
            errors.append("%s: returncode must be an integer" % tag)

        worker = result.get("worker")
        if not isinstance(worker, dict) or not _is_bool(worker.get("ok")):
            errors.append("%s: worker must be an object with a boolean ok" % tag)
            worker = None

        if invalid:
            if result.get("accepted") is not False:
                errors.append("%s: invalid case must not be accepted" % tag)
            if result.get("rejected_value_error") is not True:
                errors.append("%s: invalid case must be rejected with a ValueError" % tag)
            if result.get("oversubscribed") is not False:
                errors.append("%s: invalid case must not be oversubscribed" % tag)
            if _is_int(returncode) and returncode == 0:
                errors.append("%s: invalid case returncode must be non-zero" % tag)
            if worker is not None:
                if worker.get("ok") is not False:
                    errors.append("%s: invalid case worker must report ok=false" % tag)
                if worker.get("error_type") != "ValueError":
                    errors.append("%s: invalid case worker error_type must be ValueError" % tag)
                message = worker.get("error")
                if not isinstance(message, str) or not any(
                    token in message for token in ("budget", "affinity", "CPU")
                ):
                    errors.append("%s: invalid case error must state the CPU budget reason" % tag)
            if result.get("fx_rel_delta") is not None:
                errors.append("%s: invalid case must not carry a force drift" % tag)
            counts["invalid_total"] += 1
            if result.get("accepted") is True:
                counts["invalid_accepted"] += 1
            if result.get("rejected_value_error") is True:
                counts["invalid_rejected_value_error"] += 1
            if result.get("oversubscribed") is True:
                counts["invalid_oversubscribed"] += 1
            continue

        # ---- valid case
        if result.get("accepted") is not True:
            errors.append("%s: valid case must be accepted" % tag)
        if result.get("rejected_value_error") is not False:
            errors.append("%s: valid case must not be rejected" % tag)
        if result.get("oversubscribed") is not False:
            errors.append("%s: valid case must not be oversubscribed" % tag)
        if _is_int(returncode) and returncode != 0:
            errors.append("%s: valid case returncode must be 0" % tag)
        counts["valid_total"] += 1
        if result.get("accepted") is True:
            counts["valid_accepted"] += 1
        if worker is None or worker.get("ok") is not True:
            if worker is not None:
                errors.append("%s: valid case worker must report ok=true" % tag)
            continue
        record = worker.get("record")
        if not isinstance(record, dict):
            errors.append("%s: valid case worker record must be an object" % tag)
            continue
        if record.get("finite") is not True:
            errors.append("%s: valid case record must report finite=true" % tag)
        else:
            counts["valid_finite"] += 1
        for key, want in (
            ("L", L),
            ("steps", STEPS),
            ("warm", WARM),
            ("P", case["P"]),
            ("pin", case["pin"]),
            ("tag", tag),
        ):
            got = record.get(key)
            same = got == want and (not isinstance(got, bool) or isinstance(want, bool))
            if not same:
                errors.append("%s: record.%s must be %r, got %r" % (tag, key, want, got))
        record_cpus = record.get("cpus")
        # ``record["cpus"]`` is the per-rank count of CPUs the worker saw (a set of counts),
        # so under this audit every rank must see exactly the audited affinity size.
        if (
            not isinstance(record_cpus, list)
            or not record_cpus
            or len(record_cpus) > case["P"]
            or not all(_is_int(value) for value in record_cpus)
        ):
            errors.append("%s: record.cpus must be a short list of integers" % tag)
        elif any(value != AFFINITY_CPUS for value in record_cpus):
            errors.append("%s: every rank must see exactly %d CPUs" % (tag, AFFINITY_CPUS))

        budget = record.get("thread_budget")
        effective: int | None = None
        if not isinstance(budget, dict):
            errors.append("%s: record.thread_budget must be an object" % tag)
        else:
            missing = [key for key in BUDGET_KEYS if key not in budget]
            if missing:
                errors.append("%s: thread_budget missing %s" % (tag, missing))
            else:
                extra = sorted(set(budget) - set(BUDGET_KEYS))
                if extra:
                    errors.append("%s: thread_budget has unexpected keys %s" % (tag, extra))
                if not _is_int(budget["effective"]):
                    errors.append("%s: thread_budget.effective must be an integer" % tag)
                else:
                    effective = budget["effective"]
                for key in ("requested", "allowed_per_rank", "affinity_cpus", "ranks", "total_allowed_cpus"):
                    if not _is_int(budget[key]):
                        errors.append("%s: thread_budget.%s must be an integer" % (tag, key))
                if not isinstance(budget["placement"], str):
                    errors.append("%s: thread_budget.placement must be a string" % tag)
                if cpus is not None and _is_int(budget["effective"]):
                    want = expected_budget(case, AFFINITY_CPUS, effective)
                    for key, value in want.items():
                        got = budget.get(key)
                        same = got == value and not isinstance(got, bool)
                        if not same:
                            errors.append(
                                "%s: thread_budget.%s must be %r, got %r" % (tag, key, value, got)
                            )
                    if case["P"] * budget["effective"] > AFFINITY_CPUS:
                        errors.append("%s: ranks x threads exceeds the affinity" % tag)

        threads = record.get("threads")
        if (
            not isinstance(threads, list)
            or not threads
            or not all(_is_int(value) and value >= 1 for value in threads)
        ):
            errors.append("%s: record.threads must be a non-empty list of positive integers" % tag)
        elif effective is not None:
            if min(threads) != effective or max(threads) != effective:
                errors.append("%s: record.threads must equal the effective budget" % tag)
            if len(threads) > case["P"]:
                errors.append("%s: record.threads cannot list more entries than ranks" % tag)

        # ---- force drift must be recomputed from the recorded values
        for key in ("baseline_fx_last", "current_fx_last", "fx_abs_delta", "fx_rel_delta"):
            if not _is_finite_real(result.get(key)):
                errors.append("%s: %s must be a finite number" % (tag, key))
        fx_last = record.get("fx_last")
        if not _is_finite_real(fx_last):
            errors.append("%s: record.fx_last must be a finite number" % tag)
        else:
            baseline = result.get("baseline_fx_last")
            current = result.get("current_fx_last")
            if _is_finite_real(baseline) and float(baseline) != float(fx_last):
                errors.append("%s: baseline_fx_last must equal record.fx_last" % tag)
            if _is_finite_real(current) and float(current) != float(fx_last):
                errors.append("%s: current_fx_last must equal record.fx_last" % tag)
            if _is_finite_real(baseline) and _is_finite_real(current):
                abs_delta = abs(float(current) - float(baseline))
                rel_delta = _relative_delta(float(current), float(baseline))
                if _is_finite_real(result.get("fx_abs_delta")) and not math.isclose(
                    float(result["fx_abs_delta"]), abs_delta, rel_tol=0.0, abs_tol=1.0e-15
                ):
                    errors.append("%s: fx_abs_delta is not the recorded absolute difference" % tag)
                if _is_finite_real(result.get("fx_rel_delta")):
                    if not math.isclose(
                        float(result["fx_rel_delta"]), rel_delta, rel_tol=1.0e-12, abs_tol=1.0e-15
                    ):
                        errors.append("%s: fx_rel_delta is not the recomputed relative drift" % tag)
                    if rel_delta > FX_REL_TOLERANCE:
                        errors.append("%s: recomputed fx drift exceeds %g" % (tag, FX_REL_TOLERANCE))
                    recomputed_delta.append(rel_delta)

    expected_ids = sorted(BY_ID)
    for case_id in expected_ids:
        if seen.get(case_id, 0) != 1:
            errors.append("result id %s must appear exactly once (got %d)" % (case_id, seen.get(case_id, 0)))
    for case_id in sorted(set(seen) - set(expected_ids)):
        errors.append("unexpected result id %s" % case_id)
    if len(results) != len(BY_ID) and not errors:
        errors.append("result count must be %d" % len(BY_ID))

    summary = doc.get("summary")
    if not isinstance(summary, dict):
        errors.append("summary must be an object")
    else:
        counts["affinity_cpus"] = AFFINITY_CPUS
        for key, value in counts.items():
            got = summary.get(key)
            if not (_is_int(got) and got == value):
                errors.append("summary.%s must be integer %d, got %r" % (key, value, got))
        extra = sorted(set(summary) - set(counts) - {"valid_max_fx_rel_delta"})
        if extra:
            errors.append("summary has unexpected keys %s" % extra)
        max_delta = summary.get("valid_max_fx_rel_delta")
        if not _is_finite_real(max_delta):
            errors.append("summary.valid_max_fx_rel_delta must be a finite number")
        else:
            if float(max_delta) > FX_REL_TOLERANCE:
                errors.append("summary.valid_max_fx_rel_delta exceeds %g" % FX_REL_TOLERANCE)
            if recomputed_delta:
                actual = max(recomputed_delta)
                if not math.isclose(float(max_delta), actual, rel_tol=1.0e-12, abs_tol=1.0e-15):
                    errors.append(
                        "summary.valid_max_fx_rel_delta=%r disagrees with the per-result max %r"
                        % (max_delta, actual)
                    )
    return errors


def check_strict(
    path: Path,
    *,
    repo_root: Path | None = None,
    require_git: bool = True,
) -> list[str]:
    """Strict gate on an evidence file; duplicate keys and non-finite tokens are violations."""
    try:
        doc = load_strict_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return ["evidence JSON rejected: %s" % exc]
    return check_strict_doc(doc, repo_root=repo_root, require_git=require_git)


# --------------------------------------------------------------------------- #
# merged checker adapter
# --------------------------------------------------------------------------- #
def _merged_audit_module(repo_root: Path):
    path = repo_root / MERGED_AUDIT_TOOL
    spec = importlib.util.spec_from_file_location("theme_siteadapt_merged_thread_budget_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the merged audit tool at %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def evaluate_merged_gate(repo_root: Path, text: str) -> dict[str, Any]:
    """Run the merged checker on ``text``; classify as accepted / rejected / crash."""
    module = _merged_audit_module(repo_root)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "evidence.json"
        path.write_text(text, encoding="utf-8")
        try:
            errors = module.check_audit(path)
        except Exception as exc:  # noqa: BLE001 - a crash is a gate outcome, not a pass
            return {"outcome": "crash", "exception": type(exc).__name__, "error_count": None}
    return {
        "outcome": "accepted" if not errors else "rejected",
        "exception": None,
        "error_count": len(errors),
    }


# --------------------------------------------------------------------------- #
# predeclared mutation matrix
# --------------------------------------------------------------------------- #
def _valid_result(doc: dict) -> dict:
    return next(result for result in doc["results"] if result["id"] == "p1_none_t2")


def _invalid_result(doc: dict) -> dict:
    return next(result for result in doc["results"] if result["id"] == "p1_none_t3")


def _mut_bool_invalid_accepted(doc: dict) -> None:
    doc["summary"]["invalid_accepted"] = False


def _mut_float_invalid_rejected(doc: dict) -> None:
    doc["summary"]["invalid_rejected_value_error"] = float(len(INVALID_CASES))


def _mut_nan_summary_delta(doc: dict) -> None:
    doc["summary"]["valid_max_fx_rel_delta"] = float("nan")


def _mut_string_accepted_valid(doc: dict) -> None:
    _valid_result(doc)["accepted"] = "yes"


def _mut_string_rejected_invalid(doc: dict) -> None:
    _invalid_result(doc)["rejected_value_error"] = "0"


def _mut_forged_summary_drift(doc: dict) -> None:
    _valid_result(doc)["fx_rel_delta"] = 0.5
    doc["summary"]["valid_max_fx_rel_delta"] = 0.0


def _mut_nan_result_delta(doc: dict) -> None:
    _valid_result(doc)["fx_rel_delta"] = float("nan")


def _mut_missing_invalid_result(doc: dict) -> None:
    doc["results"] = [r for r in doc["results"] if r["id"] != "p2_none_t2"]


def _mut_duplicate_valid_result(doc: dict) -> None:
    doc["results"].append(copy.deepcopy(_valid_result(doc)))


def _mut_unknown_result_id(doc: dict) -> None:
    extra = copy.deepcopy(_valid_result(doc))
    extra["id"] = "p9_none_t1"
    doc["results"].append(extra)


def _mut_budget_allowed_inflated(doc: dict) -> None:
    _valid_result(doc)["worker"]["record"]["thread_budget"]["allowed_per_rank"] = 99


def _mut_budget_affinity_inflated(doc: dict) -> None:
    budget = _valid_result(doc)["worker"]["record"]["thread_budget"]
    budget["affinity_cpus"] = 8
    budget["total_allowed_cpus"] = 8


def _mut_budget_placement_mismatch(doc: dict) -> None:
    _valid_result(doc)["worker"]["record"]["thread_budget"]["placement"] = "numa"


def _mut_budget_requested_unbound(doc: dict) -> None:
    _valid_result(doc)["worker"]["record"]["thread_budget"]["requested"] = 7


def _mut_budget_effective_float(doc: dict) -> None:
    result = _valid_result(doc)
    result["worker"]["record"]["thread_budget"]["effective"] = 2.0
    result["worker"]["record"]["threads"] = [2.0]


def _mut_contract_drifted(doc: dict) -> None:
    doc["case_contract"]["steps"] = 5


def _mut_source_commit_foreign(doc: dict) -> None:
    doc["source_commit"] = "1" * 40


#: Predeclared evidence mutations: each one must be rejected by the strict gate.
MUTATIONS: list[tuple[str, Callable[[dict], None]]] = [
    ("bool_invalid_accepted", _mut_bool_invalid_accepted),
    ("float_invalid_rejected", _mut_float_invalid_rejected),
    ("nan_summary_delta", _mut_nan_summary_delta),
    ("string_accepted_valid", _mut_string_accepted_valid),
    ("string_rejected_invalid", _mut_string_rejected_invalid),
    ("forged_summary_drift", _mut_forged_summary_drift),
    ("nan_result_delta", _mut_nan_result_delta),
    ("missing_invalid_result", _mut_missing_invalid_result),
    ("duplicate_valid_result", _mut_duplicate_valid_result),
    ("unknown_result_id", _mut_unknown_result_id),
    ("budget_allowed_inflated", _mut_budget_allowed_inflated),
    ("budget_affinity_inflated", _mut_budget_affinity_inflated),
    ("budget_placement_mismatch", _mut_budget_placement_mismatch),
    ("budget_requested_unbound", _mut_budget_requested_unbound),
    ("budget_effective_float", _mut_budget_effective_float),
    ("contract_drifted", _mut_contract_drifted),
    ("source_commit_foreign", _mut_source_commit_foreign),
]
DUPLICATE_KEY_MUTATION = "duplicate_json_key"


def apply_mutation(doc: dict, name: str) -> str:
    """Return mutated JSON text for a named predeclared mutation."""
    if name == DUPLICATE_KEY_MUTATION:
        text = json.dumps(doc, indent=2, sort_keys=True)
        target = '"valid_max_fx_rel_delta": %r' % doc["summary"]["valid_max_fx_rel_delta"]
        if target not in text:
            target = '"valid_max_fx_rel_delta": %s' % json.dumps(
                doc["summary"]["valid_max_fx_rel_delta"]
            )
        if target not in text:
            raise AssertionError("cannot locate the summary drift key for the duplicate-key mutation")
        return text.replace(target, '"valid_max_fx_rel_delta": 1.0, ' + target, 1)
    for candidate, mutator in MUTATIONS:
        if candidate == name:
            clone = copy.deepcopy(doc)
            mutator(clone)
            return json.dumps(clone, indent=2, sort_keys=True)
    raise KeyError(name)


def _strict_from_text(repo_root: Path, text: str, require_git: bool = True) -> list[str]:
    try:
        doc = load_strict_json(text)
    except ValueError as exc:
        return ["evidence JSON rejected: %s" % exc]
    return check_strict_doc(doc, repo_root=repo_root, require_git=require_git)


def run_mutation_matrix(
    evidence_path: Path, repo_root: Path, *, require_git: bool = True
) -> dict[str, Any]:
    """Evaluate the merged checker and the strict gate on every predeclared mutation."""
    raw_text = evidence_path.read_text(encoding="utf-8")
    doc = json.loads(raw_text)
    names = [name for name, _ in MUTATIONS] + [DUPLICATE_KEY_MUTATION]
    rows = []
    for name in names:
        text = apply_mutation(doc, name)
        merged = evaluate_merged_gate(repo_root, text)
        strict_errors = _strict_from_text(repo_root, text, require_git=require_git)
        rows.append(
            {
                "mutation": name,
                "merged_outcome": merged["outcome"],
                "merged_exception": merged["exception"],
                "merged_error_count": merged["error_count"],
                "merged_false_accept": merged["outcome"] == "accepted",
                "merged_crash": merged["outcome"] == "crash",
                "strict_outcome": "rejected" if strict_errors else "accepted",
                "strict_error_count": len(strict_errors),
                "strict_first_error": strict_errors[0] if strict_errors else None,
            }
        )
    genuine_merged = evaluate_merged_gate(repo_root, raw_text)
    genuine_strict = check_strict(evidence_path, repo_root=repo_root, require_git=require_git)
    pre_fix = evidence_path.with_name(evidence_path.name.replace("post_fix", "pre_fix"))
    pre_fix_result: dict[str, Any] = {"path_found": pre_fix.is_file()}
    if pre_fix.is_file():
        pre_text = pre_fix.read_text(encoding="utf-8")
        pre_fix_result["merged"] = evaluate_merged_gate(repo_root, pre_text)["outcome"]
        pre_fix_result["strict"] = (
            "rejected"
            if _strict_from_text(repo_root, pre_text, require_git=require_git)
            else "accepted"
        )
    return {
        "schema": "suboff-thread-budget-gate-mutation-matrix-v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_commit": _head(repo_root),
        "evidence_path": str(evidence_path.relative_to(repo_root))
        if evidence_path.is_relative_to(repo_root)
        else evidence_path.name,
        "mutation_count": len(rows),
        "merged_false_accepts": sum(row["merged_false_accept"] for row in rows),
        "merged_crashes": sum(row["merged_crash"] for row in rows),
        "strict_rejections": sum(row["strict_outcome"] == "rejected" for row in rows),
        "genuine": {
            "merged_outcome": genuine_merged["outcome"],
            "strict_outcome": "rejected" if genuine_strict else "accepted",
            "strict_errors": genuine_strict[:5],
        },
        "pre_fix": pre_fix_result,
        "rows": rows,
    }


# --------------------------------------------------------------------------- #
# independent probe replay
# --------------------------------------------------------------------------- #
def _head(repo_root: Path) -> str:
    done = _git(["rev-parse", "HEAD"], repo_root)
    return done.stdout.strip() if done.returncode == 0 else ""


def _worker(args: argparse.Namespace) -> int:
    from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast

    cfg = SuboffFastConfig(
        L=L,
        steps=STEPS,
        warm=WARM,
        P=args.P,
        threads=args.threads,
        pin=args.pin,
        init="uniform",
        log_every=1,
        max_wall=10.0,
        tag=args.case_id,
    )
    try:
        record = run_suboff_fast(cfg)
    except Exception as exc:  # structured probe outcome
        print(
            json.dumps({"ok": False, "error_type": type(exc).__name__, "error": str(exc)}),
            flush=True,
        )
        return 2
    print(json.dumps({"ok": True, "record": record}, sort_keys=True), flush=True)
    return 0


def _run_case(case: dict, cpus: list[int], repo_root: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "src"), str(repo_root)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(max(1, case["threads"]))
    cmd = [
        "taskset",
        "-c",
        ",".join(str(cpu) for cpu in cpus),
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--case-id",
        case["id"],
        "--P",
        str(case["P"]),
        "--threads",
        str(case["threads"]),
        "--pin",
        case["pin"],
    ]
    proc = subprocess.run(
        cmd, cwd=repo_root, env=env, text=True, capture_output=True, timeout=TIMEOUT_S, check=False
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    try:
        parsed = json.loads(lines[-1]) if lines else {"ok": False, "error_type": "NoJSON"}
    except json.JSONDecodeError:
        parsed = {"ok": False, "error_type": "InvalidJSON"}
    if not isinstance(parsed, dict):
        parsed = {"ok": False, "error_type": "InvalidJSON"}
    record = parsed.get("record") if parsed.get("ok") else None
    accepted = proc.returncode == 0 and isinstance(record, dict) and record.get("finite") is True
    threads = record.get("threads", []) if isinstance(record, dict) else []
    cpus_seen = record.get("cpus", []) if isinstance(record, dict) else []
    oversubscribed = bool(
        accepted
        and threads
        and cpus_seen
        and int(case["P"]) * max(int(value) for value in threads) > len(cpus)
    )
    return {
        "id": case["id"],
        "P": case["P"],
        "requested_threads": case["threads"],
        "pin": case["pin"],
        "returncode": proc.returncode,
        "accepted": accepted,
        "rejected_value_error": parsed.get("error_type") == "ValueError",
        "oversubscribed": oversubscribed,
        "worker": parsed,
        "stderr_tail": proc.stderr.splitlines()[-5:],
    }


def run_probes(
    repo_root: Path, compare_to: Path | None = None, n_cpus: int = AFFINITY_CPUS
) -> dict[str, Any]:
    """Replay the 8 invalid and 4 valid configurations with an independent driver."""
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < n_cpus:
        raise RuntimeError("at least %d CPUs must be available to the audit parent" % n_cpus)
    cpus = affinity[:n_cpus]
    baseline: dict[str, Any] = {}
    if compare_to is not None:
        parent = json.loads(compare_to.read_text(encoding="utf-8"))
        for result in parent["results"]:
            if result["id"] in {case["id"] for case in VALID_CASES} and result["worker"].get("ok"):
                baseline[result["id"]] = result["worker"]["record"]
    results: list[dict[str, Any]] = []
    for case in INVALID_CASES + VALID_CASES:
        result = _run_case(case, cpus, repo_root)
        if case in VALID_CASES and result["accepted"] and case["id"] in baseline:
            reference = baseline[case["id"]]
            current = result["worker"]["record"]
            result["baseline_fx_last"] = reference.get("fx_last")
            result["current_fx_last"] = current.get("fx_last")
            result["fx_abs_delta"] = abs(
                float(current["fx_last"]) - float(reference["fx_last"])
            )
            result["fx_rel_delta"] = _relative_delta(
                float(current["fx_last"]), float(reference["fx_last"])
            )
        results.append(result)
    invalid = results[: len(INVALID_CASES)]
    valid = results[len(INVALID_CASES) :]
    summary = {
        "affinity_cpus": len(cpus),
        "invalid_total": len(invalid),
        "invalid_accepted": sum(result["accepted"] for result in invalid),
        "invalid_rejected_value_error": sum(result["rejected_value_error"] for result in invalid),
        "invalid_oversubscribed": sum(result["oversubscribed"] for result in invalid),
        "valid_total": len(valid),
        "valid_accepted": sum(result["accepted"] for result in valid),
        "valid_finite": sum(
            result["accepted"] and result["worker"]["record"]["finite"] for result in valid
        ),
        "valid_max_fx_rel_delta": max(
            (result.get("fx_rel_delta", 0.0) for result in valid), default=0.0
        ),
    }
    return {
        "schema": SCHEMA,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_commit": _head(repo_root),
        "affinity_cpu_ids": cpus,
        "case_contract": copy.deepcopy(EXPECTED_CONTRACT),
        "results": results,
        "summary": summary,
    }


# --------------------------------------------------------------------------- #
# legal controls for the strict gate
# --------------------------------------------------------------------------- #
def legal_controls(evidence_path: Path, repo_root: Path) -> list[dict[str, Any]]:
    """Semantically equivalent rewrites the strict gate must keep accepting."""
    raw_text = evidence_path.read_text(encoding="utf-8")
    doc = json.loads(raw_text)
    controls = [("genuine", raw_text)]

    shuffled = copy.deepcopy(doc)
    shuffled["results"] = list(reversed(shuffled["results"]))
    controls.append(("reversed_results", json.dumps(shuffled, sort_keys=True, separators=(",", ":"))))

    head = _head(repo_root)
    if head:
        rebound = copy.deepcopy(doc)
        rebound["source_commit"] = head
        controls.append(("source_commit_head", json.dumps(rebound, indent=4, sort_keys=True)))

    rows = []
    for name, text in controls:
        try:
            errors = _strict_from_text(repo_root, text)
        except ValueError as exc:
            errors = [str(exc)]
        rows.append(
            {"control": name, "outcome": "rejected" if errors else "accepted", "errors": errors[:3]}
        )
    return rows


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    default_repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root)
    parser.add_argument("--compare-to", type=Path)
    parser.add_argument("--output-replay", type=Path)
    parser.add_argument("--output-mutations", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--check-merged", type=Path)
    parser.add_argument("--no-git-binding", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case-id", default="probe")
    parser.add_argument("--P", type=int, default=1)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--pin", choices=["numa", "none"], default="none")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    if args.worker:
        return _worker(args)
    if args.check is not None:
        errors = check_strict(
            args.check, repo_root=repo_root, require_git=not args.no_git_binding
        )
        print(json.dumps({"ok": not errors, "errors": errors[:10], "error_count": len(errors)}))
        return 0 if not errors else 1
    if args.check_merged is not None:
        result = evaluate_merged_gate(repo_root, args.check_merged.read_text(encoding="utf-8"))
        print(json.dumps(result, sort_keys=True))
        return 0 if result["outcome"] == "accepted" else 1
    if args.output_replay is not None:
        doc = run_probes(repo_root, compare_to=args.compare_to)
        args.output_replay.parent.mkdir(parents=True, exist_ok=True)
        args.output_replay.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "replay": str(args.output_replay), "summary": doc["summary"]}, sort_keys=True))
        return 0
    if args.output_mutations is not None:
        if args.evidence is None:
            parser.error("--evidence is required with --output-mutations")
        matrix = run_mutation_matrix(
            args.evidence, repo_root, require_git=not args.no_git_binding
        )
        controls = legal_controls(args.evidence, repo_root)
        matrix["legal_controls"] = controls
        args.output_mutations.parent.mkdir(parents=True, exist_ok=True)
        args.output_mutations.write_text(
            json.dumps(matrix, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "matrix": str(args.output_mutations),
                    "mutation_count": matrix["mutation_count"],
                    "merged_false_accepts": matrix["merged_false_accepts"],
                    "merged_crashes": matrix["merged_crashes"],
                    "strict_rejections": matrix["strict_rejections"],
                    "genuine": matrix["genuine"],
                    "controls": [row["outcome"] for row in controls],
                },
                sort_keys=True,
            )
        )
        return 0
    parser.error("nothing to do: pass --check, --check-merged, --output-replay or --output-mutations")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
