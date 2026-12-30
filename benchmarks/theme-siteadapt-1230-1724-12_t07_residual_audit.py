"""Residual adversarial audit for the T07 mixed-precision stability bundle.

The audited checker validates internal summaries but does not recompute the
raw trajectories.  This auditor pins the audited script, its source files and
the canonical evidence artifact, then rebuilds every D2Q9/D3Q19 trajectory from
the initial state and compares the complete bundle against that recomputation.

The mutation catalogue is predeclared.  It covers coordinated raw-history
tampering, boolean/integer/float type confusion, forged runtime identity and
route-history swapping.  A successful audit establishes evidence integrity
only; engineering acceptance remains not evaluated.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

TASK_KEY = "theme-siteadapt-1230-1724-12"
BASELINE_TASK_KEY = "theme-siteadapt-1230-1438-31"
SCHEMA_VERSION = 1
ENGINEERING_ACCEPTANCE = "not_evaluated_pending_independent_verification"
EXPECTED_MUTATIONS = 17

BASELINE_SCRIPT = Path("benchmarks/theme-siteadapt-1230-1438-31_t07_stability_evidence.py")
ARCHIVED_BASELINE_EVIDENCE = Path("docs/evidence/theme-siteadapt-1230-1438-31/results.json")
ARCHIVED_BASELINE_EVIDENCE_SHA256 = "12ec7217e480ad74a5e35473cab86908a6d855e3a5522320684094a62be27386"
ARCHIVED_GEMM_SOURCE_SHA256 = "5e83df66e9f5c0b629b7cc455018f80ac35b62385d4827ead259f2679e39c32c"
BASELINE_EVIDENCE = Path("docs/evidence/theme-siteadapt-1230-1724-12/recomputed_baseline.json")
TRUSTED_BASELINE_SCRIPT_SHA256 = "1314386e2d4904b2d3885b46ca39e8aa383b4994ab8f1ac3eeb6e09816d77737"
TRUSTED_BASELINE_EVIDENCE_SHA256 = "6793685a9c259ff4dfeae3ff3fbaf6b4da8059066cf568cfb15946a04523f746"
TRUSTED_SOURCE_SHA256 = {
    "src/tensorlbm/gemm_collision.py": "f8f0ffb4f2076f4808b09bc29a522de019324ca566dc1a8dc393d8ad5e7101ab",
    "src/tensorlbm/d2q9.py": "2af96b358cff30d4880dfea9abe4ee6d93fbcd78336274122dfe1f24534b1db9",
    "src/tensorlbm/d3q19.py": "c662d399ee6015af8939cdafeed1542559ffe69204828c8991692da9054ba970",
    "src/tensorlbm/solver.py": "23620eedc3c633b52c83b6901cc35a5d1d39885d6db9c95daa7619ede4cb3369",
    "src/tensorlbm/solver3d.py": "01e2220e6f4f3279b0a72fce890fc8b441e56946ca26c54701189669843d1c92",
}


class AuditError(ValueError):
    """Raised when evidence is malformed, unbound or differs from recomputation."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _baseline() -> Any:
    path = _repo_root() / BASELINE_SCRIPT
    spec = importlib.util.spec_from_file_location("_t07_baseline_1438_31", path)
    if spec is None or spec.loader is None:
        raise AuditError("cannot load audited baseline module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_trusted_sources() -> None:
    root = _repo_root()
    checks = [(BASELINE_SCRIPT, TRUSTED_BASELINE_SCRIPT_SHA256)]
    checks.extend((Path(rel), digest) for rel, digest in TRUSTED_SOURCE_SHA256.items())
    checks.append((BASELINE_EVIDENCE, TRUSTED_BASELINE_EVIDENCE_SHA256))
    for rel, expected in checks:
        actual = _sha256_file(root / rel)
        if actual != expected:
            raise AuditError("trusted artifact hash mismatch: %s" % rel.as_posix())


def _reject_constant(value: str) -> None:
    raise AuditError("non-finite JSON constant: %s" % value)


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise AuditError("duplicate JSON key: %s" % key)
        out[key] = value
    return out


def load_evidence(path: Path) -> dict[str, Any]:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(
                handle,
                parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicate_pairs,
            )
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError("cannot load evidence: %s" % type(exc).__name__) from exc
    if not isinstance(payload, dict):
        raise AuditError("top-level evidence must be an object")
    return payload


@lru_cache(maxsize=1)
def _recomputed_payload() -> dict[str, Any]:
    _verify_trusted_sources()
    payload = _baseline().build_payload()
    return json.loads(json.dumps(payload, allow_nan=False))


def _compare(actual: Any, expected: Any, where: str = "$") -> None:
    if type(expected) is bool:
        if type(actual) is not bool or actual is not expected:
            raise AuditError("%s boolean mismatch" % where)
        return
    if type(expected) is int:
        if type(actual) is not int or actual != expected:
            raise AuditError("%s integer/type mismatch" % where)
        return
    if type(expected) is float:
        if type(actual) is not float or not math.isfinite(actual) or actual != expected:
            raise AuditError("%s float/bitwise mismatch" % where)
        return
    if expected is None:
        if actual is not None:
            raise AuditError("%s must be null" % where)
        return
    if type(expected) is str:
        if type(actual) is not str or actual != expected:
            raise AuditError("%s string mismatch" % where)
        return
    if type(expected) is list:
        if type(actual) is not list or len(actual) != len(expected):
            raise AuditError("%s list length/type mismatch" % where)
        for index, (got, want) in enumerate(zip(actual, expected)):
            _compare(got, want, "%s[%d]" % (where, index))
        return
    if type(expected) is dict:
        if type(actual) is not dict or set(actual) != set(expected):
            raise AuditError("%s object keys/type mismatch" % where)
        for key in expected:
            _compare(actual[key], expected[key], "%s.%s" % (where, key))
        return
    raise AuditError("%s has unsupported expected type" % where)


def validate_payload(payload: Any, *, check_sources: bool = True) -> None:
    """Validate baseline integrity and exact agreement with a full recomputation."""
    _verify_trusted_sources()
    if not isinstance(payload, dict):
        raise AuditError("top-level payload must be an object")
    try:
        _baseline().validate_payload(payload, check_sources=check_sources)
    except _baseline().EvidenceError as exc:
        raise AuditError("baseline gate rejected evidence: %s" % exc) from exc
    except Exception as exc:
        raise AuditError("baseline gate crashed: %s" % type(exc).__name__) from exc
    _compare(payload, _recomputed_payload())


def _refresh_derived(payload: dict[str, Any], case_index: int = 0) -> None:
    baseline = _baseline()
    case = payload["cases"][case_index]
    dimension = 2 if case["lattice"] == "D2Q9" else 3
    for route in baseline.ROUTES:
        route_payload = case["routes"][route]
        route_payload["summary"] = baseline._summarize(route_payload["history"], case, dimension)
    payload["observations"] = baseline._observations(payload["cases"])


def _schema_version_bool(p: dict[str, Any]) -> None:
    p["schema_version"] = True


def _step_bool(p: dict[str, Any]) -> None:
    p["cases"][0]["routes"]["reference_fp64"]["history"][0]["step"] = True


def _schema_version_float(p: dict[str, Any]) -> None:
    p["schema_version"] = 1.0


def _case_steps_float(p: dict[str, Any]) -> None:
    p["cases"][0]["steps"] = float(p["cases"][0]["steps"])


def _shape_floats(p: dict[str, Any]) -> None:
    p["cases"][0]["shape"] = [float(value) for value in p["cases"][0]["shape"]]


def _forge_python_version(p: dict[str, Any]) -> None:
    p["run_identity"]["python_version"] = "0.0.0-forged"


def _forge_torch_version(p: dict[str, Any]) -> None:
    p["run_identity"]["torch_version"] = "0.0.0-forged"


def _forge_threads(p: dict[str, Any]) -> None:
    p["run_identity"]["threads"] = 7


def _false_finite_with_summary(p: dict[str, Any]) -> None:
    p["cases"][0]["routes"]["reference_fp64"]["history"][0]["finite"] = False
    _refresh_derived(p)


def _alter_mass_with_summary(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[0]["mass"] += 1.0e-5
    _refresh_derived(p)


def _alter_energy_with_derived(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[-1]["kinetic_energy"] += 1.0e-5
    _refresh_derived(p)


def _alter_amplitude_with_summary(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[-1]["amplitude"] += 1.0e-5
    _refresh_derived(p)


def _alter_operator_error_with_summary(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[-1]["op_rel_err"] += 1.0e-5
    _refresh_derived(p)


def _alter_state_error_with_summary(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[-1]["state_rel_err"] += 1.0e-5
    _refresh_derived(p)


def _alter_momentum_with_summary(p: dict[str, Any]) -> None:
    history = p["cases"][0]["routes"]["reference_fp64"]["history"]
    history[-1]["momentum"][0] += 1.0e-5
    _refresh_derived(p)


def _swap_route_histories(p: dict[str, Any]) -> None:
    routes = p["cases"][0]["routes"]
    routes["mixed_bf16"], routes["mixed_bf16_conservative"] = (
        routes["mixed_bf16_conservative"],
        routes["mixed_bf16"],
    )
    _refresh_derived(p)


def _zero_reference_history(p: dict[str, Any]) -> None:
    case = p["cases"][0]
    dimension = 2 if case["lattice"] == "D2Q9" else 3
    for row in case["routes"]["reference_fp64"]["history"]:
        row["mass"] = 0.0
        row["momentum"] = [0.0] * dimension
        row["kinetic_energy"] = 0.0
        row["amplitude"] = 0.0
        row["finite"] = True
        row["op_rel_err"] = 0.0
        row["state_rel_err"] = 0.0
    _refresh_derived(p)


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("schema_version_boolean", _schema_version_bool),
    ("step_boolean", _step_bool),
    ("schema_version_float", _schema_version_float),
    ("case_steps_float", _case_steps_float),
    ("shape_floats", _shape_floats),
    ("forge_python_version", _forge_python_version),
    ("forge_torch_version", _forge_torch_version),
    ("forge_threads", _forge_threads),
    ("false_finite_with_summary", _false_finite_with_summary),
    ("alter_mass_with_summary", _alter_mass_with_summary),
    ("alter_energy_with_derived", _alter_energy_with_derived),
    ("alter_amplitude_with_summary", _alter_amplitude_with_summary),
    ("alter_operator_error_with_summary", _alter_operator_error_with_summary),
    ("alter_state_error_with_summary", _alter_state_error_with_summary),
    ("alter_momentum_with_summary", _alter_momentum_with_summary),
    ("swap_route_histories", _swap_route_histories),
    ("zero_reference_history", _zero_reference_history),
)


def run_mutations(payload: dict[str, Any]) -> dict[str, Any]:
    baseline = _baseline()
    rows: list[dict[str, Any]] = []
    for name, mutator in MUTATIONS:
        broken = copy.deepcopy(payload)
        mutator(broken)
        old_accepted = False
        old_error = None
        try:
            baseline.validate_payload(broken, check_sources=True)
            old_accepted = True
        except Exception as exc:
            old_error = "%s: %s" % (type(exc).__name__, exc)
        strict_rejected = False
        strict_error = None
        strict_crash = None
        try:
            validate_payload(broken, check_sources=True)
        except AuditError as exc:
            strict_rejected = True
            strict_error = str(exc)
        except Exception as exc:
            strict_crash = type(exc).__name__
        rows.append(
            {
                "name": name,
                "old_gate_accepted": old_accepted,
                "old_gate_error": old_error,
                "strict_gate_rejected": strict_rejected,
                "strict_gate_error": strict_error,
                "strict_gate_crash": strict_crash,
            }
        )
    old_accepted_count = sum(row["old_gate_accepted"] for row in rows)
    strict_rejected_count = sum(row["strict_gate_rejected"] for row in rows)
    return {
        "total": len(rows),
        "old_gate_accepted": old_accepted_count,
        "strict_gate_rejected": strict_rejected_count,
        "strict_gate_crashes": sum(row["strict_gate_crash"] is not None for row in rows),
        "rows": rows,
    }


def _canonical_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    conservative = [
        case["routes"]["mixed_bf16_conservative"]["summary"] for case in payload["cases"]
    ]
    plain_ratios = [
        payload["observations"]["plain_amplitude_ratio"][case["lattice"]]
        for case in payload["cases"]
    ]
    return {
        "cases": len(payload["cases"]),
        "routes_per_case": len(payload["cases"][0]["routes"]),
        "steps_per_route": [case["steps"] for case in payload["cases"]],
        "conservative_op_rel_err_max": max(row["op_rel_err_max"] for row in conservative),
        "conservative_mass_drift_rel_max": max(row["mass_drift_rel"] for row in conservative),
        "plain_amplitude_ratio": plain_ratios,
    }


def build_report() -> dict[str, Any]:
    _verify_trusted_sources()
    evidence_path = _repo_root() / BASELINE_EVIDENCE
    payload = load_evidence(evidence_path)
    validate_payload(payload, check_sources=True)
    mutations = run_mutations(payload)
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "audited_task_key": BASELINE_TASK_KEY,
        "audited_evidence": BASELINE_EVIDENCE.as_posix(),
        "audited_evidence_sha256": TRUSTED_BASELINE_EVIDENCE_SHA256,
        "baseline_refresh": {
            "archived_evidence": ARCHIVED_BASELINE_EVIDENCE.as_posix(),
            "archived_evidence_sha256": ARCHIVED_BASELINE_EVIDENCE_SHA256,
            "archived_gemm_source_sha256": ARCHIVED_GEMM_SOURCE_SHA256,
            "current_gemm_source_sha256": TRUSTED_SOURCE_SHA256["src/tensorlbm/gemm_collision.py"],
            "reason": "archived bundle was stale against the current collision source; regenerated without modifying the archived artifact",
        },
        "audited_script": BASELINE_SCRIPT.as_posix(),
        "audited_script_sha256": TRUSTED_BASELINE_SCRIPT_SHA256,
        "trusted_source_sha256": dict(TRUSTED_SOURCE_SHA256),
        "runtime": {
            "python_version": sys.version.split()[0],
            "torch_version": _baseline().torch.__version__,
            "threads": _baseline().torch.get_num_threads(),
            "device": "cpu",
        },
        "canonical_check": "ok",
        "canonical_metrics": _canonical_metrics(payload),
        "mutations": mutations,
        "engineering_acceptance": ENGINEERING_ACCEPTANCE,
        "independent_verification": "pending",
        "remote_jobs": 0,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mutation-report", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            payload = load_evidence(args.check)
            validate_payload(payload, check_sources=True)
        except AuditError as exc:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
            return 1
        print(
            json.dumps(
                {
                    "status": "ok",
                    "task_key": TASK_KEY,
                    "engineering_acceptance": ENGINEERING_ACCEPTANCE,
                }
            )
        )
        return 0
    if args.out is None:
        parser.error("--out is required unless --check is used")
    try:
        report = build_report()
    except AuditError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 1
    write_json(args.out, report)
    if args.mutation_report is not None:
        write_json(args.mutation_report, report["mutations"])
    mutations = report["mutations"]
    ok = (
        mutations["old_gate_accepted"] == EXPECTED_MUTATIONS
        and mutations["strict_gate_rejected"] == EXPECTED_MUTATIONS
        and mutations["strict_gate_crashes"] == 0
    )
    print(
        json.dumps(
            {
                "status": "ok" if ok else "error",
                "out": str(args.out),
                "old_gate_accepted": mutations["old_gate_accepted"],
                "strict_gate_rejected": mutations["strict_gate_rejected"],
                "strict_gate_crashes": mutations["strict_gate_crashes"],
                "engineering_acceptance": ENGINEERING_ACCEPTANCE,
            }
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
