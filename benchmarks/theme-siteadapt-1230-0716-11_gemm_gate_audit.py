"""Adversarial audit and strict gate for the T10 GEMM evidence bundle.

The legacy verifier is retained as the numerical contract.  This wrapper adds
raw-JSON ambiguity rejection, type-sensitive frozen metadata, an exact root
schema, runtime binding, and independent recomputation of the deterministic
small-K probe.  It is an evidence-integrity audit, not a physical validation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from benchmarks import theme_siteadapt_1230_0003_31_gemm_backend_consistency as legacy  # noqa: E402

AUDIT_SCHEMA = "tensorlbm.t10.gemm-evidence-gate-audit/v1"
AUDIT_SOURCE = "benchmarks/theme-siteadapt-1230-0716-11_gemm_gate_audit.py"
EVIDENCE_PATH = ROOT / "docs" / "theme_siteadapt_1230_0003_31" / "results.json"
DEFAULT_AUDIT_OUT = ROOT / "docs" / "theme-siteadapt-1230-0716-11" / "results.json"
ROOT_KEYS = {
    "schema_version",
    "case",
    "threads",
    "torch_version",
    "python_version",
    "threshold_max_rel",
    "metric_definitions",
    "backend_contract",
    "smallk_probe",
    "source_sha256",
    "physical_validation",
    "backends",
    "comparisons_cross_backend",
    "all_pass",
}
OLD_FALSE_ACCEPT_MIN = 5
LEGAL_CONTROL_COUNT = 4
PROBE_REPEATS = 3


class StrictJSONError(legacy.EvidenceError):
    """Raised when raw JSON is ambiguous or non-finite."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise legacy.EvidenceError(message)


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJSONError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_constant(token: str) -> None:
    raise StrictJSONError(f"non-finite JSON constant: {token}")


def loads_strict_json(text: str) -> Any:
    """Parse JSON without duplicate keys or NaN/Infinity extensions."""
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_pairs,
        parse_constant=_reject_nonfinite_constant,
    )


def load_strict_json(path: Path) -> Any:
    return loads_strict_json(Path(path).read_text(encoding="utf-8"))


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _typed_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/int/float coercion."""
    return _canonical_json(left) == _canonical_json(right)


def _source_hashes() -> dict[str, str]:
    relatives = list(dict.fromkeys([*legacy.SOURCE_FILES, AUDIT_SOURCE]))
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in relatives
    }


def _evidence_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_strict_evidence(
    data: object,
    *,
    expected_sources: dict[str, str] | None = None,
    recompute_probe: bool = True,
) -> dict[str, Any]:
    """Apply the legacy numerical contract plus strict evidence-integrity checks."""
    _require(isinstance(data, dict), "evidence root must be an object")
    _require(set(data) == ROOT_KEYS, "evidence root has invalid or extra keys")
    _require(
        _typed_equal(data.get("case"), legacy.CASE),
        "case does not exactly match the frozen FP64 case types and values",
    )

    summary = legacy.verify_evidence(data, expected_sources=expected_sources)
    _require(data["torch_version"] == torch.__version__, "torch_version does not match this runtime")
    _require(
        data["python_version"] == sys.version.split()[0],
        "python_version does not match this runtime",
    )

    expected_shapes = [[rows, inner, legacy.CELLS] for rows, inner in legacy.PROBE_SHAPES]
    for index, call in enumerate(data["smallk_probe"]["calls"]):
        _require(
            _typed_equal(call["shape"], expected_shapes[index]),
            f"smallk_probe.calls[{index}].shape has invalid types",
        )

    probe_exact_match = False
    if recompute_probe:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(data["threads"])
            recomputed = legacy._smallk_probe()
        finally:
            torch.set_num_threads(previous_threads)
        probe_exact_match = _typed_equal(recomputed, data["smallk_probe"])
        _require(probe_exact_match, "smallk_probe does not match independent recomputation")

    summary.update(
        {
            "strict_schema": AUDIT_SCHEMA,
            "runtime_bound": True,
            "probe_recomputed": bool(recompute_probe),
            "probe_exact_match": probe_exact_match if recompute_probe else None,
        }
    )
    return summary


def _set_path(data: dict[str, Any], path: list[Any], value: Any) -> None:
    cursor: Any = data
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _extra_root_claim(data: dict[str, Any]) -> None:
    data["engineering_acceptance"] = "PASS"


def _float_steps(data: dict[str, Any]) -> None:
    data["case"]["steps"] = float(data["case"]["steps"])


def _bool_rho0(data: dict[str, Any]) -> None:
    data["case"]["rho0"] = True


def _probe_summary_drift(data: dict[str, Any]) -> None:
    call = data["smallk_probe"]["calls"][0]
    call["max_abs"] = 1.0e-12
    call["max_rel"] = 1.0e-12


def _probe_shape_float(data: dict[str, Any]) -> None:
    shape = data["smallk_probe"]["calls"][0]["shape"]
    shape[0] = float(shape[0])


def _schema_version_float(data: dict[str, Any]) -> None:
    data["schema_version"] = float(data["schema_version"])


def _threshold_changed(data: dict[str, Any]) -> None:
    data["threshold_max_rel"] = 1.0e-6


def _history_perturbed(data: dict[str, Any]) -> None:
    data["backends"]["torch"]["paths"]["split"]["cd"][0] *= 1.01


def _source_hash_changed(data: dict[str, Any]) -> None:
    data["source_sha256"]["src/tensorlbm/gemm_step.py"] = "0" * 64


def _missing_root_key(data: dict[str, Any]) -> None:
    del data["physical_validation"]


def _raw_duplicate_all_pass(text: str) -> str:
    needle = '"all_pass": true'
    _require(needle in text, "duplicate-key fixture target is missing")
    return text.replace(needle, '"all_pass": false,\n  "all_pass": true', 1)


def _raw_nonfinite_threshold(text: str) -> str:
    needle = '"threshold_max_rel": 1e-10'
    _require(needle in text, "non-finite fixture target is missing")
    return text.replace(needle, '"threshold_max_rel": NaN', 1)


MUTATIONS: list[tuple[str, str, Callable[[Any], None]]] = [
    ("duplicate_all_pass_raw", "raw", _raw_duplicate_all_pass),
    ("extra_root_claim", "object", _extra_root_claim),
    ("case_steps_float", "object", _float_steps),
    ("case_rho0_bool", "object", _bool_rho0),
    ("probe_summary_drift", "object", _probe_summary_drift),
    ("probe_shape_float", "object", _probe_shape_float),
    ("schema_version_float", "object", _schema_version_float),
    ("threshold_changed", "object", _threshold_changed),
    ("history_perturbed", "object", _history_perturbed),
    ("source_hash_changed", "object", _source_hash_changed),
    ("nonfinite_threshold_raw", "raw", _raw_nonfinite_threshold),
    ("missing_root_key", "object", _missing_root_key),
]

_REJECTION_TYPES = (legacy.EvidenceError, json.JSONDecodeError)


def _evaluate_old(base: dict[str, Any], text: str, kind: str, mutate: Callable[[Any], None]) -> dict[str, Any]:
    try:
        if kind == "raw":
            data = json.loads(mutate(text))
        else:
            data = copy.deepcopy(base)
            mutate(data)
        summary = legacy.verify_evidence(data)
    except _REJECTION_TYPES as exc:
        return {"accepted": False, "crash": False, "error_type": type(exc).__name__, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - defensive audit classification
        return {"accepted": False, "crash": True, "error_type": type(exc).__name__, "error": str(exc)}
    return {"accepted": True, "crash": False, "error_type": None, "error": None, "summary": summary}


def _evaluate_strict(base: dict[str, Any], text: str, kind: str, mutate: Callable[[Any], None]) -> dict[str, Any]:
    try:
        if kind == "raw":
            data = loads_strict_json(mutate(text))
        else:
            data = copy.deepcopy(base)
            mutate(data)
        summary = verify_strict_evidence(data)
    except _REJECTION_TYPES as exc:
        return {"accepted": False, "crash": False, "error_type": type(exc).__name__, "error": str(exc)}
    except Exception as exc:  # pragma: no cover - defensive audit classification
        return {"accepted": False, "crash": True, "error_type": type(exc).__name__, "error": str(exc)}
    return {"accepted": True, "crash": False, "error_type": None, "error": None, "summary": summary}


def _legal_controls(base: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, str] | None]]:
    return [
        ("archived", copy.deepcopy(base), None),
        ("json_roundtrip", json.loads(_canonical_json(base)), None),
        ("reordered_root", dict(reversed(list(base.items()))), None),
        ("explicit_sources", copy.deepcopy(base), legacy._source_hashes()),
    ]


def _probe_repeat(data: dict[str, Any], *, repeats: int = PROBE_REPEATS) -> dict[str, Any]:
    previous_threads = torch.get_num_threads()
    probes = []
    try:
        torch.set_num_threads(data["threads"])
        for _ in range(repeats):
            probes.append(legacy._smallk_probe())
    finally:
        torch.set_num_threads(previous_threads)
    canonical = [_canonical_json(probe) for probe in probes]
    return {
        "repeats": repeats,
        "unique_results": len(set(canonical)),
        "bitwise_stable": len(set(canonical)) == 1,
        "matches_archive": all(_typed_equal(probe, data["smallk_probe"]) for probe in probes),
    }


def run_audit(*, evidence_path: Path = EVIDENCE_PATH, threads: int = 1) -> dict[str, Any]:
    """Run the frozen legacy-versus-strict comparison and all legal controls."""
    evidence_path = Path(evidence_path)
    text = evidence_path.read_text(encoding="utf-8")
    base = json.loads(text)
    _require(
        isinstance(threads, int) and not isinstance(threads, bool) and threads > 0,
        "threads must be a positive integer",
    )
    _require(threads == base["threads"], "threads must match the frozen evidence")
    legacy.verify_evidence(base)

    rows = []
    for name, kind, mutate in MUTATIONS:
        old = _evaluate_old(base, text, kind, mutate)
        strict = _evaluate_strict(base, text, kind, mutate)
        rows.append({"name": name, "kind": kind, "old": old, "strict": strict})

    controls = []
    for name, data, expected_sources in _legal_controls(base):
        try:
            summary = verify_strict_evidence(data, expected_sources=expected_sources)
        except _REJECTION_TYPES as exc:
            controls.append({"name": name, "accepted": False, "error_type": type(exc).__name__, "error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive audit classification
            controls.append({"name": name, "accepted": False, "crash": True, "error_type": type(exc).__name__, "error": str(exc)})
        else:
            controls.append({"name": name, "accepted": True, "summary": summary})

    old_false_accepts = [row["name"] for row in rows if row["old"]["accepted"]]
    old_crashes = [row["name"] for row in rows if row["old"]["crash"]]
    strict_accepts = [row["name"] for row in rows if row["strict"]["accepted"]]
    strict_crashes = [row["name"] for row in rows if row["strict"]["crash"]]
    probe_repeat = _probe_repeat(base)
    legal_accepted = sum(row["accepted"] for row in controls)
    all_acceptance_met = (
        len(old_false_accepts) >= OLD_FALSE_ACCEPT_MIN
        and not old_crashes
        and not strict_accepts
        and not strict_crashes
        and legal_accepted == LEGAL_CONTROL_COUNT
        and probe_repeat["bitwise_stable"]
        and probe_repeat["matches_archive"]
    )
    return {
        "schema_version": 1,
        "audit_schema": AUDIT_SCHEMA,
        "case": copy.deepcopy(base["case"]),
        "threads": threads,
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
        },
        "evidence_file": str(evidence_path.relative_to(ROOT)),
        "evidence_sha256": _evidence_sha256(evidence_path),
        "source_sha256": _source_hashes(),
        "valid_evidence_accepted": True,
        "mutation_count": len(rows),
        "mutations": rows,
        "old_false_accept_count": len(old_false_accepts),
        "old_false_accepts": old_false_accepts,
        "old_crash_count": len(old_crashes),
        "old_crashes": old_crashes,
        "strict_accepted_mutations": strict_accepts,
        "strict_crash_count": len(strict_crashes),
        "strict_crashes": strict_crashes,
        "all_mutations_rejected_by_strict": not strict_accepts,
        "legal_control_count": len(controls),
        "legal_controls": controls,
        "legal_controls_accepted": legal_accepted,
        "probe_repeat": probe_repeat,
        "all_acceptance_met": all_acceptance_met,
    }


def verify_audit(data: object, *, evidence_path: Path = EVIDENCE_PATH) -> dict[str, Any]:
    """Validate an audit artifact against current sources and archived evidence."""
    _require(isinstance(data, dict), "audit root must be an object")
    _require(
        isinstance(data.get("schema_version"), int)
        and not isinstance(data.get("schema_version"), bool)
        and data.get("schema_version") == 1,
        "audit schema_version is unsupported",
    )
    _require(data.get("audit_schema") == AUDIT_SCHEMA, "audit_schema is unsupported")
    _require(data.get("valid_evidence_accepted") is True, "valid evidence was not accepted")
    _require(_typed_equal(data.get("case"), legacy.CASE), "audit case does not match the frozen case")
    _require(
        data.get("environment")
        == {"python_version": sys.version.split()[0], "torch_version": torch.__version__},
        "audit environment does not match this runtime",
    )
    _require(data.get("mutation_count") == len(MUTATIONS), "audit mutation count is inconsistent")
    rows = data.get("mutations")
    _require(isinstance(rows, list) and len(rows) == len(MUTATIONS), "audit mutation list is incomplete")
    _require(
        [row.get("name") for row in rows if isinstance(row, dict)] == [row[0] for row in MUTATIONS],
        "audit mutation names or order do not match the contract",
    )
    for row in rows:
        _require(isinstance(row, dict), "audit mutation row must be an object")
        _require(isinstance(row.get("old"), dict), "audit mutation old result is missing")
        _require(isinstance(row.get("strict"), dict), "audit mutation strict result is missing")
        _require(row["strict"].get("accepted") is False, "strict gate accepted one or more mutations")
        _require(row["strict"].get("crash") is False, "strict gate crashed on one or more mutations")

    old_false_accepts = [row["name"] for row in rows if row["old"].get("accepted") is True]
    old_crashes = [row["name"] for row in rows if row["old"].get("crash") is True]
    strict_accepts = [row["name"] for row in rows if row["strict"].get("accepted") is True]
    strict_crashes = [row["name"] for row in rows if row["strict"].get("crash") is True]
    _require(data.get("old_false_accepts") == old_false_accepts, "legacy false-accept list is inconsistent")
    _require(data.get("old_false_accept_count") == len(old_false_accepts), "legacy false-accept count is inconsistent")
    _require(len(old_false_accepts) >= OLD_FALSE_ACCEPT_MIN, "legacy false-accept threshold was not met")
    _require(data.get("old_crashes") == old_crashes, "legacy crash list is inconsistent")
    _require(data.get("old_crash_count") == len(old_crashes), "legacy crash count is inconsistent")
    _require(not old_crashes, "legacy gate crashed on one or more mutations")
    _require(data.get("strict_accepted_mutations") == strict_accepts, "strict accepted-mutation list is inconsistent")
    _require(not strict_accepts, "strict gate accepted one or more mutations")
    _require(data.get("strict_crashes") == strict_crashes, "strict crash list is inconsistent")
    _require(data.get("strict_crash_count") == len(strict_crashes), "strict crash count is inconsistent")
    _require(not strict_crashes, "strict gate crashed on one or more mutations")
    _require(data.get("all_mutations_rejected_by_strict") is True, "strict rejection summary is inconsistent")

    controls = data.get("legal_controls")
    _require(isinstance(controls, list) and len(controls) == LEGAL_CONTROL_COUNT, "legal control list is incomplete")
    _require(
        [row.get("name") for row in controls if isinstance(row, dict)]
        == ["archived", "json_roundtrip", "reordered_root", "explicit_sources"],
        "legal control names or order do not match the contract",
    )
    _require(all(isinstance(row, dict) and row.get("accepted") is True for row in controls), "a legal control was rejected")
    _require(data.get("legal_control_count") == LEGAL_CONTROL_COUNT, "legal control count is inconsistent")
    _require(data.get("legal_controls_accepted") == LEGAL_CONTROL_COUNT, "legal control acceptance count is inconsistent")
    probe = data.get("probe_repeat")
    _require(isinstance(probe, dict), "probe repeat summary is missing")
    _require(probe.get("repeats") == PROBE_REPEATS, "probe repeat count is inconsistent")
    _require(probe.get("unique_results") == 1, "probe recomputation is not stable")
    _require(probe.get("bitwise_stable") is True, "probe recomputation is not bitwise stable")
    _require(probe.get("matches_archive") is True, "probe recomputation does not match the archive")

    expected_all = (
        len(old_false_accepts) >= OLD_FALSE_ACCEPT_MIN
        and not old_crashes
        and not strict_accepts
        and not strict_crashes
        and data.get("legal_controls_accepted") == LEGAL_CONTROL_COUNT
        and probe.get("bitwise_stable") is True
        and probe.get("matches_archive") is True
    )
    _require(data.get("all_acceptance_met") is True and expected_all, "audit acceptance summary is inconsistent")

    evidence_path = Path(evidence_path)
    _require(data.get("evidence_file") == str(evidence_path.relative_to(ROOT)), "audit evidence path mismatch")
    _require(data.get("evidence_sha256") == _evidence_sha256(evidence_path), "audit evidence hash mismatch")
    sources = data.get("source_sha256")
    expected = _source_hashes()
    _require(isinstance(sources, dict) and set(sources) == set(expected), "audit source hash keys mismatch")
    for relative, digest in expected.items():
        _require(sources.get(relative) == digest, f"audit source hash mismatch for {relative}")
    return {
        "check": "PASS",
        "audit_schema": AUDIT_SCHEMA,
        "mutation_count": len(MUTATIONS),
        "old_false_accept_count": len(old_false_accepts),
        "strict_rejected_count": len(MUTATIONS),
        "legal_controls_accepted": LEGAL_CONTROL_COUNT,
        "probe_repeats": PROBE_REPEATS,
        "source_files": len(expected),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="write a newly generated audit artifact")
    parser.add_argument("--check", type=Path, help="strictly verify one evidence bundle")
    parser.add_argument("--verify-audit", type=Path, help="verify one audit artifact")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)

    if args.check is not None:
        try:
            summary = verify_strict_evidence(load_strict_json(args.check))
        except (OSError, json.JSONDecodeError, legacy.EvidenceError) as exc:
            print(json.dumps({"check": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps(summary, sort_keys=True))
        return 0

    if args.verify_audit is not None:
        try:
            summary = verify_audit(load_strict_json(args.verify_audit))
        except (OSError, json.JSONDecodeError, legacy.EvidenceError) as exc:
            print(json.dumps({"check": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps(summary, sort_keys=True))
        return 0

    if args.out is None:
        parser.error("--out is required unless --check or --verify-audit is used")
    try:
        result = run_audit(threads=args.threads)
        summary = verify_audit(result)
    except (OSError, json.JSONDecodeError, legacy.EvidenceError) as exc:
        print(json.dumps({"check": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary["out"] = str(args.out)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
