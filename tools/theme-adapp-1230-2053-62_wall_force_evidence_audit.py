"""Adversarial audit of the differentiable wall-force evidence checker."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

from tensorlbm.theme_adapp_1230_2053_62_wall_force_evidence import (
    EvidenceContractError,
    validate_evidence,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-adapp-1230-1924-95_wall_force_probe.py"
SCHEMA = "tensorlbm-theme-adapp-1230-2053-62-wall-force-evidence-audit-v1"
SOURCE_PATHS = (
    "src/tensorlbm/theme_adapp_1230_1924_95_wall_force_ad.py",
    "src/tensorlbm/theme_adapp_1229_2117_11_wall_field_ad.py",
    "src/tensorlbm/boundary/wall_model.py",
)
MUTATION_NAMES = (
    "missing_source_hashes",
    "wrong_source_hash",
    "source_hash_wrong_type",
    "config_parameters_tamper",
    "config_fd_step_tamper",
    "summary_count_tamper",
    "summary_min_tamper",
    "summary_all_finite_false",
    "within_limit_false",
    "ranking_tamper",
    "raw_ad_string",
    "gradient_extra_key",
)


def load_probe():
    spec = importlib.util.spec_from_file_location("wall_force_probe_audit", PROBE_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive guard
        raise ImportError("cannot load the wall-force probe")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mutation(name: str) -> Callable[[dict[str, Any]], None]:
    if name == "missing_source_hashes":
        return lambda data: data.pop("source_hashes")
    if name == "wrong_source_hash":
        return lambda data: data["source_hashes"].__setitem__("wall_force", "0" * 64)
    if name == "source_hash_wrong_type":
        return lambda data: data["source_hashes"].__setitem__("wall_force", [1, 2])
    if name == "config_parameters_tamper":
        return lambda data: data["config"].__setitem__("parameters", ["nu"])
    if name == "config_fd_step_tamper":
        return lambda data: data["config"].__setitem__("fd_relative_step", 1.0e-3)
    if name == "summary_count_tamper":
        return lambda data: data["summary"].__setitem__("nonzero_gradient_count", 999)
    if name == "summary_min_tamper":
        return lambda data: data["summary"].__setitem__("min_objective", -1.0)
    if name == "summary_all_finite_false":
        return lambda data: data["summary"].__setitem__("all_finite", False)
    if name == "within_limit_false":
        return lambda data: data["rows"][0]["gradients"]["kappa"].__setitem__("within_limit", False)
    if name == "ranking_tamper":
        return lambda data: data["rows"][0].__setitem__(
            "gradient_ranking", ["b", "kappa", "nu_floor", "nu"]
        )
    if name == "raw_ad_string":
        return lambda data: data["rows"][0]["gradients"]["kappa"].__setitem__(
            "ad", str(data["rows"][0]["gradients"]["kappa"]["ad"])
        )
    if name == "gradient_extra_key":
        return lambda data: data["rows"][0]["gradients"]["kappa"].__setitem__("extra", 1)
    raise ValueError(f"unknown mutation {name!r}")  # pragma: no cover - defensive guard


def _strict_validate(data: dict[str, Any], expected: dict[str, Any]) -> None:
    validate_evidence(
        data,
        expected_config=expected["config"],
        expected_thresholds=expected["thresholds"],
        expected_source_hashes=expected["source_hashes"],
    )


def _source_drift(probe, base: dict[str, Any]) -> dict[str, Any]:
    original_root = probe.ROOT
    with tempfile.TemporaryDirectory(prefix="wall-force-evidence-") as temporary:
        temporary_root = Path(temporary)
        for relative in SOURCE_PATHS:
            destination = temporary_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((original_root / relative).read_bytes())
        drifted_source = temporary_root / SOURCE_PATHS[0]
        with drifted_source.open("a", encoding="utf-8") as stream:
            stream.write("\n# source-drift audit sentinel\n")
        probe.ROOT = temporary_root
        try:
            drifted = probe.run_probe()
        finally:
            probe.ROOT = original_root

    old_accepted = True
    try:
        probe.validate_result(base)
    except Exception:
        old_accepted = False
    strict_accepted = True
    strict_error = None
    try:
        _strict_validate(base, drifted)
    except EvidenceContractError as exc:
        strict_accepted = False
        strict_error = str(exc)
    return {
        "changed_file": SOURCE_PATHS[0],
        "hash_changed": drifted["source_hashes"]["wall_force"]
        != base["source_hashes"]["wall_force"],
        "old_accepts_original": old_accepted,
        "strict_accepts_original": strict_accepted,
        "strict_error": strict_error,
    }


def run_audit() -> dict[str, Any]:
    probe = load_probe()
    base = probe.run_probe()
    probe.validate_result(base)
    _strict_validate(base, base)

    rows: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated = copy.deepcopy(base)
        _mutation(name)(mutated)
        old_accepted = True
        old_error = None
        try:
            probe.validate_result(mutated)
        except Exception as exc:
            old_accepted = False
            old_error = f"{type(exc).__name__}: {exc}"
        strict_accepted = True
        strict_error = None
        try:
            _strict_validate(mutated, base)
        except EvidenceContractError as exc:
            strict_accepted = False
            strict_error = str(exc)
        rows.append(
            {
                "mutation": name,
                "old_accepted": old_accepted,
                "old_error": old_error,
                "strict_accepted": strict_accepted,
                "strict_error": strict_error,
            }
        )

    serialized = json.loads(json.dumps(base, ensure_ascii=False, sort_keys=True))
    controls: list[dict[str, Any]] = []
    for name, payload in (("fresh", base), ("serialized", serialized)):
        accepted = True
        error = None
        try:
            _strict_validate(payload, base)
        except EvidenceContractError as exc:
            accepted = False
            error = str(exc)
        controls.append({"control": name, "strict_accepted": accepted, "error": error})

    source_drift = _source_drift(probe, base)
    old_false_accepts = sum(row["old_accepted"] for row in rows)
    strict_rejects = sum(not row["strict_accepted"] for row in rows)
    controls_accepted = sum(row["strict_accepted"] for row in controls)
    summary = {
        "mutation_count": len(rows),
        "old_false_accept_count": old_false_accepts,
        "strict_reject_count": strict_rejects,
        "control_count": len(controls),
        "controls_accepted": controls_accepted,
        "source_drift_detected": (
            source_drift["hash_changed"]
            and source_drift["old_accepts_original"]
            and not source_drift["strict_accepts_original"]
        ),
    }
    summary["pass"] = (
        old_false_accepts >= 10
        and strict_rejects == len(MUTATION_NAMES)
        and controls_accepted == len(controls)
        and summary["source_drift_detected"]
    )
    return {
        "schema": SCHEMA,
        "mutation_names": list(MUTATION_NAMES),
        "rows": rows,
        "controls": controls,
        "source_drift": source_drift,
        "summary": summary,
    }


def _audit_keys(value: Any, keys: set[str], path: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        raise ValueError(f"{path} contract mismatch")
    return value


def _audit_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{path} must be boolean")
    return value


def _audit_int(value: Any, path: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{path} must be an integer")
    return value


def _audit_optional_string(value: Any, path: str) -> str | None:
    if value is not None and type(value) is not str:
        raise ValueError(f"{path} must be a string or null")
    return value


def validate_audit(result: dict[str, Any]) -> None:
    _audit_keys(
        result,
        {"schema", "mutation_names", "rows", "controls", "source_drift", "summary"},
        "audit top-level",
    )
    if result["schema"] != SCHEMA or result["mutation_names"] != list(MUTATION_NAMES):
        raise ValueError("audit schema or mutation grid mismatch")
    if type(result["mutation_names"]) is not list or type(result["rows"]) is not list:
        raise ValueError("audit grids must be arrays")
    rows = result["rows"]
    if [row.get("mutation") for row in rows] != list(MUTATION_NAMES):
        raise ValueError("audit row grid mismatch")
    for index, row in enumerate(rows):
        path = f"audit.rows[{index}]"
        _audit_keys(
            row,
            {"mutation", "old_accepted", "old_error", "strict_accepted", "strict_error"},
            path,
        )
        if type(row["mutation"]) is not str:
            raise ValueError(f"{path}.mutation must be a string")
        _audit_bool(row["old_accepted"], f"{path}.old_accepted")
        _audit_bool(row["strict_accepted"], f"{path}.strict_accepted")
        _audit_optional_string(row["old_error"], f"{path}.old_error")
        _audit_optional_string(row["strict_error"], f"{path}.strict_error")
    controls = result["controls"]
    if type(controls) is not list or [row.get("control") for row in controls] != [
        "fresh",
        "serialized",
    ]:
        raise ValueError("audit control grid mismatch")
    for index, row in enumerate(controls):
        path = f"audit.controls[{index}]"
        _audit_keys(row, {"control", "strict_accepted", "error"}, path)
        if type(row["control"]) is not str:
            raise ValueError(f"{path}.control must be a string")
        _audit_bool(row["strict_accepted"], f"{path}.strict_accepted")
        _audit_optional_string(row["error"], f"{path}.error")
    drift = _audit_keys(
        result["source_drift"],
        {
            "changed_file",
            "hash_changed",
            "old_accepts_original",
            "strict_accepts_original",
            "strict_error",
        },
        "audit.source_drift",
    )
    if type(drift["changed_file"]) is not str:
        raise ValueError("audit.source_drift.changed_file must be a string")
    _audit_bool(drift["hash_changed"], "audit.source_drift.hash_changed")
    _audit_bool(drift["old_accepts_original"], "audit.source_drift.old_accepts_original")
    _audit_bool(drift["strict_accepts_original"], "audit.source_drift.strict_accepts_original")
    _audit_optional_string(drift["strict_error"], "audit.source_drift.strict_error")
    expected = {
        "mutation_count": len(rows),
        "old_false_accept_count": sum(row["old_accepted"] for row in rows),
        "strict_reject_count": sum(not row["strict_accepted"] for row in rows),
        "control_count": len(controls),
        "controls_accepted": sum(row["strict_accepted"] for row in controls),
        "source_drift_detected": (
            drift["hash_changed"]
            and drift["old_accepts_original"]
            and not drift["strict_accepts_original"]
        ),
    }
    expected["pass"] = (
        expected["old_false_accept_count"] >= 10
        and expected["strict_reject_count"] == len(MUTATION_NAMES)
        and expected["controls_accepted"] == len(controls)
        and expected["source_drift_detected"]
    )
    summary = _audit_keys(result["summary"], set(expected), "audit.summary")
    for key, wanted in expected.items():
        if type(wanted) is bool:
            _audit_bool(summary[key], f"audit.summary.{key}")
        else:
            _audit_int(summary[key], f"audit.summary.{key}")
        if summary[key] != wanted:
            raise ValueError("audit summary is not derived from raw rows")


def serialize(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        recorded = load_json_strict(args.check)
        validate_audit(recorded)
        fresh = run_audit()
        validate_audit(fresh)
        if recorded != fresh:
            raise ValueError("recorded audit does not match a fresh rerun")
        print(
            "PASS: "
            f"old false accepts={fresh['summary']['old_false_accept_count']}/12; "
            f"strict rejects={fresh['summary']['strict_reject_count']}/12; "
            f"controls={fresh['summary']['controls_accepted']}/2; "
            "source drift detected"
        )
        return 0
    result = run_audit()
    validate_audit(result)
    payload = serialize(result)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(
        f"{'PASS' if result['summary']['pass'] else 'FAIL'}: "
        f"old false accepts={result['summary']['old_false_accept_count']}/12; "
        f"strict rejects={result['summary']['strict_reject_count']}/12; "
        f"controls={result['summary']['controls_accepted']}/2"
    )
    return 0 if result["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
