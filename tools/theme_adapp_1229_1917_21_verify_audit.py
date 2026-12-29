#!/usr/bin/env python3
"""Adversarially audit the multi-step AD/FD evidence verifier.

The audit starts from the committed numerical evidence and applies predeclared
contract mutations.  A hardened verifier must reject every mutation without
raising; the recorded pre-fix run documents which mutations the former verifier
accepted or on which it crashed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

from tools import theme_adapp_1229_1738_40_ad_fd_rollout as harness

SCHEMA = "theme-adapp-1229-1917-21-verifier-audit-v1"
DEFAULT_EVIDENCE = Path("docs/theme_adapp_1229_1738_40/results.json")
VERIFIER_SOURCE = Path("tools/theme_adapp_1229_1738_40_ad_fd_rollout.py")

Payload = dict
Mutation = Callable[[Payload], None]


def _resummarize(payload: Payload) -> None:
    payload["summary"] = harness.summarize(payload["directions"])


def _rename_direction(payload: Payload) -> None:
    payload["directions"][0]["name"] = "forged_direction"


def _reverse_directions(payload: Payload) -> None:
    payload["directions"].reverse()


def _drop_direction(payload: Payload) -> None:
    payload["directions"].pop(0)
    _resummarize(payload)


def _duplicate_direction(payload: Payload) -> None:
    payload["directions"][0] = copy.deepcopy(payload["directions"][1])
    _resummarize(payload)


def _flip_informational(payload: Payload) -> None:
    payload["directions"][0]["informational"] = True
    _resummarize(payload)


def _restore_informational(payload: Payload) -> None:
    payload["directions"][-1]["informational"] = False
    _resummarize(payload)


def _change_param(payload: Payload) -> None:
    payload["directions"][0]["param"] = "forged_param"


def _change_kind(payload: Payload) -> None:
    payload["directions"][0]["kind"] = "state"


def _change_steps(payload: Payload) -> None:
    payload["directions"][0]["steps"] = 999


def _change_shape(payload: Payload) -> None:
    payload["directions"][0]["shape"] = [1, 1, 1]


def _change_note(payload: Payload) -> None:
    payload["directions"][0]["note"] = "forged note"


def _change_config_seed(payload: Payload) -> None:
    payload["config"]["seed"] = 1


def _change_config_threads_type(payload: Payload) -> None:
    payload["config"]["threads"] = "4"


def _change_config_tau(payload: Payload) -> None:
    payload["config"]["tau0"] = 0.9


def _change_config_shape(payload: Payload) -> None:
    payload["config"]["periodic_shape"] = [1, 1, 1]


def _add_config_key(payload: Payload) -> None:
    payload["config"]["unexpected"] = True


def _add_threshold_key(payload: Payload) -> None:
    payload["thresholds"]["unexpected"] = 1.0


def _relax_threshold(payload: Payload) -> None:
    payload["thresholds"]["fp64_rtol"] = 1e-3


def _add_direction_key(payload: Payload) -> None:
    payload["directions"][0]["unexpected"] = True


def _add_summary_key(payload: Payload) -> None:
    payload["summary"]["unexpected"] = True


def _add_top_level_key(payload: Payload) -> None:
    payload["unexpected"] = True


def _missing_config_key(payload: Payload) -> None:
    payload["config"].pop("seed")


def _missing_direction_key(payload: Payload) -> None:
    payload["directions"][0].pop("ad64")


def _wrong_numeric_type(payload: Payload) -> None:
    payload["directions"][0]["ad64"] = "not-a-number"


def _bool_as_config_number(payload: Payload) -> None:
    payload["config"]["threads"] = True


def _nonfinite_config(payload: Payload) -> None:
    payload["config"]["tau0"] = float("nan")


def _nonfinite_numeric(payload: Payload) -> None:
    payload["directions"][0]["ad64"] = float("inf")


def _null_direction(payload: Payload) -> None:
    payload["directions"][0] = None


def _wrong_directions_type(payload: Payload) -> None:
    payload["directions"] = {}


def _nonempty_verify_mismatches(payload: Payload) -> None:
    payload["verify_mismatches"] = ["prior verification failure"]


def _add_nested_row_key(payload: Payload) -> None:
    payload["directions"][0]["fp64_rows"][0]["unexpected"] = 1.0


def _missing_nested_row_key(payload: Payload) -> None:
    payload["directions"][0]["fp64_rows"][0].pop("loss_plus")


def _summary_numeric_string(payload: Payload) -> None:
    value = payload["summary"]["fp64_best_max_rel"]
    payload["summary"]["fp64_best_max_rel"] = str(value)


def _summary_float_as_int(payload: Payload) -> None:
    payload["summary"]["floor_points"] = float(payload["summary"]["floor_points"])


def _config_float_as_int(payload: Payload) -> None:
    payload["config"]["threads"] = float(payload["config"]["threads"])


def _direction_steps_float(payload: Payload) -> None:
    payload["directions"][0]["steps"] = float(payload["directions"][0]["steps"])


def _direction_informational_int(payload: Payload) -> None:
    payload["directions"][0]["informational"] = 0
    _resummarize(payload)


MUTATIONS: tuple[tuple[str, str, Mutation], ...] = (
    ("rename_direction", "rename a gated direction", _rename_direction),
    ("reverse_directions", "reverse the direction manifest order", _reverse_directions),
    ("drop_direction", "drop one direction and recompute summary", _drop_direction),
    ("duplicate_direction", "duplicate another direction and recompute summary", _duplicate_direction),
    ("flip_informational", "mark a gated direction informational", _flip_informational),
    ("restore_informational", "mark an informational direction gated", _restore_informational),
    ("change_param", "change a direction parameter name", _change_param),
    ("change_kind", "change a direction kind", _change_kind),
    ("change_steps", "change a direction step count", _change_steps),
    ("change_shape", "change a direction shape", _change_shape),
    ("change_note", "change a direction note", _change_note),
    ("change_config_seed", "change the declared random seed", _change_config_seed),
    ("change_config_threads_type", "use a string thread count", _change_config_threads_type),
    ("change_config_tau", "change the declared base relaxation time", _change_config_tau),
    ("change_config_shape", "change a declared scenario shape", _change_config_shape),
    ("add_config_key", "add an unknown configuration key", _add_config_key),
    ("add_threshold_key", "add an unknown threshold key", _add_threshold_key),
    ("relax_threshold", "relax a predeclared threshold", _relax_threshold),
    ("add_direction_key", "add an unknown direction key", _add_direction_key),
    ("add_summary_key", "add an unknown summary key", _add_summary_key),
    ("add_top_level_key", "add an unknown top-level key", _add_top_level_key),
    ("missing_config_key", "remove a required configuration key", _missing_config_key),
    ("missing_direction_key", "remove a required direction key", _missing_direction_key),
    ("wrong_numeric_type", "replace a numeric value with a string", _wrong_numeric_type),
    ("bool_as_config_number", "use a boolean as the thread count", _bool_as_config_number),
    ("nonfinite_config", "place NaN in configuration", _nonfinite_config),
    ("nonfinite_numeric", "place infinity in a numeric result", _nonfinite_numeric),
    ("null_direction", "replace a direction with null", _null_direction),
    ("wrong_directions_type", "replace the direction list with an object", _wrong_directions_type),
    ("nonempty_verify_mismatches", "declare prior verification mismatches", _nonempty_verify_mismatches),
    ("add_nested_row_key", "add an unknown finite-difference row key", _add_nested_row_key),
    ("missing_nested_row_key", "remove a required finite-difference row key", _missing_nested_row_key),
    ("summary_numeric_string", "encode a summary number as a string", _summary_numeric_string),
    ("summary_float_as_int", "encode an integer summary count as float", _summary_float_as_int),
    ("config_float_as_int", "encode an integer configuration count as float", _config_float_as_int),
    ("direction_steps_float", "encode an integer step count as float", _direction_steps_float),
    ("direction_informational_int", "encode a boolean manifest flag as integer", _direction_informational_int),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_audit(evidence_path: Path, verifier_path: Path) -> dict:
    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for name, description, mutation in MUTATIONS:
        candidate = copy.deepcopy(payload)
        mutation(candidate)
        error: str | None = None
        try:
            problems = harness.verify(candidate)
        except Exception as exc:  # audit must record verifier crashes, not hide them
            problems = []
            error = f"{type(exc).__name__}: {exc}"
        if error is not None:
            outcome = "CRASH"
        elif problems:
            outcome = "REJECTED"
        elif candidate.get("summary", {}).get("verdict") == "PASS":
            outcome = "ACCEPTED_PASS"
        else:
            outcome = "ACCEPTED_NONPASS"
        rows.append(
            {
                "name": name,
                "description": description,
                "outcome": outcome,
                "problem_count": len(problems),
                "first_problem": problems[0] if problems else None,
                "exception": error,
            }
        )
    outcomes = {key: sum(row["outcome"] == key for row in rows) for key in (
        "REJECTED", "ACCEPTED_PASS", "ACCEPTED_NONPASS", "CRASH"
    )}
    return {
        "schema": SCHEMA,
        "source_evidence": evidence_path.as_posix(),
        "source_evidence_sha256": _sha256(evidence_path),
        "verifier_source": verifier_path.as_posix(),
        "verifier_source_sha256": _sha256(verifier_path),
        "verifier_schema": harness.SCHEMA,
        "mutations": rows,
        "summary": {
            "mutations": len(rows),
            **outcomes,
            "all_rejected_without_crash": outcomes["REJECTED"] == len(rows),
        },
    }


def _markdown(result: dict) -> str:
    lines = [
        "# AD/FD verifier adversarial audit",
        "",
        f"Verifier source SHA256: `{result['verifier_source_sha256']}`",
        "",
        "| mutation | outcome | problems | first problem / exception |",
        "|---|---|---:|---|",
    ]
    for row in result["mutations"]:
        detail = row["exception"] or row["first_problem"] or ""
        detail = detail.replace("|", "\\|")
        lines.append(f"| {row['name']} | {row['outcome']} | {row['problem_count']} | {detail} |")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- mutations: {result['summary']['mutations']}",
            f"- rejected: {result['summary']['REJECTED']}",
            f"- accepted PASS: {result['summary']['ACCEPTED_PASS']}",
            f"- accepted non-PASS: {result['summary']['ACCEPTED_NONPASS']}",
            f"- crashes: {result['summary']['CRASH']}",
            f"- all rejected without crash: {result['summary']['all_rejected_without_crash']}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--verifier-source", type=Path, default=VERIFIER_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--require-rejected", action="store_true")
    args = parser.parse_args()
    result = run_audit(args.evidence, args.verifier_source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(result), encoding="utf-8")
    summary = result["summary"]
    print(
        f"mutations={summary['mutations']} rejected={summary['REJECTED']} "
        f"accepted_pass={summary['ACCEPTED_PASS']} accepted_nonpass={summary['ACCEPTED_NONPASS']} "
        f"crashes={summary['CRASH']}"
    )
    for row in result["mutations"]:
        if row["outcome"] != "REJECTED":
            print(f"{row['name']}: {row['outcome']} {row['exception'] or row['first_problem'] or ''}")
    if args.require_rejected and not summary["all_rejected_without_crash"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
