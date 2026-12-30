#!/usr/bin/env python3
"""Canonical three-column compute ledger (utilization / effective-efficiency / waste).

The board's core accounting requirement for *any* performance claim is the
three-column ledger, with three hard semantic rules:

* three columns: ``utilization`` / ``effective_efficiency`` / ``waste``;
* "calibration only as a denominator" (标定只当分母) -- a calibration value may
  normalise the ledger but may never inflate the useful-work numerator;
* "no matrix-multiply fill, no peak addition" (禁矩阵乘填空、禁峰值相加) -- the
  useful work must be measured, never estimated by summing per-core peaks;
* "record waited_s and wall_s in the same job" (同一作业里记 waited_s 与 wall_s);
* useful core-time cannot exceed the requested cores times the useful wall-time.

Every campaign ledger (g3 / g4 / fs_mass / sdaa / scale / closure ...) currently
hand-computes or re-implements these columns.  This module is the single
canonical, deterministic, site-free implementation: campaigns call
:func:`compute_three_col_ledger` instead of re-deriving the semantics, so the
forbidden errors are rejected by the machine before a number is ever reported.

Semantics (all inputs are *measured* quantities of one job):

* ``utilization``          = ``useful_s / wall_s``
  -- fraction of the running wall-time during which useful compute happened.
* ``effective_efficiency`` = ``useful_core_s / (requested_cores * wall_s)``
  -- fraction of the *requested* core-time that was useful.  This is the column
  that the "no peak addition" rule guards: it can never exceed 1.
* ``waste``                = ``1 - effective_efficiency``.

``utilization`` and ``effective_efficiency`` are deliberately distinct: a job
can run usefully the whole time (``utilization == 1``) while only a fraction of
the requested cores do useful work (``effective_efficiency << 1``).

Zero site information: no site / CPU / node / account / path / queue names.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "tensorlbm.three-col-ledger/v1"
TASK_KEY = "theme-siteadapt-1230-0416-37"

# Relative tolerance for "physically impossible" bounds and self-consistency.
_EPS = 1.0e-12
# Absolute floor so a zero-valued bound is still checked against round-off.
_ABS_FLOOR = 1.0e-15

# Reason codes (machine-checkable prefix of each message).
CODE_MISSING_PAIR = "MISSING_PAIR"
CODE_PEAK_ADDITION = "PEAK_ADDITION"
CODE_USEFUL_OVER_WALL = "USEFUL_OVER_WALL"
CODE_USEFUL_CORE_OVER_WINDOW = "USEFUL_CORE_OVER_WINDOW"
CODE_CALIBRATION_AS_NUMERATOR = "CALIBRATION_AS_NUMERATOR"
CODE_CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
CODE_STEPS_EQUIV_MISMATCH = "STEPS_EQUIV_MISMATCH"
CODE_INVALID = "INVALID"


class LedgerContractError(ValueError):
    """Raised when a ledger input violates the board's semantic contract.

    ``reasons`` is a list of human-readable strings, each prefixed by a stable
    reason code (see ``CODE_*``) so callers and tests can match on the code.
    """

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _rel_close(a: float, b: float) -> bool:
    return abs(a - b) <= _EPS * max(1.0, abs(a), abs(b))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of applying last-key-wins."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    """Reject NaN and infinities, which are not JSON numbers."""
    raise ValueError(f"non-finite JSON constant: {value}")


def _load_json_strict(path: str) -> Any:
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_json_constant,
    )


def compute_three_col_ledger(
    requested_cores: int,
    waited_s: float | None,
    wall_s: float | None,
    useful_s: float,
    useful_core_s: float,
    calibration_s: float | None = None,
    claimed_useful_steps: float | None = None,
) -> dict[str, Any]:
    """Compute the canonical three-column ledger for one job.

    All contract violations are collected and raised together as
    :class:`LedgerContractError` *before* any column is returned, so a bad
    input can never produce a (partially) computed ledger.
    """
    reasons: list[str] = []

    # --- requested_cores -------------------------------------------------
    if isinstance(requested_cores, bool) or not isinstance(requested_cores, int):
        reasons.append(f"{CODE_INVALID}: requested_cores must be an int, got {type(requested_cores).__name__}")
    elif requested_cores < 1:
        reasons.append(f"{CODE_INVALID}: requested_cores must be >= 1, got {requested_cores}")

    # --- waited_s / wall_s must be a pair from the same job --------------
    pair_ok = True
    if waited_s is None or wall_s is None:
        reasons.append(
            f"{CODE_MISSING_PAIR}: waited_s and wall_s must both be recorded from the same job "
            f"(got waited_s={'None' if waited_s is None else 'set'}, "
            f"wall_s={'None' if wall_s is None else 'set'})"
        )
        pair_ok = False
    else:
        if not _is_number(waited_s):
            reasons.append(f"{CODE_INVALID}: waited_s must be a finite number")
            pair_ok = False
        if not _is_number(wall_s):
            reasons.append(f"{CODE_INVALID}: wall_s must be a finite number")
            pair_ok = False
        if pair_ok:
            if waited_s < 0.0:
                reasons.append(f"{CODE_INVALID}: waited_s must be >= 0, got {waited_s}")
                pair_ok = False
            if wall_s <= 0.0:
                reasons.append(f"{CODE_INVALID}: wall_s must be > 0, got {wall_s}")
                pair_ok = False

    # --- useful_s / useful_core_s ---------------------------------------
    useful_ok = True
    if not _is_number(useful_s):
        reasons.append(f"{CODE_INVALID}: useful_s must be a finite number")
        useful_ok = False
    elif useful_s < 0.0:
        reasons.append(f"{CODE_INVALID}: useful_s must be >= 0, got {useful_s}")
        useful_ok = False
    if not _is_number(useful_core_s):
        reasons.append(f"{CODE_INVALID}: useful_core_s must be a finite number")
        useful_ok = False
    elif useful_core_s < 0.0:
        reasons.append(f"{CODE_INVALID}: useful_core_s must be >= 0, got {useful_core_s}")
        useful_ok = False

    # --- optional calibration / claimed steps ----------------------------
    calib_ok = True
    if calibration_s is not None:
        if not _is_number(calibration_s) or calibration_s <= 0.0:
            reasons.append(f"{CODE_INVALID}: calibration_s must be a finite number > 0, got {calibration_s}")
            calib_ok = False
    if claimed_useful_steps is not None:
        if not _is_number(claimed_useful_steps) or claimed_useful_steps < 0.0:
            reasons.append(f"{CODE_INVALID}: claimed_useful_steps must be a finite number >= 0, got {claimed_useful_steps}")
            calib_ok = False
        elif calibration_s is None:
            reasons.append(
                f"{CODE_CALIBRATION_REQUIRED}: claimed_useful_steps requires calibration_s "
                "so the step count has a defined core-second denominator"
            )
            calib_ok = False

    if reasons:
        raise LedgerContractError(reasons)

    # --- semantic (board-rule) checks, now that all inputs are valid -----
    core_budget = float(requested_cores) * float(wall_s)  # type: ignore[operator]
    if float(useful_core_s) > core_budget * (1.0 + _EPS) + _ABS_FLOOR:
        reasons.append(
            f"{CODE_PEAK_ADDITION}: useful_core_s={useful_core_s!r} exceeds the available "
            f"core-time requested_cores*wall_s={core_budget!r} (peak addition / over-claim)"
        )
    if float(useful_s) > float(wall_s) * (1.0 + _EPS) + _ABS_FLOOR:  # type: ignore[operator]
        reasons.append(
            f"{CODE_USEFUL_OVER_WALL}: useful_s={useful_s!r} exceeds wall_s={wall_s!r} "
            f"(useful wall-time cannot exceed the running wall-time)"
        )
    useful_window_core_budget = float(requested_cores) * float(useful_s)
    if float(useful_core_s) > useful_window_core_budget * (1.0 + _EPS) + _ABS_FLOOR:
        reasons.append(
            f"{CODE_USEFUL_CORE_OVER_WINDOW}: useful_core_s={useful_core_s!r} exceeds "
            f"requested_cores*useful_s={useful_window_core_budget!r} "
            "(useful core-time cannot exceed the core-time available during the useful window)"
        )
    if calibration_s is not None and claimed_useful_steps is not None:
        # Correct usage: useful_core_s == claimed_useful_steps * calibration_s
        # (calibration is the per-step cost, i.e. a denominator when going
        # steps -> core-seconds).  A caller that used calibration as a
        # numerator (claimed = useful_core_s * calibration_s) fails this.
        implied = float(claimed_useful_steps) * float(calibration_s)
        if not _rel_close(implied, float(useful_core_s)):
            reasons.append(
                f"{CODE_CALIBRATION_AS_NUMERATOR}: claimed_useful_steps*calibration_s="
                f"{implied!r} != useful_core_s={useful_core_s!r}; calibration may only "
                f"appear as a denominator (useful steps = useful_core_s / calibration_s)"
            )

    if reasons:
        raise LedgerContractError(reasons)

    utilization = float(useful_s) / float(wall_s)  # type: ignore[operator]
    effective_efficiency = float(useful_core_s) / core_budget
    waste = 1.0 - effective_efficiency
    useful_steps_equiv = (
        float(useful_core_s) / float(calibration_s) if calibration_s is not None else None
    )

    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "requested_cores": int(requested_cores),
        "waited_s": float(waited_s),  # type: ignore[arg-type]
        "wall_s": float(wall_s),  # type: ignore[arg-type]
        "useful_s": float(useful_s),
        "useful_core_s": float(useful_core_s),
        "utilization": utilization,
        "effective_efficiency": effective_efficiency,
        "waste": waste,
        "calibration_s": (float(calibration_s) if calibration_s is not None else None),
        "claimed_useful_steps": (
            float(claimed_useful_steps) if claimed_useful_steps is not None else None
        ),
        "useful_steps_equiv": useful_steps_equiv,
    }


_REQUIRED_FIELDS = {
    "schema": str,
    "task_key": str,
    "requested_cores": int,
    "waited_s": float,
    "wall_s": float,
    "useful_s": float,
    "useful_core_s": float,
    "utilization": float,
    "effective_efficiency": float,
    "waste": float,
}


def validate_ledger_record(record: Any) -> tuple[bool, list[str]]:
    """Strict schema + self-consistency check for a ledger record.

    Returns ``(ok, reasons)``.  ``reasons`` is empty when ``ok`` is True.
    The check recomputes the three columns from the raw inputs and requires
    them to match the stored columns, so a hand-edited / inconsistent record
    is rejected even if every field is present and typed.
    """
    reasons: list[str] = []
    if not isinstance(record, dict):
        return False, [f"{CODE_INVALID}: record must be a JSON object, got {type(record).__name__}"]

    for field, typ in _REQUIRED_FIELDS.items():
        if field not in record:
            reasons.append(f"{CODE_INVALID}: missing field '{field}'")
            continue
        val = record[field]
        if typ is int:
            if isinstance(val, bool) or not isinstance(val, int):
                reasons.append(f"{CODE_INVALID}: field '{field}' must be an int, got {type(val).__name__}")
        elif typ is str:
            if not isinstance(val, str) or not val:
                reasons.append(f"{CODE_INVALID}: field '{field}' must be a non-empty string, got {val!r}")
        elif not _is_number(val):
            reasons.append(f"{CODE_INVALID}: field '{field}' must be a finite number, got {val!r}")

    if record.get("schema") != SCHEMA:
        reasons.append(f"{CODE_INVALID}: schema must be {SCHEMA!r}, got {record.get('schema')!r}")

    if reasons:
        return False, reasons

    # Self-consistency: recompute the three columns from the raw inputs.
    try:
        recomputed = compute_three_col_ledger(
            requested_cores=record["requested_cores"],
            waited_s=record["waited_s"],
            wall_s=record["wall_s"],
            useful_s=record["useful_s"],
            useful_core_s=record["useful_core_s"],
            calibration_s=record.get("calibration_s"),
            claimed_useful_steps=record.get("claimed_useful_steps"),
        )
    except LedgerContractError as exc:
        return False, list(exc.reasons)

    for field in ("utilization", "effective_efficiency", "waste"):
        if not _rel_close(float(record[field]), float(recomputed[field])):
            reasons.append(
                f"{CODE_INVALID}: stored {field}={record[field]!r} != recomputed {recomputed[field]!r}"
            )
    if not (0.0 <= record["utilization"] <= 1.0):
        reasons.append(f"{CODE_INVALID}: utilization out of [0,1]: {record['utilization']!r}")
    if not (0.0 <= record["effective_efficiency"] <= 1.0):
        reasons.append(f"{CODE_INVALID}: effective_efficiency out of [0,1]: {record['effective_efficiency']!r}")
    if not _rel_close(record["waste"], 1.0 - record["effective_efficiency"]):
        reasons.append(f"{CODE_INVALID}: waste != 1 - effective_efficiency")

    expected_steps = recomputed["useful_steps_equiv"]
    stored_steps = record.get("useful_steps_equiv")
    if expected_steps is None:
        if stored_steps is not None:
            reasons.append(
                f"{CODE_STEPS_EQUIV_MISMATCH}: useful_steps_equiv={stored_steps!r} "
                "must be null when calibration_s is absent"
            )
    else:
        if "useful_steps_equiv" not in record:
            reasons.append(
                f"{CODE_INVALID}: missing field 'useful_steps_equiv' required with calibration_s"
            )
        elif not _is_number(stored_steps):
            reasons.append(
                f"{CODE_STEPS_EQUIV_MISMATCH}: useful_steps_equiv must be a finite number "
                f"when calibration_s is present, got {stored_steps!r}"
            )
        elif not _rel_close(float(stored_steps), float(expected_steps)):
            reasons.append(
                f"{CODE_STEPS_EQUIV_MISMATCH}: stored useful_steps_equiv={stored_steps!r} "
                f"!= recomputed {expected_steps!r}"
            )

    return (len(reasons) == 0), reasons


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical three-column compute ledger.")
    parser.add_argument("--check", metavar="JSON", help="validate a ledger record JSON file; exit 1 on any violation")
    args = parser.parse_args(argv)

    if args.check:
        try:
            record = _load_json_strict(args.check)
        except (OSError, UnicodeError, ValueError) as exc:
            print(json.dumps({
                "ok": False,
                "reasons": [f"{CODE_INVALID}_JSON: {type(exc).__name__}: {exc}"],
            }, ensure_ascii=False))
            return 1
        ok, reasons = validate_ledger_record(record)
        if ok:
            print(json.dumps({"ok": True, "schema": SCHEMA}, ensure_ascii=False))
            return 0
        print(json.dumps({"ok": False, "reasons": reasons}, ensure_ascii=False))
        return 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
