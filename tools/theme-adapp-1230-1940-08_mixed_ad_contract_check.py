"""Check the SUBOFF mixed-precision AD baseline contract and micro comparisons."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "examples" / "suboff_mixed_ad.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1230_1940_08_runner", RUNNER)
assert SPEC is not None and SPEC.loader is not None
RUNNER_MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER_MODULE)

SCHEMA = "tensorlbm.adapp.mixed-ad-baseline-contract-check/v1"
INVALID_MODES = (
    "",
    " ",
    "float32",
    "bfloat16",
    "float64,float64",
    "float32,float32",
    "float64,float32,float64",
    "float32,float64",
    "float64,magic",
    "FLOAT64,float32",
    "float64, float32",
    "float64,,float32",
    "float64,float32,",
    ",float64",
)
VALID_MODES = (
    "float64",
    "float64,float32",
    "float64,bfloat16",
    "float64,float32,bfloat16",
    "float64,bfloat16,float32",
    " float64,float32 ",
)
MICRO_MODES = ("float64", "float64,float32")


def run_check() -> dict[str, Any]:
    invalid_rows = []
    for modes in INVALID_MODES:
        try:
            RUNNER_MODULE.parse_modes(modes)
        except ValueError as exc:
            invalid_rows.append({"modes": modes, "rejected": True, "error": str(exc)})
        else:
            invalid_rows.append({"modes": modes, "rejected": False, "error": None})

    valid_rows = []
    for modes in VALID_MODES:
        parsed = RUNNER_MODULE.parse_modes(modes)
        valid_rows.append({"modes": modes, "accepted": True, "parsed": parsed})

    micro_rows = []
    for modes in MICRO_MODES:
        rows = RUNNER_MODULE.run_comparison(modes, device="cpu", L=4, steps=1, re=1000)
        finite = all(
            math.isfinite(row[key])
            for row in rows
            for key in ("cd", "shape_gradient", "cd_abs_error", "gradient_relative_error")
        )
        explicit_reference = all(
            row["baseline_mode"] == "float64"
            and row["comparison_reference"] == "float64"
            for row in rows
        )
        micro_rows.append(
            {
                "modes": modes,
                "rows": rows,
                "finite": finite,
                "explicit_reference": explicit_reference,
                "accepted": finite and explicit_reference,
            }
        )

    invalid_rejected = sum(row["rejected"] for row in invalid_rows)
    valid_accepted = sum(row["accepted"] for row in valid_rows)
    micro_accepted = sum(row["accepted"] for row in micro_rows)
    max_gradient_relative_error = max(
        row["gradient_relative_error"]
        for case in micro_rows
        for row in case["rows"]
    )
    contract_pass = (
        invalid_rejected == len(INVALID_MODES)
        and valid_accepted == len(VALID_MODES)
        and micro_accepted == len(MICRO_MODES)
    )
    return {
        "schema": SCHEMA,
        "config": {
            "invalid_modes": list(INVALID_MODES),
            "valid_modes": list(VALID_MODES),
            "micro_modes": list(MICRO_MODES),
            "micro_L": 4,
            "micro_steps": 1,
            "micro_re": 1000,
            "device": "cpu",
        },
        "invalid_cases": invalid_rows,
        "valid_cases": valid_rows,
        "micro_cases": micro_rows,
        "summary": {
            "invalid_rejected": invalid_rejected,
            "invalid_total": len(INVALID_MODES),
            "valid_accepted": valid_accepted,
            "valid_total": len(VALID_MODES),
            "micro_accepted": micro_accepted,
            "micro_total": len(MICRO_MODES),
            "max_gradient_relative_error": max_gradient_relative_error,
            "contract_pass": contract_pass,
            "engineering_eligible": False,
            "review_status": "pending_independent_review",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run the deterministic contract check")
    parser.add_argument("--output", type=Path, help="write the JSON evidence record")
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("--check is required")
    result = run_check()
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if result["summary"]["contract_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
