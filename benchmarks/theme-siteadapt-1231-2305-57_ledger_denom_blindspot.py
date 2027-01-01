#!/usr/bin/env python3
"""T14-followup: demonstrate the three-column ledger gate's denominator blind spot.

The full-node benchmark harness (``benchmarks/suboff_fast_cpu_node.py``) computes, per repeat:

    cpu_util             = cpu_total_s / (wall_external_s * n_cpus_allowed)
    effective_efficiency = cpu_util
    waste                = 1 - cpu_util

so ``effective_efficiency + waste == 1`` *by construction*.  The fail-closed gate
``ledger_violations`` therefore checks ``CLOSURE_BROKEN`` (|eff + waste - 1| > 2e-4), which can
never fire for a self-produced record, and it has no independent re-derivation of ``cpu_util``.
Consequently a record whose ``cpu_util`` is systematically wrong (a formula / accounting bug that
keeps the value inside [0, 1]) still satisfies every gate check and is passed silently.

This script constructs exactly such a record and shows the current gate returns ``[]`` for it.
It is a pure demonstration (no solver run, no remote compute); every number is written to the
evidence JSON verbatim.

Usage::

    python benchmarks/theme-siteadapt-1231-2305-57_ledger_denom_blindspot.py \
        --out docs/evidence/theme-siteadapt-1231-2305-57/blindspot_demo.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HARNESS = REPO / "benchmarks" / "suboff_fast_cpu_node.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location("sfcn_under_audit", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bad_record() -> dict:
    """A record whose cpu_util is systematically wrong but still in [0,1] and closed.

    The stored primitives say the true cpu_util is 100 / (50 * 16) = 0.125, but the record
    carries cpu_util = 0.25 (a factor-of-2 formula error).  effective_efficiency and waste are
    derived from the *stored* cpu_util exactly as run_repeat does, so they are closed.
    """
    cpu_user_s = 60.0
    cpu_sys_s = 40.0
    cpu_total_s = 100.0
    wall_external_s = 50.0
    n_cpus_allowed = 16
    true_cpu_util = cpu_total_s / (wall_external_s * n_cpus_allowed)  # 0.125
    buggy_cpu_util = 0.25  # what a formula bug would store
    return {
        "cpu_user_s": cpu_user_s,
        "cpu_sys_s": cpu_sys_s,
        "cpu_total_s": cpu_total_s,
        "wall_external_s": wall_external_s,
        "n_cpus_allowed": n_cpus_allowed,
        "true_cpu_util": true_cpu_util,
        "cpu_util": buggy_cpu_util,
        "effective_efficiency": buggy_cpu_util,
        "waste": round(1.0 - buggy_cpu_util, 4),
        "utilization": 0.8,
        "sres_wall_s": 45.0,
        "sres_setup_s": 5.0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="evidence JSON path")
    args = ap.parse_args(argv)

    harness = _load_harness()
    rec = _bad_record()

    gate_flags = harness.ledger_violations(
        utilization=rec["utilization"],
        effective_efficiency=rec["effective_efficiency"],
        waste=rec["waste"],
        sres_wall_s=rec["sres_wall_s"],
        sres_setup_s=rec["sres_setup_s"],
    )

    closure = rec["effective_efficiency"] + rec["waste"]
    evidence = {
        "schema": "tensorlbm.siteadapt.ledger-denom-blindspot/1",
        "task_key": "theme-siteadapt-1231-2305-57",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "harness": str(HARNESS.relative_to(REPO)),
        "record": rec,
        "closure_eff_plus_waste": closure,
        "gate_flags_before_fix": gate_flags,
        "gate_passed_bad_record": gate_flags == [],
        "true_cpu_util": rec["true_cpu_util"],
        "stored_cpu_util": rec["cpu_util"],
        "relative_error_of_stored_cpu_util": abs(
            rec["cpu_util"] - rec["true_cpu_util"]
        )
        / rec["true_cpu_util"],
        "conclusion": (
            "the current ledger_violations gate returns [] for a record whose cpu_util is "
            "systematically wrong (stored %.4f vs true %.4f, rel err %.1f) because "
            "effective_efficiency and waste are exact complements; an independent "
            "denominator re-derivation is required to close the gate"
            % (
                rec["cpu_util"],
                rec["true_cpu_util"],
                abs(rec["cpu_util"] - rec["true_cpu_util"]) / rec["true_cpu_util"],
            )
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        "blindspot: gate_flags=%s passed_bad_record=%s stored_cpu_util=%.4f true=%.4f"
        % (gate_flags, evidence["gate_passed_bad_record"], rec["cpu_util"], rec["true_cpu_util"])
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
