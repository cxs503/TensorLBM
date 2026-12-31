#!/usr/bin/env python3
"""TXX Environment diagnosis: check for missing modules required by SITE_ADAPT tasks.

Checks the availability of modules required by H2, T02, and other SITE_ADAPT tasks.
Outputs a JSON report with the status of each module.

Usage:
    python tools/theme-siteadapt-1231-0757-77_txx_env_diagnosis.py \
        --out-dir docs/theme-siteadapt-1231-0757-77
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check_module(module_name: str) -> dict:
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        return {"module": module_name, "status": "ok"}
    except ImportError as exc:
        return {"module": module_name, "status": "missing", "error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="docs/theme-siteadapt-1231-0757-77", help="Output directory")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Modules to check
    modules = [
        "tensorlbm.suboff_wallmodel_cpu",  # H2
        "tensorlbm.kernels.sme_f64_gemm",  # T02
        "tensorlbm.suboff_fast_cpu",  # General SUBOFF
        "tensorlbm.suboff_wallmodel_les_runner",  # LES wall model
        "tensorlbm.suboff_wallfn_fullgrid_runner",  # Wall function
        "tensorlbm.suboff_cmk_kbc_runner",  # CM/CUMULANT/KBC
        "tensorlbm.suboff_trt_runner",  # TRT
    ]

    results = [check_module(m) for m in modules]

    report = {
        "task": "TXX-env-diagnosis",
        "modules": results,
        "missing_modules": [r["module"] for r in results if r["status"] == "missing"],
        "ok_modules": [r["module"] for r in results if r["status"] == "ok"],
    }

    report_path = out_dir / "env_diagnosis.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {report_path}")
    print(json.dumps(report, indent=2))

    return 0 if not report["missing_modules"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
