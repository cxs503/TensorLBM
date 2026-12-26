"""Supplementary FP32 receipts for the three droplet preflight cases.

``gpu_preflight.py`` stops at the first case that reports issues, so the optional
FP32 preflight (which stopped at ``mrt5000_b.05``) never ran ``drop6/drop8/drop10``.
This wrapper reuses the pinned preflight unchanged - same command construction, same
CPU reference receipts, same comparison tolerances - on that subset only. It is NOT
the G0 preflight; it only completes the FP32 record.
"""

import sys
from pathlib import Path

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO / "benchmarks" / "pending" / "rti3d_yin2026"))
import gpu_preflight as gp  # noqa: E402

gp.CASES = {k: gp.CASES[k] for k in ("drop6", "drop8", "drop10")}
sys.argv = ["gpu_preflight.py", "--device", "cuda:0", "--dtype", "fp32", "--out", str(OUT)]
raise SystemExit(gp.main())
