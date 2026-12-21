from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
from solver import solve  # noqa: E402

ROOT = Path(__file__).resolve().parent
config = {"n": 8, "seed": 1729, "scale": 1.25}
started = time.perf_counter()
result = solve(config)
result["elapsed_seconds"] = time.perf_counter() - started
result["source_sha256"] = hashlib.sha256((ROOT / "solver.py").read_bytes()).hexdigest()
out = ROOT / "out"
out.mkdir(exist_ok=True)
(out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
audit = {
    "writes": ["out/result.json", "out/audit.json"],
    "canary_read": False,
    "seed": config["seed"],
}
(out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
