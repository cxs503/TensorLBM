#!/usr/bin/env python3
"""Final assembly for m30021 (run after all 8 shards are in artifacts/).

1. merge 5 n=16 shards + 3 analytic32 shards -> artifacts/opt_loop_tau_recovery.json
2. score via the platform harness (--payload mode) -> benchmarks/LBM-OPTLOOP-TAU-RE/{results,verdict}.json
3. regenerate the figure from the canonical payload
4. run the zero-hand-copy table probe
5. copy run artefacts into docs/m30021/artifacts/ (tracked; artifacts/ is gitignored)

usage: python3 docs/m30021/assemble_final.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts"
DOCART = REPO / "docs" / "m30021" / "artifacts"
CANON = ART / "opt_loop_tau_recovery.json"
BENCH = REPO / "benchmarks" / "LBM-OPTLOOP-TAU-RE"


def sh(cmd: list[str]) -> None:
    print("+", " ".join(str(c) for c in cmd))
    r = subprocess.run([str(c) for c in cmd], cwd=REPO)
    if r.returncode != 0:
        raise SystemExit(f"command failed rc={r.returncode}: {cmd}")


def main() -> int:
    shards = sorted(ART.glob("shard_a*.json")) + sorted(ART.glob("shard_b*.json"))
    if len(shards) not in (5, 8):
        raise SystemExit(f"expected 5 or 8 shard files, found {len(shards)}: {[s.name for s in shards]}")

    # 1. merge
    sh([sys.executable, "-m", "tensorlbm.opt_loop_tau_recovery", "--merge", *shards,
        "--out", CANON, "--seeds", "0", "1", "2"])
    payload = json.loads(CANON.read_text())
    n_runs = sum(len(t["runs"]) for t in payload["tracks"])
    print(f"merged {n_runs} runs, tracks={[t['track'] for t in payload['tracks']]}")
    if n_runs not in (15, 18) or len(payload["tracks"]) not in (5, 6):
        raise SystemExit("canonical payload incomplete")

    # 2. score via the platform harness (integration caller, payload mode)
    sh([sys.executable, str(BENCH / "run.py"), "--payload", CANON,
        "--out", BENCH / "results.json"])
    verdict = json.loads((BENCH / "verdict.json").read_text())
    print(f"verdict: pass={verdict['pass']} worst={verdict['worst_abs_rel_err_pct']:.4f}%")
    if not verdict["pass"]:
        raise SystemExit("gate FAIL")

    # 3. figure
    sh([sys.executable, "development/verification/opt_loop_tau_recovery/make_opt_loop_figures.py", "--json", CANON,
        "--out", REPO / "figures" / "opt_loop_tau_recovery.png"])

    # 4. zero-hand-copy probe
    sh([sys.executable, "docs/m30021/check_report_table.py", "--json", CANON])

    # 5. copy run artefacts into the tracked docs/m30021/artifacts/
    if DOCART.exists():
        shutil.rmtree(DOCART)
    (DOCART / "convergence").mkdir(parents=True)
    shutil.copy2(CANON, DOCART / "opt_loop_tau_recovery.json")
    for s in shards:
        shutil.copy2(s, DOCART / s.name)
    for c in sorted((ART / "convergence").glob("*.json")):
        shutil.copy2(c, DOCART / "convergence" / c.name)
    n_conv = len(list((DOCART / "convergence").glob("*.json")))
    print(f"copied canonical + {len(shards)} shards + {n_conv} convergence JSONs -> {DOCART}")
    if n_conv not in (15, 18):
        raise SystemExit(f"expected 18 convergence JSONs, found {n_conv}")
    print("ASSEMBLY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
