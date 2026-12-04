#!/usr/bin/env python3
"""Post-process the sharded paper campaign for GAP-DIFFLBM-ADJOINT-VERDICT.

Steps (all numbers flow from the shard JSONs; zero hand-copy):
  1. merge the per-config shard JSONs with the repo's own merger
     (benchmarks/adjoint_verdict_merge.py -- same summarise/verdict code as a
     serial run);
  2. copy the merged artifact to docs/m30022/results_paper.json;
  3. render the paper figures locally from the merged JSON + field npz;
  4. regenerate report.md (make_report.py) and results.json/verdict.json
     (run.py --existing).

Usage (from the repository root)::

    python docs/m30022/merge_and_report.py \
        artifacts/adjoint_verdict_diff_lbm_R1_yc050.json \
        artifacts/adjoint_verdict_diff_lbm_R1_yc055.json \
        artifacts/adjoint_verdict_diff_lbm_R2_yc050.json \
        artifacts/adjoint_verdict_diff_lbm_R2_yc055.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def main() -> int:
    shards = sys.argv[1:]
    if not shards:
        raise SystemExit(__doc__)
    merged_path = os.path.join(ROOT, "artifacts", "adjoint_verdict_diff_lbm.json")

    # 1. merge (repo's own merger; refuses to mix incomparable runs)
    cmd = [sys.executable, os.path.join(ROOT, "benchmarks", "adjoint_verdict_merge.py"),
           "--out", merged_path] + shards
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

    # 2. copy the merged artifact into the pushed deliverable dir
    dst = os.path.join(HERE, "results_paper.json")
    with open(merged_path) as f:
        merged = json.load(f)
    with open(dst, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"merged -> {dst} ({len(merged['configs'])} configs)")

    # 3. render the paper figures locally (matplotlib only, short task)
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    from adjoint_verdict_report import make_figures  # noqa: E402
    figdir = os.path.join(HERE, "figures")
    made = make_figures(merged, os.path.dirname(merged_path), figdir=figdir)
    for p in made:
        print("figure:", p)

    # 4. regenerate report.md + results.json + verdict.json
    quick = os.path.join(HERE, "results_quick.json")
    driver = os.path.join(HERE, "results_driver.json")
    subprocess.run([sys.executable, os.path.join(HERE, "make_report.py"),
                    "--paper", dst, "--quick", quick, "--driver", driver], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "run.py"), "--existing", dst, "--mode-label", "paper"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
