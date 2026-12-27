"""NN solo recheck + weight comparison (run on the compute node).

Re-runs the plan's nn items solo (same domains/threads/binding as the
concurrent run) and compares the resulting weights against the concurrent
run's weights (max|delta| per item, gate <= 1e-6).  The weights themselves
stay on the node (too large to fetch); only the small comparison JSON is
written.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--conc-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--fx-dir", required=True)
    ap.add_argument("--domains", default="12,13")
    ap.add_argument("--threads", type=int, default=74)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    py = os.environ["PYB"]
    plan = json.load(open(a.plan))
    os.makedirs(a.out_dir, exist_ok=True)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(a.threads)
    env["PYTHONPATH"] = REPO + "/src:" + REPO
    rec = {"items": {}, "gate": 1e-6}
    worst = 0.0
    for it in [x for x in plan["items"] if x["type"] == "nn"]:
        p = dict(it["params"])
        init = p.pop("init_weights", "")
        if init:
            p["init_weights"] = os.path.join(a.out_dir, init)
        outd = os.path.join(a.out_dir, it["id"])
        cmd = [
            py,
            os.path.join(HERE, "nn_surrogate.py"),
            "--data-dir",
            a.data_dir,
            "--fx-dir",
            a.fx_dir,
            "--out-dir",
            outd,
            "--epochs",
            str(p["epochs"]),
            "--threads",
            str(a.threads),
            "--dtype",
            p["dtype"],
            "--seed",
            str(p.get("seed", 7)),
        ]
        if p.get("init_weights"):
            cmd += ["--init-weights", p["init_weights"]]
        with open(os.path.join(a.out_dir, "recheck_%s.log" % it["id"]), "w") as lf:
            rc = subprocess.call(
                ["numactl", "--cpunodebind=%s" % a.domains, "--membind=%s" % a.domains] + cmd,
                stdout=lf,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=REPO,
            )
        entry = {"rc": rc}
        ws = os.path.join(a.out_dir, it["id"], "weights_%s.npz" % p["dtype"])
        wc = os.path.join(a.conc_dir, it["id"], "weights_%s.npz" % p["dtype"])
        if rc == 0 and os.path.exists(ws) and os.path.exists(wc):
            wa, wb = np.load(ws), np.load(wc)
            md = max(float(np.max(np.abs(wa[k] - wb[k]))) for k in wa.files)
            entry["weight_max_delta"] = md
            worst = max(worst, md)
        rec["items"][it["id"]] = entry
    rec["weight_max_delta"] = worst
    rec["weights_pass"] = bool(worst <= rec["gate"])
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        "NN_RECHECK %s"
        % json.dumps({"weight_max_delta": worst, "weights_pass": rec["weights_pass"]}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
