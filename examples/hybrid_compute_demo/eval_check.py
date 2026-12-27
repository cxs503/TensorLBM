"""G-EVAL: surrogate blind test + solo-vs-concurrent verification.

Modes:
  blindtest  --weights <npz> --data-dir <dir> --out <json>
             Load a trained MLP (weights_<dtype>.npz), evaluate RMSE on the blind design points.
  fdgrad     --L --steps --P --threads --param eps,u_in --out <json>
             Central-difference sensitivity of the production FP32 path.
  verify     --solo <dir> --conc <dir> --out <json>
             Compare solo vs concurrent outputs:
               - G-FWD drag history (relative diff, gate <= 1e-6)
               - G-AD autograd gradient (relative diff, gate <= 1e-8)
               - G-NN weights (max |delta|, gate <= 1e-6)
             Writes a verification JSON with per-quantity PASS/FAIL.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def load_mlp(npz_path: str) -> torch.nn.Sequential:
    w = np.load(npz_path)
    # weights saved as state_dict of Sequential(Linear, ReLU, Linear, ReLU, Linear)
    in_dim = w["0.weight"].shape[1]
    model = torch.nn.Sequential(
        torch.nn.Linear(in_dim, w["0.weight"].shape[0]),
        torch.nn.ReLU(),
        torch.nn.Linear(w["0.weight"].shape[0], w["2.weight"].shape[0]),
        torch.nn.ReLU(),
        torch.nn.Linear(w["2.weight"].shape[0], w["4.weight"].shape[0]),
    )
    sd = {k: torch.as_tensor(w[k]) for k in w.files}
    model.load_state_dict(sd)
    model.eval()
    return model


def blindtest(weights: str, data_dir: str, out: str, threads: int, fx_dir: str = "") -> int:
    torch.set_num_threads(threads)
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from nn_surrogate import load_dataset, split_by_tag

    X, Y, tags, design = load_dataset(data_dir, None, fx_dir)
    idx = split_by_tag(tags, design)
    Xbl = torch.as_tensor(X[idx["blind"]], dtype=torch.float32)
    Ybl = torch.as_tensor(Y[idx["blind"]], dtype=torch.float32).reshape(-1, 1)
    model = load_mlp(weights)
    with torch.no_grad():
        pred = model(Xbl).reshape(-1)
        rmse = float(torch.sqrt(torch.nn.functional.mse_loss(pred, Ybl.reshape(-1))))
    rec = {
        "weights": weights,
        "n_blind": int(len(idx["blind"])),
        "blind_tags": sorted(set(tags[idx["blind"]])),
        "blind_rmse": rmse,
    }
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        "BLINDTEST %s rmse=%.6e n=%d" % (os.path.basename(weights), rmse, len(idx["blind"])),
        flush=True,
    )
    return 0


def read_fx(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        if line.startswith("#"):
            continue
        p = line.split()
        out[int(p[0])] = float(p[1])
    return out


def read_ad_grads(path: str) -> dict:
    """Parse 'd(Cd)/d(name)  AD <val>  FD <val>  ratio <val>' lines -> {name: ad_val}."""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        if "AD" not in line or "d(Cd)/d(" not in line:
            continue
        try:
            name = line.split("d(Cd)/d(")[1].split(")")[0]
            vals = line.split("AD")[1].split()
            out[name] = float(vals[0])
        except (IndexError, ValueError):
            continue
    return out


def fdgrad(
    L: float,
    steps: int,
    P: int,
    threads: int,
    eps: float,
    u_in: float,
    h: float,
    out: str,
    params: tuple = ("eps",),
    pin: str = "numa",
) -> int:
    """G-EVAL: central-difference sensitivity of the window-mean drag (first ``steps`` steps from
    rest) w.r.t. the case parameters the production FP32 path exposes (``eps``, ``u_in``), used as
    an independent code path from the FP64 AD engine.  ``h`` is relative to the base value."""
    import subprocess

    py = os.environ["PYB"]
    base = {"eps": eps, "u_in": u_in}
    per_rank = max(1, int(threads) // max(1, int(P)))
    rec = {
        "L": L,
        "steps": steps,
        "P": P,
        "eps": eps,
        "u_in": u_in,
        "h": h,
        "pin": pin,
        "threads_per_rank": per_rank,
        "params": {},
    }
    for name in params:
        if name not in base:
            continue
        entry = {"base": base[name], "h": h * max(1e-12, abs(base[name]))}
        rec["params"][name] = entry
        cds = {}
        for sign, val in (("plus", base[name] + entry["h"]), ("minus", base[name] - entry["h"])):
            vals = dict(base)
            vals[name] = val
            fxp = os.path.join(os.path.dirname(out) or ".", "fd_fx_%s_%s.txt" % (name, sign))
            cmd = [
                py,
                "-m",
                "tensorlbm.suboff_fast_cpu",
                "--L",
                str(L),
                "--P",
                str(P),
                "--pin",
                pin,
                "--init",
                "rest",
                "--steps",
                str(steps),
                "--warm",
                "0",
                "--threads",
                str(per_rank),
                "--log-every",
                "1",
                "--fx-file",
                fxp,
                "--tag",
                "fd_%s_%s" % (name, sign),
                "--eps",
                str(vals["eps"]),
                "--u-in",
                str(vals["u_in"]),
            ]
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = str(per_rank)
            env["PYTHONPATH"] = (
                os.path.abspath(os.path.join(HERE, "..", ".."))
                + "/src:"
                + os.path.abspath(os.path.join(HERE, "..", ".."))
            )
            with open(fxp + ".log", "w") as lf:
                rc = subprocess.call(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=os.path.abspath(os.path.join(HERE, "..", "..")),
                )
            if rc != 0:
                rec["params"][name] = {"error": "rollout %s rc=%d" % (sign, rc)}
                break
            fx = read_fx(fxp)
            v = [fx[k] for k in range(1, steps + 1) if k in fx]
            cds[sign] = float(sum(v) / len(v)) if v else float("nan")
        if "error" not in rec["params"].get(name, {}):
            rec["params"][name]["cd_plus"] = cds["plus"]
            rec["params"][name]["cd_minus"] = cds["minus"]
            g = (cds["plus"] - cds["minus"]) / (2.0 * entry["h"])
            rec["params"][name]["g_fd"] = g
            rec["g_fd_%s" % name] = g
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print(
        "FDGRAD %s" % json.dumps({k: v.get("g_fd") for k, v in rec["params"].items()}), flush=True
    )
    return 0


def verify(solo_dir: str, conc_dir: str, out: str, plan_path: str = "") -> int:
    """Solo-vs-concurrent correctness gates, plan-driven (per item id)."""
    rec = {"gates": {}, "quantities": {}}
    plan = json.load(open(plan_path)) if plan_path else {"items": []}
    by_type = {}
    for it in plan["items"]:
        by_type.setdefault(it["type"], []).append(it["id"])

    # G-FWD drag history (per item, gate rel diff <= 1e-6)
    worst = 0.0
    n_fx = 0
    for iid in by_type.get("fwd", []):
        fs = read_fx(os.path.join(solo_dir, "fx_%s.txt" % iid))
        fc = read_fx(os.path.join(conc_dir, "fx_%s.txt" % iid))
        common = sorted(set(fs) & set(fc))
        if not common:
            continue
        n_fx += 1
        worst = max(worst, max(abs(fc[k] - fs[k]) / max(1e-30, abs(fs[k])) for k in common))
    if n_fx:
        rec["quantities"]["fx_rel_diff_max"] = worst
        rec["quantities"]["fx_n_items"] = n_fx
        rec["gates"]["fx"] = "PASS" if worst <= 1e-6 else "FAIL"
    else:
        rec["gates"]["fx"] = "NO_DATA"

    # G-AD autograd gradient (per item, gate rel diff <= 1e-8)
    worst = 0.0
    n_ad = 0
    for iid in by_type.get("ad", []):
        gs = read_ad_grads(os.path.join(solo_dir, "item_%s.log" % iid))
        gc = read_ad_grads(os.path.join(conc_dir, "item_%s.log" % iid))
        common = sorted(set(gs) & set(gc))
        if not common:
            continue
        n_ad += 1
        worst = max(worst, max(abs(gc[k] - gs[k]) / max(1e-30, abs(gs[k])) for k in common))
    if n_ad:
        rec["quantities"]["ad_grad_rel_diff_max"] = worst
        rec["quantities"]["ad_n_items"] = n_ad
        rec["gates"]["ad_grad"] = "PASS" if worst <= 1e-8 else "FAIL"
    else:
        rec["gates"]["ad_grad"] = "NO_DATA"

    # G-NN weights (per item, gate max|delta| <= 1e-6)
    worst = 0.0
    n_w = 0
    for iid in by_type.get("nn", []):
        ws = os.path.join(solo_dir, iid, "weights_fp32.npz")
        wc = os.path.join(conc_dir, iid, "weights_fp32.npz")
        if not (os.path.exists(ws) and os.path.exists(wc)):
            continue
        a = np.load(ws)
        b = np.load(wc)
        n_w += 1
        worst = max(worst, max(float(np.max(np.abs(a[k] - b[k]))) for k in a.files))
    if n_w:
        rec["quantities"]["weight_max_delta"] = worst
        rec["quantities"]["weight_n_items"] = n_w
        rec["gates"]["weights"] = "PASS" if worst <= 1e-6 else "FAIL"
    else:
        rec["gates"]["weights"] = "NO_DATA"

    # G-EVAL fd gradient + blind rmse (informational, gate rel diff <= 1e-6)
    worst = 0.0
    n_e = 0
    for iid in by_type.get("fd", []) + by_type.get("blind", []):
        js = os.path.join(
            solo_dir, "%s_%s.json" % ("fd" if iid in by_type.get("fd", []) else "blind", iid)
        )
        jc = os.path.join(
            conc_dir, "%s_%s.json" % ("fd" if iid in by_type.get("fd", []) else "blind", iid)
        )
        if not (os.path.exists(js) and os.path.exists(jc)):
            continue
        a, b = json.load(open(js)), json.load(open(jc))
        n_e += 1
        for k in a:
            if isinstance(a[k], (int, float)) and isinstance(b.get(k), (int, float)):
                worst = max(worst, abs(b[k] - a[k]) / max(1e-30, abs(a[k])))
    if n_e:
        rec["quantities"]["eval_rel_diff_max"] = worst
        rec["quantities"]["eval_n_items"] = n_e
        rec["gates"]["eval"] = "PASS" if worst <= 1e-6 else "FAIL"
    else:
        rec["gates"]["eval"] = "NO_DATA"

    rec["all_pass"] = all(v == "PASS" for v in rec["gates"].values())
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("VERIFY %s" % json.dumps(rec["gates"]), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["blindtest", "verify", "fdgrad"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--solo", default="")
    ap.add_argument("--conc", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--fx-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=37)
    ap.add_argument("--L", type=float, default=40.0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--P", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--u-in", type=float, default=0.06)
    ap.add_argument("--param", default="eps", help="comma separated case-parameter subset (fdgrad)")
    ap.add_argument("--pin", default="numa", choices=["numa", "none"])
    ap.add_argument("--h", type=float, default=1e-2)
    a = ap.parse_args()
    if a.mode == "blindtest":
        return blindtest(a.weights, a.data_dir, a.out, a.threads, a.fx_dir)
    if a.mode == "fdgrad":
        return fdgrad(
            a.L,
            a.steps,
            a.P,
            a.threads,
            a.eps,
            a.u_in,
            a.h,
            a.out,
            tuple(x for x in a.param.split(",") if x),
            a.pin,
        )
    return verify(a.solo, a.conc, a.out, a.plan)


if __name__ == "__main__":
    raise SystemExit(main())
