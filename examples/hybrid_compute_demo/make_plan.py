"""Generate the P2 work plan (plan.json) for orchestrator.py.

The plan is a fixed list of real closed-loop work items.  Sizes come from a
preset (``--kind``) and every knob can be overridden on the command line, so a
run can be scaled up until every engine group has useful work for the whole
window.  The demo never pads with synthetic work: a group that runs out of
items idles, and that idle time is what the waste ledger measures.

Item types
  fwd    design-point forward run (production FP32 path, P processes).
         ``dump`` items also save the final field; nn_data_prep.py turns it
         into the surrogate feature vector.
  ad     geometry gradient check (FP64 AD vs central difference)
  nn     surrogate training batch (fp32, then optionally bf16 continued)
  fd     central-difference sensitivity of the production FP32 path
  blind  surrogate blind test

Group allocation (``--alloc a,b,c,d``): fwd / ad / nn / eval domains, with
``--threads`` threads per domain (the fwd group runs one rank per domain, so
its ``threads`` is per rank).

Scales
  smoke   4 domains (1 per group), tiny -- pipeline check only
  small   the queue drains early: groups that run out of work idle
  medium  more items per group
  full    every group has work for the whole window
"""

from __future__ import annotations

import argparse
import json

EPS = (0.3, 0.5, 0.7)
UIN = (0.03, 0.04, 0.06, 0.08, 0.10)
AD_PARAMS = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")

PRESETS = {
    "smoke": {
        "alloc": (1, 1, 1, 1),
        "threads": 8,
        "pin": "none",
        "fwd_items": 3,
        "fwd_l": 40.0,
        "fwd_steps": 40,
        "big_items": 0,
        "big_l": (60.0,),
        "big_steps": 40,
        "ad_items": 1,
        "ad_l": (40.0,),
        "ad_window": 2,
        "nn_items": 1,
        "nn_epochs": 2,
        "fd_items": 1,
        "fd_steps": 2,
        "refill_batches": 0,
        "refill_n": 0,
        "refill_steps": 40,
    },
    "small": {
        "alloc": (8, 4, 2, 2),
        "threads": 37,
        "pin": "numa",
        "fwd_items": 6,
        "fwd_l": 40.0,
        "fwd_steps": 300,
        "big_items": 0,
        "big_l": (60.0,),
        "big_steps": 300,
        "ad_items": 2,
        "ad_l": (40.0,),
        "ad_window": 4,
        "nn_items": 1,
        "nn_epochs": 20,
        "fd_items": 1,
        "fd_steps": 4,
        "refill_batches": 0,
        "refill_n": 0,
        "refill_steps": 300,
    },
    "medium": {
        "alloc": (8, 4, 2, 2),
        "threads": 37,
        "pin": "numa",
        "fwd_items": 12,
        "fwd_l": 40.0,
        "fwd_steps": 500,
        "big_items": 2,
        "big_l": (60.0,),
        "big_steps": 300,
        "ad_items": 4,
        "ad_l": (40.0, 60.0),
        "ad_window": 4,
        "nn_items": 2,
        "nn_epochs": 60,
        "fd_items": 2,
        "fd_steps": 4,
        "refill_batches": 0,
        "refill_n": 0,
        "refill_steps": 500,
    },
    "full": {
        "alloc": (8, 4, 2, 2),
        "threads": 37,
        "pin": "numa",
        "fwd_items": 15,
        "extra_fwd_items": 24,
        "fwd_l": 40.0,
        "fwd_steps": 500,
        "big_items": 2,
        "big_l": (60.0,),
        "big_steps": 300,
        "ad_items": 8,
        "ad_l": (40.0, 60.0),
        "ad_window": 4,
        "nn_items": 2,
        "nn_epochs": 120,
        "fd_items": 4,
        "fd_steps": 4,
        "refill_batches": 0,
        "refill_n": 0,
        "refill_steps": 500,
    },
}


def build_plan(cfg: dict) -> dict:
    a_fwd, a_ad, a_nn, a_eval = cfg["alloc"]
    tpd = int(cfg["threads"])
    pin = cfg.get("pin", "numa")
    dom = list(cfg.get("domains") or range(a_fwd + a_ad + a_nn + a_eval))
    if len(dom) < a_fwd + a_ad + a_nn + a_eval:
        raise SystemExit(
            "--domains lists %d ids, the allocation needs %d"
            % (len(dom), a_fwd + a_ad + a_nn + a_eval)
        )

    # ---- fwd: dumped design points (surrogate data) -----------------------
    fwd_dump = []
    for i in range(int(cfg["fwd_items"])):
        e = EPS[i % len(EPS)]
        u = UIN[(i // len(EPS)) % len(UIN)]
        tag = "d%02d_e%d_u%d" % (i, int(e * 10), int(u * 100))
        fwd_dump.append(
            {
                "id": "fwd_%s" % tag,
                "group": "fwd",
                "type": "fwd",
                "params": {
                    "L": float(cfg["fwd_l"]),
                    "steps": int(cfg["fwd_steps"]),
                    "eps": e,
                    "u_in": u,
                    "re": 1000.0,
                    "dump": True,
                    "dump_down": 8,
                    "pin": pin,
                },
                "deps": [],
            }
        )

    # ---- fwd: extra design points without surrogate data -------------------
    fwd_extra = []
    for i in range(int(cfg.get("extra_fwd_items", 0))):
        e = EPS[(i + 1) % len(EPS)]
        u = UIN[(i // len(EPS) + 2) % len(UIN)]
        fwd_extra.append(
            {
                "id": "fwd_x%02d_e%d_u%d" % (i, int(e * 10), int(u * 100)),
                "group": "fwd",
                "type": "fwd",
                "params": {
                    "L": float(cfg["fwd_l"]),
                    "steps": int(cfg["fwd_steps"]),
                    "eps": e,
                    "u_in": u,
                    "re": 1000.0 + 100.0 * (i % 5),
                    "dump": False,
                    "pin": pin,
                },
                "deps": [],
            }
        )

    # ---- fwd: larger design points (no surrogate data) --------------------
    fwd_big = []
    big_l = cfg["big_l"]
    for i in range(int(cfg["big_items"])):
        L = float(big_l[i % len(big_l)])
        e = EPS[i % len(EPS)]
        u = UIN[(i + 1) % len(UIN)]
        fwd_big.append(
            {
                "id": "fwd_L%d_%d" % (int(L), i),
                "group": "fwd",
                "type": "fwd",
                "params": {
                    "L": L,
                    "steps": int(cfg["big_steps"]),
                    "eps": e,
                    "u_in": u,
                    "re": 1000.0,
                    "dump": False,
                    "pin": pin,
                },
                "deps": [],
            }
        )

    # ---- ad: FP64 gradient checks ----------------------------------------
    ad = []
    ad_l = cfg["ad_l"]
    for i in range(int(cfg["ad_items"])):
        L = float(ad_l[i % len(ad_l)])
        form = "packed" if i % 2 == 0 else "split"
        par = AD_PARAMS[i % len(AD_PARAMS)]
        ad.append(
            {
                "id": "ad_%02d_L%d_%s" % (i, int(L), form),
                "group": "ad",
                "type": "ad",
                "params": {
                    "L": L,
                    "W": int(cfg["ad_window"]),
                    "form": form,
                    "params": par,
                    "fd_h": 1e-3,
                },
                "deps": [],
            }
        )

    # ---- nn: surrogate training ------------------------------------------
    dumped_ids = [it["id"] for it in fwd_dump]
    nn = [
        {
            "id": "nn_1",
            "group": "nn",
            "type": "nn",
            "params": {"epochs": int(cfg["nn_epochs"]), "dtype": "fp32", "seed": 7},
            "deps": list(dumped_ids),
        }
    ]
    if int(cfg["nn_items"]) > 1:
        nn.append(
            {
                "id": "nn_2",
                "group": "nn",
                "type": "nn",
                "params": {
                    "epochs": int(cfg["nn_epochs"]),
                    "dtype": "bf16",
                    "seed": 7,
                    "init_weights": "nn_1/weights_fp32.npz",
                },
                "deps": ["nn_1"] + dumped_ids,
            }
        )

    # ---- eval: FD sensitivities + blind tests -----------------------------
    fd = []
    for i in range(int(cfg["fd_items"])):
        e = EPS[i % len(EPS)]
        u = UIN[(i + 2) % len(UIN)]
        fd.append(
            {
                "id": "fd_%02d" % i,
                "group": "eval",
                "type": "fd",
                "params": {
                    "L": float(cfg["fwd_l"]),
                    "steps": int(cfg["fd_steps"]),
                    "P": max(1, a_eval),
                    "eps": e,
                    "u_in": u,
                    "param": "eps" if i % 2 == 0 else "eps,u_in",
                    "h": 1e-2,
                    "pin": pin,
                },
                "deps": [],
            }
        )
    blind = []
    for it in nn:
        dtype = it["params"]["dtype"]
        blind.append(
            {
                "id": "blind_%s" % it["id"],
                "group": "eval",
                "type": "blind",
                "params": {"weights": "%s/weights_%s.npz" % (it["id"], dtype)},
                "deps": [it["id"]],
            }
        )

    refill = []
    for b in range(int(cfg["refill_batches"])):
        refill.append(
            {
                "n": int(cfg["refill_n"]),
                "L": float(cfg["fwd_l"]),
                "steps": int(cfg["refill_steps"]),
                "dump": False,
                "re": 800.0 if b % 2 == 0 else 1200.0,
            }
        )

    return {
        "seed": 11,
        "refill_threshold": 2,
        "refill_batches": refill,
        "serial_order": ["fwd", "ad", "nn", "eval"],
        "groups": {
            "fwd": {"domains": dom[0:a_fwd], "threads": tpd},
            "ad": {"domains": dom[a_fwd : a_fwd + a_ad], "threads": tpd * a_ad},
            "nn": {"domains": dom[a_fwd + a_ad : a_fwd + a_ad + a_nn], "threads": tpd * a_nn},
            "eval": {
                "domains": dom[a_fwd + a_ad + a_nn : a_fwd + a_ad + a_nn + a_eval],
                "threads": tpd * a_eval,
            },
        },
        "items": fwd_dump + fwd_extra + fwd_big + ad + nn + fd + blind,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", required=True, choices=sorted(PRESETS))
    ap.add_argument("--out", required=True)
    for key, typ in (
        ("fwd_items", int),
        ("extra_fwd_items", int),
        ("fwd_steps", int),
        ("big_items", int),
        ("ad_items", int),
        ("ad_window", int),
        ("nn_items", int),
        ("nn_epochs", int),
        ("fd_items", int),
        ("fd_steps", int),
        ("refill_batches", int),
        ("refill_n", int),
        ("refill_steps", int),
        ("threads", int),
    ):
        ap.add_argument("--" + key.replace("_", "-"), type=typ, default=None)
    ap.add_argument("--fwd-l", type=float, default=None)
    ap.add_argument("--alloc", default=None, help="a,b,c,d domains for fwd,ad,nn,eval")
    ap.add_argument(
        "--domains",
        default=None,
        help="comma separated NUMA domain ids the allocation is laid out on",
    )
    ap.add_argument("--pin", default=None, choices=["numa", "none"])
    a = ap.parse_args()

    cfg = dict(PRESETS[a.kind])
    for key in (
        "fwd_items",
        "extra_fwd_items",
        "fwd_steps",
        "big_items",
        "ad_items",
        "ad_window",
        "nn_items",
        "nn_epochs",
        "fd_items",
        "fd_steps",
        "refill_batches",
        "refill_n",
        "refill_steps",
        "threads",
        "fwd_l",
        "pin",
    ):
        v = getattr(a, key)
        if v is not None:
            cfg[key] = v
    if a.alloc:
        cfg["alloc"] = tuple(int(x) for x in a.alloc.split(","))
        if len(cfg["alloc"]) != 4:
            raise SystemExit("--alloc needs four comma separated domain counts")
    if a.domains:
        cfg["domains"] = [int(x) for x in a.domains.split(",") if x != ""]

    plan = build_plan(cfg)
    with open(a.out, "w") as fh:
        json.dump(plan, fh, indent=1)
    n_by = {}
    for it in plan["items"]:
        n_by[it["type"]] = n_by.get(it["type"], 0) + 1
    print(
        "plan %s: %d items %s refill_batches=%d"
        % (
            a.kind,
            len(plan["items"]),
            json.dumps(n_by, sort_keys=True),
            len(plan["refill_batches"]),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
