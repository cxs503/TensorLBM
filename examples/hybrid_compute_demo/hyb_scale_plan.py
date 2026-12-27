"""Generate the node-filling work plan (``plan_scale_*.json``) for hyb_scale_orch.py.

The plan is a fixed list of **real** closed-loop work items, every one of which runs on a
single NUMA domain as a single process:

  fwd   SUBOFF design-point forward run, production FP32 CPU path, ``--P 1 --pin none``
        (the outer ``numactl`` binding decides the domain, the rank does not re-pin itself)
  ad    geometry gradient check, FP64, GEMM solver, AD against central differences
        (``suboff_ad_big.py adcheck``), one shape parameter FD-checked per item
  gemm  dense square GEMM block at production size (the dense linear algebra of the
        surrogate training step), work-boxed: a fixed number of multiplies, not a duration

No padding: there is no synthetic item in the list, and the GEMM class is a small,
explicitly budgeted share of the list cost (the ledger is also reported without it).

Sizes follow the direction "larger L, longer window, larger N".  The cost model below is an
*estimate* used only to size the list; the ledger uses the measured single-domain costs
(``hyb_scale_run.sh`` runs one item of every class alone on one domain before the
orchestrated rounds).

Ordering: the big items come first, the small items last, so that the queue drains through
short items and the tail skew (the last items finishing at different times) stays small.

Scales (fractions of the full list, same class proportions at every scale):
  small  25 %   medium  50 %   full  100 %   over  400 % (overload behaviour)

The total list cost is sized so that it is at least twice the work the node can consume in
the first half of the orchestrated run; the analysis therefore reports the ledger both for
the steady window (queue non-empty by construction) and for the whole run (drain tail
included).
"""

from __future__ import annotations

import argparse
import json

EPS = (0.3, 0.5, 0.7)
UIN = (0.03, 0.04, 0.06, 0.08, 0.10)
RE = (800.0, 1000.0, 1200.0, 1400.0)
AD_PARAMS = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")

# ---- cost model (estimates, seconds per item on one domain under full-node load) ----
# The numbers come from the first design round (measured, docs/hybrid_scale.md section 6):
# a forward item at L = 90 with 12 threads takes 1.37 s per step when all 16 domains are
# busy (0.36 s when one domain runs alone), the AD check at L = 60, W = 4 takes 55 s alone
# and 85 s under load, a GEMM block of 150 multiplies 37 s alone and 64 s under load.
# They are used to size the list only; the ledger uses the measured single-domain costs.
MLUPS_CORE = 1.3
GEMM_GFLOPS = 570.0


def cells(L: float) -> int:
    nx = int(round(6 * L))
    ny = int(round(2.1 * L))
    return nx * ny * ny


def fwd_cost(L: float, steps: int, warm: int, threads: int) -> float:
    mlups = MLUPS_CORE * threads
    return 25.0 + (steps + warm) * cells(L) / (mlups * 1e6)


def ad_cost(L: float, window: int, threads: int) -> float:
    base = 30.0 if window <= 1 else 50.0
    return base * (L / 50.0) ** 3 * (12.0 / threads) ** 0.5


def gemm_cost(n: int, reps: int) -> float:
    return 5.0 + reps * 2.0 * n**3 / (GEMM_GFLOPS * 1e9)


# ---- class table of the full (100 %) list -------------------------------------------
# (class name, item type, count at full scale, tail?)
# Counts are multiples of 48 = 16 domains x 3 slots for the heavy class, so that every
# slot has a heavy item in every wave at every scale (the first design round lost a
# quarter of its slot-time to a wave structure with fewer heavy items than slots).
CLASSES = (
    ("fwd_L90", "fwd", 192, False),
    ("ad_L50_W4", "ad", 16, False),
    ("gemm_N4096", "gemm", 48, False),
    ("fwd_L90s", "fwd", 48, True),
    ("ad_L50_W1", "ad", 12, True),
)

# Peak resident memory per item (GB), measured in the first design round
# (fwd L = 90: 8.5 GB, AD L = 60 W = 4: 13.3 GB, W = 1: 9.2 GB, GEMM: 0.4 GB) and scaled
# by cell count for the AD items at L = 50.  The orchestrator admits an item to a domain
# only if the memory already in flight on that domain plus this number fits the budget.
MEM_GB = {"fwd_L90": 9.0, "fwd_L90s": 9.0, "ad_L50_W4": 9.0, "ad_L50_W1": 6.0, "gemm_N4096": 0.6}

SCALES = {"small": 0.25, "medium": 0.5, "full": 1.0, "over": 4.0}


def make_item(cls: str, typ: str, idx: int, threads: int) -> dict:
    if cls in ("fwd_L90", "fwd_L90s"):
        steps, warm = (160, 20) if cls == "fwd_L90" else (40, 10)
        L = 90.0
        return {
            "id": "%s_%03d" % (cls.lower(), idx),
            "type": "fwd",
            "cls": cls,
            "params": {
                "L": L,
                "steps": steps,
                "warm": warm,
                "eps": EPS[idx % len(EPS)],
                "u_in": UIN[(idx // len(EPS)) % len(UIN)],
                "re": RE[idx % len(RE)],
                "log_every": 40,
            },
            "work": cells(L) * steps,
            "work_unit": "lattice_updates",
            "mem_gb": MEM_GB[cls],
            "est_s": round(fwd_cost(L, steps, warm, threads), 1),
        }
    if cls in ("ad_L50_W4", "ad_L50_W1"):
        L = 50.0
        window = 1 if cls.endswith("W1") else 4
        return {
            "id": "%s_%03d" % (cls.lower(), idx),
            "type": "ad",
            "cls": cls,
            "params": {
                "L": L,
                "W": window,
                "form": "packed" if idx % 2 == 0 else "split",
                "params": AD_PARAMS[idx % len(AD_PARAMS)],
                "fd_h": 1e-3,
            },
            "work": cells(L) * window * 3,
            "work_unit": "ad_lattice_steps",
            "mem_gb": MEM_GB[cls],
            "est_s": round(ad_cost(L, window, threads), 1),
        }
    if cls == "gemm_N4096":
        n, reps = 4096, 150
        return {
            "id": "gemm_%03d" % idx,
            "type": "gemm",
            "cls": cls,
            "params": {"n": n, "reps": reps, "dtype": "float32"},
            "work": reps * 2 * n**3,
            "work_unit": "flop",
            "mem_gb": MEM_GB[cls],
            "est_s": round(gemm_cost(n, reps), 1),
        }
    raise ValueError("unknown class %s" % cls)


def build_plan(scale: str, threads: int, slots: int) -> dict:
    frac = SCALES[scale]
    head, tail = [], []
    for cls, typ, n_full, is_tail in CLASSES:
        n = max(1, int(round(n_full * frac)))
        for i in range(n):
            (tail if is_tail else head).append(make_item(cls, typ, i, threads))
    items = head + tail
    for order, it in enumerate(items):
        it["order"] = order
    by_cls: dict[str, dict] = {}
    for it in items:
        c = by_cls.setdefault(it["cls"], {"n": 0, "est_s": 0.0})
        c["n"] += 1
        c["est_s"] = round(c["est_s"] + it["est_s"], 1)
    return {
        "scale": scale,
        "frac_of_full": frac,
        "mem_budget_gb": 29.0,
        "seed": 11,
        "slots_per_domain": slots,
        "threads": threads,
        "n_items": len(items),
        "est_total_s": round(sum(it["est_s"] for it in items), 1),
        "classes": by_cls,
        "cost_model": {
            "mlups_core": MLUPS_CORE,
            "gemm_gflops": GEMM_GFLOPS,
            "note": "estimates under full-node load, for sizing only; the ledger uses measured "
            "single-domain costs",
        },
        "items": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scale", required=True, choices=sorted(SCALES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=37, help="threads per item")
    ap.add_argument("--slots", type=int, default=1, help="concurrent items per NUMA domain")
    a = ap.parse_args()
    plan = build_plan(a.scale, a.threads, a.slots)
    with open(a.out, "w") as fh:
        json.dump(plan, fh, indent=1)
    print(
        "PLAN scale=%s items=%d est_total=%.0f s (%.2f domain-hours) threads=%d slots=%d"
        % (
            a.scale,
            plan["n_items"],
            plan["est_total_s"],
            plan["est_total_s"] / 3600.0,
            a.threads,
            a.slots,
        )
    )
    for cls, c in plan["classes"].items():
        print(
            "  %-12s n=%3d est=%8.1f s  (%.1f %%)"
            % (cls, c["n"], c["est_s"], 100 * c["est_s"] / plan["est_total_s"])
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
