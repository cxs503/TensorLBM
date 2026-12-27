"""Self-test of the node-filling demo: invariants of the plan, the sampler means and the ledger.

Run with ``python examples/hybrid_compute_demo/hyb_scale_selftest.py`` or with pytest.  The
checks are invariants, not smoke tests:

* the heavy class of the list is a multiple of the slot count at every scale, so every slot
  has a heavy item in every wave;
* the tail classes come last and the item ids are unique;
* every item carries a memory estimate and the sum of the heaviest wave fits the budget;
* a constant busy fraction in the 1 s samples is returned unchanged by the time-weighted
  mean, and the idle / under-used split adds up to the idle part of the window;
* identical drag values across rounds give a zero reproducibility difference.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analyze_scale as A  # noqa: E402
import hyb_scale_plan as P  # noqa: E402

SLOTS = 48  # 16 domains x 3 slots


def test_plan_invariants() -> None:
    for scale, frac in P.SCALES.items():
        plan = P.build_plan(scale, 12, 3)
        items = plan["items"]
        ids = [it["id"] for it in items]
        assert len(ids) == len(set(ids)), "duplicate item id at scale %s" % scale
        assert [it["order"] for it in items] == list(range(len(items)))
        n_heavy = sum(1 for it in items if it["cls"] == "fwd_L90")
        assert n_heavy % SLOTS == 0, "heavy class %d is not a multiple of %d at %s" % (
            n_heavy,
            SLOTS,
            scale,
        )
        assert n_heavy >= SLOTS, "every slot must have a heavy item in the first wave"
        tail = [i for i, it in enumerate(items) if it["cls"] in ("fwd_L90s", "ad_L50_W1")]
        head = [i for i, it in enumerate(items) if it["cls"] not in ("fwd_L90s", "ad_L50_W1")]
        assert max(head) < min(tail), "tail classes must come last"
        for it in items:
            assert it["mem_gb"] > 0 and it["est_s"] > 0 and it["work"] > 0
        # the heaviest wave on one domain: three heavy items must fit the budget
        heavy_mem = 3 * max(it["mem_gb"] for it in items if it["cls"] == "fwd_L90")
        assert heavy_mem <= plan["mem_budget_gb"], "three heavy items do not fit the domain budget"
        assert abs(plan["frac_of_full"] - frac) < 1e-12
        assert plan["n_items"] == len(items)


def test_scales_are_fractions_of_the_full_list() -> None:
    full = P.build_plan("full", 12, 3)
    for scale in ("small", "medium"):
        plan = P.build_plan(scale, 12, 3)
        assert abs(plan["n_items"] - round(full["n_items"] * P.SCALES[scale])) <= 6


def test_sampler_means_constant_series() -> None:
    f = 0.625
    series = [
        {
            "t": float(t),
            "own": {"0": f, "1": f},
            "stat": {"0": 0.9, "1": 0.9},
            "nproc": {"0": 3, "1": 3},
        }
        for t in range(1, 61)
    ]
    sampler = {"series": series, "domains": [0, 1], "slots": 3}
    m = A.sampler_means(sampler)
    assert abs(m["own"] - f) < 1e-6
    assert abs(m["stat"] - 0.9) < 1e-6
    assert m["idle_slot_fraction"] == 0.0
    assert abs(m["underused_fraction"] - (1 - f)) < 1e-6
    assert abs(m["own"] + m["underused_fraction"] + m["idle_slot_fraction"] - 1.0) < 1e-6
    half = A.sampler_means(sampler, t_max=30.0)
    assert abs(half["own"] - f) < 1e-6


def test_sampler_means_starved_slot() -> None:
    series = [
        {"t": float(t), "own": {"0": 1.0}, "stat": {"0": 1.0}, "nproc": {"0": 0 if t > 30 else 3}}
        for t in range(1, 61)
    ]
    m = A.sampler_means({"series": series, "domains": [0], "slots": 3})
    # half of the window has no item: the slot-idle share is 0.5, nothing is under-used
    assert abs(m["idle_slot_fraction"] - 0.5) < 0.02
    assert m["underused_fraction"] == 0.0


def test_reproducibility_zero_for_identical_rounds() -> None:
    rounds = [
        {"_items": [{"id": "fwd_1", "type": "fwd", "sres": {"fx_last": 1.25e-3}}]},
        {"_items": [{"id": "fwd_1", "type": "fwd", "sres": {"fx_last": 1.25e-3}}]},
    ]
    r = A.reproducibility(rounds)
    assert r["n_items_compared"] == 1 and r["max_rel_diff_fx_last"] == 0.0
    rounds[1]["_items"][0]["sres"]["fx_last"] = 1.26e-3
    r = A.reproducibility(rounds)
    assert r["max_rel_diff_fx_last"] > 0.007


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print("%d self-tests passed" % len(tests))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
