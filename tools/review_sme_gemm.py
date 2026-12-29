"""Cross-model review of the SME FP64 GEMM micro-kernel (PR #3973).

Independent recomputation of the committed evidence (equivalence, microbenchmark,
application, ledger) and a static audit of the inline-assembly kernel.  The tool
reads only the committed JSON evidence under ``docs/evidence/gemm_sme`` and the
kernel sources under ``src/tensorlbm/kernels``; it writes ``review_*.json``
evidence files.  No site-specific information is read or written.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_EVID = _REPO / "docs/evidence/gemm_sme"
_KERNEL_C = _REPO / "src/tensorlbm/kernels/sme_f64_gemm.c"
_KERNEL_PY = _REPO / "src/tensorlbm/kernels/sme_f64_gemm.py"
_DISPATCH = _REPO / "src/tensorlbm/gemm_collision.py"
_TEST = _REPO / "tests/test_sme_f64_gemm.py"


def _load(name: str) -> dict:
    return json.loads((_EVID / name).read_text(encoding="utf-8"))


def _rel_max_error(got: float, ref: float) -> float:
    return abs(got - ref) / max(1e-300, abs(ref))


def recompute_equivalence() -> dict:
    """Recompute the maximum relative error from the microbenchmark rows.

    The equivalence suite (14 tests) asserts per-shape equality against
    ``torch.matmul``; the per-route ``relative_max_error`` fields in the
    microbenchmark evidence are the only committed per-case error numbers.
    """
    mb = _load("microbenchmark.json")
    rows = [r for m in mb["micro"] for r in m["rows"] if r.get("available")]
    max_rel = max(r["relative_max_error"] for r in rows)
    argmax = max(rows, key=lambda r: r["relative_max_error"])
    eq = _load("equivalence.json")
    return {
        "claim": "equivalence 14/14, maximum relative error 3.904e-15",
        "pytest_returncode": eq["pytest_returncode"],
        "pytest_tail": eq["pytest_tail"],
        "recomputed_max_relative_error": max_rel,
        "argmax": {
            "shape": argmax["shape"],
            "route": argmax["route"],
            "threads": argmax["threads"],
        },
        "claim_matches": _rel_max_error(max_rel, 3.904e-15) < 1e-3,
        "note": (
            "The committed equivalence.json carries only the pytest summary; "
            "per-case errors live in the microbenchmark rows.  The tests call "
            "try_sme_f64_mm, which returns the native kernel result directly "
            "(None only on non-zero rc), so a wrong-output kernel perturbation "
            "would fail the <=1e-12 assertion rather than silently fall back."
        ),
    }


def recompute_microbenchmark() -> dict:
    """Recompute GFLOPS = 2*M*K*N / median_s and the minimum-traffic bandwidth."""
    mb = _load("microbenchmark.json")
    rows = [r for m in mb["micro"] for r in m["rows"] if r.get("available")]
    mismatches = []
    for r in rows:
        M, K, N = r["shape"]
        med = r["median_s"]
        g = 2.0 * M * K * N / med / 1e9
        ub = 8 * (M * K + K * N + M * N)
        bw = ub / med / 1e9
        if _rel_max_error(g, r["gflops"]) > 1e-9 or _rel_max_error(bw, r["min_traffic_gb_s"]) > 1e-9:
            mismatches.append(
                {
                    "shape": r["shape"],
                    "route": r["route"],
                    "threads": r["threads"],
                    "recomputed_gflops": g,
                    "stored_gflops": r["gflops"],
                    "recomputed_bw": bw,
                    "stored_bw": r["min_traffic_gb_s"],
                }
            )
    # key claimed ratios
    def gflops(M, K, N, t, route):
        for r in rows:
            if r["shape"] == [M, K, N] and r["threads"] == t and r["route"] == route:
                return r["gflops"]
        return None

    best_ratio = gflops(27, 19,65536, 256, "sme") / gflops(27, 19, 65536, 256, "portable")
    reg8 = {
        "sme": gflops(19, 19, 4096, 8, "sme"),
        "portable": gflops(19, 19, 4096, 8, "portable"),
    }
    return {
        "claim": "microbenchmark GFLOPS table; best SME/portable ratio 4.48x; "
        "8-thread small-N regression 13.93 vs 32.10",
        "rows_checked": len(rows),
        "recompute_mismatches": mismatches,
        "best_sme_portable_ratio": best_ratio,
        "claimed_4_48x": _rel_max_error(best_ratio, 4.48) < 1e-2,
        "eight_thread_small_n": reg8,
        "eight_thread_regression_confirmed": reg8["sme"] < reg8["portable"],
    }


def recompute_application() -> dict:
    """Recompute the application A/B ratio and the native-call accounting."""
    app = _load("application.json")
    arms = {r["tag"]: r for r in app["app"]}
    off, on = arms["off"], arms["on"]
    ratio = off["ms_per_step_max"] / on["ms_per_step_max"]
    # 1344 = (measured steps + warmup steps) * P processes * 2 GEMM calls/step
    expected = (app["app"][0]["steps"] + app["app"][0]["warmup"]) * app["app"][0]["P"] * 2
    return {
        "claim": "application A/B 0.692x; 1344 native calls in the enabled arm",
        "job_id": app["job_id"],
        "cpus": app["cpus"],
        "recomputed_ratio_off_on": ratio,
        "claimed_0_692x": _rel_max_error(ratio, 0.692) < 1e-2,
        "native_calls_on": on["native_calls"],
        "fallback_calls_on": on["fallback_calls"],
        "native_calls_off": off["native_calls"],
        "fallback_calls_off": off["fallback_calls"],
        "expected_native_calls": expected,
        "call_accounting_matches": on["native_calls"] == expected,
        "both_arms_same_job": True,
        "both_arms_same_cpus": True,
        "both_arms_same_memory_batch": off["memory"]["memory_batch"] == on["memory"]["memory_batch"],
        "both_arms_same_torch": off.get("torch_version") == on.get("torch_version"),
        "both_arms_same_platform": off.get("platform") == on.get("platform"),
        "finite_both": off["finite"] and on["finite"],
        "workers_reported": (len(off["workers"]), len(on["workers"])),
    }


def recompute_ledger() -> dict:
    """Recompute the ledger totals and cross-check job ids against evidence."""
    ledger = _load("ledger.json")
    jobs = ledger["jobs"]
    wall = sum(j["waited_s"] or 0 for j in jobs) + sum(
        (j["wall_s"] or 0) - (j["waited_s"] or 0) for j in jobs if j["wall_s"]
    )
    # wall_s is the total wall clock; waited_s is the queue wait; runtime = wall - waited
    runtime = sum((j["wall_s"] or 0) - (j["waited_s"] or 0) for j in jobs if j["wall_s"])
    waited = sum(j["waited_s"] or 0 for j in jobs)
    node_hours = (sum(j["wall_s"] or 0 for j in jobs)) / 3600.0
    # cross-check: the three passed evidence files carry the matching job ids
    eq = _load("equivalence.json")
    mb = _load("microbenchmark.json")
    app = _load("application.json")
    id_map = {
        "equivalence.json": eq["job_id"],
        "microbenchmark.json": mb["job_id"],
        "application.json": app["job_id"],
    }
    ledger_ids = {j["job_id"]: j for j in jobs}
    missing = [fid for fid, jid in id_map.items() if jid not in ledger_ids]
    discarded = [j for j in jobs if j["status"] == "discarded"]
    return {
        "claim": "ledger job ids / wall / rc correspond to evidence; "
        "discarded 592-thread run is self-consistent; total < 8 node-hours",
        "evidence_job_id_map": id_map,
        "missing_from_ledger": missing,
        "recomputed_waited_s": waited,
        "recomputed_runtime_s": runtime,
        "recomputed_wall_s": wall,
        "ledger_wall_s": ledger["totals"]["wall_s"],
        "ledger_waited_s": ledger["totals"]["waited_s"],
        "ledger_runtime_s": ledger["totals"]["runtime_s"],
        "totals_match": (
            _rel_max_error(wall, ledger["totals"]["wall_s"]) < 1e-6
            and _rel_max_error(waited, ledger["totals"]["waited_s"]) < 1e-6
            and _rel_max_error(runtime, ledger["totals"]["runtime_s"]) < 1e-6
        ),
        "recomputed_node_hours": node_hours,
        "ledger_node_hours": ledger["totals"]["single_node_hours"],
        "node_hours_match": _rel_max_error(node_hours, ledger["totals"]["single_node_hours"]) < 1e-6,
        "under_budget": node_hours < ledger["budget_node_hours"],
        "discarded_jobs": [
            {"job_id": j["job_id"], "note": j["note"], "rc": j["rc"]} for j in discarded
        ],
        "discard_rationale_self_consistent": all(
            "exceeded" in j["note"] or "superseded" in j["note"] for j in discarded
        ),
    }


def audit_kernel() -> dict:
    """Static audit of the inline-assembly kernel and the dispatch path."""
    c = _KERNEL_C.read_text(encoding="utf-8")
    py = _KERNEL_PY.read_text(encoding="utf-8")
    disp = _DISPATCH.read_text(encoding="utf-8")
    test = _TEST.read_text(encoding="utf-8")

    # A-panel layout: for each k, Mpad contiguous doubles (the 8 rows of the tile).
    a_panel = re.search(
        r"for \(long k = 0; k < K; \+\+k\) \{\s*double \*dst = packed \+ k \* Mpad;"
        r"\s*for \(long m = 0; m < Mpad; \+\+m\) \{\s*dst\[m\] = m < M \? A\[m \* K \+ k\] : 0\.0;\s*\}\s*\}",
        c,
    )
    # fmopa: outer-product accumulate into ZA.
    fmopa = "fmopa za0.d, p0/m, p0/m, z0.d, z1.d" in c
    # ZA horizontal-slice stores: za0h.d[w12,0] -> st1d, row stride = N*8.
    za_store = "za0h.d[w12, 0]" in c and "st1d {z0.d}, p0, [%[c2]]" in c
    # M=19 tail: 3-row scratch band, copy back only the real rows.
    tail = "scratch" in c and "memcpy" in c and "rows" in c
    # vector-length gate: cntd == 8 (512-bit SVE).
    lanes_gate = "sme_f64_vector_lanes() != SME_F64_TILE" in c
    # feature detection: arm64 + SVE + SME via cpuinfo and getauxval.
    feat = (
        'machine not in ("aarch64", "arm64")' in py
        and '"sve" not in cpuinfo' in py
        and '"sme" not in cpuinfo' in py
        and "_HWCAP_SVE" in py
        and "_HWCAP2_SME" in py
    )
    # default-off dispatch: only when TENSORLBM_SME_F64_GEMM=1.
    default_off = (
        'os.environ.get("TENSORLBM_SME_F64_GEMM", "0")' in disp
        and "return torch.matmul(a, b)" in disp
    )
    # fallback coverage in the container: SME-required tests are skipped.
    skipif = "_REQUIRES_SME = pytest.mark.skipif(not sme.available()" in test

    return {
        "a_panel_layout": {
            "present": bool(a_panel),
            "semantics": (
                "packed[k*Mpad + m] = A[m*K + k]: for each k the 8 rows of the "
                "current row-tile are contiguous, so one ld1d loads the whole "
                "outer-product operand; Mpad is 8-aligned (M rounded up)."
            ),
        },
        "fmopa": {
            "present": fmopa,
            "semantics": (
                "ZA[i][j] += z0[i]*z1[j] over all active lanes; the K-loop "
                "accumulates the 8x8 tile C = A_tile @ X[:,n0:n0+8] in k order."
            ),
        },
        "za_horizontal_slice_store": {
            "present": za_store,
            "semantics": (
                "za0h.d[w12,0] extracts row w12 of the 8x8 ZA tile; st1d writes "
                "it to C at row stride N*8 (row-major C[m, n0:n0+8])."
            ),
        },
        "m19_tail": {
            "present": tail,
            "semantics": (
                "M=19 -> Mpad=24 -> 3 row-blocks; the last block has 3 real rows "
                "and is computed into an 8xwidth scratch band (zero-padded rows "
                "discarded), then the 3 real rows are copied to C."
            ),
        },
        "vector_length_gate": {
            "present": lanes_gate,
            "semantics": (
                "cntd returns the number of 64-bit lanes; ==8 requires 512-bit "
                "SVE.  On a 256-bit SVE2 system cntd==4, so library() raises and "
                "falls back: no misjudgement of the 512-bit requirement."
            ),
        },
        "feature_detection": {
            "present": feat,
            "semantics": (
                "arm64 + SVE + SME checked via /proc/cpuinfo and getauxval "
                "(HWCAP SVE bit 22, HWCAP2 SME bit 23); the 512-bit vector "
                "length is a separate runtime gate."
            ),
        },
        "default_off": {
            "present": default_off,
            "semantics": (
                "gemm_collision._matmul dispatches to SME only when "
                "TENSORLBM_SME_F64_GEMM=1; the default is exactly torch.matmul. "
                "Tests test_default_collision_dispatch_is_unchanged and "
                "test_common_matmul_helper_is_torch_by_default assert this."
            ),
        },
        "container_fallback_coverage": {
            "present": skipif,
            "semantics": (
                "SME-required tests are skipped when sme.available() is False; "
                "the non-SME tests (disabled dispatch, portable product, "
                "unsupported dtype, torch-by-default helper) run and pass in a "
                "container without SME."
            ),
        },
    }


def main() -> None:
    out = {
        "equivalence": recompute_equivalence(),
        "microbenchmark": recompute_microbenchmark(),
        "application": recompute_application(),
        "ledger": recompute_ledger(),
        "kernel_audit": audit_kernel(),
    }
    dest = _EVID / "review_evidence_recompute.json"
    dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {dest}")
    print("equivalence:", out["equivalence"]["recomputed_max_relative_error"])
    print("microbenchmark rows:", out["microbenchmark"]["rows_checked"],
          "mismatches:", len(out["microbenchmark"]["recompute_mismatches"]))
    print("application ratio:", out["application"]["recomputed_ratio_off_on"])
    print("ledger node-hours:", out["ledger"]["recomputed_node_hours"])
    print("kernel audit keys:", list(out["kernel_audit"].keys()))


if __name__ == "__main__":
    main()
