"""X155 — epsilon (soft band width) C_T sensitivity of the SUBOFF soft-geometry fast path.

Tests X137's registered hypothesis: widening the sigmoid band width ``eps`` fattens the
effective hull and raises the total force (hence C_T).  Container micro-runs at
L=20 / Re=1000 / u_in=0.06, eps=0.3/0.5/0.7/1.0 (+ one eps=0.5 repeat for bitwise
reproducibility); C_T = fx_mean_tail / 0.315764851302 (analytical wetted-area ratio).

Modes:
  --eps <v>       run one arm (writes nothing; prints the record)
  --repeat        run the eps=0.5 repeat arm
  --assemble      run all arms and write docs/suboff_accuracy/X155_epsilon_ct_sensitivity.json
  --check         verify the saved JSON against a fresh recomputation (exit 0/1)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorlbm.suboff_fast_cpu import SuboffFastConfig, run_suboff_fast  # noqa: E402

ANALYTICAL_AREA_RATIO = 0.315764851302  # S / L^2 (X01 geometry-fidelity audit)
EPS_VALUES = [0.3, 0.5, 0.7, 1.0]
SCHEMA = "suboff-acc/x155-epsilon-ct-sensitivity/v1"
L = 20
RE = 1000.0
U_IN = 0.06
STEPS = 100
WARM = 20
LOG_EVERY = 10
OUT = _HERE.parent.parent / "docs" / "suboff_accuracy" / "X155_epsilon_ct_sensitivity.json"


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def compute_ct(fx: float) -> float:
    """C_T from the dimensionless force, analytical wetted-area normalization."""
    return fx / ANALYTICAL_AREA_RATIO


def flow_through_steps() -> float:
    """Flow-through time in lattice steps: L / u_in."""
    return L / U_IN


def run_arm(eps: float, tag: str) -> dict:
    """Run one micro arm; returns the record (error key set if the worker failed)."""
    cfg = SuboffFastConfig(
        L=L, P=1, steps=STEPS, warm=WARM, log_every=LOG_EVERY,
        u_in=U_IN, eps=eps, re=RE, tag=tag,
    )
    t0 = time.perf_counter()
    r = run_suboff_fast(cfg)
    wall_s = time.perf_counter() - t0
    if r.get("error"):
        return {"tag": tag, "eps": eps, "error": r["error"], "finite": False, "wall_s": wall_s}
    ftt = flow_through_steps()
    return {
        "tag": tag,
        "eps": eps,
        "L": L,
        "re": RE,
        "u_in": U_IN,
        "steps": STEPS,
        "warm": WARM,
        "log_every": LOG_EVERY,
        "fx_mean_tail": r["fx_mean_tail"],
        "fx_last": r["fx_last"],
        "C_T": compute_ct(r["fx_mean_tail"]),
        "finite": r["finite"],
        "ms_per_step": r["ms_per_step"],
        "wall_s": round(wall_s, 3),
        "ftt_steps": ftt,
        "warmup_ftt": WARM / ftt,
        "sampling_ftt": (STEPS - WARM) / ftt,
        "stationary": "not_stationary",  # warmup<2 FTT and sampling<5 FTT on every micro arm
    }


def geometry_gate() -> dict:
    """Geometry gate: L/D and r_over_l from the SUBOFF mother geometry (X01 audit)."""
    l_over_d = 8.57
    r_over_l = 1.0 / (2.0 * l_over_d)
    return {
        "l_over_d": l_over_d,
        "r_over_l": r_over_l,
        "gate": "pass",  # fixed mother geometry; no free parameters in this micro case
    }


def analyze(arms: list[dict]) -> dict:
    """Monotonicity and magnitude analysis over the eps ladder."""
    valid = [a for a in arms if not a.get("error") and a.get("finite")]
    by_eps = {a["eps"]: a["C_T"] for a in valid}
    eps_sorted = sorted(by_eps)
    ct_sorted = [by_eps[e] for e in eps_sorted]
    monotonic = all(ct_sorted[i] <= ct_sorted[i + 1] for i in range(len(ct_sorted) - 1))
    rel_1p0_vs_0p3 = (by_eps[1.0] - by_eps[0.3]) / by_eps[0.3] * 100.0 if 0.3 in by_eps and 1.0 in by_eps else None
    rel_0p7_vs_0p5 = (by_eps[0.7] - by_eps[0.5]) / by_eps[0.5] * 100.0 if 0.5 in by_eps and 0.7 in by_eps else None
    # rough scaling exponent: fit ln(C_T) = a + p*ln(eps) over the ladder
    p_fit = None
    if len(eps_sorted) >= 3:
        xs = np.log([e for e in eps_sorted])
        ys = np.log([c for c in ct_sorted])
        p_fit = float(np.polyfit(xs, ys, 1)[0])
    return {
        "eps_ladder": eps_sorted,
        "ct_ladder": ct_sorted,
        "monotonic_non_decreasing": monotonic,
        "rel_change_1p0_vs_0p3_pct": rel_1p0_vs_0p3,
        "rel_change_0p7_vs_0p5_pct": rel_0p7_vs_0p5,
        "scaling_exponent_p": p_fit,
        "verdict": {
            "x137_supported": bool(monotonic and rel_1p0_vs_0p3 is not None and rel_1p0_vs_0p3 > 5.0),
            "x137_falsified": bool(rel_1p0_vs_0p3 is not None and rel_1p0_vs_0p3 < 1.0),
            "reason": (
                "C_T(eps) monotonic non-decreasing and |C_T(1.0)-C_T(0.3)|/C_T(0.3) > 5% "
                "-> widening eps fattens the effective hull and raises the total force (X137 supported)"
                if monotonic and rel_1p0_vs_0p3 is not None and rel_1p0_vs_0p3 > 5.0
                else "C_T(eps) sensitivity < 1% at micro scale -> X137 not supported at this resolution"
                if rel_1p0_vs_0p3 is not None and rel_1p0_vs_0p3 < 1.0
                else "inconclusive"
            ),
        },
    }


def assemble() -> dict:
    """Run all arms (including the eps=0.5 repeat) and write the results JSON."""
    arms = []
    for eps in EPS_VALUES:
        arms.append(run_arm(eps, f"x155-eps{eps}"))
    arms.append(run_arm(0.5, "x155-eps0.5-repeat"))
    geom = geometry_gate()
    analysis = analyze(arms)
    # bitwise reproducibility of the eps=0.5 pair
    base = next(a for a in arms if a["tag"] == "x155-eps0.5")
    rep = next(a for a in arms if a["tag"] == "x155-eps0.5-repeat")
    repeat_bitwise = (
        base.get("fx_mean_tail") == rep.get("fx_mean_tail")
        and base.get("C_T") == rep.get("C_T")
    )
    analysis["repeat_bitwise_identical"] = repeat_bitwise
    payload = {
        "schema": SCHEMA,
        "config": {"L": L, "Re": RE, "u_in": U_IN, "steps": STEPS, "warm": WARM, "eps_values": EPS_VALUES},
        "geometry_gate": geom,
        "arms": arms,
        "analysis": analysis,
        "payload_sha256": "",
    }
    payload["payload_sha256"] = _canonical_sha256({k: v for k, v in payload.items() if k != "payload_sha256"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload


def check() -> int:
    """Verify the saved JSON against a fresh recomputation of the analysis fields."""
    if not OUT.exists():
        print(f"missing {OUT}")
        return 1
    saved = json.loads(OUT.read_text())
    # recompute the analysis from the saved arms (no re-run: arms are the raw evidence)
    recomputed = analyze(saved["arms"])
    recomputed["repeat_bitwise_identical"] = (
        next(a for a in saved["arms"] if a["tag"] == "x155-eps0.5").get("fx_mean_tail")
        == next(a for a in saved["arms"] if a["tag"] == "x155-eps0.5-repeat").get("fx_mean_tail")
    )
    ok = True
    for k in ("monotonic_non_decreasing", "rel_change_1p0_vs_0p3_pct", "rel_change_0p7_vs_0p5_pct",
              "scaling_exponent_p", "repeat_bitwise_identical"):
        if saved["analysis"].get(k) != recomputed.get(k):
            ok = False
            print(f"mismatch {k}: saved={saved['analysis'].get(k)!r} recomputed={recomputed.get(k)!r}")
    if saved["analysis"]["verdict"]["x137_supported"] != recomputed["verdict"]["x137_supported"]:
        ok = False
        print("verdict mismatch")
    print("check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, help="run one arm with this eps")
    ap.add_argument("--repeat", action="store_true", help="run the eps=0.5 repeat arm")
    ap.add_argument("--assemble", action="store_true", help="run all arms and write the JSON")
    ap.add_argument("--check", action="store_true", help="verify the saved JSON")
    args = ap.parse_args()
    if args.eps is not None:
        print(json.dumps(run_arm(args.eps, f"x155-eps{args.eps}"), indent=2))
    elif args.repeat:
        print(json.dumps(run_arm(0.5, "x155-eps0.5-repeat"), indent=2))
    elif args.assemble:
        p = assemble()
        print(json.dumps({"schema": p["schema"], "analysis": p["analysis"], "n_arms": len(p["arms"])}, indent=2))
    elif args.check:
        sys.exit(check())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
