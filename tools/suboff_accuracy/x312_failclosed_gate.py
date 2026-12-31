"""X312 — proposed fail-closed continuity gate for the SP1-D1 stability gate.

Q6-style fix proposal (new file only; the audited module
``sp1_d1_analysis.py`` is not edited here — the companion unified diff
``docs/suboff_accuracy/X312_sp1_d1_analysis_failclosed.patch`` carries the
minimal in-place change).

Defect being repaired (X310 audit of SP1-D1, findings F2/F3/F4/F10)
-------------------------------------------------------------------
The pre-registered stability-gate criterion 3 says "both criteria hold
continuously for >= 2 flow-through times".  The implemented arm gate
(``sp1_d1_analysis.analyse_run``) evaluates the two criteria on two long
windows only (the whole stitched series and its late half) plus a total-length
test ``n >= 2 * flow_through_steps``.  The signed odd/even reading of a long
window is a mean over pairs, so a burst of alternation cancels inside it, and
a linear drift of the mean enters the same signed mean and can cancel the
alternation as well.  The archived arm B0 is published as ``gate = yes``
although its own sub-windows exceed the 1e-3 threshold after step 1000 and
several of its constituent jobs trip on their own series.

Proposed rule (predeclared in prereg/X312.json)
-----------------------------------------------
* continuity: criterion 1 (dKE odd/even < 1e-3) and criterion 2 (Nyquist
  amplitude < 1e-3 of the series scale and Nyquist/next bin < 3) are evaluated
  on EVERY contiguous sub-window of widths 1000 / 250 / 100 / 20 steps across
  the whole stitched series; a single tripped window fails the arm.
* drift-robustness: criterion 1 is additionally evaluated on the window after
  removing its linear trend (mean-preserving), and the worst of the raw and
  the detrended reading decides (``odd_even_rel_worst``).  Criterion 2 already
  detrends inside ``sp1_period2.nyquist_stats``.
* per-job aggregation: a constituent job whose own series trips either
  criterion fails the arm (the arm is not a single trajectory).
* fail-closed guards: a series shorter than 2 flow-through times, a
  non-finite sample, or a non-positive series scale fails the arm.

Every threshold is imported from ``sp1_period2.GATE_*`` (predeclared); the
readings reuse ``sp1_d1_analysis.window_reading`` so the numbers are directly
comparable with the published table.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sp1_d1_analysis as A  # noqa: E402
import sp1_period2 as p2  # noqa: E402

#: predeclared sub-window widths (steps); 250/100/20 are the X310 audit widths
WIDTHS: tuple[int, ...] = (1000, 250, 100, 20)
#: a job series shorter than this is not gated on its own (too few pairs)
JOB_MIN_SAMPLES = 40
ARMS = ("B0", "A1", "B2")


def detrend_window(series: Sequence[float]) -> list[float]:
    """Remove the least-squares linear trend of one window, keeping its mean."""
    x = np.asarray([float(v) for v in series], dtype=np.float64)
    n = x.size
    if n < 2:
        return x.tolist()
    t = np.arange(n, dtype=np.float64)
    t -= t.mean()
    denom = float(np.dot(t, t))
    slope = float(np.dot(t, x - x.mean()) / denom) if denom > 0.0 else 0.0
    return (x - slope * t).tolist()


def window_verdict(series: Sequence[float], use_window_reading: bool = False) -> dict[str, Any]:
    """One window: raw + detrended criterion 1, raw criterion 2 (fail-closed).

    By default the readings are taken from the two functions that
    ``sp1_d1_analysis.window_reading`` itself calls (``sp1_period2.odd_even_stats``
    and ``sp1_period2.nyquist_stats``) with the same predeclared thresholds;
    ``use_window_reading=True`` binds the window to the audited wrapper instead
    (used by the equivalence test).
    """
    if use_window_reading:
        raw = A.window_reading(series)
        det = A.window_reading(detrend_window(series))
        oe_raw = float(raw["dke_odd_even_rel"])
        oe_det = float(det["dke_odd_even_rel"])
        ny_amp = float(raw["nyquist_amp_rel"])
        ny_next = float(raw["nyquist_to_next"])
        n_samples = int(raw["n_samples"])
        c2 = bool(raw["prereg_criterion_2_nyquist"])
    else:
        x = [float(v) for v in series]
        oe_raw = float(p2.odd_even_stats(x)["odd_even_rel"])
        oe_det = float(p2.odd_even_stats(detrend_window(x))["odd_even_rel"])
        ny = p2.nyquist_stats(x)
        ny_amp = float(ny["nyquist_amp_rel"])
        ny_next = float(ny["nyquist_to_next"])
        n_samples = len(x)
        c2 = bool(
            ny_amp < p2.GATE_NYQUIST_AMP_REL and ny_next < p2.GATE_NYQUIST_TO_NEXT
        )
    oe_worst = max(oe_raw, oe_det)
    c1 = bool(oe_worst < p2.GATE_ODD_EVEN_REL)
    return {
        "n_samples": n_samples,
        "odd_even_rel_raw": oe_raw,
        "odd_even_rel_detrended": oe_det,
        "odd_even_rel_worst": oe_worst,
        "nyquist_amp_rel": ny_amp,
        "nyquist_to_next": ny_next,
        "criterion_1": c1,
        "criterion_2": c2,
        "trip": bool(not (c1 and c2)),
        "trip_criterion_1": bool(not c1),
        "trip_criterion_2": bool(not c2),
    }


def scan_continuity(
    series: Sequence[float], widths: Sequence[int] = WIDTHS, stride: int = 1
) -> dict[str, Any]:
    """Scan every contiguous sub-window of each predeclared width."""
    x = [float(v) for v in series]
    n = len(x)
    out: dict[str, Any] = {"n_samples": n, "stride": int(stride), "widths": {}}
    for w in widths:
        w = int(w)
        if w > n:
            out["widths"][str(w)] = {
                "n_windows": 0,
                "n_trip": 0,
                "n_trip_criterion_1": 0,
                "n_trip_criterion_2": 0,
                "first_trip_window_start_step": None,
                "first_trip_step_1based": None,
                "max_odd_even_rel_raw": None,
                "max_odd_even_rel_detrended": None,
                "max_odd_even_rel_worst": None,
            }
            continue
        n_trip = n_c1 = n_c2 = 0
        first = None
        max_raw = max_det = max_worst = 0.0
        count = 0
        for s in range(0, n - w + 1, max(1, int(stride))):
            v = window_verdict(x[s : s + w])
            count += 1
            max_raw = max(max_raw, v["odd_even_rel_raw"])
            max_det = max(max_det, v["odd_even_rel_detrended"])
            max_worst = max(max_worst, v["odd_even_rel_worst"])
            if v["trip_criterion_1"]:
                n_c1 += 1
            if v["trip_criterion_2"]:
                n_c2 += 1
            if v["trip"]:
                n_trip += 1
                if first is None:
                    first = s
        out["widths"][str(w)] = {
            "n_windows": count,
            "n_trip": n_trip,
            "n_trip_criterion_1": n_c1,
            "n_trip_criterion_2": n_c2,
            "first_trip_window_start_step": first,
            "first_trip_step_1based": None if first is None else first + 1,
            "max_odd_even_rel_raw": max_raw,
            "max_odd_even_rel_detrended": max_det,
            "max_odd_even_rel_worst": max_worst,
        }
    return out


def job_trips(jobs: Sequence[dict[str, Any]], min_samples: int = JOB_MIN_SAMPLES) -> dict[str, Any]:
    """Per-job criterion trips on each job's own ke_roi series (fail-closed)."""
    rows: list[dict[str, Any]] = []
    for job in sorted(jobs, key=A._order_key):
        series = job.get("series", {}).get("ke_roi") or []
        name = job.get("name")
        if len(series) < int(min_samples):
            rows.append({"name": name, "n_samples": len(series), "gated": False, "trip": False})
            continue
        v = window_verdict(series)
        rows.append(
            {
                "name": name,
                "n_samples": len(series),
                "gated": True,
                "trip": v["trip"],
                "trip_criterion_1": v["trip_criterion_1"],
                "trip_criterion_2": v["trip_criterion_2"],
                "odd_even_rel_worst": v["odd_even_rel_worst"],
                "nyquist_amp_rel": v["nyquist_amp_rel"],
            }
        )
    tripped = [r["name"] for r in rows if r["trip"]]
    return {
        "min_samples": int(min_samples),
        "n_jobs": len(rows),
        "n_gated": sum(1 for r in rows if r["gated"]),
        "n_trip": len(tripped),
        "tripped_jobs": tripped,
        "rows": rows,
    }


def arm_verdict(
    series: Sequence[float],
    jobs: Sequence[dict[str, Any]],
    flow_through_steps: float,
    widths: Sequence[int] = WIDTHS,
) -> dict[str, Any]:
    """Proposed fail-closed arm gate: continuity AND jobs AND span AND finite."""
    x = [float(v) for v in series]
    n = len(x)
    finite = bool(all(np.isfinite(v) for v in x)) if n else False
    scale_ok = bool(finite and n > 0 and float(np.mean(np.abs(x))) > 0.0)
    span_ok = bool(flow_through_steps and n >= 2.0 * float(flow_through_steps) - 1e-9)
    if finite and scale_ok:
        # the shared reading raises on non-finite samples and divides by the
        # series scale: both degenerate cases short-circuit as a fail here
        cont = scan_continuity(x, widths=widths)
        trips = {w: cont["widths"][w]["n_trip"] for w in cont["widths"]}
        continuity_ok = bool(all(v == 0 for v in trips.values())) and bool(trips)
        jobs_rep = job_trips(jobs)
        jobs_ok = bool(jobs_rep["n_trip"] == 0)
    else:
        cont = {"n_samples": n, "skipped": "non_finite_or_zero_scale", "widths": {}}
        continuity_ok = False
        jobs_rep = {
            "min_samples": int(JOB_MIN_SAMPLES),
            "n_jobs": len(jobs),
            "n_gated": 0,
            "n_trip": 0,
            "tripped_jobs": [],
            "rows": [],
            "skipped": "non_finite_or_zero_scale",
        }
        jobs_ok = False
    gate_pass = bool(finite and scale_ok and span_ok and continuity_ok and jobs_ok)
    reasons: list[str] = []
    if not finite:
        reasons.append("non_finite_sample")
    elif not scale_ok:
        reasons.append("non_positive_scale")
    else:
        if not span_ok:
            reasons.append("span_below_two_flow_throughs")
        if not continuity_ok:
            reasons.append("continuity_trip")
        if not jobs_ok:
            reasons.append("constituent_job_trip")
    return {
        "flow_through_steps": flow_through_steps,
        "steps": n,
        "flow_throughs": (n / float(flow_through_steps)) if flow_through_steps else None,
        "finite": finite,
        "scale_ok": scale_ok,
        "span_ok": span_ok,
        "continuity": cont,
        "continuity_ok": continuity_ok,
        "jobs": jobs_rep,
        "jobs_ok": jobs_ok,
        "pass": gate_pass,
        "fail_reasons": reasons,
    }


def old_rule_verdict(series: Sequence[float], flow_through_steps: float) -> dict[str, Any]:
    """The implemented rule of ``sp1_d1_analysis`` (two long windows + length)."""
    x = [float(v) for v in series]
    n = len(x)
    full = A.window_reading(x)
    late = A.window_reading(x[n // 2 :])
    sustained = bool(flow_through_steps and n >= 2.0 * float(flow_through_steps) - 1e-9)
    prereg_pass = bool(
        full["prereg_criterion_1_odd_even"]
        and full["prereg_criterion_2_nyquist"]
        and late["prereg_criterion_1_odd_even"]
        and late["prereg_criterion_2_nyquist"]
    )
    tool_pass = bool(full["tool_gate_pass"] and late["tool_gate_pass"] and sustained)
    late_det = A.window_reading(detrend_window(x[n // 2 :]))
    return {
        "full_window_odd_even_rel": float(full["dke_odd_even_rel"]),
        "late_half_odd_even_rel": float(late["dke_odd_even_rel"]),
        "late_half_odd_even_rel_detrended": float(late_det["dke_odd_even_rel"]),
        "late_half_detrend_over_raw": (
            float(late_det["dke_odd_even_rel"]) / float(late["dke_odd_even_rel"])
            if float(late["dke_odd_even_rel"]) > 0.0
            else None
        ),
        "full_window_c1": bool(full["prereg_criterion_1_odd_even"]),
        "full_window_c2": bool(full["prereg_criterion_2_nyquist"]),
        "late_half_c1": bool(late["prereg_criterion_1_odd_even"]),
        "late_half_c2": bool(late["prereg_criterion_2_nyquist"]),
        "sustained_two_flow_throughs": sustained,
        "prereg_criteria_pass": prereg_pass,
        "tool_gate_pass": tool_pass,
        "pass": bool(prereg_pass and tool_pass),
    }


def white_noise_width20_false_positive(seeds: Sequence[int] = (1, 2, 3, 4, 5, 6)) -> dict[str, Any]:
    """False-positive probe of the shortest predeclared width on white noise.

    A quiet series (mean 1.0, white noise amplitude 1e-6, no alternation) must
    not trip criterion 1 at any width; criterion 2 on a 20-step window sees a
    10-bin spectrum, so ``nyquist_to_next`` can exceed 3 by chance.  Measured,
    not assumed.
    """
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        q = [1.0 + 1.0e-6 * float(v) for v in rng.standard_normal(4000)]
        d = scan_continuity(q, widths=(20,))["widths"]["20"]
        rows.append(
            {
                "seed": int(seed),
                "n_windows": d["n_windows"],
                "n_trip": d["n_trip"],
                "n_trip_criterion_1": d["n_trip_criterion_1"],
                "n_trip_criterion_2": d["n_trip_criterion_2"],
            }
        )
    worst = max(rows, key=lambda r: r["n_trip"])
    return {
        "width": 20,
        "n_seeds": len(rows),
        "rows": rows,
        "max_trip_fraction": worst["n_trip"] / worst["n_windows"] if worst["n_windows"] else None,
        "max_trip_seed": worst["seed"],
        "criterion_1_trips_total": sum(r["n_trip_criterion_1"] for r in rows),
        "seeds_with_any_trip": sum(1 for r in rows if r["n_trip"] > 0),
    }


def load_arm_jobs(docs: Path, arm: str) -> list[dict[str, Any]]:
    files = sorted(glob.glob(str(Path(docs) / "SP1_data" / f"D1_{arm}_j*.json")))
    return [json.load(open(f, encoding="utf-8")) for f in files]


def replay(docs: Path, widths: Sequence[int] = WIDTHS) -> dict[str, Any]:
    """Replay the archived three arms under the implemented and the proposed rule."""
    results_path = Path(docs) / "SP1_D1_results.json"
    published = json.load(open(results_path, encoding="utf-8")) if results_path.exists() else None
    arms: dict[str, Any] = {}
    for arm in ARMS:
        jobs = load_arm_jobs(docs, arm)
        if not jobs:
            arms[arm] = {"n_jobs": 0, "note": "no archived job file"}
            continue
        st = A.stitch(jobs)
        ke = st["series"]["ke_roi"]
        ft = float(jobs[-1]["configuration"]["flow_through_steps"])
        old = old_rule_verdict(ke, ft)
        new = arm_verdict(ke, jobs, ft, widths=widths)
        pub = None
        if published and arm in published.get("arms", {}):
            g = published["arms"][arm]["gate"]
            pub = {
                "pass": bool(g["pass"]),
                "full_window_odd_even_rel": float(g["full_window"]["dke_odd_even_rel"]),
                "late_half_odd_even_rel": float(g["late_half"]["dke_odd_even_rel"]),
                "sustained_two_flow_throughs": bool(g["sustained_two_flow_throughs"]),
            }
        arms[arm] = {
            "n_jobs": len(jobs),
            "stitched_steps": st["steps"],
            "flow_through_steps": ft,
            "published": pub,
            "implemented_rule": old,
            "implemented_rule_reproduces_published": (
                None if pub is None else bool(pub["pass"] == old["pass"])
            ),
            "proposed_gate": new,
            "gate_flag_flip": (
                None if pub is None else bool(pub["pass"] != new["pass"])
            ),
        }
    lane_decision = {
        "implemented": None if published is None else published.get("decision", {}).get("verdict"),
        "proposed": None,
        "unchanged": None,
    }
    if all("proposed_gate" in arms[a] for a in ARMS):
        a1_pass = bool(arms["A1"]["proposed_gate"]["pass"])
        lane_decision["proposed"] = "GATE_PASS" if a1_pass else "FAIL"
        lane_decision["unchanged"] = bool(lane_decision["proposed"] == lane_decision["implemented"])
    return {
        "schema": "suboff-accuracy/x312-failclosed-gate/v1",
        "lane": "X312",
        "widths": [int(w) for w in widths],
        "gate_constants": A.gate_constants(),
        "arms": arms,
        "lane_decision": lane_decision,
        "white_noise_width20": white_noise_width20_false_positive(),
    }


def render_markdown(rep: dict[str, Any], verify: dict[str, Any] | None = None) -> str:
    lines = [
        "# X312 — proposed fail-closed continuity gate for the SP1-D1 stability gate (Q6 fix proposal)",
        "",
        "Replay of the archived SP1-D1 three-arm series (`docs/suboff_accuracy/SP1_data/`) under the",
        "implemented two-long-window rule and under the proposed per-sub-window continuity rule.",
        "All numbers below are written programmatically from `X312_failclosed_gate.json`.",
        "",
        "Thresholds (predeclared, `sp1_period2.GATE_*`): odd/even < "
        f"{rep['gate_constants']['GATE_ODD_EVEN_REL']}, Nyquist amp rel < "
        f"{rep['gate_constants']['GATE_NYQUIST_AMP_REL']}, Nyquist/next bin < "
        f"{rep['gate_constants']['GATE_NYQUIST_TO_NEXT']}. Sub-window widths: {rep['widths']} steps.",
        "",
        "| arm | jobs | steps | implemented pass | published pass | proposed pass | flip |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        a = rep["arms"].get(arm, {})
        if "proposed_gate" not in a:
            lines.append(f"| {arm} | {a.get('n_jobs')} | — | — | — | — | — |")
            continue
        lines.append(
            "| {arm} | {nj} | {st} | {old} | {pub} | {new} | {flip} |".format(
                arm=arm,
                nj=a["n_jobs"],
                st=a["stitched_steps"],
                old=a["implemented_rule"]["pass"],
                pub=None if a["published"] is None else a["published"]["pass"],
                new=a["proposed_gate"]["pass"],
                flip=a["gate_flag_flip"],
            )
        )
    lines += ["", "## Continuity trips (proposed rule)", ""]
    lines.append("| arm | width | windows | trips | c1 trips | c2 trips | first trip step | max odd/even worst |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = rep["arms"].get(arm, {})
        if "proposed_gate" not in a:
            continue
        for w, d in a["proposed_gate"]["continuity"]["widths"].items():
            lines.append(
                f"| {arm} | {w} | {d['n_windows']} | {d['n_trip']} | {d['n_trip_criterion_1']} | "
                f"{d['n_trip_criterion_2']} | {d['first_trip_step_1based']} | "
                f"{d['max_odd_even_rel_worst']} |"
            )
    lines += ["", "## Drift-robustness of criterion 1 (late half)", ""]
    lines.append("| arm | raw odd/even | detrended odd/even | detrended / raw |")
    lines.append("|---|---|---|---|")
    for arm in ARMS:
        a = rep["arms"].get(arm, {})
        if "implemented_rule" not in a:
            continue
        o = a["implemented_rule"]
        lines.append(
            f"| {arm} | {o['late_half_odd_even_rel']} | {o['late_half_odd_even_rel_detrended']} | "
            f"{o['late_half_detrend_over_raw']} |"
        )
    lines += ["", "## Per-job criterion trips (constituent trajectories)", ""]
    for arm in ARMS:
        a = rep["arms"].get(arm, {})
        if "proposed_gate" not in a:
            continue
        j = a["proposed_gate"]["jobs"]
        lines.append(
            f"- {arm}: {j['n_trip']} of {j['n_jobs']} jobs trip on their own series "
            f"({j['n_gated']} gated, >= {j['min_samples']} samples): {', '.join(j['tripped_jobs']) or '—'}"
        )
    w = rep.get("white_noise_width20", {})
    lines += [
        "",
        "## Lane decision",
        "",
        f"- implemented verdict: {rep['lane_decision']['implemented']}",
        f"- proposed verdict: {rep['lane_decision']['proposed']}",
        f"- unchanged: {rep['lane_decision']['unchanged']}",
        "",
        "## Limitation of the shortest predeclared width (measured, not tuned)",
        "",
        f"On quiet white-noise series (mean 1.0, amplitude 1e-6, no alternation) the 20-step window trips",
        f"criterion 2 in {w.get('seeds_with_any_trip')} of {w.get('n_seeds')} seeds "
        f"(max {w.get('max_trip_fraction')} of windows, seed {w.get('max_trip_seed')}); "
        f"criterion-1 trips over all seeds: {w.get('criterion_1_trips_total')}.",
        "The 20-step spectrum has 10 bins, so `nyquist_to_next >= 3` is reached by chance. The rule is",
        "fail-closed, so this is a false-positive cost only; the widths 1000/250/100 trip on the archived",
        "control arm by themselves. Recommendation for the coordinator: keep the shortest width out of the",
        "arm-level AND, or raise its minimum sample count before the confirmation run.",
        "",
        "",
        "## Companion patch (applied to a throwaway copy, working tree untouched)",
    ]
    if verify:
        lines += [
            "",
            f"- patch: `{verify.get('patch')}` sha256 `{verify.get('patch_sha256')}`",
            f"- applies: {verify.get('applies')} (touched: {', '.join(verify.get('touched') or []) or '—'})",
            f"- existing test file `{verify.get('existing_test_file')}` on the patched copy: "
            f"rc={verify.get('existing_tests', {}).get('rc')}, {verify.get('existing_tests', {}).get('summary')}",
            f"- patched `analyse_run` on the archived B0 arm: gate pass "
            f"{verify.get('patched_B0', {}).get('patched_gate_pass')} (published "
            f"{verify.get('published_B0', {}).get('gate_pass')}), flip {verify.get('gate_flag_flip')}, "
            f"published readings unchanged: {verify.get('readings_unchanged')}",
            f"- patched continuity trips: {verify.get('patched_B0', {}).get('continuity_widths')}; "
            f"constituent job trips {verify.get('patched_B0', {}).get('constituent_job_trips')} of "
            f"{verify.get('patched_B0', {}).get('constituent_jobs')}",
        ]
    else:
        lines.append("")
        lines.append("Not verified in this run (no verification JSON supplied).")
    lines += [
        "",
        "**Deviation statement (no verification claim):** the proposed gate is a defect repair for the",
        "continuity clause of the pre-registered criterion 3; it flips the published control-arm flag",
        "and leaves the lane decision unchanged. Engineering acceptance of any configuration still",
        "requires an independent verification run (待独立复核).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="X312 fail-closed continuity gate replay")
    ap.add_argument("--docs", default=str(HERE.parent.parent / "docs" / "suboff_accuracy"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--verify", default=None, help="patch verification JSON to embed")
    args = ap.parse_args(argv)
    docs = Path(args.docs)
    rep = replay(docs)
    verify = json.load(open(args.verify, encoding="utf-8")) if args.verify else None
    text = json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text[:3000])
    if args.md:
        Path(args.md).write_text(render_markdown(rep, verify), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI helper
    raise SystemExit(main())
