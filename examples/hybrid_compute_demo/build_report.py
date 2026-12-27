"""Render the demo report from the evidence JSONs (zero hand copying).

The template (``report_template.md``) carries the narrative and dotted
placeholders into the evidence namespace::

    {{p2_small.phases.solo.utilisation.mean_busy}}
    {{p1.phases.solo.float64_N2048.per_domain_median_gflops|%.1f}}

Namespace keys:
    p1            p1_analysis.json          (three-precision GEMM calibration)
    p2_<scale>    p2_<scale>_metrics.json   (analyze_p2.py output)
    verify_<scale> verify_<scale>.json      (solo-vs-concurrent gates)
    a100          a100_reference.json       (cited A100 numbers)
    meta          run metadata written by this script

A placeholder whose path is missing renders as ``n/a`` and is reported at the
end, so the report can never silently carry a stale or invented number.

Usage:
  python3 build_report.py --evidence <dir> --template <md> --out <md>
"""

from __future__ import annotations

import argparse
import json
import os
import re

PLACEHOLDER = re.compile(r"\{\{([A-Za-z0-9_.\[\]]+)(?:\|([^}]+))?\}\}")


def load(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except json.JSONDecodeError:
        return None


def build_namespace(ev: str) -> dict:
    ns: dict = {"meta": {}}
    p1 = load(os.path.join(ev, "p1_analysis.json"))
    if p1 is not None:
        ns["p1"] = p1
    a100 = load(os.path.join(ev, "a100_reference.json"))
    if a100 is not None:
        ns["a100"] = a100.get("a100", a100)
    for name in sorted(os.listdir(ev)) if os.path.isdir(ev) else []:
        m = re.match(r"p2_([a-z0-9]+)_metrics\.json$", name)
        if m:
            ns["p2_" + m.group(1)] = load(os.path.join(ev, name))
        m = re.match(r"verify_([a-z0-9]+)\.json$", name)
        if m:
            ns["verify_" + m.group(1)] = load(os.path.join(ev, name))
    ns["meta"]["scales"] = sorted(k[3:] for k in ns if k.startswith("p2_"))
    led = load(os.path.join(ev, "job_ledger.json")) or {"jobs": []}
    for job in led.get("jobs", []):
        if job.get("label"):
            job = dict(job)
            span = job.get("measured_run_span_s")
            cores = job.get("cores_requested")
            if span:
                # accounting unit of this work: one node-hour = the requested 256 cores for an hour
                job["node_hours"] = round(float(span) / 3600.0, 4)
                job["core_hours"] = round(float(cores or 0) * float(span) / 3600.0, 2)
            ns["ledger_" + str(job["label"])] = job
    # derived helpers used by the template (kept here so the template stays declarative)
    a = ns.get("a100") or {}
    act = a.get("nsys_stream_activity") or {}
    vals = [v for k, v in act.items() if isinstance(v, (int, float))]
    if vals:
        mean = sum(vals) / len(vals)
        ns["a100_stream_mean"] = round(mean, 4)
        ns["a100_idle_pct"] = round(100.0 * (1.0 - mean), 1)
    # forward item size at which the compute phase is 9x the setup phase (small scale, first item)
    try:
        it = (((ns.get("p2_small") or {}).get("phases") or {}).get("solo") or {}).get("items") or {}
        f = it.get("fwd_d00_e3_u3") or {}
        if f.get("setup_s_max") and f.get("ms_per_step"):
            ns["fwd_steps_9x"] = int(round(9.0 * f["setup_s_max"] / (f["ms_per_step"] / 1000.0)))
    except (TypeError, ValueError):
        pass
    # forward throughput ratios used by the comparison table
    cal = ((ns.get("p2_full") or {}).get("calibration")) or {}
    f40, f120 = (cal.get("fwd_L40") or {}).get("mlups"), (cal.get("fwd_L120") or {}).get("mlups")
    if f40 and f120:
        ns["fwd40_to_fwd120"] = round(f120 / f40, 2)
    if f120 and (ns.get("a100") or {}).get("fwd_eager_L120_mlups"):
        ns["fwd120_vs_a100_eager"] = round(f120 / float(ns["a100"]["fwd_eager_L120_mlups"]), 2)
    if f120 and (ns.get("a100") or {}).get("fwd_gemm_fused_L120_mlups_collision_only"):
        ns["a100_fused_vs_fwd120"] = round(
            float(ns["a100"]["fwd_gemm_fused_L120_mlups_collision_only"]) / f120, 2
        )
    # capacity-weighted ceiling of the node utilisation with a perfectly packed queue:
    # each engine group can at best reach the core efficiency of its own items
    for key in list(ns):
        if not key.startswith("p2_"):
            continue
        scale = key[3:]
        for phase, ph in ((ns[key] or {}).get("phases") or {}).items():
            ice = ph.get("item_core_efficiency") or {}
            num = sum(
                v["capacity_cores"] * v["median"] for v in ice.values() if v.get("capacity_cores")
            )
            den = sum(v["capacity_cores"] for v in ice.values() if v.get("capacity_cores"))
            if den:
                ns["ceiling_%s_%s" % (scale, phase)] = round(num / den, 4)
        ph = (ns[key] or {}).get("phases") or {}
        # per-item core efficiency (cpu time over the cores of the item's group times its wall)
        for phase_name, phase in ph.items():
            caps = {
                g: v.get("capacity_cores")
                for g, v in (phase.get("item_core_efficiency") or {}).items()
            }
            for iid, item in (phase.get("items") or {}).items():
                grp = (
                    "fwd"
                    if iid.startswith("fwd_")
                    else "ad"
                    if iid.startswith("ad_")
                    else "nn"
                    if iid.startswith("nn_")
                    else "eval"
                )
                cap = caps.get(grp)
                if cap and item.get("cpu_s") and item.get("wall_s"):
                    ns["item_eff_%s_%s_%s" % (scale, phase_name, iid)] = round(
                        float(item["cpu_s"]) / (float(cap) * float(item["wall_s"])), 4
                    )
        wl = (ns[key] or {}).get("waste_ledger") or {}
        solo, conc = ph.get("solo") or {}, ph.get("conc_r1") or {}
        if solo.get("wall_s") and conc.get("wall_s"):
            ns["speedup_%s" % scale] = round(solo["wall_s"] / conc["wall_s"], 3)
        if wl.get("solo", {}).get("waste_core_s") and wl.get("conc_r1", {}).get("waste_core_s"):
            ns["waste_ratio_%s" % scale] = round(
                wl["conc_r1"]["waste_core_s"] / wl["solo"]["waste_core_s"], 3
            )
    return ns


def resolve(ns: dict, path: str):
    cur = ns
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return None, False
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None, False
        else:
            return None, False
    return cur, True


def render(template: str, ns: dict) -> tuple[str, list[str]]:
    missing: list[str] = []

    def sub(m: re.Match) -> str:
        path, fmt = m.group(1), m.group(2)
        val, ok = resolve(ns, path)
        if not ok or val is None:
            missing.append(path)
            return "n/a"
        if fmt:
            try:
                return fmt % val
            except (TypeError, ValueError):
                return str(val)
        if isinstance(val, float):
            return "%.4g" % val
        if isinstance(val, (dict, list)):
            return json.dumps(val, sort_keys=True)
        return str(val)

    return PLACEHOLDER.sub(sub, template), sorted(set(missing))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ns = build_namespace(a.evidence)
    with open(a.template, encoding="utf-8") as fh:
        template = fh.read()
    text, missing = render(template, ns)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("rendered %s (%d bytes); scales=%s" % (a.out, len(text), ns["meta"]["scales"]))
    if missing:
        print("MISSING (%d): %s" % (len(missing), ", ".join(missing)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
