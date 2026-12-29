#!/usr/bin/env python3
"""Closure and CPU-accounting audit of the hybrid compute demo three-column ledger.

The hybrid compute demo reports a three-column ledger (utilisation / effective
efficiency / waste) for node-filling runs.  This tool re-derives every ledger
quantity of every orchestrated round from the primitives stored in the in-repo
metrics files and checks four things that no test covered so far:

1. reproduction -- the stored per-round values are reproduced from the stored
   primitives within the rounding of those primitives (allocated, idle,
   interference, baseline slack, waste, utilisation, effective efficiency,
   speed-up, waste percent, single-domain cost of the list);
2. closure -- the three stored waste components (idle, interference, baseline
   slack) are compared with the stored waste column.  The identity that closes is

       waste = idle + interference - baseline_slack = idle + (busy - T_serial)

   whereas the sum of the three stored components is

       idle + interference + baseline_slack = waste + 2 * baseline_slack ;

3. definition drift -- the two reports define the waste column differently
   (``docs/hybrid_scale.md``: "waste = idle + interference";
   ``docs/hybrid_scale_fastbatch.md``: "waste = allocated - useful work,
   decomposed into idle, interference and baseline slack"), so the audit
   quantifies, per round and per scale, the gap between each documented
   definition and the stored column, in percent of the allocated domain-seconds;
4. CPU accounting -- the CPU total behind the busy column (rusage of the item
   processes) is compared with two independent paths in the same evidence: the
   per-class CPU table (item count times per-class mean CPU) and the 1 s
   ``/proc`` sampler total (CPU seconds of the item process groups).

It also evaluates the utilisation target declared in the benchmark case file
against every round and re-checks the numbers printed in the report tables
against the evidence, so no number in the output is hand-copied.

Usage::

    python3 tools/theme_siteadapt_1229_1625_84_ledger_closure_audit.py \
        --repo-root . \
        --out docs/evidence/theme_siteadapt_1229_1625_84/ledger_closure_audit.json

Exit status: 0 when every reproduction check and the closing identity hold,
1 otherwise; with ``--strict`` the run also fails when the stored components of
any round do not sum to the stored waste column (the gate that would have
caught the defect this audit reports).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from decimal import Decimal
from typing import Any

SCHEMA = "tensorlbm-hyb-ledger-closure-audit/1"

EVIDENCE_GLOBS = (
    "docs/evidence/hyb_scale1/*_metrics.json",
    "docs/evidence/hyb_scale_fastbatch/*_metrics.json",
)
CASE_FILES = {
    "hyb_scale1": "benchmarks/hyb_scale1/benchmark_case.json",
    "fastbatch": "benchmarks/hyb_scale_fastbatch_history/benchmark_case.json",
}
DOC_FILES = {
    "hyb_scale1": "docs/hybrid_scale.md",
    "fastbatch": "docs/hybrid_scale_fastbatch.md",
}

# header text (lower case) -> evidence field
HEADER_FIELDS = {
    "utilisation": "utilisation",
    "utilisation (whole run)": "utilisation",
    "utilisation, whole run": "utilisation",
    "utilisation (steady)": "utilisation_steady_first_half",
    "utilisation (steady window)": "utilisation_steady_first_half",
    "utilisation, steady window": "utilisation_steady_first_half",
    "utilisation, steady window (first half)": "utilisation_steady_first_half",
    "effective efficiency": "effective_efficiency",
    "waste pct of allocated": "waste_pct_of_allocated",
    "waste, % of allocated": "waste_pct_of_allocated",
    "wall s": "wall_s",
    "wall s per round": "wall_s",
    "wall s (one round)": "wall_s",
    "speed-up vs 1 domain": "speedup_vs_single_domain",
    "idle-slot frac": "idle_slot_fraction",
    "idle-slot fraction": "idle_slot_fraction",
    "under-used frac": "underused_fraction",
    "items": "n_items",
}

SCALE_NAMES = ("small", "medium", "full", "over")
EPS = 1e-9


# --------------------------------------------------------------------------
# rounding helpers
# --------------------------------------------------------------------------
def decimals(value: Any) -> int:
    """Number of decimals of a stored number (from its shortest repr)."""
    if value is None or isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return 0
    try:
        exponent = Decimal(repr(float(value))).as_tuple().exponent
    except Exception:  # pragma: no cover - defensive
        return 6
    if not isinstance(exponent, int):
        return 6
    return max(0, -exponent)


def half_unit(value: Any) -> float:
    """Half of the last decimal of a stored number (its rounding bound)."""
    return 0.5 * 10.0 ** (-decimals(value))


def rnd(value: float | None, n: int = 4) -> float | None:
    return None if value is None else round(float(value), n)


def within(dev: float, tol: float) -> bool:
    """Comparison with a relative slack so a boundary case is not a failure."""
    return dev <= tol * (1.0 + EPS) + 1e-12


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# per-round re-derivation
# --------------------------------------------------------------------------
def recompute_round(rec: dict, solo_classes: dict, cores: int, n_domains: int,
                    slots: int) -> dict:
    """Re-derive every ledger quantity of one orchestrated round.

    Inputs are the stored primitives only: ``wall_s``, ``allocated_domain_s``,
    ``busy_domain_s``, ``t_serial_list_s``, the per-class item counts and CPU /
    wall means, and the single-domain baseline (``solo.classes``).  Each
    recomputed value carries a tolerance equal to the rounding bound of its
    inputs plus the rounding of the stored value it is compared with, so a
    stored value is "reproduced" when it lies inside the rounding envelope of
    the primitives it was derived from.
    """
    wall = float(rec["wall_s"])
    alloc = float(rec["allocated_domain_s"])
    busy = float(rec["busy_domain_s"])
    t_serial = float(rec["t_serial_list_s"])
    per_class = rec.get("per_class") or {}

    cpu_solo = 0.0
    cpu_solo_tol = 0.0
    t_serial_re = 0.0
    t_serial_tol = 0.0
    missing: list[str] = []
    for cls, pc in sorted(per_class.items()):
        n = float(pc.get("n") or 0.0)
        solo = solo_classes.get(cls)
        if not solo or solo.get("cpu_mean_s") is None or solo.get("wall_mean_s") is None:
            missing.append(cls)
            continue
        cpu_solo += n * float(solo["cpu_mean_s"])
        cpu_solo_tol += n * half_unit(solo["cpu_mean_s"])
        t_serial_re += (n / float(slots)) * float(solo["wall_mean_s"])
        t_serial_tol += (n / float(slots)) * half_unit(solo["wall_mean_s"])

    cpu_conc = 0.0
    cpu_conc_tol = 0.0
    for cls, pc in sorted(per_class.items()):
        n = float(pc.get("n") or 0.0)
        mean_cpu = pc.get("cpu_mean_s")
        if mean_cpu is None:
            continue
        cpu_conc += n * float(mean_cpu)
        cpu_conc_tol += n * half_unit(mean_cpu)

    busy_from_classes = cpu_conc / float(cores)
    alloc_from_wall = float(n_domains) * wall

    idle = alloc - busy
    interference = busy - cpu_solo / float(cores)
    slack = t_serial - cpu_solo / float(cores)
    waste = alloc - t_serial
    utilisation = busy / alloc if alloc else None
    speedup = t_serial / wall if wall else None
    eff = speedup / float(n_domains) if speedup is not None else None
    waste_pct = 100.0 * waste / alloc if alloc else None

    tol = {
        "wall_s": 0.0,
        "allocated_domain_s": half_unit(rec["allocated_domain_s"])
        + float(n_domains) * half_unit(rec["wall_s"]),
        "idle": half_unit(rec["allocated_domain_s"]) + half_unit(rec["busy_domain_s"]),
        "interference": half_unit(rec["busy_domain_s"]) + cpu_solo_tol / float(cores),
        "baseline_slack": half_unit(rec["t_serial_list_s"]) + cpu_solo_tol / float(cores),
        "t_serial_list_s": half_unit(rec["t_serial_list_s"]) + t_serial_tol,
        "waste_domain_s": half_unit(rec["allocated_domain_s"])
        + half_unit(rec["t_serial_list_s"]),
    }
    if alloc:
        tol["utilisation"] = (
            half_unit(rec["busy_domain_s"]) / alloc
            + busy * half_unit(rec["allocated_domain_s"]) / alloc ** 2
        )
        tol["waste_pct_of_allocated"] = 100.0 * (
            tol["waste_domain_s"] / alloc
            + abs(waste) * half_unit(rec["allocated_domain_s"]) / alloc ** 2
        )
    if wall:
        tol["speedup_vs_single_domain"] = (
            half_unit(rec["t_serial_list_s"]) / wall
            + t_serial * half_unit(rec["wall_s"]) / wall ** 2
        )
        tol["effective_efficiency"] = (
            half_unit(rec["t_serial_list_s"]) / wall
            + t_serial * half_unit(rec["wall_s"]) / wall ** 2
        ) / float(n_domains)

    return {
        "cpu_solo_s": cpu_solo,
        "cpu_from_class_table_s": cpu_conc,
        "cpu_from_class_table_tol_s": cpu_conc_tol,
        "busy_from_classes_domain_s": busy_from_classes,
        "allocated_from_wall_domain_s": alloc_from_wall,
        "classes_without_baseline": missing,
        "idle": idle,
        "interference": interference,
        "baseline_slack": slack,
        "waste": waste,
        "utilisation": utilisation,
        "effective_efficiency": eff,
        "speedup_vs_single_domain": speedup,
        "waste_pct_of_allocated": waste_pct,
        "t_serial_recomputed_s": t_serial_re,
        "tolerance": tol,
    }


def closure_from_values(idle: float, interference: float, slack: float,
                        waste: float, alloc: float) -> dict:
    """Compare the three components with the waste column."""
    closing = idle + interference - slack
    components_sum = idle + interference + slack
    out = {
        "waste_domain_s": waste,
        "closing_identity_domain_s": closing,
        "closure_residual_domain_s": waste - closing,
        "components_sum_domain_s": components_sum,
        "components_sum_minus_waste_domain_s": components_sum - waste,
        "two_baseline_slack_domain_s": 2.0 * slack,
        "components_sum_minus_two_slack_abs_dev_domain_s": abs(
            (components_sum - waste) - 2.0 * slack
        ),
        "documented_idle_plus_interference_domain_s": idle + interference,
        "documented_idle_plus_interference_minus_waste_domain_s": idle + interference - waste,
        "two_term_decomposition_domain_s": {
            "idle": idle,
            "concurrency_excess": interference - slack,
        },
    }
    if alloc:
        out["pct_of_allocated"] = {
            "waste_column": 100.0 * waste / alloc,
            "closing_identity": 100.0 * closing / alloc,
            "documented_idle_plus_interference": 100.0 * (idle + interference) / alloc,
            "components_sum": 100.0 * components_sum / alloc,
        }
        out["components_sum_over_waste_ratio"] = components_sum / waste if waste else None
    return out


def minimal_missing_items(means: list[float], counts: list[int], gap: float,
                          base_tol: float = 2.0, max_per_class: int = 20):
    """Smallest number of items whose mean CPU reproduces ``gap``.

    The producer averages CPU over the items of a class that carry a CPU record
    while the class size counts every item, so items without a CPU record leave
    a gap of ``m_C * mean_C`` per class.  The decomposition is not unique; the
    smallest-item solution is reported as an estimate only.
    """
    best: list[Any] = [None, None]

    def rec(index: int, rem: float, combo: list[int], used: int) -> None:
        if index == len(means):
            if used > 0 and abs(rem) <= base_tol + 0.005 * used:
                if best[0] is None or used < best[0]:
                    best[0] = used
                    best[1] = tuple(combo)
            return
        mean = means[index]
        limit = min(counts[index], max_per_class)
        for count in range(0, limit + 1):
            if count > 0 and count * mean > rem + base_tol + 1.0:
                break
            if rem < -(base_tol + 1.0):
                return
            rec(index + 1, rem - count * mean, combo + [count], used + count)

    rec(0, gap, [], 0)
    return best[0], best[1]


# --------------------------------------------------------------------------
# markdown table parsing (report numbers vs evidence)
# --------------------------------------------------------------------------
def parse_md_tables(text: str) -> list[dict]:
    tables: list[dict] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|[\s:\-\|]+\|\s*$", lines[i + 1]
        ):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            tables.append({"line": i + 1, "header": header, "rows": rows})
            i = j
        else:
            i += 1
    return tables


def parse_value_cell(cell: str) -> dict | None:
    """Parse ``mean (min to max)`` or a single number; None when not numeric."""
    text = cell.strip()
    m = re.match(
        r"^(-?\d+(?:\.\d+)?)\s*\(\s*(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)\s*\)$",
        text,
    )
    if m:
        return {
            "mean": float(m.group(1)),
            "min": float(m.group(2)),
            "max": float(m.group(3)),
            "decimals": decimals(float(m.group(1))),
        }
    m = re.match(r"^(-?\d+(?:\.\d+)?)$", text)
    if m:
        value = float(m.group(1))
        return {"mean": value, "min": None, "max": None, "decimals": decimals(value)}
    return None


def group_of_row(row: list[str], default_group: str) -> str:
    return "hyb_scale1" if "HYB-SCALE1" in " ".join(row) else default_group


def collect_doc_claims(repo_root: str, aggregates: dict) -> list[dict]:
    """Compare the numbers printed in the report tables with the evidence."""
    claims: list[dict] = []
    for group, rel in DOC_FILES.items():
        path = os.path.join(repo_root, rel)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for table in parse_md_tables(text):
            header = table["header"]
            header_is_quantity = bool(
                header
                and header[0].lower().startswith("quantity")
                and "over" in header[0].lower()
            )
            for row in table["rows"]:
                if not row:
                    continue
                if header_is_quantity:
                    scale = "over"
                    row_group = group
                    cells = [(row[0], row[1] if len(row) > 1 else "")]
                else:
                    first = row[0].strip("`").lower()
                    if first not in SCALE_NAMES:
                        continue
                    scale = first
                    row_group = group_of_row(row, group)
                    cells = list(zip(header, row))
                agg = aggregates.get((row_group, scale))
                if agg is None:
                    continue
                for head, cell in cells:
                    field = HEADER_FIELDS.get(head.strip().lower())
                    if field is None:
                        continue
                    parsed = parse_value_cell(cell)
                    if parsed is None:
                        continue
                    ev = agg.get(field)
                    if ev is None:
                        claims.append({
                            "doc": rel,
                            "line": table["line"],
                            "group": row_group,
                            "scale": scale,
                            "quantity": head,
                            "doc_cell": cell,
                            "evidence": None,
                            "ok": False,
                            "note": "no evidence field",
                        })
                        continue
                    tol = 0.5 * 10.0 ** (-parsed["decimals"]) + float(ev.get("tol", 0.0))
                    entry = {
                        "doc": rel,
                        "line": table["line"],
                        "group": row_group,
                        "scale": scale,
                        "quantity": head,
                        "field": field,
                        "doc_cell": cell,
                        "evidence_mean": rnd(ev["mean"], 6),
                        "evidence_min": rnd(ev.get("min"), 6),
                        "evidence_max": rnd(ev.get("max"), 6),
                        "tolerance": rnd(tol, 8),
                        "dev_mean": rnd(abs(parsed["mean"] - ev["mean"]), 8),
                        "ok": within(abs(parsed["mean"] - ev["mean"]), tol),
                    }
                    if parsed["min"] is not None and ev.get("min") is not None:
                        tol_min = 0.5 * 10.0 ** (-decimals(parsed["min"])) + float(
                            ev.get("tol", 0.0)
                        )
                        dev_min = abs(parsed["min"] - ev["min"])
                        entry["dev_min"] = rnd(dev_min, 8)
                        entry["ok_min"] = within(dev_min, tol_min)
                    if parsed["max"] is not None and ev.get("max") is not None:
                        tol_max = 0.5 * 10.0 ** (-decimals(parsed["max"])) + float(
                            ev.get("tol", 0.0)
                        )
                        dev_max = abs(parsed["max"] - ev["max"])
                        entry["dev_max"] = rnd(dev_max, 8)
                        entry["ok_max"] = within(dev_max, tol_max)
                    entry["ok"] = bool(
                        entry["ok"] and entry.get("ok_min", True) and entry.get("ok_max", True)
                    )
                    claims.append(entry)
    return claims


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------
def sampler_cpu_seconds(timeline_entry: dict | None) -> float | None:
    own = (timeline_entry or {}).get("per_domain_own_cpu_s") or {}
    if not own:
        return None
    return sum(float(v) for v in own.values())


def audit_file(path: str, repo_root: str) -> dict:
    data = load_json(path)
    node = data.get("node") or {}
    cores = int(node.get("cores_per_domain") or 0)
    n_domains_declared = int(node.get("n_domains") or 0)
    slots = int(node.get("slots_per_domain") or 1)
    solo_classes = (data.get("solo") or {}).get("classes") or {}
    rel = os.path.relpath(path, repo_root)
    group = "fastbatch" if "fastbatch" in rel else "hyb_scale1"
    timeline = {t.get("round"): t for t in (data.get("timeline_10s") or [])
                if isinstance(t, dict)}

    rounds_out = []
    for index, rec in enumerate(data.get("rounds") or []):
        wall = float(rec["wall_s"])
        alloc = float(rec["allocated_domain_s"])
        implied = alloc / wall if wall else None
        mismatch = (
            implied is not None
            and n_domains_declared
            and abs(implied - float(n_domains_declared)) > 0.01
        )
        n_domains = int(round(implied)) if mismatch else n_domains_declared

        re_ = recompute_round(rec, solo_classes, cores, n_domains, slots)
        tol = re_["tolerance"]
        stored = {
            "wall_s": rec.get("wall_s"),
            "allocated_domain_s": rec.get("allocated_domain_s"),
            "idle": (rec.get("waste_components_domain_s") or {}).get("idle"),
            "interference": (rec.get("waste_components_domain_s") or {}).get("interference"),
            "baseline_slack": (rec.get("waste_components_domain_s") or {}).get("baseline_slack"),
            "waste_domain_s": rec.get("waste_domain_s"),
            "t_serial_list_s": rec.get("t_serial_list_s"),
            "utilisation": rec.get("utilisation"),
            "effective_efficiency": rec.get("effective_efficiency"),
            "speedup_vs_single_domain": rec.get("speedup_vs_single_domain"),
            "waste_pct_of_allocated": rec.get("waste_pct_of_allocated"),
        }
        recomputed = {
            "wall_s": wall,
            "allocated_domain_s": re_["allocated_from_wall_domain_s"],
            "idle": re_["idle"],
            "interference": re_["interference"],
            "baseline_slack": re_["baseline_slack"],
            "waste_domain_s": re_["waste"],
            "t_serial_list_s": re_["t_serial_recomputed_s"],
            "utilisation": re_["utilisation"],
            "effective_efficiency": re_["effective_efficiency"],
            "speedup_vs_single_domain": re_["speedup_vs_single_domain"],
            "waste_pct_of_allocated": re_["waste_pct_of_allocated"],
        }
        checks = {}
        for key, value in recomputed.items():
            target = stored.get(key)
            if value is None or target is None:
                checks[key] = {"stored": target, "recomputed": rnd(value, 6),
                               "dev": None, "tolerance": rnd(tol.get(key), 8), "ok": False}
                continue
            dev = abs(float(value) - float(target))
            budget = tol.get(key, 0.0) + half_unit(target)
            checks[key] = {
                "stored": target,
                "recomputed": rnd(value, 6),
                "dev": rnd(dev, 8),
                "tolerance": rnd(budget, 8),
                "ok": bool(within(dev, budget)),
            }

        closure_recomputed = closure_from_values(
            re_["idle"], re_["interference"], re_["baseline_slack"], re_["waste"], alloc
        )
        comp = rec.get("waste_components_domain_s") or {}
        closure_stored = closure_from_values(
            float(comp.get("idle", 0.0)), float(comp.get("interference", 0.0)),
            float(comp.get("baseline_slack", 0.0)), float(rec.get("waste_domain_s", 0.0)),
            alloc,
        )

        # --- CPU accounting: three independent paths ---------------------
        cpu_rusage = float(rec["busy_domain_s"]) * float(cores)
        cpu_class = re_["cpu_from_class_table_s"]
        cpu_sampler = sampler_cpu_seconds(timeline.get(rec.get("round")))
        names = sorted((rec.get("per_class") or {}).keys())
        means = [float((rec["per_class"])[c].get("cpu_mean_s") or 0.0) for c in names]
        counts = [int((rec["per_class"])[c].get("n") or 0) for c in names]
        gap = cpu_class - cpu_rusage
        used, combo = minimal_missing_items(means, counts, gap)
        diagnostics = {
            "cpu_rusage_s": rnd(cpu_rusage, 3),
            "cpu_from_class_table_s": rnd(cpu_class, 3),
            "cpu_sampler_s": rnd(cpu_sampler, 3) if cpu_sampler is not None else None,
            "class_over_rusage": rnd(cpu_class / cpu_rusage, 6) if cpu_rusage else None,
            "sampler_over_rusage": rnd(cpu_sampler / cpu_rusage, 6)
            if cpu_sampler is not None and cpu_rusage else None,
            "sampler_over_class": rnd(cpu_sampler / cpu_class, 6)
            if cpu_sampler is not None and cpu_class else None,
            "gap_domain_s": rnd(gap / float(cores), 4) if cores else None,
            "gap_pct_of_allocated": rnd(100.0 * gap / float(cores) / alloc, 4) if alloc else None,
            "utilisation_from_class_table": rnd(cpu_class / float(cores) / alloc, 6)
            if cores and alloc else None,
            "utilisation_sampled": rec.get("utilisation_sampled"),
            "minimal_items_without_cpu_record": used,
            "minimal_items_combination": (
                {names[i]: combo[i] for i in range(len(names)) if combo and combo[i]}
                if combo else None
            ),
        }
        if cpu_sampler is not None and cores and n_domains and rec.get("utilisation_sampled"):
            window = cpu_sampler / (
                float(cores) * float(n_domains) * float(rec["utilisation_sampled"])
            )
            diagnostics["sampler_window_s_est"] = rnd(window, 2)
            diagnostics["sampler_window_over_wall"] = rnd(window / wall, 4) if wall else None

        rounds_out.append({
            "round": rec.get("round"),
            "pointer": "/rounds/%d" % index,
            "wall_s": rec.get("wall_s"),
            "n_items": rec.get("n_items"),
            "n_ok": rec.get("n_ok"),
            "budget_truncated": rec.get("budget_truncated"),
            "classes_without_baseline": re_["classes_without_baseline"],
            "node_domains": {
                "declared": n_domains_declared,
                "implied_by_allocated_over_wall": rnd(implied, 4),
                "used": n_domains,
                "mismatch": bool(mismatch),
            },
            "checks": checks,
            "diagnostics": diagnostics,
            "closure": {k: (rnd(v, 6) if isinstance(v, float) else v)
                        for k, v in closure_recomputed.items() if not isinstance(v, dict)},
            "closure_pct_of_allocated": {
                k: rnd(v, 4) for k, v in closure_recomputed.get("pct_of_allocated", {}).items()
            },
            "closure_two_term_decomposition_domain_s": {
                k: rnd(v, 3) for k, v in
                closure_recomputed["two_term_decomposition_domain_s"].items()
            },
            "closure_from_stored_components": {
                k: (rnd(v, 6) if isinstance(v, float) else v)
                for k, v in closure_stored.items() if not isinstance(v, dict)
            },
            "utilisation_steady_first_half": rec.get("utilisation_steady_first_half"),
            "idle_slot_fraction": rec.get("idle_slot_fraction"),
            "underused_fraction": rec.get("underused_fraction"),
        })

    note = data.get("_note")
    return {
        "path": rel,
        "group": group,
        "scale": data.get("scale"),
        "batch": data.get("batch"),
        "note": note,
        "is_smoke": bool(note and "not a measurement" in str(note).lower()),
        "node": {
            "n_domains": n_domains_declared,
            "cores_per_domain": cores,
            "slots_per_domain": slots,
        },
        "node_meminfo_total_gb": data.get("node_meminfo_total_gb"),
        "n_rounds": len(rounds_out),
        "rounds": rounds_out,
    }


def aggregate_rounds(file_entry: dict) -> dict:
    """Mean / min / max of the per-round quantities of one file."""
    from_checks = ("utilisation", "effective_efficiency", "waste_pct_of_allocated",
                   "wall_s", "speedup_vs_single_domain")
    from_fields = ("utilisation_steady_first_half", "idle_slot_fraction",
                   "underused_fraction", "n_items")
    out: dict[str, Any] = {}
    rounds = file_entry["rounds"]
    for field in from_checks:
        values = [r["checks"][field]["recomputed"] for r in rounds
                  if field in r["checks"] and r["checks"][field]["recomputed"] is not None]
        tol = max([float(r["checks"][field]["tolerance"] or 0.0) for r in rounds
                   if field in r["checks"]] or [0.0])
        if values:
            out[field] = {"mean": sum(values) / len(values), "min": min(values),
                          "max": max(values), "n": len(values), "tol": tol}
    for field in from_fields:
        values = [r.get(field) for r in rounds if r.get(field) is not None]
        if values:
            out[field] = {"mean": sum(values) / len(values), "min": min(values),
                          "max": max(values), "n": len(values), "tol": 0.0}
    return out


def build_report(repo_root: str) -> dict:
    paths: list[str] = []
    for pattern in EVIDENCE_GLOBS:
        paths.extend(sorted(glob.glob(os.path.join(repo_root, pattern))))
    files = []
    aggregates: dict[tuple[str, str], dict] = {}
    for path in paths:
        entry = audit_file(path, repo_root)
        entry["aggregate"] = aggregate_rounds(entry)
        files.append(entry)
        scale = entry.get("scale")
        name = os.path.basename(path)
        if scale in SCALE_NAMES and name == "%s_metrics.json" % scale:
            aggregates[(entry["group"], scale)] = entry["aggregate"]

    n_rounds = sum(f["n_rounds"] for f in files)

    # --- reproduction summary -------------------------------------------
    worst = {"dev_over_tolerance": 0.0, "field": None, "path": None, "round": None}
    n_checks = 0
    n_checks_ok = 0
    for entry in files:
        for round_entry in entry["rounds"]:
            for field, check in round_entry["checks"].items():
                n_checks += 1
                if check["ok"]:
                    n_checks_ok += 1
                elif check["dev"] is not None and check["tolerance"]:
                    ratio = check["dev"] / check["tolerance"]
                    if ratio > worst["dev_over_tolerance"]:
                        worst = {
                            "dev_over_tolerance": rnd(ratio, 6),
                            "field": field,
                            "path": entry["path"],
                            "round": round_entry["round"],
                        }

    # --- closure summary -------------------------------------------------
    closure_rows = []
    for entry in files:
        for round_entry in entry["rounds"]:
            closure_rows.append({
                "path": entry["path"],
                "group": entry["group"],
                "scale": entry["scale"],
                "is_smoke": entry["is_smoke"],
                "round": round_entry["round"],
                "closure": round_entry["closure"],
                "pct_of_allocated": round_entry["closure_pct_of_allocated"],
                "stored_components": round_entry["closure_from_stored_components"],
            })
    max_residual = max(abs(r["closure"]["closure_residual_domain_s"]) for r in closure_rows)
    max_residual_stored = max(
        abs(r["stored_components"]["closure_residual_domain_s"]) for r in closure_rows
    )
    max_overshoot_dev = max(
        r["closure"]["components_sum_minus_two_slack_abs_dev_domain_s"] for r in closure_rows
    )
    overshoot_pct = [r["pct_of_allocated"]["components_sum"]
                     - r["pct_of_allocated"]["waste_column"] for r in closure_rows]
    doc_gap_pct = [r["pct_of_allocated"]["documented_idle_plus_interference"]
                   - r["pct_of_allocated"]["waste_column"] for r in closure_rows]
    ratios = [r["closure"]["components_sum_over_waste_ratio"] for r in closure_rows
              if r["closure"].get("components_sum_over_waste_ratio") is not None]
    n_overshoot = sum(1 for r in closure_rows
                      if r["closure"]["components_sum_minus_waste_domain_s"] > 0.0)
    n_doc_gap = sum(1 for r in closure_rows
                    if r["closure"]["documented_idle_plus_interference_minus_waste_domain_s"] > 0.0)

    measured_closure = [r for r in closure_rows if not r["is_smoke"]]

    # --- CPU accounting summary -----------------------------------------
    cpu_rows = []
    for entry in files:
        for round_entry in entry["rounds"]:
            diag = round_entry["diagnostics"]
            cpu_rows.append({
                "path": entry["path"],
                "group": entry["group"],
                "scale": entry["scale"],
                "is_smoke": entry["is_smoke"],
                "round": round_entry["round"],
                "n_items": round_entry["n_items"],
                "class_over_rusage": diag["class_over_rusage"],
                "sampler_over_rusage": diag["sampler_over_rusage"],
                "sampler_over_class": diag["sampler_over_class"],
                "gap_pct_of_allocated": diag["gap_pct_of_allocated"],
                "minimal_items_without_cpu_record": diag["minimal_items_without_cpu_record"],
                "utilisation_stored": round_entry["checks"]["utilisation"]["recomputed"],
                "utilisation_from_class_table": diag["utilisation_from_class_table"],
                "utilisation_sampled": diag["utilisation_sampled"],
            })
    with_sampler = [r for r in cpu_rows if r["sampler_over_class"] is not None]
    measured_cpu = [r for r in cpu_rows if not r["is_smoke"]]
    measured_sampler = [r for r in with_sampler if not r["is_smoke"]]
    measured_overshoot_pct = [
        r["pct_of_allocated"]["components_sum"] - r["pct_of_allocated"]["waste_column"]
        for r in measured_closure
    ]
    measured_doc_gap_pct = [
        r["pct_of_allocated"]["documented_idle_plus_interference"]
        - r["pct_of_allocated"]["waste_column"]
        for r in measured_closure
    ]
    class_ratios = [r["class_over_rusage"] for r in cpu_rows
                    if r["class_over_rusage"] is not None]
    sampler_class = [r["sampler_over_class"] for r in with_sampler]
    n_gap = sum(1 for r in cpu_rows if (r["class_over_rusage"] or 1.0) > 1.0 + 1e-6)
    items_est = [r["minimal_items_without_cpu_record"] for r in cpu_rows
                 if r["minimal_items_without_cpu_record"] is not None]

    # --- utilisation target ---------------------------------------------
    target_info: dict[str, Any] = {"declared": None, "source": None}
    case = load_json(os.path.join(repo_root, CASE_FILES["hyb_scale1"]))
    criteria = case.get("criteria") or {}
    declared = criteria.get("reported_utilisation_target")
    whole = [r["utilisation_stored"] for r in cpu_rows if r["utilisation_stored"] is not None]
    whole_class = [r["utilisation_from_class_table"] for r in cpu_rows
                   if r["utilisation_from_class_table"] is not None]
    steady = []
    for entry in files:
        for round_entry in entry["rounds"]:
            steady.append(round_entry.get("utilisation_steady_first_half"))
    if declared is not None:
        declared = float(declared)
        target_info = {
            "declared": declared,
            "source": CASE_FILES["hyb_scale1"] + " /criteria/reported_utilisation_target",
            "declared_outcome_in_case_file": criteria.get("reported_target_outcome"),
            "current_acceptance_in_case_file": criteria.get("current_acceptance"),
            "n_rounds": len(whole),
            "n_meeting_whole_run": sum(1 for v in whole if v >= declared),
            "n_meeting_steady_window": sum(1 for v in steady if v is not None and v >= declared),
            "max_whole_run": rnd(max(whole), 6),
            "max_steady_window": rnd(max(v for v in steady if v is not None), 6),
            "max_whole_run_from_class_table": rnd(max(whole_class), 6),
            "n_meeting_whole_run_from_class_table": sum(1 for v in whole_class if v >= declared),
        }

    # --- report tables vs evidence --------------------------------------
    doc_claims = collect_doc_claims(repo_root, aggregates)
    n_claims_bad = sum(1 for c in doc_claims if not c["ok"])

    findings: list[dict] = [
        {
            "id": "F1",
            "severity": "material",
            "statement": (
                "The three stored waste components do not sum to the stored waste column: "
                "idle + interference + baseline_slack = waste + 2 * baseline_slack on %d of "
                "%d rounds, while the identity that closes is waste = idle + interference - "
                "baseline_slack (max residual %.3g domain-seconds)."
                % (n_overshoot, len(closure_rows), max_residual)
            ),
            "max_components_sum_minus_two_slack_abs_dev_domain_s": rnd(max_overshoot_dev, 6),
            "max_overshoot_pct_of_allocated": rnd(max(overshoot_pct), 4),
            "min_overshoot_pct_of_allocated": rnd(min(overshoot_pct), 4),
            "max_components_sum_over_waste_ratio": rnd(max(ratios), 4) if ratios else None,
            "measurement_rounds_only": {
                "n_rounds": len(measured_closure),
                "max_overshoot_pct_of_allocated": rnd(max(measured_overshoot_pct), 4),
                "min_overshoot_pct_of_allocated": rnd(min(measured_overshoot_pct), 4),
            },
        },
        {
            "id": "F2",
            "severity": "material",
            "statement": (
                "The two reports define the waste column differently: the first round's "
                "report defines waste as idle + interference, which exceeds the stored "
                "column by exactly the baseline slack on %d of %d rounds."
                % (n_doc_gap, len(closure_rows))
            ),
            "max_gap_pct_of_allocated": rnd(max(doc_gap_pct), 4),
            "min_gap_pct_of_allocated": rnd(min(doc_gap_pct), 4),
            "measurement_rounds_only": {
                "n_rounds": len(measured_closure),
                "max_gap_pct_of_allocated": rnd(max(measured_doc_gap_pct), 4),
                "min_gap_pct_of_allocated": rnd(min(measured_doc_gap_pct), 4),
            },
        },
        {
            "id": "F3",
            "severity": "documentation",
            "statement": (
                "The second round's report labels the components as idle = 'no item in the "
                "slot', interference = 'the item's own under-used cores' and baseline slack "
                "= 'the baseline ran faster than the in-queue item', while the producer "
                "computes idle = allocated - busy (all non-busy allocated time, starved and "
                "under-used together), interference = (concurrent CPU - baseline CPU) / cores "
                "and baseline slack = T_serial - baseline CPU / cores."
            ),
        },
        {
            "id": "F4",
            "severity": "material",
            "statement": (
                "The CPU total behind the busy column is below the per-class CPU table on "
                "%d of %d rounds (class table over rusage up to %.4f) and below the "
                "independent 1 s process sampler on %d of the %d rounds that carry a sampler "
                "total; on the %d measurement rounds the two independent paths agree with "
                "each other to within %.4f..%.4f. The producer averages CPU over the items "
                "of a class that carry a CPU record while the class size counts every item, "
                "so the gap is the signature of items without a CPU record; the busy column, "
                "and with it utilisation, is therefore understated by up to %.2f percent of "
                "the allocated domain-seconds, idle is overstated and interference "
                "understated by the same amount. The waste column (allocated - T_serial) and "
                "the effective efficiency do not use the busy column and are unaffected. The "
                "per-item records are not archived, so the mechanism behind the gap cannot be "
                "closed from the repository."
                % (
                    n_gap, len(cpu_rows), max(class_ratios),
                    sum(1 for r in with_sampler if (r["sampler_over_rusage"] or 1.0) > 1.0 + 1e-6),
                    len(with_sampler),
                    len(measured_sampler),
                    min(r["sampler_over_class"] for r in measured_sampler)
                    if measured_sampler else float("nan"),
                    max(r["sampler_over_class"] for r in measured_sampler)
                    if measured_sampler else float("nan"),
                    max(r["gap_pct_of_allocated"] for r in cpu_rows
                        if r["gap_pct_of_allocated"] is not None),
                )
            ),
            "max_class_over_rusage": rnd(max(class_ratios), 6),
            "min_class_over_rusage": rnd(min(class_ratios), 6),
            "min_sampler_over_class": rnd(min(sampler_class), 6) if sampler_class else None,
            "max_sampler_over_class": rnd(max(sampler_class), 6) if sampler_class else None,
            "max_gap_pct_of_allocated": rnd(
                max(r["gap_pct_of_allocated"] for r in cpu_rows
                    if r["gap_pct_of_allocated"] is not None), 4
            ),
            "measurement_rounds_only": {
                "n_rounds": len(measured_cpu),
                "n_rounds_class_table_above_rusage": sum(
                    1 for r in measured_cpu if (r["class_over_rusage"] or 1.0) > 1.0 + 1e-6
                ),
                "max_class_over_rusage": rnd(
                    max(r["class_over_rusage"] for r in measured_cpu), 6
                ),
                "min_sampler_over_class": rnd(
                    min(r["sampler_over_class"] for r in measured_sampler), 6
                ) if measured_sampler else None,
                "max_sampler_over_class": rnd(
                    max(r["sampler_over_class"] for r in measured_sampler), 6
                ) if measured_sampler else None,
                "max_gap_pct_of_allocated": rnd(
                    max(r["gap_pct_of_allocated"] for r in measured_cpu), 4
                ),
            },
            "minimal_items_without_cpu_record_estimate": {
                "n_rounds_with_estimate": len(items_est),
                "min": min(items_est) if items_est else None,
                "max": max(items_est) if items_est else None,
                "note": "smallest-item integer decomposition of the gap; not unique",
            },
        },
    ]
    if declared is not None:
        findings.append({
            "id": "F5",
            "severity": "informational",
            "statement": (
                "The declared utilisation target %.2f is met by %d of %d rounds on the whole "
                "run (max %.4f) and by %d of %d rounds on the steady window (max %.4f); with "
                "the per-class CPU table as numerator the whole-run maximum is %.4f, still "
                "below the target."
                % (declared, target_info["n_meeting_whole_run"], len(whole),
                   target_info["max_whole_run"], target_info["n_meeting_steady_window"],
                   len(steady), target_info["max_steady_window"],
                   target_info["max_whole_run_from_class_table"])
            ),
        })
    n_incomplete = sum(
        1 for entry in files for r in entry["rounds"]
        if r.get("n_ok") is not None and r.get("n_items") is not None
        and r["n_ok"] != r["n_items"]
    )
    findings.append({
        "id": "F6",
        "severity": "informational",
        "statement": (
            "%d of %d rounds finished with fewer ok items than planned items; the ledger "
            "still charges the full list to the single-domain baseline."
            % (n_incomplete, n_rounds)
        ),
    })
    mismatched = [
        {"path": entry["path"], "round": r["round"], **r["node_domains"]}
        for entry in files for r in entry["rounds"] if r["node_domains"]["mismatch"]
    ]
    if mismatched:
        findings.append({
            "id": "F7",
            "severity": "evidence",
            "statement": (
                "%d round(s) carry a node domain count that contradicts their own ledger "
                "(allocated domain-seconds divided by wall is not the declared number of "
                "domains, and the effective efficiency divides the speed-up by the implied "
                "count); the audit uses the implied count."
                % len(mismatched)
            ),
            "rounds": mismatched,
        })

    return {
        "schema": SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_globs": list(EVIDENCE_GLOBS),
        "n_files": len(files),
        "n_rounds": n_rounds,
        "reproduction": {
            "n_checks": n_checks,
            "n_checks_ok": n_checks_ok,
            "worst": worst,
            "tolerance_model": (
                "each recomputed value carries the rounding bound of the stored primitives "
                "it is derived from plus the rounding of the stored value it is compared "
                "with (half of the last decimal of each input, propagated through the "
                "formula)"
            ),
        },
        "closure_summary": {
            "n_rounds": len(closure_rows),
            "n_rounds_components_overshoot_waste": n_overshoot,
            "n_rounds_documented_definition_exceeds_column": n_doc_gap,
            "max_abs_closure_residual_domain_s": rnd(max_residual, 8),
            "max_abs_closure_residual_from_stored_components_domain_s": rnd(
                max_residual_stored, 8
            ),
            "max_components_sum_minus_two_slack_abs_dev_domain_s": rnd(max_overshoot_dev, 8),
            "closing_identity": "waste = idle + interference - baseline_slack",
            "stored_components_sum":
                "idle + interference + baseline_slack = waste + 2 * baseline_slack",
        },
        "cpu_accounting": {
            "n_rounds": len(cpu_rows),
            "n_rounds_class_table_above_rusage": n_gap,
            "n_rounds_with_sampler": len(with_sampler),
            "max_class_over_rusage": rnd(max(class_ratios), 6),
            "min_class_over_rusage": rnd(min(class_ratios), 6),
            "min_sampler_over_class": rnd(min(sampler_class), 6) if sampler_class else None,
            "max_sampler_over_class": rnd(max(sampler_class), 6) if sampler_class else None,
            "max_gap_pct_of_allocated": rnd(
                max(r["gap_pct_of_allocated"] for r in cpu_rows
                    if r["gap_pct_of_allocated"] is not None), 4
            ),
            "rows": cpu_rows,
        },
        "utilisation_target": target_info,
        "doc_claims": {
            "n": len(doc_claims),
            "n_not_reproduced": n_claims_bad,
            "entries": doc_claims,
        },
        "findings": findings,
        "files": files,
    }


# --------------------------------------------------------------------------
# markdown rendering (so that no number in the report is typed by hand)
# --------------------------------------------------------------------------
def _fmt(value: Any, n: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)):
        return str(value)
    try:
        return ("%%.%df" % n) % float(value)
    except (TypeError, ValueError):
        return str(value)


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Hybrid compute demo: closure and CPU-accounting audit of the three-column ledger")
    add("")
    add("Generated by `tools/theme_siteadapt_1229_1625_84_ledger_closure_audit.py` from the "
        "archived evidence; every number below is injected from "
        "`docs/evidence/theme_siteadapt_1229_1625_84/ledger_closure_audit.json`. "
        "Independent verification: pending (this report is not self-approved).")
    add("")
    add("## 1. Scope and method")
    add("")
    add("The node-filling demonstration reports a three-column ledger (utilisation / effective "
        "efficiency / waste). The audit re-derives every ledger quantity of every archived "
        "orchestrated round from the primitives stored in the metrics files "
        "(%d files, %d rounds) and checks it against the rounding of those primitives: "
        "allocated, idle, interference, baseline slack, waste, utilisation, effective "
        "efficiency, speed-up, waste percent and the single-domain cost of the list. "
        "It then checks three things that no test covered:"
        % (report["n_files"], report["n_rounds"]))
    add("")
    add("1. **closure** of the waste column against its three stored components;")
    add("2. **definition drift** between the two reports and the stored column;")
    add("3. **CPU accounting** behind the busy column, against two independent paths in the "
        "same evidence: the per-class CPU table (item count times per-class mean CPU) and the "
        "1 s process sampler total (CPU seconds of the item process groups).")
    add("")
    repro = report["reproduction"]
    add("Reproduction: %d of %d recomputed values lie inside the rounding envelope of their "
        "inputs (worst deviation over tolerance %s)."
        % (repro["n_checks_ok"], repro["n_checks"], _fmt(repro["worst"]["dev_over_tolerance"], 3)))
    add("")
    add("## 2. Findings")
    add("")
    for finding in report["findings"]:
        add("### %s (%s)" % (finding["id"], finding["severity"]))
        add("")
        add(finding["statement"])
        add("")
    by_id = {f["id"]: f for f in report["findings"]}
    f1, f2, f4 = by_id.get("F1", {}), by_id.get("F2", {}), by_id.get("F4", {})
    m1, m2, m4 = (f1.get("measurement_rounds_only") or {}, f2.get("measurement_rounds_only") or {},
                  f4.get("measurement_rounds_only") or {})
    if m1 or m2 or m4:
        add("### Measurement rounds only")
        add("")
        add("The container smoke file is excluded from this block because its own note states "
            "that it is not a measurement.")
        add("")
        add("| quantity | all rounds | measurement rounds |")
        add("|---|---|---|")
        add("| components sum minus waste, max (%% of allocated) | %s | %s |"
            % (_fmt(f1.get("max_overshoot_pct_of_allocated"), 2),
               _fmt(m1.get("max_overshoot_pct_of_allocated"), 2)))
        add("| components sum minus waste, min (%% of allocated) | %s | %s |"
            % (_fmt(f1.get("min_overshoot_pct_of_allocated"), 2),
               _fmt(m1.get("min_overshoot_pct_of_allocated"), 2)))
        add("| documented idle+interference minus column, max (%% of allocated) | %s | %s |"
            % (_fmt(f2.get("max_gap_pct_of_allocated"), 2),
               _fmt(m2.get("max_gap_pct_of_allocated"), 2)))
        add("| per-class CPU table over rusage, max | %s | %s |"
            % (_fmt(f4.get("max_class_over_rusage"), 4), _fmt(m4.get("max_class_over_rusage"), 4)))
        add("| sampler total over per-class table, min | %s | %s |"
            % (_fmt(f4.get("min_sampler_over_class"), 4),
               _fmt(m4.get("min_sampler_over_class"), 4)))
        add("| sampler total over per-class table, max | %s | %s |"
            % (_fmt(f4.get("max_sampler_over_class"), 4),
               _fmt(m4.get("max_sampler_over_class"), 4)))
        add("| CPU gap, max (%% of allocated) | %s | %s |"
            % (_fmt(f4.get("max_gap_pct_of_allocated"), 3),
               _fmt(m4.get("max_gap_pct_of_allocated"), 3)))
        add("")
    add("## 3. Per-round table")
    add("")
    add("| evidence file | scale | round | waste column (% alloc) | idle+interference (% alloc) "
        "| components sum (% alloc) | closure residual (domain-s) | class/rusage | sampler/class "
        "| CPU gap (% alloc) | utilisation stored | utilisation from class table | utilisation "
        "sampled |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for entry in report["files"]:
        for round_entry in entry["rounds"]:
            pct = round_entry["closure_pct_of_allocated"]
            diag = round_entry["diagnostics"]
            add("| `%s` | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                entry["path"], entry["scale"], round_entry["round"],
                _fmt(pct["waste_column"], 2), _fmt(pct["documented_idle_plus_interference"], 2),
                _fmt(pct["components_sum"], 2),
                _fmt(round_entry["closure"]["closure_residual_domain_s"], 6),
                _fmt(diag["class_over_rusage"], 4), _fmt(diag["sampler_over_class"], 4),
                _fmt(diag["gap_pct_of_allocated"], 3),
                _fmt(round_entry["checks"]["utilisation"]["recomputed"], 4),
                _fmt(diag["utilisation_from_class_table"], 4),
                _fmt(diag["utilisation_sampled"], 4),
            ))
    add("")
    add("## 4. Declared utilisation target")
    add("")
    target = report["utilisation_target"]
    if target.get("declared") is not None:
        add("Target %s (source `%s`, case file outcome `%s`, case file acceptance `%s`)."
            % (_fmt(target["declared"], 2), target["source"],
               target.get("declared_outcome_in_case_file"),
               target.get("current_acceptance_in_case_file")))
        add("")
        add("| quantity | value |")
        add("|---|---|")
        add("| rounds | %d |" % target["n_rounds"])
        add("| rounds meeting the target, whole run | %d |" % target["n_meeting_whole_run"])
        add("| rounds meeting the target, steady window | %d |"
            % target["n_meeting_steady_window"])
        add("| maximum whole-run utilisation | %s |" % _fmt(target["max_whole_run"], 4))
        add("| maximum steady-window utilisation | %s |" % _fmt(target["max_steady_window"], 4))
        add("| maximum whole-run utilisation from the per-class CPU table | %s |"
            % _fmt(target["max_whole_run_from_class_table"], 4))
        add("| rounds meeting the target with the per-class CPU table | %d |"
            % target["n_meeting_whole_run_from_class_table"])
    else:
        add("No target declared in the case file.")
    add("")
    add("## 5. Report tables against the evidence")
    add("")
    claims = report["doc_claims"]
    add("%d numbers printed in the two report tables were re-derived from the evidence; "
        "%d were not reproduced." % (claims["n"], claims["n_not_reproduced"]))
    add("")
    add("## 6. Recommended minimal fixes (not applied by this audit)")
    add("")
    add("The audit only adds files; the producer, the two reports and the archived evidence are "
        "untouched. The following changes are the smallest ones that make the ledger "
        "self-consistent:")
    add("")
    add("1. In the producer, store the closing combination next to the components, e.g. "
        "`waste_from_components_domain_s = idle + interference - baseline_slack` and "
        "`waste_closure_residual_domain_s = waste - (idle + interference - baseline_slack)`, "
        "and state the identity in the module docstring. A residual above the rounding bound "
        "should fail the analysis.")
    add("2. In the first report, replace the sentence that defines waste as idle plus "
        "interference by the implemented column (allocated minus the single-domain cost of the "
        "list), or change the column to the documented definition and re-derive every number; "
        "the two differ by exactly the baseline slack.")
    add("3. In the second report, replace the component labels by the implemented formulas "
        "(idle = allocated - busy covers starved slots *and* under-used cores; interference = "
        "extra CPU under orchestration; baseline slack = single-domain cost minus baseline "
        "CPU per core).")
    add("4. For the busy column, record the CPU time of every item (or count the items without "
        "a CPU record and report them), and gate the analysis on "
        "`per-class CPU total == rusage total == sampler total` inside the rounding bound. "
        "Until then, the per-class total and the sampler total are the better numerator.")
    add("")
    add("## 7. Reproduction")
    add("")
    add("```")
    add("python3 tools/theme_siteadapt_1229_1625_84_ledger_closure_audit.py \\")
    add("    --repo-root . \\")
    add("    --out docs/evidence/theme_siteadapt_1229_1625_84/ledger_closure_audit.json \\")
    add("    --md docs/theme_siteadapt_1229_1625_84_ledger_closure_audit.md")
    add("python3 -m pytest tests/test_theme_siteadapt_1229_1625_84_ledger_closure_audit.py -q")
    add("```")
    add("")
    add("Exit status 0 means every recomputed value and the closing identity hold; `--strict` "
        "additionally fails while the stored components do not sum to the waste column.")
    add("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-root", default=".", help="repository root")
    ap.add_argument("--out", default="", help="write the audit JSON here")
    ap.add_argument("--md", default="", help="write the markdown report here")
    ap.add_argument("--strict", action="store_true",
                    help="also fail when the stored components do not sum to the waste column")
    a = ap.parse_args(argv)

    report = build_report(a.repo_root)
    if a.out:
        parent = os.path.dirname(a.out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")

    if a.md:
        parent = os.path.dirname(a.md)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(report))

    repro = report["reproduction"]
    closure = report["closure_summary"]
    cpu = report["cpu_accounting"]
    print("files=%d rounds=%d" % (report["n_files"], report["n_rounds"]))
    print("reproduction: %d/%d checks inside the rounding envelope (worst ratio %s)"
          % (repro["n_checks_ok"], repro["n_checks"], repro["worst"]["dev_over_tolerance"]))
    print("closure: max |waste - (idle+interference-slack)| = %s domain-s (stored components "
          "%s); components sum "
          "overshoots waste on %d/%d rounds (max %s %% of allocated)"
          % (closure["max_abs_closure_residual_domain_s"],
             closure["max_abs_closure_residual_from_stored_components_domain_s"],
             closure["n_rounds_components_overshoot_waste"], closure["n_rounds"],
             report["findings"][0]["max_overshoot_pct_of_allocated"]))
    print("documented idle+interference exceeds the column on %d/%d rounds (max %s %% of allocated)"
          % (closure["n_rounds_documented_definition_exceeds_column"], closure["n_rounds"],
             report["findings"][1]["max_gap_pct_of_allocated"]))
    print("cpu accounting: class table over rusage up to %s (%d/%d rounds), sampler over "
          "class %s..%s, max gap %s %% of allocated"
          % (cpu["max_class_over_rusage"], cpu["n_rounds_class_table_above_rusage"],
             cpu["n_rounds"], cpu["min_sampler_over_class"], cpu["max_sampler_over_class"],
             cpu["max_gap_pct_of_allocated"]))
    print("report tables: %d numbers checked, %d not reproduced"
          % (report["doc_claims"]["n"], report["doc_claims"]["n_not_reproduced"]))

    rc = 0
    if repro["n_checks_ok"] != repro["n_checks"]:
        rc = 1
    if closure["max_abs_closure_residual_domain_s"] > 0.15:
        rc = 1
    if closure["max_abs_closure_residual_from_stored_components_domain_s"] > 0.15:
        rc = 1
    if a.strict and closure["n_rounds_components_overshoot_waste"]:
        rc = 1
    return rc


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
