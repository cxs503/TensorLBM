#!/usr/bin/env python3
"""Independent adversarial audit gate for a T14 node-agnostic retest evidence file.

What is audited
---------------
A T14 retest writes a three-column ledger (utilisation / effective efficiency /
waste) whose stated reference is ``examples/hybrid_compute_demo/analyze_scale.py``.
This gate re-derives every ledger quantity from the raw per-item fields, checks
the stored component columns against the reference *implementation* (not its
prose), accounts for the job envelope that the ledger window does not cover,
re-derives the node-class label from the recorded memory figures, and refuses to
call an evidence file ready for an efficiency claim while any of those is
unresolved.

Two independent verdicts are emitted:

``verdict``          PASS only if the artifact is internally consistent *and* its
                     stored component columns follow the reference
                     implementation's units (domain-seconds).  Driven exclusively
                     by blocking findings; every failed check must be explained by
                     a finding or the gate reports an uncovered check and fails.
``claim_readiness``  READY only if the artifact can support a job-level
                     "no wasted compute" statement: envelope metadata present,
                     envelope account disclosed in the ledger, ledger core count
                     equal to the allocation, item thread caps recorded and within
                     the allocation, node class verifiable, instruction-set family
                     recorded.

The gate is fail-closed: missing or unknown inputs produce findings, never silent
passes.  It never modifies the audited artifact.

Usage::

    python3 tools/theme-siteadapt-1231-1342-79_t14_hyb_audit.py \
        --evidence docs/evidence/<file>.json [--harness benchmarks/<retest>.py] \
        [--out audit.json]

Exit codes: 0 = verdict PASS and claim_readiness READY, 1 = otherwise,
2 = the evidence could not be parsed under the strict reader.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterator

SCHEMA = "tensorlbm.siteadapt.t14-hyb-audit/1"
TOOL = "theme-siteadapt-1231-1342-79_t14_hyb_audit"

KIB = 1024.0
STRICT_REL = 1e-9
ROUNDED_REL = 5e-4
ROUNDED_ABS_S = 2e-3
GENERIC_CLASSES = ("fast", "slow")
LEDGER_KEYS = (
    "utilisation",
    "effective_efficiency",
    "waste_domain_s",
    "busy_domain_s",
    "allocated_domain_s",
    "t_serial_s",
    "window_s",
    "domains",
    "cores",
)
ENVELOPE_DISCLOSURE_KEYS = ("envelope_core_s", "envelope_busy_fraction")

# Findings raised by failed checks are staged here and drained by ``_finish``.
_PENDING: list[dict] = []


# --------------------------------------------------------------------- strict IO
def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key %r" % (key,))
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError("non-finite JSON constant %r" % (name,))


def load_json_strict(path: str | Path) -> Any:
    """Parse JSON rejecting duplicate keys and NaN/Infinity constants."""
    text = Path(path).read_text(encoding="utf-8")
    return json.loads(
        text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
    )


# ------------------------------------------------------------------- primitives
def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _finite(x: Any) -> bool:
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(float(x))
    )


def _rel(a: float, b: float) -> float:
    if b == 0.0:
        return 0.0 if a == 0.0 else math.inf
    return abs(a - b) / abs(b)


def _close(a: Any, b: Any, rel: float, abs_tol: float = 0.0) -> bool:
    if not (_finite(a) and _finite(b)):
        return False
    return abs(float(a) - float(b)) <= max(abs_tol, rel * max(abs(float(a)), abs(float(b))))


def _numbers(obj: Any) -> Iterator[float]:
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _numbers(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _numbers(value)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        yield float(obj)


def _decimals(x: float) -> int:
    text = repr(float(x))
    if "e" in text or "E" in text:
        return 99
    return len(text.split(".")[1]) if "." in text else 0


def _is_rounded_transcription(block: Any) -> bool:
    """True when every number in the block carries at most four decimals."""
    values = list(_numbers(block))
    return bool(values) and all(_decimals(v) <= 4 for v in values)


def _finding(
    fid: str,
    severity: str,
    blocking: bool,
    title: str,
    detail: str,
    evidence: dict | None = None,
    check_id: str | list[str] | None = None,
) -> dict:
    return {
        "id": fid,
        "severity": severity,
        "blocking": bool(blocking),
        "title": title,
        "detail": detail,
        "evidence": evidence or {},
        "check_ids": [check_id] if isinstance(check_id, str) else list(check_id or []),
    }


def _check(
    cid: str,
    ok: bool,
    detail: str,
    *,
    emit: bool = True,
    severity: str = "high",
    blocking: bool = True,
    title: str | None = None,
    evidence: dict | None = None,
) -> dict:
    """Record a check; by default a failed check stages a finding that explains it."""
    entry = {"id": cid, "ok": bool(ok), "detail": detail}
    if not ok and emit:
        _PENDING.append(
            _finding(
                cid,
                severity,
                blocking,
                title or "check failed: %s" % cid,
                detail,
                evidence,
                check_id=cid,
            )
        )
    return entry


def _readiness(rid: str, ok: bool, detail: str) -> dict:
    return {"id": rid, "ok": bool(ok), "detail": detail}


def _finish(
    name: str,
    checks: list[dict],
    findings: list[dict],
    recomputed: dict,
    readiness: list[dict],
) -> dict:
    """Drain staged findings, enforce check/finding coverage and close the block."""
    findings.extend(_PENDING)
    _PENDING.clear()
    covered = {cid for f in findings for cid in f.get("check_ids", [])}
    for check in checks:
        if not check["ok"] and check["id"] not in covered:
            findings.append(
                _finding(
                    "%s.uncovered_failed_check" % name,
                    "high",
                    True,
                    "failed check without an explaining finding",
                    "check %s failed and no finding explains it" % check["id"],
                    {},
                    check_id=check["id"],
                )
            )
    blocking = [f for f in findings if f["blocking"]]
    return {
        "checks": checks,
        "findings": findings,
        "recomputed": recomputed,
        "verdict": "FAIL" if blocking else "PASS",
        "readiness": readiness,
        "readiness_reasons": [
            "%s: %s" % (r["id"], r["detail"]) for r in readiness if not r["ok"]
        ],
    }


# ------------------------------------------------------------------ block audit
def _audit_block(name: str, block: Any, envelope: Any = None) -> dict:
    """Audit one retest block (a harness result or an evidence sub-block)."""
    _PENDING.clear()
    checks: list[dict] = []
    findings: list[dict] = []
    recomputed: dict[str, Any] = {}
    readiness: list[dict] = []

    if not isinstance(block, dict):
        findings.append(
            _finding(
                "%s.not_an_object" % name,
                "high",
                True,
                "block is not a JSON object",
                "the audited block must be an object with ledger and item_summaries",
            )
        )
        return _finish(name, checks, findings, recomputed, readiness)

    led = block.get("ledger")
    items = block.get("item_summaries")
    struct_ok = isinstance(led, dict) and isinstance(items, list) and len(items) > 0
    checks.append(
        _check(
            "%s.structure" % name,
            struct_ok,
            "ledger object and non-empty item_summaries list are required",
            emit=False,
        )
    )
    if not struct_ok:
        findings.append(
            _finding(
                "%s.structure" % name,
                "high",
                True,
                "block lacks a ledger or item summaries",
                "nothing can be recomputed from this block",
                check_id="%s.structure" % name,
            )
        )
        return _finish(name, checks, findings, recomputed, readiness)

    missing_keys = [k for k in LEDGER_KEYS if k not in led]
    checks.append(
        _check(
            "%s.ledger_keys" % name,
            not missing_keys,
            "missing ledger keys: %r" % (missing_keys,),
            emit=False,
        )
    )
    if missing_keys:
        findings.append(
            _finding(
                "%s.ledger_keys" % name,
                "high",
                True,
                "ledger is missing required columns",
                "missing: %s" % ", ".join(missing_keys),
                check_id="%s.ledger_keys" % name,
            )
        )

    rounded = _is_rounded_transcription(block)
    rel_tol = ROUNDED_REL if rounded else STRICT_REL
    abs_tol = ROUNDED_ABS_S if rounded else 0.0
    recomputed["rounded_transcription"] = rounded
    if rounded:
        findings.append(
            _finding(
                "%s.rounded_transcription" % name,
                "low",
                False,
                "block numbers carry at most four decimals",
                "the block is a rounded copy rather than the raw result file, so its quantities "
                "can only be re-derived to rounding accuracy (rel %.1e, abs %.1e s); bit-level "
                "reproducibility is impossible" % (rel_tol, abs_tol),
            )
        )

    cores = block.get("cores", led.get("cores"))
    domains = block.get("domains", led.get("domains"))
    cores_ok = _is_int(cores) and cores >= 1
    domains_ok = _is_int(domains) and domains >= 1
    checks.append(
        _check("%s.cores_type" % name, cores_ok, "cores must be an integer >= 1", emit=False)
    )
    checks.append(
        _check(
            "%s.domains_type" % name, domains_ok, "domains must be an integer >= 1", emit=False
        )
    )
    if not (cores_ok and domains_ok):
        findings.append(
            _finding(
                "%s.cores_domains_invalid" % name,
                "high",
                True,
                "cores/domains are not positive integers",
                "cores=%r domains=%r" % (cores, domains),
                check_id="%s.cores_type" % name,
            )
        )
        return _finish(name, checks, findings, recomputed, readiness)
    if "cores" in block and "cores" in led and block["cores"] != led["cores"]:
        checks.append(
            _check(
                "%s.cores_agree" % name,
                False,
                "block cores %r and ledger cores %r disagree" % (block["cores"], led["cores"]),
                emit=False,
            )
        )
        findings.append(
            _finding(
                "%s.cores_agree" % name,
                "high",
                True,
                "cores disagree between block and ledger",
                "block=%r ledger=%r" % (block["cores"], led["cores"]),
                check_id="%s.cores_agree" % name,
            )
        )
    if "domains" in block and "domains" in led and block["domains"] != led["domains"]:
        checks.append(
            _check(
                "%s.domains_agree" % name,
                False,
                "block domains %r and ledger domains %r disagree"
                % (block["domains"], led["domains"]),
                emit=False,
            )
        )
        findings.append(
            _finding(
                "%s.domains_agree" % name,
                "high",
                True,
                "domains disagree between block and ledger",
                "block=%r ledger=%r" % (block["domains"], led["domains"]),
                check_id="%s.domains_agree" % name,
            )
        )

    domain_records = block.get("domain_records")
    if domains > 1:
        evidenced = isinstance(domain_records, list) and len(domain_records) == domains
        checks.append(
            _check(
                "%s.domains_evidenced" % name,
                evidenced,
                "a multi-domain ledger needs one record per domain (got %r records for %d domains)"
                % (len(domain_records) if isinstance(domain_records, list) else None, domains),
                emit=False,
            )
        )
        if not evidenced:
            findings.append(
                _finding(
                    "%s.domains_unverified" % name,
                    "high",
                    True,
                    "multi-domain ledger without per-domain evidence",
                    "the domain count multiplies allocated and waste, so a ledger with %d domains "
                    "and no per-domain record cannot be distinguished from a single-domain run "
                    "rescaled by hand" % domains,
                    {"domains": domains, "domain_records": domain_records},
                    check_id="%s.domains_evidenced" % name,
                )
            )

    # ---- per-item finiteness
    item_ok = True
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            item_ok = False
            findings.append(
                _finding(
                    "%s.item_%d_not_an_object" % (name, idx),
                    "high",
                    True,
                    "item summary is not an object",
                    "index %d" % idx,
                    check_id="%s.items_finite" % name,
                )
            )
            continue
        wall = item.get("wall_s")
        cpu = item.get("cpu_s")
        if not (_finite(wall) and float(wall) > 0.0 and _finite(cpu) and float(cpu) >= 0.0):
            item_ok = False
            findings.append(
                _finding(
                    "%s.item_%d_invalid" % (name, idx),
                    "high",
                    True,
                    "item wall/cpu is not a usable measurement",
                    "id=%r wall_s=%r cpu_s=%r" % (item.get("id"), wall, cpu),
                    check_id="%s.items_finite" % name,
                )
            )
    checks.append(
        _check(
            "%s.items_finite" % name,
            item_ok,
            "every item needs wall_s > 0 and cpu_s >= 0",
            emit=False,
        )
    )

    window = led.get("window_s")
    window_ok = _finite(window) and float(window) > 0.0
    checks.append(
        _check(
            "%s.window_positive" % name,
            window_ok,
            "window_s must be finite and > 0 (got %r)" % (window,),
        )
    )
    if not (item_ok and window_ok):
        return _finish(name, checks, findings, recomputed, readiness)

    busy_core_s = sum(float(i["cpu_s"]) for i in items)
    t_serial_s = sum(float(i["wall_s"]) for i in items)
    allocated_core_s = float(domains) * float(cores) * float(window)
    utilisation = busy_core_s / allocated_core_s
    effective = (t_serial_s / float(window)) / float(domains)
    waste_domain_s = float(domains) * float(window) - t_serial_s
    recomputed.update(
        {
            "busy_core_s": busy_core_s,
            "t_serial_s": t_serial_s,
            "allocated_core_s": allocated_core_s,
            "utilisation": utilisation,
            "effective_efficiency": effective,
            "waste_domain_s": waste_domain_s,
            "cores": cores,
            "domains": domains,
            "window_s": float(window),
        }
    )

    checks.append(
        _check(
            "%s.window_covers_items" % name,
            float(window) + abs_tol + rel_tol * float(window) >= t_serial_s,
            "window_s (%.6f) must cover the summed item walls (%.6f)"
            % (float(window), t_serial_s),
        )
    )
    checks.append(
        _check(
            "%s.identity_utilisation" % name,
            _close(led.get("utilisation"), utilisation, rel_tol),
            "stored %r vs recomputed %.12g" % (led.get("utilisation"), utilisation),
        )
    )
    checks.append(
        _check(
            "%s.identity_effective_efficiency" % name,
            _close(led.get("effective_efficiency"), effective, rel_tol),
            "stored %r vs recomputed %.12g" % (led.get("effective_efficiency"), effective),
        )
    )
    checks.append(
        _check(
            "%s.identity_waste" % name,
            _close(led.get("waste_domain_s"), waste_domain_s, rel_tol, abs_tol),
            "stored %r vs recomputed %.12g" % (led.get("waste_domain_s"), waste_domain_s),
        )
    )
    checks.append(
        _check(
            "%s.identity_t_serial" % name,
            _close(led.get("t_serial_s"), t_serial_s, rel_tol, abs_tol),
            "stored %r vs recomputed %.12g" % (led.get("t_serial_s"), t_serial_s),
        )
    )

    stored_busy = led.get("busy_domain_s")
    stored_alloc = led.get("allocated_domain_s")
    internal_ok = (
        _finite(stored_busy)
        and _finite(stored_alloc)
        and float(stored_alloc) > 0.0
        and _close(float(stored_busy) / float(stored_alloc), led.get("utilisation"), rel_tol)
    )
    checks.append(
        _check(
            "%s.ratio_internal" % name,
            internal_ok,
            "busy/allocated stored columns must reproduce the stored utilisation "
            "(busy=%r allocated=%r utilisation=%r)"
            % (stored_busy, stored_alloc, led.get("utilisation")),
        )
    )

    # ---- reference-implementation units
    ref_alloc_domain_s = float(domains) * float(window)
    ref_busy_domain_s = busy_core_s / float(cores)
    recomputed["reference_allocated_domain_s"] = ref_alloc_domain_s
    recomputed["reference_busy_domain_s"] = ref_busy_domain_s
    alloc_unit_ok = _close(stored_alloc, ref_alloc_domain_s, rel_tol, abs_tol)
    busy_unit_ok = _close(stored_busy, ref_busy_domain_s, rel_tol, abs_tol)
    checks.append(
        _check(
            "%s.unit_allocated_domain_s" % name,
            alloc_unit_ok,
            "stored %r vs reference implementation %.12g" % (stored_alloc, ref_alloc_domain_s),
            emit=False,
        )
    )
    checks.append(
        _check(
            "%s.unit_busy_domain_s" % name,
            busy_unit_ok,
            "stored %r vs reference implementation %.12g" % (stored_busy, ref_busy_domain_s),
            emit=False,
        )
    )
    if not (alloc_unit_ok and busy_unit_ok):
        factor_alloc = float(stored_alloc) / ref_alloc_domain_s if ref_alloc_domain_s else math.inf
        factor_busy = float(stored_busy) / ref_busy_domain_s if ref_busy_domain_s else math.inf
        waste_pct_from_stored = (
            100.0 * float(led.get("waste_domain_s", 0.0)) / float(stored_alloc)
            if _finite(stored_alloc) and float(stored_alloc)
            else math.inf
        )
        waste_pct_reference = 100.0 * waste_domain_s / ref_alloc_domain_s
        recomputed["unit_factor_allocated"] = factor_alloc
        recomputed["unit_factor_busy"] = factor_busy
        recomputed["waste_pct_from_stored_columns"] = waste_pct_from_stored
        recomputed["waste_pct_reference_units"] = waste_pct_reference
        findings.append(
            _finding(
                "%s.component_columns_not_reference_units" % name,
                "high",
                True,
                "stored busy/allocated columns are not in the reference implementation's units",
                "the reference implementation stores allocated_domain_s = domains x window and "
                "busy_domain_s = cpu_total / cores (domain-seconds); this artifact stores "
                "core-seconds, i.e. both columns are larger by exactly the core count "
                "(allocated x%.6g, busy x%.6g).  The three headline columns agree, but any "
                "quantity that mixes the stored columns with waste_domain_s inherits the "
                "factor: waste as a percentage of allocated is %.4f%% from the stored columns "
                "against %.4f%% in reference units."
                % (factor_alloc, factor_busy, waste_pct_from_stored, waste_pct_reference),
                {
                    "cores": cores,
                    "stored_allocated_domain_s": stored_alloc,
                    "reference_allocated_domain_s": ref_alloc_domain_s,
                    "stored_busy_domain_s": stored_busy,
                    "reference_busy_domain_s": ref_busy_domain_s,
                    "waste_pct_from_stored_columns": waste_pct_from_stored,
                    "waste_pct_reference_units": waste_pct_reference,
                },
                check_id=[
                    "%s.unit_allocated_domain_s" % name,
                    "%s.unit_busy_domain_s" % name,
                ],
            )
        )

    # ---- node class
    ncr = block.get("node_class_record")
    node_class = block.get("node_class")
    nc_ok = node_class in GENERIC_CLASSES
    checks.append(
        _check(
            "%s.node_class_label" % name,
            nc_ok,
            "node_class must be one of %r (got %r)" % (GENERIC_CLASSES, node_class),
        )
    )
    node_class_verifiable = False
    node_class_unit_ok = True
    if isinstance(ncr, dict):
        kb = ncr.get("mem_total_kb")
        thr = ncr.get("threshold_kb")
        if _is_int(kb) and kb > 0 and _is_int(thr) and thr > 0:
            expected = "slow" if kb >= thr else "fast"
            rule_ok = expected == ncr.get("node_class") == node_class
            checks.append(
                _check(
                    "%s.node_class_rule" % name,
                    rule_ok,
                    "MemTotal_kb=%r threshold_kb=%r -> %s (record %r, block %r)"
                    % (kb, thr, expected, ncr.get("node_class"), node_class),
                    emit=False,
                )
            )
            if not rule_ok:
                findings.append(
                    _finding(
                        "%s.node_class_rule" % name,
                        "high",
                        True,
                        "node class does not follow from the recorded memory figures",
                        "MemTotal_kb=%r threshold_kb=%r implies %s" % (kb, thr, expected),
                        check_id="%s.node_class_rule" % name,
                    )
                )
            gb = ncr.get("mem_total_gb_decimal")
            if _finite(gb):
                true_gb = float(kb) * KIB / 1e9
                unit_rel = _rel(float(gb), true_gb)
                recomputed["mem_total_gb_true_decimal"] = true_gb
                recomputed["mem_total_gb_reported"] = float(gb)
                recomputed["mem_total_gb_rel_error"] = unit_rel
                node_class_unit_ok = unit_rel <= 1e-6
                checks.append(
                    _check(
                        "%s.node_class_memory_unit" % name,
                        node_class_unit_ok,
                        "reported %r GB vs kernel-unit conversion %.6f GB" % (gb, true_gb),
                        emit=False,
                    )
                )
                if not node_class_unit_ok:
                    band_lo_kb = float(thr) / 1.024
                    findings.append(
                        _finding(
                            "%s.node_class_memory_unit" % name,
                            "medium",
                            False,
                            "memory figure labelled as decimal GB is the kernel kB count over 1e6",
                            "the kernel reports MemTotal in kB (1024-byte units), so the "
                            "decimal-GB value is MemTotal_kb x 1024 / 1e9 = %.6f GB, not the "
                            "reported %.6f GB (relative error %.4f%%).  The class rule itself "
                            "works in kB and is unaffected for the recorded hosts, but a consumer "
                            "that applies a decimal-GB threshold to the reported field disagrees "
                            "with the kB rule for MemTotal_kb in [%.0f, %.0f)."
                            % (true_gb, float(gb), 100.0 * unit_rel, band_lo_kb, float(thr)),
                            {
                                "mem_total_kb": kb,
                                "reported_gb_decimal": float(gb),
                                "true_gb_decimal": true_gb,
                                "rel_error": unit_rel,
                                "disagreement_band_kb": [band_lo_kb, float(thr)],
                            },
                            check_id="%s.node_class_memory_unit" % name,
                        )
                    )
            if float(kb) > 1.5 * float(thr) and not block.get("node_class_caveat"):
                findings.append(
                    _finding(
                        "%s.node_class_far_above_threshold" % name,
                        "medium",
                        False,
                        "memory heuristic labels a host far above the threshold without a caveat",
                        "MemTotal_kb=%r is %.2fx the threshold; the label is a memory-only "
                        "heuristic and must not be read as a fleet batch class"
                        % (kb, float(kb) / float(thr)),
                    )
                )
            node_class_verifiable = rule_ok and node_class_unit_ok
        else:
            checks.append(
                _check(
                    "%s.node_class_record_fields" % name,
                    False,
                    "node_class_record needs positive integer mem_total_kb and threshold_kb "
                    "(got %r, %r)" % (kb, thr),
                    emit=False,
                )
            )
            findings.append(
                _finding(
                    "%s.node_class_record_fields" % name,
                    "high",
                    True,
                    "node-class record lacks usable memory figures",
                    "mem_total_kb=%r threshold_kb=%r" % (kb, thr),
                    check_id="%s.node_class_record_fields" % name,
                )
            )
    else:
        checks.append(
            _check(
                "%s.node_class_record_present" % name,
                False,
                "node_class is asserted without the record that would allow recomputation",
                emit=False,
            )
        )
        findings.append(
            _finding(
                "%s.node_class_record_missing" % name,
                "medium",
                False,
                "node class asserted without its record",
                "the label cannot be recomputed from the evidence; the memory figures and the "
                "threshold are absent",
                check_id="%s.node_class_record_present" % name,
            )
        )
    readiness.append(
        _readiness(
            "%s.node_class_verifiable" % name,
            node_class_verifiable,
            "node class must be recomputable from the record and its memory unit must be correct",
        )
    )

    # ---- item thread caps
    item_defs = block.get("items")
    caps: list[int] = []
    caps_known = isinstance(item_defs, list) and len(item_defs) > 0
    if caps_known:
        for definition in item_defs:
            params = definition.get("params") if isinstance(definition, dict) else None
            threads = params.get("threads", 1) if isinstance(params, dict) else 1
            if _is_int(threads) and threads >= 1:
                caps.append(int(threads))
            else:
                caps_known = False
                break
    max_cap = max(caps) if caps_known and caps else None
    recomputed["item_thread_caps"] = caps if caps_known else None
    recomputed["max_item_threads"] = max_cap
    checks.append(
        _check(
            "%s.item_definitions_present" % name,
            caps_known,
            "item definitions with thread caps are required to audit the denominator",
            emit=False,
        )
    )
    if not caps_known:
        findings.append(
            _finding(
                "%s.item_definitions_missing" % name,
                "medium",
                False,
                "item definitions (parameters and thread caps) are absent",
                "the ledger denominator cannot be cross-checked against the threads the items "
                "were allowed to use",
                check_id="%s.item_definitions_present" % name,
            )
        )
    else:
        cap_ok = max_cap is not None and max_cap <= cores
        checks.append(
            _check(
                "%s.item_caps_within_cores" % name,
                cap_ok,
                "max item thread cap %r must not exceed ledger cores %r" % (max_cap, cores),
                emit=False,
            )
        )
        if not cap_ok:
            findings.append(
                _finding(
                    "%s.item_caps_exceed_cores" % name,
                    "high",
                    True,
                    "an item may use more threads than the ledger's core count",
                    "max item thread cap %r > cores %r" % (max_cap, cores),
                    check_id="%s.item_caps_within_cores" % name,
                )
            )
        elif max_cap < cores:
            findings.append(
                _finding(
                    "%s.item_caps_below_cores" % name,
                    "low",
                    False,
                    "items are capped below the ledger core count",
                    "max item thread cap %d < cores %d, so part of the counted allocation is "
                    "idle by construction" % (max_cap, cores),
                )
            )
    readiness.append(
        _readiness(
            "%s.item_caps_recorded" % name,
            bool(caps_known and max_cap is not None and max_cap <= cores),
            "item thread caps must be recorded and must not exceed the ledger core count",
        )
    )

    # ---- job envelope
    envelope_ok = isinstance(envelope, dict) and bool(envelope)
    env_fields_ok = False
    if envelope_ok:
        req = envelope.get("request_cpus")
        job_wall = envelope.get("wall_s")
        waited = envelope.get("waited_s")
        rc = envelope.get("rc")
        env_fields_ok = (
            _is_int(req)
            and req >= 1
            and _finite(job_wall)
            and float(job_wall) > 0.0
            and _finite(waited)
            and float(waited) >= 0.0
            and _is_int(rc)
        )
        checks.append(
            _check(
                "%s.envelope_fields" % name,
                env_fields_ok,
                "envelope needs request_cpus>=1, wall_s>0, waited_s>=0 and an integer rc "
                "(got %r, %r, %r, %r)" % (req, job_wall, waited, rc),
                severity="medium",
                blocking=False,
            )
        )
    else:
        checks.append(
            _check(
                "%s.envelope_present" % name,
                False,
                "no job envelope metadata accompanies this block",
                emit=False,
            )
        )
        findings.append(
            _finding(
                "%s.envelope_missing" % name,
                "medium",
                False,
                "no job envelope metadata",
                "allocation, job wall and queue wait are absent, so the ledger cannot be read "
                "as a job-level account",
                check_id="%s.envelope_present" % name,
            )
        )
    readiness.append(
        _readiness(
            "%s.envelope_metadata" % name,
            env_fields_ok,
            "allocation, job wall, queue wait and return code must accompany the block",
        )
    )

    disclosed_ok = False
    if env_fields_ok:
        req = int(envelope["request_cpus"])
        job_wall = float(envelope["wall_s"])
        envelope_core_s = float(req) * job_wall
        recomputed["envelope_core_s"] = envelope_core_s
        recomputed["envelope_busy_fraction"] = busy_core_s / envelope_core_s
        recomputed["ledger_window_fraction_of_job_wall"] = float(window) / job_wall
        recomputed["ledger_allocated_fraction_of_envelope"] = allocated_core_s / envelope_core_s
        recomputed["allocation_consistent_utilisation"] = busy_core_s / (
            float(domains) * float(req) * float(window)
        )
        checks.append(
            _check(
                "%s.cores_within_allocation" % name,
                cores <= req,
                "ledger cores %r must not exceed the allocation %r" % (cores, req),
            )
        )
        checks.append(
            _check(
                "%s.window_within_job_wall" % name,
                float(window) <= job_wall * (1.0 + rel_tol),
                "ledger window %.6f must fit inside the job wall %.6f" % (float(window), job_wall),
            )
        )
        if cores < req:
            alloc_util = recomputed["allocation_consistent_utilisation"]
            findings.append(
                _finding(
                    "%s.cores_below_allocation" % name,
                    "high",
                    False,
                    "ledger core count is below the allocated core count",
                    "the ledger counts %d cores while the job held %d, so %d allocated cores "
                    "appear in no column; the allocation-consistent utilisation is %.6f against "
                    "the reported %.6f (ratio %.4f)"
                    % (
                        cores,
                        req,
                        req - cores,
                        alloc_util,
                        utilisation,
                        utilisation / alloc_util if alloc_util else math.inf,
                    ),
                    {
                        "ledger_cores": cores,
                        "request_cpus": req,
                        "max_item_threads": max_cap,
                    },
                )
            )
        if allocated_core_s < envelope_core_s:
            findings.append(
                _finding(
                    "%s.envelope_not_covered" % name,
                    "high",
                    False,
                    "the ledger window covers only part of the job envelope",
                    "the ledger accounts for %.1f core-seconds of the %.1f core-seconds the job "
                    "held (%.2f%%); the busy fraction over the whole envelope is %.4f%% against "
                    "the %.4f%% reported inside the window"
                    % (
                        allocated_core_s,
                        envelope_core_s,
                        100.0 * allocated_core_s / envelope_core_s,
                        100.0 * busy_core_s / envelope_core_s,
                        100.0 * utilisation,
                    ),
                    {
                        "ledger_allocated_core_s": allocated_core_s,
                        "envelope_core_s": envelope_core_s,
                        "job_wall_s": job_wall,
                        "window_s": float(window),
                    },
                )
            )
        disclosed = {k: led.get(k, block.get(k)) for k in ENVELOPE_DISCLOSURE_KEYS}
        disclosed_ok = (
            _finite(disclosed["envelope_core_s"])
            and _finite(disclosed["envelope_busy_fraction"])
            and _close(disclosed["envelope_core_s"], envelope_core_s, rel_tol)
            and _close(
                disclosed["envelope_busy_fraction"],
                busy_core_s / envelope_core_s,
                rel_tol,
            )
        )
        checks.append(
            _check(
                "%s.envelope_disclosed" % name,
                disclosed_ok,
                "the ledger must disclose %s (expected %.6f and %.6f, got %r)"
                % (
                    ", ".join(ENVELOPE_DISCLOSURE_KEYS),
                    envelope_core_s,
                    busy_core_s / envelope_core_s,
                    disclosed,
                ),
                severity="medium",
                blocking=False,
            )
        )
        readiness.append(
            _readiness(
                "%s.cores_equal_allocation" % name,
                cores == req,
                "the ledger core count must equal the allocated core count (%r vs %r)"
                % (cores, req),
            )
        )
    else:
        readiness.append(
            _readiness(
                "%s.cores_equal_allocation" % name,
                False,
                "cannot compare the ledger core count with an absent allocation",
            )
        )
    readiness.append(
        _readiness(
            "%s.envelope_disclosed" % name,
            disclosed_ok,
            "the ledger must disclose the envelope account (%s)" % ", ".join(ENVELOPE_DISCLOSURE_KEYS),
        )
    )

    arch = block.get("arch")
    arch_ok = isinstance(arch, str) and bool(arch)
    checks.append(
        _check(
            "%s.arch_present" % name,
            arch_ok,
            "instruction-set family is required (got %r)" % (arch,),
            emit=False,
        )
    )
    if not arch_ok:
        findings.append(
            _finding(
                "%s.arch_missing" % name,
                "medium",
                False,
                "instruction-set family not recorded",
                "readings from different instruction-set families must never be compared as "
                "batch classes",
                check_id="%s.arch_present" % name,
            )
        )
    readiness.append(
        _readiness(
            "%s.arch_recorded" % name,
            arch_ok,
            "the instruction-set family must be recorded with the timings",
        )
    )

    return _finish(name, checks, findings, recomputed, readiness)


# ------------------------------------------------------------------ static scan
def _function_body(text: str, name: str) -> str:
    match = re.search(r"^def %s\(" % re.escape(name), text, flags=re.MULTILINE)
    if not match:
        return ""
    rest = text[match.end() :]
    nxt = re.search(r"^(def |class |_[A-Z_]+ = )", rest, flags=re.MULTILINE)
    return rest[: nxt.start()] if nxt else rest


def static_scan(text: str) -> dict:
    """Structural checks on the retest harness source (no execution)."""
    _PENDING.clear()
    checks: list[dict] = []
    findings: list[dict] = []
    identity_lines = [
        line for line in text.splitlines() if 'ckpt["items"]' in line or "ckpt['items']" in line
    ]
    guarded = any(("params" in line or "threads" in line) for line in identity_lines)
    checks.append(
        _check(
            "harness.resume_identity_covers_params",
            guarded,
            "checkpoint identity lines: %r" % (identity_lines,),
            emit=False,
        )
    )
    if identity_lines and not guarded:
        findings.append(
            _finding(
                "harness.resume_identity_id_only",
                "low",
                False,
                "checkpoint resume identity compares item ids only",
                "a rerun with a different thread count or item parameters reuses summaries "
                "measured under the earlier configuration, so a resumed ledger can mix "
                "incompatible measurements",
                check_id="harness.resume_identity_covers_params",
            )
        )
    gemm_body = _function_body(text, "_run_gemm")
    forces_single = "torch.set_num_threads(1)" in gemm_body
    checks.append(
        _check(
            "harness.gemm_threads_configurable",
            not forces_single,
            "the GEMM item must not hard-code its own thread count",
            emit=False,
        )
    )
    if forces_single:
        findings.append(
            _finding(
                "harness.gemm_threads_hardcoded",
                "low",
                False,
                "the GEMM item hard-codes a single thread",
                "the item ignores the run-level thread argument, so the ledger core count can "
                "exceed what any item may use",
                check_id="harness.gemm_threads_configurable",
            )
        )
    suboff_body = _function_body(text, "_run_suboff")
    uses_params_threads = 'params.get("threads"' in suboff_body
    checks.append(
        _check(
            "harness.suboff_threads_from_run_argument",
            not uses_params_threads,
            "the SUBOFF item should take its thread count from the run argument",
            emit=False,
        )
    )
    if uses_params_threads:
        findings.append(
            _finding(
                "harness.item_threads_from_item_params",
                "low",
                False,
                "item thread counts come from the item parameters, not the run argument",
                "the run-level thread argument only sets the ledger denominator, so the "
                "denominator and the item thread caps can diverge",
                check_id="harness.suboff_threads_from_run_argument",
            )
        )
    has_foreign_load = "foreign_load" in text or "/proc/stat" in text
    checks.append(
        _check(
            "harness.foreign_load_sampled",
            has_foreign_load,
            "a shared host needs a foreign-load indicator next to the timings",
            emit=False,
        )
    )
    if not has_foreign_load:
        findings.append(
            _finding(
                "harness.no_foreign_load_indicator",
                "medium",
                False,
                "no foreign-load indicator is recorded with the timings",
                "when the visible CPU set is larger than the allocation, the timings can be "
                "perturbed by other work on the host and nothing in the result shows it",
                check_id="harness.foreign_load_sampled",
            )
        )
    return _finish("harness", checks, findings, {}, [])


# ------------------------------------------------------------------- document
def _blocks(doc: Any) -> list[tuple[str, Any, Any]]:
    """Return (name, block, envelope) triples found in an evidence document."""
    out: list[tuple[str, Any, Any]] = []
    if not isinstance(doc, dict):
        return out
    if isinstance(doc.get("ledger"), dict):
        out.append(("result", doc, doc.get("envelope")))
    for key in ("result", "container_smoke"):
        if isinstance(doc.get(key), dict):
            envelope = doc.get("remote_job") if key == "result" else None
            out.append((key, doc[key], envelope))
    return out


def _comparability(blocks: list[tuple[str, Any, Any]]) -> dict:
    archs = {name: (block or {}).get("arch") for name, block, _ in blocks}
    classes = {name: (block or {}).get("node_class") for name, block, _ in blocks}
    same_arch_pairs = []
    for i, (name_a, _, _) in enumerate(blocks):
        for name_b, _, _ in blocks[i + 1 :]:
            if archs.get(name_a) and archs.get(name_a) == archs.get(name_b):
                if classes.get(name_a) != classes.get(name_b):
                    same_arch_pairs.append([name_a, name_b])
    return {
        "arch_by_block": archs,
        "node_class_by_block": classes,
        "same_arch_opposite_class_pairs": same_arch_pairs,
        "batch_class_claim_supported": bool(same_arch_pairs),
        "reason": "a batch-class claim needs two blocks with the same instruction-set family "
        "and different node classes",
    }


def audit(doc: Any, harness_text: str | None = None) -> dict:
    blocks = _blocks(doc)
    block_reports: dict[str, Any] = {}
    all_findings: list[dict] = []
    all_checks: list[dict] = []
    readiness: list[dict] = []
    if not blocks:
        all_findings.append(
            _finding(
                "document.no_blocks",
                "high",
                True,
                "no auditable block found",
                "expected a harness result object or a result/container_smoke sub-block",
            )
        )
    for name, block, envelope in blocks:
        report = _audit_block(name, block, envelope)
        block_reports[name] = report
        all_findings.extend(report["findings"])
        all_checks.extend(report["checks"])
        readiness.extend(report["readiness"])
    static = None
    if harness_text is not None:
        static = static_scan(harness_text)
        all_findings.extend(static["findings"])
        all_checks.extend(static["checks"])
    comparability = _comparability(blocks)
    verdict = "FAIL" if any(f["blocking"] for f in all_findings) else "PASS"
    readiness.append(
        _readiness("document.verdict_pass", verdict == "PASS", "the artifact verdict must be PASS")
    )
    claim_readiness = (
        "READY" if all(entry["ok"] for entry in readiness) else "NOT_READY"
    )
    severity_rank = {"high": 0, "medium": 1, "low": 2, "info": 3}
    all_findings.sort(key=lambda f: (severity_rank.get(f["severity"], 9), f["id"]))
    return {
        "schema": SCHEMA,
        "tool": TOOL,
        "verdict": verdict,
        "claim_readiness": claim_readiness,
        "readiness": readiness,
        "readiness_reasons": [
            "%s: %s" % (r["id"], r["detail"]) for r in readiness if not r["ok"]
        ],
        "n_checks": len(all_checks),
        "n_failed_checks": sum(1 for c in all_checks if not c["ok"]),
        "n_findings": len(all_findings),
        "n_blocking_findings": sum(1 for f in all_findings if f["blocking"]),
        "findings": all_findings,
        "checks": all_checks,
        "blocks": block_reports,
        "static_scan": static,
        "comparability": comparability,
        "not_run": [
            "the audited artifact was not re-executed on its original host class",
            "checkpoint resume bit-identity was not re-verified",
            "prose claims in the accompanying document were not machine-checked",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--evidence", required=True, help="evidence or result JSON file")
    parser.add_argument("--harness", default=None, help="retest harness source for the static scan")
    parser.add_argument("--out", default=None, help="write the audit report JSON here")
    parser.add_argument("--quiet", action="store_true", help="print only the verdict lines")
    args = parser.parse_args(argv)

    try:
        doc = load_json_strict(args.evidence)
    except Exception as exc:  # fail closed: an unparsable artifact is not a pass
        report = {
            "schema": SCHEMA,
            "tool": TOOL,
            "verdict": "FAIL",
            "claim_readiness": "NOT_READY",
            "parse_error": "%s: %s" % (type(exc).__name__, exc),
        }
        if args.out:
            Path(args.out).write_text(
                json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
            )
        print("verdict=FAIL claim_readiness=NOT_READY parse_error=%s" % (report["parse_error"],))
        return 2

    harness_text = None
    if args.harness:
        harness_text = Path(args.harness).read_text(encoding="utf-8", errors="replace")
    report = audit(doc, harness_text)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if not args.quiet:
        for finding in report["findings"]:
            print(
                "[%s]%s %s: %s"
                % (
                    finding["severity"],
                    " blocking" if finding["blocking"] else "",
                    finding["id"],
                    finding["title"],
                )
            )
    print(
        "verdict=%s claim_readiness=%s checks=%d failed=%d findings=%d blocking=%d"
        % (
            report["verdict"],
            report["claim_readiness"],
            report["n_checks"],
            report["n_failed_checks"],
            report["n_findings"],
            report["n_blocking_findings"],
        )
    )
    return 0 if (report["verdict"] == "PASS" and report["claim_readiness"] == "READY") else 1


if __name__ == "__main__":
    sys.exit(main())
