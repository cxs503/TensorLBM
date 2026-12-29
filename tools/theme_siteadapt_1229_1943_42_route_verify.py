#!/usr/bin/env python3
"""Fail-closed verifier for production common-GEMM route evidence.

The production fast path records the *requested* dispatcher name
(``TENSORLBM_GEMM_MM``) in its run summary.  A silent fallback - kernel not
built, ``K``/``R`` above the kernel contract, unsupported dtype, non-contiguous
output - therefore still produces a summary that says ``smallk``.  This verifier
closes that gap: it accepts only evidence that carries *executed* kernel counts
per collision product, a thread observation, repeated interleaved timings, and
digests that it recomputes from the stored raw data.

Every violation is reported as ``{"code", "where", "detail"}`` and the CLI exits
non-zero when the list is non-empty.  ``normalize_published`` maps the older
single-shot route evidence onto the same record so that it can be judged against
this contract instead of being silently accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

SCHEMA = "theme-siteadapt-route-audit/1"
BACKENDS = ("torch", "smallk")
#: the two collision products of the production fast path, as (label, R, K)
PRODUCTION_PRODUCTS = (("P_f", 4, 19), ("M_packed", 19, 29))
DEFAULT_MIN_REPS = 3
DEFAULT_THREAD_SLACK = 4
DEFAULT_MIN_EFFECT_RATIO = 1.2


def _violation(code: str, where: str, detail: str) -> dict:
    return {"code": code, "where": where, "detail": detail}


def ct_digest(ct) -> str:
    """Canonical SHA-256 of a ``[[step, C_T], ...]`` history."""
    array = np.ascontiguousarray(np.asarray(ct, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()


def max_rel_diff(a, b) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError("drag histories have different shapes")
    denominator = np.maximum(np.abs(left), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(left - right) / denominator))


def _parse_key(key: str):
    try:
        left, right = key.split("@")
        r, k = (int(v) for v in left.split("x"))
        k2, n = (int(v) for v in right.split("x"))
    except (ValueError, AttributeError):
        return None
    if k != k2:
        return None
    return r, k, n


def _median(values):
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def verify(
    evidence: dict,
    *,
    min_reps: int = DEFAULT_MIN_REPS,
    thread_slack: int = DEFAULT_THREAD_SLACK,
    require_source_match: bool = False,
    root: Path | None = None,
) -> list[dict]:
    """Return the list of contract violations (empty means the evidence passes)."""
    out: list[dict] = []
    if not isinstance(evidence, dict) or evidence.get("schema") != SCHEMA:
        return [_violation("schema", "evidence", f"expected schema {SCHEMA!r}")]

    products = evidence.get("products")
    expected_products = [{"label": label, "R": r, "K": k} for label, r, k in PRODUCTION_PRODUCTS]
    if products != expected_products:
        out.append(
            _violation(
                "product_contract",
                "evidence.products",
                f"expected {expected_products}, got {products!r}",
            )
        )

    config = evidence.get("config") or {}
    threads_requested = config.get("threads")
    if not isinstance(threads_requested, int) or isinstance(threads_requested, bool) or threads_requested < 1:
        out.append(_violation("config", "evidence.config.threads", f"invalid {threads_requested!r}"))

    arms = evidence.get("arms")
    if not isinstance(arms, list):
        return out + [_violation("arms", "evidence.arms", "arms must be a list")]
    by_backend = {}
    for index, arm in enumerate(arms):
        if not isinstance(arm, dict) or arm.get("backend_requested") not in BACKENDS:
            out.append(_violation("arm", f"arms[{index}]", f"unknown backend {arm!r}"[:120]))
            continue
        by_backend.setdefault(arm["backend_requested"], arm)
    for backend in BACKENDS:
        if backend not in by_backend:
            out.append(_violation("arm_missing", "evidence.arms", f"no arm for {backend}"))

    seen_ids: set[str] = set()
    field_digests: dict[str, list[str]] = {}
    ct_histories: dict[str, list] = {}
    timing: dict[str, list[float]] = {}
    pair_data: dict[str, dict[str, float]] = {}
    probe_seen: dict[str, bool] = {backend: False for backend in BACKENDS}

    for backend, arm in by_backend.items():
        runs = arm.get("runs")
        if not isinstance(runs, list) or not runs:
            out.append(_violation("runs", f"arms[{backend}]", "no runs recorded"))
            continue
        for run_index, run in enumerate(runs):
            where = f"arms[{backend}].runs[{run_index}]"
            if not isinstance(run, dict):
                out.append(_violation("run", where, "run must be an object"))
                continue
            run_id = run.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                out.append(_violation("run_id", where, f"invalid run_id {run_id!r}"))
            elif run_id in seen_ids:
                out.append(_violation("duplicate_run_id", where, f"run_id {run_id!r} repeated"))
            else:
                seen_ids.add(run_id)
            if run.get("returncode") != 0:
                out.append(_violation("run_failed", where, f"returncode {run.get('returncode')!r}"))

            mode = run.get("mode")
            if mode not in ("timing", "probe"):
                out.append(_violation("run_mode", where, f"unknown mode {mode!r}"))
            ms = run.get("ms_per_step")
            if not _finite_number(ms) or ms <= 0.0:
                out.append(_violation("non_finite", where, f"ms_per_step {ms!r}"))
            elif mode == "timing":
                timing.setdefault(backend, []).append(float(ms))
                pair_id = run.get("pair_id")
                if isinstance(pair_id, str) and pair_id:
                    pair_data.setdefault(pair_id, {})[backend] = float(ms)

            field = run.get("field")
            if not isinstance(field, dict) or not isinstance(field.get("sha256"), str):
                out.append(_violation("field", where, "field digest missing"))
            else:
                if field.get("finite") is not True:
                    out.append(_violation("non_finite", where, "field is not finite"))
                field_digests.setdefault(backend, []).append(field["sha256"])

            ct = run.get("ct")
            if not isinstance(ct, list) or not ct:
                out.append(_violation("ct", where, "drag history missing"))
            else:
                try:
                    array = np.asarray(ct, dtype=np.float64)
                except (TypeError, ValueError):
                    array = None
                if array is None or array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 1:
                    out.append(_violation("ct", where, "drag history must be [[step, C_T], ...]"))
                elif not np.all(np.isfinite(array)):
                    out.append(_violation("non_finite", where, "drag history has non-finite values"))
                else:
                    ct_histories.setdefault(backend, []).append(array)
                    if run.get("ct_sha256") != ct_digest(array):
                        out.append(
                            _violation(
                                "ct_digest_mismatch",
                                where,
                                "stored ct_sha256 does not match the stored history",
                            )
                        )

            kernel_calls = run.get("kernel_calls")
            if mode == "probe":
                probe_seen[backend] = True
                if not isinstance(kernel_calls, dict):
                    out.append(_violation("executed_kernel_missing", where, "no executed-kernel counts"))
                else:
                    parsed = {key: _parse_key(key) for key in kernel_calls}
                    for label, r, k in PRODUCTION_PRODUCTS:
                        matches = [
                            key
                            for key, shape in parsed.items()
                            if shape is not None and shape[0] == r and shape[1] == k
                        ]
                        if backend == "smallk":
                            if not matches:
                                out.append(
                                    _violation(
                                        "route_incomplete",
                                        where,
                                        f"no executed-kernel record for product {label} ({r}x{k})",
                                    )
                                )
                                continue
                            for key in matches:
                                record = kernel_calls[key]
                                if not isinstance(record, dict) or record.get("used", 0) < 1:
                                    out.append(
                                        _violation(
                                            "executed_kernel_missing",
                                            where,
                                            f"product {label} fell back to the torch path ({record!r})",
                                        )
                                    )
                        else:
                            for key in matches:
                                record = kernel_calls[key]
                                if isinstance(record, dict) and record.get("used", 0) > 0:
                                    out.append(
                                        _violation(
                                            "route_contaminated",
                                            where,
                                            f"torch arm executed the kernel for {label} ({record!r})",
                                        )
                                    )
                peak = run.get("threads_peak")
                if not isinstance(peak, int) or isinstance(peak, bool) or peak < 1:
                    out.append(_violation("thread_observation_missing", where, f"threads_peak {peak!r}"))
                elif isinstance(threads_requested, int) and peak > threads_requested + thread_slack:
                    out.append(
                        _violation(
                            "thread_contract",
                            where,
                            f"peak threads {peak} exceed requested {threads_requested} + slack {thread_slack}",
                        )
                    )

    for backend in BACKENDS:
        if backend in by_backend and not probe_seen[backend]:
            out.append(
                _violation("executed_kernel_missing", f"arms[{backend}]", "no probe run with executed counts")
            )

    comparison = evidence.get("comparison")
    if not isinstance(comparison, dict):
        out.append(_violation("comparison", "evidence.comparison", "comparison block missing"))
        comparison = {}

    all_fields = [digest for digests in field_digests.values() for digest in digests]
    if all_fields:
        fields_equal = len(set(all_fields)) == 1
        if comparison.get("field_sha256_equal_all") is not fields_equal:
            out.append(
                _violation(
                    "field_claim_mismatch",
                    "evidence.comparison.field_sha256_equal_all",
                    f"claim {comparison.get('field_sha256_equal_all')!r} but recomputed {fields_equal}",
                )
            )
    ct_all = [array for arrays in ct_histories.values() for array in arrays]
    if ct_all:
        digests = {ct_digest(array) for array in ct_all}
        ct_equal = len(digests) == 1
        if comparison.get("ct_sha256_equal_all") is not ct_equal:
            out.append(
                _violation(
                    "ct_claim_mismatch",
                    "evidence.comparison.ct_sha256_equal_all",
                    f"claim {comparison.get('ct_sha256_equal_all')!r} but recomputed {ct_equal}",
                )
            )
        if len(ct_all) > 1:
            reference = ct_all[0]
            try:
                recomputed = max(max_rel_diff(reference[:, 1], other[:, 1]) for other in ct_all[1:])
            except ValueError as exc:
                out.append(_violation("ct", "evidence.comparison", str(exc)))
            else:
                claimed = comparison.get("ct_max_rel_diff")
                if not _finite_number(claimed) or abs(float(claimed) - recomputed) > 1e-15:
                    out.append(
                        _violation(
                            "ct_claim_mismatch",
                            "evidence.comparison.ct_max_rel_diff",
                            f"claim {claimed!r} but recomputed {recomputed!r}",
                        )
                    )

    recomputed_pairs = {
        pair_id: entry
        for pair_id, entry in sorted(pair_data.items())
        if "torch" in entry and "smallk" in entry and entry["smallk"] > 0
    }
    pair_ratios = [entry["torch"] / entry["smallk"] for entry in recomputed_pairs.values()]
    timing_summary = comparison.get("timing")
    if not isinstance(timing_summary, dict):
        timing_summary = {}
    claimed_pairs = timing_summary.get("pairs")
    if pair_ratios or claimed_pairs:
        if not isinstance(claimed_pairs, list) or len(claimed_pairs) != len(pair_ratios):
            out.append(
                _violation(
                    "pairing_claim_mismatch",
                    "comparison.timing.pairs",
                    "claimed %r pairs, recomputed %d" % (
                        len(claimed_pairs) if isinstance(claimed_pairs, list) else claimed_pairs,
                        len(pair_ratios),
                    ),
                )
            )
        else:
            for row in claimed_pairs:
                if not isinstance(row, dict):
                    out.append(_violation("pairing_claim_mismatch", "comparison.timing.pairs", "malformed row"))
                    continue
                entry = recomputed_pairs.get(row.get("pair_id"))
                if entry is None:
                    out.append(
                        _violation(
                            "pairing_claim_mismatch",
                            "comparison.timing.pairs",
                            "unknown pair_id %r" % (row.get("pair_id"),),
                        )
                    )
                    continue
                for backend in BACKENDS:
                    claimed_ms = row.get(backend + "_ms")
                    if not _finite_number(claimed_ms) or abs(float(claimed_ms) - entry[backend]) > 1e-9:
                        out.append(
                            _violation(
                                "pairing_claim_mismatch",
                                "comparison.timing.pairs.%s.%s_ms" % (row.get("pair_id"), backend),
                                "claim %r but recomputed %r" % (claimed_ms, entry[backend]),
                            )
                        )
                ratio = entry["torch"] / entry["smallk"]
                claimed_ratio = row.get("ratio")
                if not _finite_number(claimed_ratio) or abs(float(claimed_ratio) - ratio) > 1e-9:
                    out.append(
                        _violation(
                            "pairing_claim_mismatch",
                            "comparison.timing.pairs.%s.ratio" % (row.get("pair_id"),),
                            "claim %r but recomputed %r" % (claimed_ratio, ratio),
                        )
                    )
            for key, recomputed in (
                ("n_pairs", len(pair_ratios)),
                ("paired_ratio_median", _median(pair_ratios)),
                ("paired_smallk_faster", sum(1 for value in pair_ratios if value > 1.0)),
            ):
                claimed = timing_summary.get(key)
                if isinstance(recomputed, int) and not isinstance(recomputed, bool):
                    ok = claimed == recomputed
                else:
                    ok = _finite_number(claimed) and abs(float(claimed) - recomputed) <= 1e-9
                if not ok:
                    out.append(
                        _violation(
                            "pairing_claim_mismatch",
                            "comparison.timing.%s" % key,
                            "claim %r but recomputed %r" % (claimed, recomputed),
                        )
                    )

    for backend in BACKENDS:
        runs = timing.get(backend, [])
        if len(runs) < min_reps:
            out.append(
                _violation(
                    "timing_repetitions",
                    f"arms[{backend}]",
                    f"{len(runs)} timing runs recorded, {min_reps} required",
                )
            )
    summary = comparison.get("timing")
    if not isinstance(summary, dict):
        out.append(_violation("timing_summary", "evidence.comparison.timing", "timing summary missing"))
    else:
        for backend in BACKENDS:
            entry = summary.get(backend)
            runs = timing.get(backend, [])
            if not isinstance(entry, dict) or not runs:
                out.append(_violation("timing_summary", f"comparison.timing.{backend}", "missing"))
                continue
            for key, recomputed in (
                ("median_ms", _median(runs)),
                ("min_ms", float(min(runs))),
                ("max_ms", float(max(runs))),
            ):
                claimed = entry.get(key)
                if not _finite_number(claimed) or abs(float(claimed) - recomputed) > 1e-9:
                    out.append(
                        _violation(
                            "timing_claim_mismatch",
                            f"comparison.timing.{backend}.{key}",
                            f"claim {claimed!r} but recomputed {recomputed!r}",
                        )
                    )
        if "torch" in timing and "smallk" in timing and timing["torch"] and timing["smallk"]:
            ratio = _median(timing["torch"]) / _median(timing["smallk"])
            claimed = summary.get("speedup_median_ratio")
            if not _finite_number(claimed) or abs(float(claimed) - ratio) > 1e-9:
                out.append(
                    _violation(
                        "timing_claim_mismatch",
                        "comparison.timing.speedup_median_ratio",
                        f"claim {claimed!r} but recomputed {ratio!r}",
                    )
                )
            disjoint = min(timing["torch"]) > max(timing["smallk"])
            if summary.get("ranges_disjoint") is not disjoint:
                out.append(
                    _violation(
                        "timing_claim_mismatch",
                        "comparison.timing.ranges_disjoint",
                        f"claim {summary.get('ranges_disjoint')!r} but recomputed {disjoint}",
                    )
                )
            if summary.get("speedup_supported") is True and not disjoint:
                out.append(
                    _violation(
                        "timing_claim_unsupported",
                        "comparison.timing.speedup_supported",
                        "speed-up claimed although the per-arm ranges overlap",
                    )
                )
            min_effect = summary.get("min_effect_ratio", DEFAULT_MIN_EFFECT_RATIO)
            if not _finite_number(min_effect) or float(min_effect) <= 0.0:
                out.append(
                    _violation(
                        "timing_claim_mismatch",
                        "comparison.timing.min_effect_ratio",
                        f"invalid predeclared minimum effect {min_effect!r}",
                    )
                )
            elif summary.get("speedup_supported") is True and ratio < float(min_effect):
                out.append(
                    _violation(
                        "timing_claim_unsupported",
                        "comparison.timing.speedup_supported",
                        f"median ratio {ratio} below the predeclared minimum effect {min_effect}",
                    )
                )

    micro = evidence.get("operator_micro_timing")
    if micro is not None:
        where = "evidence.operator_micro_timing"
        products_block = micro.get("products") if isinstance(micro, dict) else None
        if not isinstance(products_block, dict) or not products_block:
            out.append(_violation("micro_timing", where, "malformed block"))
        else:
            if isinstance(threads_requested, int) and micro.get("threads") != threads_requested:
                out.append(
                    _violation(
                        "micro_timing",
                        where + ".threads",
                        f"micro timing used {micro.get('threads')!r} threads, run config {threads_requested}",
                    )
                )
            for label, entry in sorted(products_block.items()):
                where = "operator_micro_timing.products.%s" % label
                if not isinstance(entry, dict):
                    out.append(_violation("micro_timing", where, "malformed product entry"))
                    continue
                medians = {}
                for backend in BACKENDS:
                    arm = entry.get(backend)
                    samples = arm.get("samples_ms") if isinstance(arm, dict) else None
                    if not isinstance(samples, list) or not samples:
                        out.append(_violation("micro_timing", where + "." + backend, "missing samples"))
                        continue
                    if not all(_finite_number(v) and v > 0 for v in samples):
                        out.append(_violation("non_finite", where + "." + backend, "invalid sample"))
                        continue
                    medians[backend] = _median(samples)
                    for key, recomputed in (
                        ("median_ms", medians[backend]),
                        ("min_ms", float(min(samples))),
                        ("max_ms", float(max(samples))),
                    ):
                        claimed = arm.get(key)
                        if not _finite_number(claimed) or abs(float(claimed) - recomputed) > 1e-5:
                            out.append(
                                _violation(
                                    "micro_timing_claim_mismatch",
                                    "%s.%s.%s" % (where, backend, key),
                                    f"claim {claimed!r} but recomputed {recomputed!r}",
                                )
                            )
                if len(medians) == 2:
                    ratio = medians["torch"] / medians["smallk"]
                    claimed = entry.get("ratio_median")
                    if not _finite_number(claimed) or abs(float(claimed) - ratio) > 1e-5:
                        out.append(
                            _violation(
                                "micro_timing_claim_mismatch",
                                where + ".ratio_median",
                                f"claim {claimed!r} but recomputed {ratio!r}",
                            )
                        )

    if require_source_match:
        base = Path(root) if root is not None else Path(".")
        digests = evidence.get("source_sha256")
        if not isinstance(digests, dict) or not digests:
            out.append(_violation("source_digest_mismatch", "evidence.source_sha256", "missing"))
        else:
            for rel, claimed in sorted(digests.items()):
                path = base / rel
                if not path.is_file():
                    out.append(_violation("source_digest_mismatch", rel, "file not found"))
                    continue
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != claimed:
                    out.append(
                        _violation("source_digest_mismatch", rel, "digest does not match this tree")
                    )
    return out


def normalize_published(result: dict, baseline: dict | None = None) -> dict:
    """Map older single-shot route evidence onto the audited record shape.

    Fields the older evidence never recorded (executed kernel counts, thread
    observation) stay ``None`` so that the contract judges them as missing
    instead of silently accepting them.
    """
    arms = []
    for arm in result.get("arms", []):
        summary = arm.get("summary") or {}
        arms.append(
            {
                "backend_requested": arm.get("backend"),
                "runs": [
                    {
                        "run_id": "published-%s" % arm.get("backend"),
                        "mode": "timing",
                        "returncode": arm.get("returncode"),
                        "ms_per_step": summary.get("ms_per_step"),
                        "ms_min": summary.get("ms_min"),
                        "field": arm.get("field"),
                        "ct": arm.get("ct"),
                        "ct_sha256": arm.get("ct_sha256"),
                        "kernel_calls": None,
                        "threads_peak": None,
                        "threads_first": None,
                    }
                ],
            }
        )
    comparison = dict(result.get("comparison") or {})
    # the older evidence uses the singular claim names
    if "field_sha256_equal" in comparison:
        comparison["field_sha256_equal_all"] = comparison.pop("field_sha256_equal")
    if "ct_sha256_equal" in comparison:
        comparison["ct_sha256_equal_all"] = comparison.pop("ct_sha256_equal")
    thread_values = set()
    for arm in result.get("arms", []):
        summary = arm.get("summary")
        if isinstance(summary, dict):
            value = summary.get("threads")
            thread_values.add(tuple(value) if isinstance(value, list) else value)
    threads = None
    if len(thread_values) == 1:
        only = next(iter(thread_values))
        if isinstance(only, tuple) and len(only) == 1 and isinstance(only[0], int):
            threads = only[0]
        elif isinstance(only, int) and not isinstance(only, bool):
            threads = only
    torch_arm = next((a for a in arms if a["backend_requested"] == "torch"), None)
    smallk_arm = next((a for a in arms if a["backend_requested"] == "smallk"), None)
    if torch_arm and smallk_arm:
        t_ms = torch_arm["runs"][0]["ms_per_step"]
        s_ms = smallk_arm["runs"][0]["ms_per_step"]
        if _finite_number(t_ms) and _finite_number(s_ms) and s_ms > 0:
            comparison["timing"] = {
                "torch": {"median_ms": float(t_ms), "min_ms": float(t_ms), "max_ms": float(t_ms)},
                "smallk": {"median_ms": float(s_ms), "min_ms": float(s_ms), "max_ms": float(s_ms)},
                "speedup_median_ratio": float(t_ms) / float(s_ms),
                "ranges_disjoint": True,
            }
    return {
        "schema": SCHEMA,
        "products": [{"label": label, "R": r, "K": k} for label, r, k in PRODUCTION_PRODUCTS],
        "config": {"threads": threads},
        "arms": arms,
        "comparison": comparison,
        "source_sha256": result.get("source_sha256"),
        "published": True,
        "published_baseline_present": baseline is not None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, help="audited evidence JSON")
    parser.add_argument("--published", type=Path, help="older route evidence JSON to judge")
    parser.add_argument("--published-baseline", type=Path)
    parser.add_argument("--min-reps", type=int, default=DEFAULT_MIN_REPS)
    parser.add_argument("--thread-slack", type=int, default=DEFAULT_THREAD_SLACK)
    parser.add_argument("--require-source-match", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if (args.evidence is None) == (args.published is None):
        parser.error("exactly one of --evidence / --published is required")

    if args.evidence is not None:
        record = json.loads(args.evidence.read_text(encoding="utf-8"))
        violations = verify(
            record,
            min_reps=args.min_reps,
            thread_slack=args.thread_slack,
            require_source_match=args.require_source_match,
            root=args.root,
        )
        subject = str(args.evidence)
    else:
        result = json.loads(args.published.read_text(encoding="utf-8"))
        baseline = (
            json.loads(args.published_baseline.read_text(encoding="utf-8"))
            if args.published_baseline is not None
            else None
        )
        violations = verify(
            normalize_published(result, baseline),
            min_reps=args.min_reps,
            thread_slack=args.thread_slack,
        )
        subject = str(args.published)

    payload = {"subject": subject, "violations": violations, "passed": not violations}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
