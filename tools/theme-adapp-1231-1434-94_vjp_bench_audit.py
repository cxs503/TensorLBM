#!/usr/bin/env python3
"""Independent adversarial audit of the merged 3-scope VJP wrapper benchmark.

Audited artifacts (merged on the main line):

* ``examples/theme-adapp-1230-1509-39_vjp_bench.py`` -- the benchmark that
  times three local autograd wrappers (``legacy`` / ``optimized`` /
  ``minimal``) and reports a ``minimal``-vs-``optimized`` backward speedup.
* ``tests/test_theme-adapp-1230-1509-39_vjp_bench.py`` -- its correctness and
  performance gate.

What this audit does (all predeclared, all measured in-process):

1. **Static contract checks.**  Does the benchmark time the shipped library
   wrapper, or local stand-ins?  Does its measurement protocol match its own
   documented protocol?  Is the performance gate self-consistent?
2. **Gradient equivalence.**  Four scopes -- the three benchmark scopes plus
   the real ``tensorlbm.mixed_ad.mixed_mm(a, x, "float32")`` -- must agree on
   the state gradient (max relative difference <= 1e-12).
3. **Autocast semantics.**  Each scope is re-run inside a CPU autocast region;
   the gradient of every scope is compared with the no-autocast reference.
4. **Controlled re-measurement.**  Warm-up, randomised scope order inside every
   block, ``blocks`` paired repetitions, median ratio with a bootstrap 95 %
   confidence interval.  The merged single-pass protocol is repeated
   ``repeat`` times to expose its run-to-run spread.
5. **Gate audit.**  The merged gate's threshold, its acceptance of regressions,
   and the pass rate it would have on the measured distribution.

The audit only adds files; it does not modify the audited benchmark or its
test.  Results are written as JSON (no hand-copied numbers).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "examples" / "theme-adapp-1230-1509-39_vjp_bench.py"
TEST_PATH = ROOT / "tests" / "test_theme-adapp-1230-1509-39_vjp_bench.py"
MIXED_AD_PATH = ROOT / "src" / "tensorlbm" / "mixed_ad.py"
DEFAULT_OUT = ROOT / "docs" / "theme-adapp-1231-1434-94" / "results.json"

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.mixed_ad import _MixedMM, mixed_mm  # noqa: E402

TASK_KEY = "theme-adapp-1231-1434-94"

# --------------------------------------------------------------------------- #
# Predeclared design constants (fixed before any measurement is inspected)
# --------------------------------------------------------------------------- #

GRID = (4, 4, 4)          # same box as the audited benchmark
SEED_TENSORS = 0          # tensor values
SEED_ORDER = 20261231     # scope order inside each block
SEED_BOOT = 7             # bootstrap resampling
EQUIV_TOL = 1e-12         # max relative gradient difference, default path
AUTOCAST_TOL = 1e-6       # max relative gradient drift tolerated under autocast
CLAIM_RATIO = 1.1         # the pre-registered acceptance ratio

# Extra left-matrix shapes used to probe the dispatch condition of each scope.
SHAPE_CASES = (
    {"name": "audited_19x29", "a_shape": (19, 29), "n": 64},
    {"name": "moment_like_4x29", "a_shape": (4, 29), "n": 64},
    {"name": "narrow_19x4", "a_shape": (19, 4), "n": 64},
    {"name": "audited_19x29_n4096", "a_shape": (19, 29), "n": 4096},
)
SWEEP_BLOCKS = 10
SWEEP_INNER = 20
SWEEP_WARMUP = 50


def load_bench():
    """Import the audited benchmark module from its hyphenated file name."""
    spec = importlib.util.spec_from_file_location("audited_vjp_bench", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return None
    return out.stdout.strip() or None


def make_tensors(seed: int = SEED_TENSORS):
    """Constant left matrix (19, 29) and state (29, N) for the D3Q19 VJP."""
    torch.manual_seed(seed)
    n = GRID[0] * GRID[1] * GRID[2]
    a = torch.randn(19, 29, dtype=torch.float64)
    x = torch.randn(29, n, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(19, n, dtype=torch.float64)
    return a, x, probe


def scope_table(bench) -> dict[str, Callable]:
    """The three audited scopes plus the real shipped library wrapper."""
    return {
        "legacy": bench._legacy_mixed_mm,
        "optimized": bench._optimized_mixed_mm_vjp,
        "minimal": bench._minimal_mixed_mm,
        "library": lambda a, x: mixed_mm(a, x, "float32"),
    }


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #

def _time_calls(fn, a, x, probe, inner: int) -> tuple[float, float]:
    forward_s = 0.0
    backward_s = 0.0
    for _ in range(inner):
        t0 = time.perf_counter()
        y = fn(a, x)
        t1 = time.perf_counter()
        torch.autograd.grad(y, x, probe, retain_graph=True)
        t2 = time.perf_counter()
        forward_s += t1 - t0
        backward_s += t2 - t1
    return forward_s / inner * 1e6, backward_s / inner * 1e6


def paired_blocks(scopes, a, x, probe, blocks: int, inner: int, warmup: int,
                  seed: int = SEED_ORDER):
    """Warm up, then time every scope once per block in a random order."""
    for fn in scopes.values():
        for _ in range(warmup):
            y = fn(a, x)
            torch.autograd.grad(y, x, probe, retain_graph=True)

    rng = random.Random(seed)
    records = []
    for block in range(blocks):
        order = list(scopes.items())
        rng.shuffle(order)
        row = {"block": block, "order": [name for name, _ in order]}
        for name, fn in order:
            fwd, bwd = _time_calls(fn, a, x, probe, inner)
            row[name] = {
                "forward_us": fwd,
                "backward_us": bwd,
                "total_us": fwd + bwd,
            }
        records.append(row)
    return records


def bootstrap_median_ci(values, n_boot: int = 10000, seed: int = SEED_BOOT):
    """Percentile bootstrap 95 % CI of the median."""
    values = list(values)
    n = len(values)
    rng = random.Random(seed)
    medians = []
    for _ in range(n_boot):
        sample = sorted(values[rng.randrange(n)] for _ in range(n))
        medians.append(statistics.median(sample))
    medians.sort()
    lo = medians[int(0.025 * n_boot)]
    hi = medians[min(n_boot - 1, int(0.975 * n_boot))]
    return lo, hi


def summarise_ratio(records, numerator: str, denominator: str, key: str,
                    n_boot: int):
    """Paired per-block ratio ``t[numerator] / t[denominator]`` on ``key``."""
    ratios = [r[numerator][key] / r[denominator][key] for r in records]
    lo, hi = bootstrap_median_ci(ratios, n_boot=n_boot)
    return {
        "definition": f"{numerator}/{denominator} on {key} (>1 means {denominator} faster)",
        "n_blocks": len(ratios),
        "median": statistics.median(ratios),
        "mean": statistics.fmean(ratios),
        "min": min(ratios),
        "max": max(ratios),
        "median_ci95": [lo, hi],
        "frac_ge_claim": sum(1 for r in ratios if r >= CLAIM_RATIO) / len(ratios),
        "frac_ge_one": sum(1 for r in ratios if r >= 1.0) / len(ratios),
        "frac_lt_one": sum(1 for r in ratios if r < 1.0) / len(ratios),
        "raw": ratios,
    }



def claim_verdict_from_ci(lo: float, hi: float, claim_ratio: float = CLAIM_RATIO) -> str:
    """Predeclared decision rule on the bootstrap CI of the median ratio."""
    if lo >= claim_ratio:
        return "supported"
    if hi < claim_ratio:
        return "refuted"
    return "inconclusive"


def per_scope_median(records, key: str):
    out = {}
    names = [k for k in records[0] if k not in ("block", "order")]
    for name in names:
        vals = [r[name][key] for r in records]
        out[name] = {
            "median_us": statistics.median(vals),
            "min_us": min(vals),
            "max_us": max(vals),
        }
    return out


# --------------------------------------------------------------------------- #
# Gradient / semantics probes
# --------------------------------------------------------------------------- #

def grad_of(fn, a, x, probe):
    y = fn(a, x)
    return torch.autograd.grad(y, x, probe, retain_graph=False)[0]


def max_rel_diff(g, ref) -> float:
    denom = float(ref.abs().max().item())
    if denom == 0.0:
        return float("inf")
    return float((g - ref).abs().max().item()) / denom


def gradient_equivalence(scopes, a, x, probe):
    ref = grad_of(scopes["legacy"], a, x, probe)
    out = {"reference_scope": "legacy", "tolerance": EQUIV_TOL, "scopes": {}}
    for name, fn in scopes.items():
        g = grad_of(fn, a, x, probe)
        out["scopes"][name] = {
            "max_rel_diff": max_rel_diff(g, ref),
            "bitwise_equal": bool(torch.equal(g, ref)),
            "dtype": str(g.dtype),
            "grad_absmax": float(g.abs().max().item()),
            "within_tolerance": max_rel_diff(g, ref) <= EQUIV_TOL,
        }
    out["all_within_tolerance"] = all(
        v["within_tolerance"] for v in out["scopes"].values()
    )
    return out, ref


def autocast_probe(scopes, a, x, probe, ref):
    """Re-run every scope inside a CPU autocast region and compare gradients."""
    out = {
        "device_type": "cpu",
        "autocast_dtype": "bfloat16",
        "tolerance": AUTOCAST_TOL,
        "scopes": {},
    }
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out["autocast_enabled_inside_region"] = bool(
            torch.is_autocast_enabled("cpu")
        )
        for name, fn in scopes.items():
            y = fn(a, x)
            g = grad_of(fn, a, x, probe)
            rel = max_rel_diff(g, ref)
            out["scopes"][name] = {
                "forward_dtype": str(y.dtype),
                "grad_dtype": str(g.dtype),
                "max_rel_diff_vs_no_autocast": rel,
                "within_tolerance": rel <= AUTOCAST_TOL,
            }
    out["divergent_scopes"] = [
        name for name, v in out["scopes"].items() if not v["within_tolerance"]
    ]
    return out


# --------------------------------------------------------------------------- #
# Shape sweep: dispatch condition and functional probe
# --------------------------------------------------------------------------- #

class _LibraryMM(torch.autograd.Function):
    """Auxiliary probe: shipped wrapper structure with the shape dispatch removed.

    Same forward precompute of the low-precision transpose and the same
    saved-tensor set as the shipped wrapper; the backward always uses
    ``torch.mm`` instead of the shape-based ``F.linear`` branch.  Used only in
    the shape sweep, to isolate the effect of that dispatch.
    """

    @staticmethod
    def forward(ctx, a, x):
        if ctx.needs_input_grad[1]:
            a_t = a.T.float()
            ctx.save_for_backward(a, a_t)
        return torch.mm(a, x)

    @staticmethod
    def backward(ctx, g):
        (_a, a_t) = ctx.saved_tensors
        return None, torch.mm(a_t, g.float()), None


def aux_scope_table(bench):
    """Audited scopes plus three probes of the shipped wrapper.

    ``library``       public ``mixed_mm`` (validation + environment lookup +
                      shape dispatch).
    ``library_apply`` the wrapper's autograd function called directly, i.e.
                      the same dispatch without the public argument layer.
    ``library_mm``    the same structure with the shape dispatch removed.
    """
    table = scope_table(bench)
    table["library_apply"] = lambda a, x: _MixedMM.apply(a, x, "float32")
    table["library_mm"] = lambda a, x: _LibraryMM.apply(a, x)
    return table


def shape_case_tensors(a_shape, n: int, seed: int = SEED_TENSORS):
    """Constant left matrix ``a_shape`` and matching state / probe tensors."""
    torch.manual_seed(seed)
    a = torch.randn(a_shape[0], a_shape[1], dtype=torch.float64)
    x = torch.randn(a_shape[1], n, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(a_shape[0], n, dtype=torch.float64)
    return a, x, probe


def dispatch_branch(name: str, a_shape) -> str:
    """Branch each scope takes, derived from its own source condition.

    The audited stand-ins test ``a.shape[1] <= 4``; the shipped wrapper tests
    ``a_t.shape[1] <= 4`` where ``a_t`` is the transpose of ``a``, i.e. the
    number of *rows* of ``a``.
    """
    if name in ("library", "library_apply"):
        return "linear" if a_shape[0] <= 4 else "mm"
    if name in ("minimal", "library_mm"):
        return "mm"
    return "linear" if a_shape[1] <= 4 else "mm"


def functional_probe(scopes, a, x, probe):
    """Forward+backward every scope; record failures and gradient agreement."""
    out = {"scopes": {}, "reference_scope": None}
    ref = None
    for name, fn in scopes.items():
        try:
            g = grad_of(fn, a, x, probe)
        except Exception as exc:  # noqa: BLE001 - the failure mode is the finding
            out["scopes"][name] = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            }
            continue
        if ref is None:
            ref = g
            out["reference_scope"] = name
        out["scopes"][name] = {
            "ok": True,
            "grad_dtype": str(g.dtype),
            "max_rel_diff_vs_reference": max_rel_diff(g, ref),
            "bitwise_equal_to_reference": bool(torch.equal(g, ref)),
        }
    return out


def shape_sweep(bench, blocks: int = SWEEP_BLOCKS, inner: int = SWEEP_INNER,
                warmup: int = SWEEP_WARMUP):
    """Repeat the functional and timing probe on extra left-matrix shapes."""
    scopes = aux_scope_table(bench)
    cases = []
    for case in SHAPE_CASES:
        a_shape = tuple(case["a_shape"])
        a, x, probe = shape_case_tensors(a_shape, case["n"])
        func = functional_probe(scopes, a, x, probe)
        ok_scopes = {
            name: fn for name, fn in scopes.items()
            if func["scopes"][name]["ok"]
        }
        records = paired_blocks(ok_scopes, a, x, probe, blocks=blocks,
                                inner=inner, warmup=warmup)
        medians = per_scope_median(records, "backward_us")
        entry = {
            "name": case["name"],
            "a_shape": list(a_shape),
            "n": case["n"],
            "dispatch_branch": {
                name: dispatch_branch(name, a_shape) for name in scopes
            },
            "functional": func,
            "backward_median_us": medians,
            "blocks": blocks,
            "raw_blocks": records,
            "inner_iterations": inner,
        }
        if "library" in ok_scopes and len(ok_scopes) > 1:
            ratios = {}
            for name in ok_scopes:
                if name == "library":
                    continue
                ratios[name] = summarise_ratio(
                    records, name, "library", "backward_us", n_boot=200
                )
                ratios[name].pop("raw", None)
            entry["backward_ratio_vs_library"] = ratios
        if "optimized" in ok_scopes and "minimal" in ok_scopes:
            claim = summarise_ratio(records, "optimized", "minimal",
                                    "backward_us", n_boot=200)
            claim.pop("raw", None)
            entry["claim_ratio_optimized_over_minimal"] = claim
        cases.append(entry)
    return cases


# --------------------------------------------------------------------------- #
# Static contract checks on the audited sources
# --------------------------------------------------------------------------- #

def static_checks(bench):
    bench_src = BENCH_PATH.read_text(encoding="utf-8")
    test_src = TEST_PATH.read_text(encoding="utf-8")
    mixed_src = MIXED_AD_PATH.read_text(encoding="utf-8")

    imports = sorted(set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_][\w.]*)",
                                    bench_src, flags=re.M)))
    run_src = inspect_source(bench.run_benchmark)
    gate_match = re.search(r"speedup\s*>=\s*([0-9.]+)", test_src)
    gate_threshold = float(gate_match.group(1)) if gate_match else None
    doc_ratios = sorted(set(re.findall(r"(\d+\.\d+)x", test_src)))
    bench_doc_ratios = sorted(set(re.findall(r"(\d+\.\d+)x", bench_src)))

    return {
        "bench_imports": imports,
        "bench_imports_library": any(i.startswith("tensorlbm") for i in imports),
        "bench_docstring_claims_rotating_order": (
            "rotating measurement order" in bench_src
        ),
        "run_benchmark_uses_random_order": bool(
            re.search(r"random|shuffle|permutation", run_src)
        ),
        "run_benchmark_has_warmup": "warmup" in run_src.lower(),
        "run_benchmark_has_repetitions": bool(
            re.search(r"for\s+_\s+in\s+range\(\s*reps", run_src)
        ),
        "bench_imports_statistics_but_unused": (
            "import statistics" in bench_src and "statistics." not in bench_src
        ),
        "bench_scope2_is_local_reimplementation": (
            "_OptimizedMixedMM.apply" in bench_src
            and "tensorlbm" not in bench_src
        ),
        "library_forward_precomputes_transpose": (
            "ctx.save_for_backward(a, a_t)" in mixed_src
        ),
        "bench_scopes_recast_left_matrix_in_backward": (
            bench_src.count("torch.mm(a.T.float(), g.float())")
        ),
        "gate_asserted_threshold": gate_threshold,
        "gate_docstring_ratios": doc_ratios,
        "bench_docstring_ratios": bench_doc_ratios,
        "gate_threshold_matches_docstring": (
            gate_threshold is not None
            and f"{gate_threshold}x" in doc_ratios
        ),
        "gate_states_relaxed_from_claim": (
            f"relaxed from {CLAIM_RATIO}x" in test_src
        ),
        "gate_accepts_no_speedup": (
            gate_threshold is not None and 1.0 >= gate_threshold
        ),
        "gate_accepts_regression_up_to_pct": (
            (1.0 / gate_threshold - 1.0) * 100.0 if gate_threshold else None
        ),
    }


def inspect_source(obj) -> str:
    return inspect.getsource(obj)


def merged_protocol_repeat(bench, repeat: int, iterations: int):
    """Repeat the audited single-pass protocol and collect its reported ratio."""
    ratios = []
    for _ in range(repeat):
        res = bench.run_benchmark(grid=GRID, iterations=iterations, device="cpu")
        ratios.append(res["scopes"]["speedup"]["minimal_vs_optimized_backward"])
    return {
        "repeat": repeat,
        "iterations": iterations,
        "median": statistics.median(ratios),
        "min": min(ratios),
        "max": max(ratios),
        "frac_ge_claim": sum(1 for r in ratios if r >= CLAIM_RATIO) / len(ratios),
        "frac_ge_one": sum(1 for r in ratios if r >= 1.0) / len(ratios),
        "raw": ratios,
    }


def gate_pass_rates(ratios, threshold):
    return sum(1 for r in ratios if r >= threshold) / len(ratios)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def run_audit(blocks: int = 40, inner: int = 50, warmup: int = 300,
              repeat: int = 20, n_boot: int = 10000,
              threads: int | None = 1, sweep_enabled: bool = True) -> dict:
    if threads is not None:
        torch.set_num_threads(threads)
    bench = load_bench()
    a, x, probe = make_tensors()
    scopes = scope_table(bench)

    static = static_checks(bench)
    equiv, ref = gradient_equivalence(scopes, a, x, probe)
    autocast = autocast_probe(scopes, a, x, probe, ref)
    sweep = shape_sweep(bench) if sweep_enabled else []

    records = paired_blocks(scopes, a, x, probe, blocks=blocks, inner=inner,
                            warmup=warmup)
    ratio_min_opt = summarise_ratio(records, "optimized", "minimal",
                                    "backward_us", n_boot)
    ratio_lib_opt = summarise_ratio(records, "optimized", "library",
                                    "backward_us", n_boot)
    ratio_lib_min = summarise_ratio(records, "minimal", "library",
                                    "backward_us", n_boot)
    ratio_total = summarise_ratio(records, "optimized", "minimal",
                                  "total_us", n_boot)
    merged_repeat = merged_protocol_repeat(bench, repeat=repeat,
                                           iterations=inner)

    lo, hi = ratio_min_opt["median_ci95"]
    claim_verdict = claim_verdict_from_ci(lo, hi, CLAIM_RATIO)

    threshold = static["gate_asserted_threshold"]
    gate = {
        "asserted_threshold": threshold,
        "docstring_ratios": static["gate_docstring_ratios"],
        "accepts_no_speedup": static["gate_accepts_no_speedup"],
        "accepts_regression_up_to_pct": static["gate_accepts_regression_up_to_pct"],
        "pass_rate_on_paired_blocks": (
            gate_pass_rates(ratio_min_opt["raw"], threshold)
            if threshold else None
        ),
        "pass_rate_on_merged_repeats": (
            gate_pass_rates(merged_repeat["raw"], threshold)
            if threshold else None
        ),
        "pass_rate_if_docstring_threshold_used": (
            gate_pass_rates(ratio_min_opt["raw"], 1.02) if threshold else None
        ),
        "pass_rate_if_preregistered_threshold_used": gate_pass_rates(
            ratio_min_opt["raw"], CLAIM_RATIO
        ),
    }

    return {
        "case": "vjp_bench_audit",
        "task_key": TASK_KEY,
        "audited_artifacts": {
            "bench": str(BENCH_PATH.relative_to(ROOT)),
            "bench_sha256": sha256_of(BENCH_PATH),
            "test": str(TEST_PATH.relative_to(ROOT)),
            "test_sha256": sha256_of(TEST_PATH),
            "library_module": str(MIXED_AD_PATH.relative_to(ROOT)),
            "library_module_sha256": sha256_of(MIXED_AD_PATH),
            "git_head": git_head(),
        },
        "env": {
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "device": "cpu",
            "dtype": "float64",
        },
        "design": {
            "grid": list(GRID),
            "blocks": blocks,
            "inner_iterations": inner,
            "warmup_calls_per_scope": warmup,
            "order": "random permutation per block, fixed seed",
            "seed_tensors": SEED_TENSORS,
            "seed_order": SEED_ORDER,
            "seed_bootstrap": SEED_BOOT,
            "bootstrap_resamples": n_boot,
            "equivalence_tolerance": EQUIV_TOL,
            "autocast_tolerance": AUTOCAST_TOL,
            "claim_ratio": CLAIM_RATIO,
            "decision_rule": (
                "supported if the 95% bootstrap CI lower bound of the median "
                "ratio >= claim_ratio; refuted if the upper bound < "
                "claim_ratio; otherwise inconclusive"
            ),
        },
        "static_checks": static,
        "shape_sweep": sweep,
        "gradient_equivalence": equiv,
        "autocast_probe": autocast,
        "timing": {
            "per_scope_median_backward_us": per_scope_median(records,
                                                             "backward_us"),
            "per_scope_median_forward_us": per_scope_median(records,
                                                            "forward_us"),
            "minimal_vs_optimized_backward": ratio_min_opt,
            "minimal_vs_optimized_total": ratio_total,
            "library_vs_optimized_backward": ratio_lib_opt,
            "library_vs_minimal_backward": ratio_lib_min,
            "blocks": records,
        },
        "merged_protocol_repeat": merged_repeat,
        "gate_audit": gate,
        "claim_verdict": {
            "claim": (
                "minimal backward is at least 1.1x faster than optimized "
                "backward"
            ),
            "verdict": claim_verdict,
            "median_ratio": ratio_min_opt["median"],
            "median_ci95": ratio_min_opt["median_ci95"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--inner", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=1,
                        help="torch intra-op threads; 0 keeps the default")
    parser.add_argument("--no-shape-sweep", action="store_true",
                        help="skip the extra left-matrix shape cases")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUT))
    args = parser.parse_args()

    result = run_audit(
        blocks=args.blocks,
        inner=args.inner,
        warmup=args.warmup,
        repeat=args.repeat,
        n_boot=args.bootstrap,
        threads=None if args.threads == 0 else args.threads,
        sweep_enabled=not args.no_shape_sweep,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=False), encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "claim_verdict": result["claim_verdict"],
        "gate_audit": result["gate_audit"],
        "gradient_equivalence_all_within_tolerance":
            result["gradient_equivalence"]["all_within_tolerance"],
        "autocast_divergent_scopes": result["autocast_probe"]["divergent_scopes"],
        "shape_sweep": [
            {
                "name": c["name"],
                "dispatch_branch": c["dispatch_branch"],
                "failed_scopes": [n for n, v in c["functional"]["scopes"].items()
                                  if not v["ok"]],
            }
            for c in result["shape_sweep"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
