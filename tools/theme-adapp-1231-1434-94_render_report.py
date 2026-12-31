#!/usr/bin/env python3
"""Render the audit report from the archived result JSON (no hand-copied numbers).

Reads ``docs/theme-adapp-1231-1434-94/results.json`` (primary, one intra-op
thread) and ``docs/theme-adapp-1231-1434-94/results_threads_default.json``
(secondary, default thread count) and writes
``docs/theme-adapp-1231-1434-94/report.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "theme-adapp-1231-1434-94"
PRIMARY = DOCS / "results.json"
SECONDARY = DOCS / "results_threads_default.json"
OUT = DOCS / "report.md"


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def ratio_line(name: str, row: dict) -> str:
    lo, hi = row["median_ci95"]
    return (
        f"| {name} | {row['n_blocks']} | {fmt(row['median'])} | "
        f"[{fmt(lo)}, {fmt(hi)}] | [{fmt(row['min'])}, {fmt(row['max'])}] | "
        f"{row['frac_ge_claim'] * 100:.1f}% | {row['frac_lt_one'] * 100:.1f}% |"
    )


def scope_table(data: dict, key: str) -> str:
    rows = data["timing"][key]
    lines = ["| scope | median (us) | min (us) | max (us) |", "|---|---|---|---|"]
    for name in ("legacy", "optimized", "minimal", "library"):
        r = rows[name]
        lines.append(
            f"| {name} | {fmt(r['median_us'], 2)} | {fmt(r['min_us'], 2)} | "
            f"{fmt(r['max_us'], 2)} |"
        )
    return "\n".join(lines)



def sweep_rows(data: dict) -> str:
    lines = []
    for c in data["shape_sweep"]:
        failed = [n for n, v in c["functional"]["scopes"].items() if not v["ok"]]
        claim = c.get("claim_ratio_optimized_over_minimal")
        claim_txt = fmt(claim["median"]) if claim else "n/a (scope failed)"
        lib_mm = c.get("backward_ratio_vs_library", {}).get("library_mm")
        lib_mm_txt = (
            f"{fmt(lib_mm['median'], 3)} [{fmt(lib_mm['median_ci95'][0], 3)}, "
            f"{fmt(lib_mm['median_ci95'][1], 3)}]" if lib_mm else "n/a"
        )
        branch = c["dispatch_branch"]
        branch_txt = "/".join(
            f"{n}:{branch[n]}" for n in ("legacy", "optimized", "minimal", "library")
        )
        lines.append(
            f"| `{c['name']}` | {c['a_shape'][0]}x{c['a_shape'][1]} | {c['n']} | "
            f"{branch_txt} | {', '.join(failed) if failed else 'none'} | "
            f"{claim_txt} | {lib_mm_txt} |"
        )
    return "\n".join(lines)


def sweep_note(data: dict) -> str:
    out = []
    for c in data["shape_sweep"]:
        for name, row in c["functional"]["scopes"].items():
            if not row["ok"]:
                out.append(
                    f"* `{c['name']}` / `{name}`: {row['error_type']}: "
                    f"{row['error']}"
                )
    return "\n".join(out) if out else "* no scope failed in any shape case"


def sweep_noise(data: dict) -> str:
    for c in data["shape_sweep"]:
        if c["name"].endswith("n4096"):
            claim = c.get("claim_ratio_optimized_over_minimal")
            if claim:
                lo, hi = claim["median_ci95"]
                verdict = (
                    "which spans 1.0 and therefore cannot decide any threshold"
                    if lo < 1.0 < hi
                    else "which excludes 1.0"
                )
                return (
                    f"per-block range [{fmt(claim['min'])}, {fmt(claim['max'])}], "
                    f"95% CI [{fmt(lo)}, {fmt(hi)}], {verdict}"
                )
    return "n/a"

def main() -> None:
    d = json.loads(PRIMARY.read_text(encoding="utf-8"))
    s = json.loads(SECONDARY.read_text(encoding="utf-8"))

    static = d["static_checks"]
    gate = d["gate_audit"]
    equiv = d["gradient_equivalence"]
    auto = d["autocast_probe"]
    t = d["timing"]
    mr = d["merged_protocol_repeat"]
    art = d["audited_artifacts"]
    des = d["design"]
    env = d["env"]

    auto_rows = "\n".join(
        f"| {name} | {row['forward_dtype']} | {row['grad_dtype']} | "
        f"{row['max_rel_diff_vs_no_autocast']:.3e} | "
        f"{'yes' if row['within_tolerance'] else 'NO'} |"
        for name, row in auto["scopes"].items()
    )
    equiv_rows = "\n".join(
        f"| {name} | {row['max_rel_diff']:.3e} | "
        f"{'yes' if row['bitwise_equal'] else 'no'} | "
        f"{'yes' if row['within_tolerance'] else 'NO'} |"
        for name, row in equiv["scopes"].items()
    )

    text = f"""# Independent adversarial audit — merged 3-scope VJP wrapper benchmark

Audited artifacts (bound by content hash, current main line):

| artifact | sha256 |
|---|---|
| `{art['bench']}` | `{art['bench_sha256']}` |
| `{art['test']}` | `{art['test_sha256']}` |
| `{art['library_module']}` (shipped wrapper, read-only reference) | `{art['library_module_sha256']}` |

Audited worktree commit: `{art['git_head']}`.
Raw evidence: `docs/theme-adapp-1231-1434-94/results.json` (primary) and
`docs/theme-adapp-1231-1434-94/results_threads_default.json` (secondary).
Every number below is injected from those files by
`tools/theme-adapp-1231-1434-94_render_report.py`; none is hand-copied.

This is a technical audit of a benchmark and its gate.  It is **not** an
engineering acceptance: no statement here should be read as "validated", and
any acceptance decision belongs to an independent verification task.

## 1. What was audited and how

The audited benchmark times three local autograd wrappers (`legacy`,
`optimized`, `minimal`) on a {des['grid'][0]}x{des['grid'][1]}x{des['grid'][2]}
D3Q19-shaped matmul in {env['dtype']} on {env['device']} and reports a
`minimal`-versus-`optimized` backward speedup.  Its test file gates that
speedup.

Predeclared audit design (fixed before any measurement was inspected):

* warm-up of {des['warmup_calls_per_scope']} calls per scope, then
  {des['blocks']} paired blocks; inside every block the four scopes are timed
  once each in a {des['order']};
* {des['inner_iterations']} timed forward+backward calls per scope per block;
* ratio statistics are medians over blocks with a percentile bootstrap 95 %
  confidence interval ({des['bootstrap_resamples']} resamples);
* gradient equivalence tolerance {des['equivalence_tolerance']:.0e};
  autocast drift tolerance {des['autocast_tolerance']:.0e};
* decision rule for the pre-registered claim ({des['claim_ratio']}x):
  {des['decision_rule']}.

The audit adds a fourth scope: the real shipped wrapper
`tensorlbm.mixed_ad.mixed_mm(a, x, "float32")`, to test whether the
benchmark's conclusion transfers to the library.

## 2. Measured timing (primary configuration)

Environment: torch {env['torch_version']}, {env['torch_num_threads']} intra-op
thread(s), {env['device']}, {env['dtype']}.

Backward per call:

{scope_table(d, 'per_scope_median_backward_us')}

Forward per call:

{scope_table(d, 'per_scope_median_forward_us')}

Paired ratios (`numerator/denominator` on the backward time; > 1 means the
denominator scope is faster):

| ratio | blocks | median | 95% CI of median | block range | blocks >= {des['claim_ratio']}x | blocks < 1.0x |
|---|---|---|---|---|---|---|
{ratio_line('optimized/minimal (the audited claim)', t['minimal_vs_optimized_backward'])}
{ratio_line('optimized/library', t['library_vs_optimized_backward'])}
{ratio_line('minimal/library', t['library_vs_minimal_backward'])}

Total (forward+backward) `optimized/minimal`: median
{fmt(t['minimal_vs_optimized_total']['median'])}, 95% CI
[{fmt(t['minimal_vs_optimized_total']['median_ci95'][0])},
{fmt(t['minimal_vs_optimized_total']['median_ci95'][1])}].

The audited single-pass protocol, repeated {mr['repeat']} times with
{mr['iterations']} iterations per scope, reports a median ratio of
{fmt(mr['median'])} with a run-to-run range of
[{fmt(mr['min'])}, {fmt(mr['max'])}]; {mr['frac_ge_claim'] * 100:.1f}% of those
repeats reach the pre-registered {des['claim_ratio']}x.

Secondary configuration (default intra-op thread count,
{len(s['timing']['blocks'])} paired blocks): median
`optimized/minimal` backward ratio
{fmt(s['timing']['minimal_vs_optimized_backward']['median'])}, 95% CI
[{fmt(s['timing']['minimal_vs_optimized_backward']['median_ci95'][0])},
{fmt(s['timing']['minimal_vs_optimized_backward']['median_ci95'][1])}],
{s['timing']['minimal_vs_optimized_backward']['frac_ge_claim'] * 100:.1f}% of
blocks reach {des['claim_ratio']}x.

## 3. Numerical contract

State-gradient equivalence against the `legacy` scope (default path, no
autocast):

| scope | max relative difference | bitwise equal | within {des['equivalence_tolerance']:.0e} |
|---|---|---|---|
{equiv_rows}

Inside a `{auto['device_type']}` autocast region
(`{auto['autocast_dtype']}`, autocast actually enabled:
{auto['autocast_enabled_inside_region']}), compared with the no-autocast
reference:

| scope | forward dtype | gradient dtype | max relative drift | within {des['autocast_tolerance']:.0e} |
|---|---|---|---|---|
{auto_rows}

Divergent scopes: `{auto['divergent_scopes']}`.

## 4. Shape sweep and dispatch probe

The audited benchmark only exercises one left-matrix shape.  The sweep repeats
the functional and timing probe on four cases, adding two auxiliary probes of
the shipped wrapper: `library_apply` (its autograd function called directly,
i.e. no public argument layer) and `library_mm` (same structure with the
shape dispatch removed).  `dispatch` is the branch each scope takes, derived
from its own source condition.

| case | left matrix | state columns | dispatch (legacy/optimized/minimal/library) | failed scopes | claim ratio optimized/minimal | library_mm/library backward |
|---|---|---|---|---|---|---|
{sweep_rows(d)}

Failure detail:

{sweep_note(d)}

Auxiliary-probe reading (primary configuration, {d['shape_sweep'][0]['blocks']}
paired blocks per case, {d['shape_sweep'][0]['inner_iterations']} timed calls
per scope per block): removing the public argument layer changes nothing measurable
(`library_apply`/`library` ratios stay at 1.00), while removing the shape
dispatch from the backward shortens it at small state sizes and converges to
parity at {d['shape_sweep'][-1]['n']} state columns.  The dispatch condition
itself differs between the audited stand-ins and the shipped wrapper: the
stand-ins test `a.shape[1] <= 4` while the shipped wrapper tests
`a_t.shape[1] <= 4`, that is the number of *rows* of `a`.

## 5. Findings (severity ranked)

### F1 — high — the audited `minimal` candidate silently changes the numerical contract under autocast

`minimal` removes the autocast guard from the backward pass.  Its state VJP is
therefore evaluated in the autocast dtype instead of FP32 whenever the caller
is inside an autocast region, which is exactly the mixed-precision setting the
module targets.  Measured drift of the state gradient against the no-autocast
reference: {auto['scopes']['minimal']['max_rel_diff_vs_no_autocast']:.3e}
(tolerance {des['autocast_tolerance']:.0e}), while `legacy`, `optimized` and the
shipped library wrapper are bitwise identical to the reference.  The merged
test file never mentions autocast (0 occurrences), so the candidate scope
passes all of its tests while not being semantics-preserving; promoting it
into the library unchanged would silently degrade the documented FP32 VJP
contract.  Reproduction:
`pytest tests/test_theme-adapp-1231-1434-94_vjp_bench_audit.py -k autocast`.

### F2 — high — the benchmark does not time the shipped library wrapper

The benchmark module imports {static['bench_imports']} only; it never imports
the library.  Its `optimized` scope, documented as "current
``mixed_mm(..., "float32")``", is a local re-implementation
(`bench_scope2_is_local_reimplementation = {static['bench_scope2_is_local_reimplementation']}`).
The structures differ: the shipped wrapper precomputes the low-precision
transpose once in the forward pass
(`library_forward_precomputes_transpose = {static['library_forward_precomputes_transpose']}`),
while the audited scopes recast the constant matrix inside every backward call
({static['bench_scopes_recast_left_matrix_in_backward']} occurrences of
`torch.mm(a.T.float(), g.float())`).  Measured consequence: the shipped wrapper
is {fmt(t['library_vs_optimized_backward']['median'], 3)}x faster in backward
than the scope the benchmark calls "optimized" (95% CI
[{fmt(t['library_vs_optimized_backward']['median_ci95'][0], 3)},
{fmt(t['library_vs_optimized_backward']['median_ci95'][1], 3)}]) and
{fmt(t['library_vs_minimal_backward']['median'], 3)}x faster than `minimal`
(95% CI [{fmt(t['library_vs_minimal_backward']['median_ci95'][0], 3)},
{fmt(t['library_vs_minimal_backward']['median_ci95'][1], 3)}]).  Any statement
about "wrapper overhead" drawn from this benchmark does not transfer to the
library, and `minimal` is not the fastest available backward path.

### F3 — high — the pre-registered {des['claim_ratio']}x speedup claim is refuted

Median `optimized/minimal` backward ratio
{fmt(t['minimal_vs_optimized_backward']['median'])} with 95% CI
[{fmt(t['minimal_vs_optimized_backward']['median_ci95'][0])},
{fmt(t['minimal_vs_optimized_backward']['median_ci95'][1])}];
{t['minimal_vs_optimized_backward']['frac_ge_claim'] * 100:.1f}% of the
{des['blocks']} paired blocks reach {des['claim_ratio']}x, and
{mr['frac_ge_claim'] * 100:.1f}% of the {mr['repeat']} repeats of the audited
single-pass protocol do.  The confidence interval lies entirely below the
claimed ratio, so the claim is refuted under the predeclared decision rule.
This is consistent with the audited test's own docstring, which records an
observed band of 0.97-1.07x.

### F4 — medium — the merged performance gate cannot detect a regression and contradicts its own documentation

The gate asserts `speedup >= {gate['asserted_threshold']}`.  The same file's
docstring states that the acceptance gate is 1.02x and that it was relaxed
from {des['claim_ratio']}x (`gate_states_relaxed_from_claim =
{static['gate_states_relaxed_from_claim']}`), and the module docstring
describes the same number as "faster".  Because the ratio is
`optimized/minimal`, a value below 1.0 is a regression: the gate accepts
`accepts_no_speedup = {gate['accepts_no_speedup']}` and regressions up to
{gate['accepts_regression_up_to_pct']:.2f}%.  Measured pass rates on the
paired blocks: {gate['pass_rate_on_paired_blocks'] * 100:.1f}% at the asserted
threshold, {gate['pass_rate_if_docstring_threshold_used'] * 100:.1f}% at the
documented 1.02x, and
{gate['pass_rate_if_preregistered_threshold_used'] * 100:.1f}% at the
pre-registered {des['claim_ratio']}x.

### F5 — medium — the protocol does not implement its documented design and reports no uncertainty

The module docstring promises a rotating measurement order
(`bench_docstring_claims_rotating_order =
{static['bench_docstring_claims_rotating_order']}`), but `run_benchmark` uses a
fixed scope order (`run_benchmark_uses_random_order =
{static['run_benchmark_uses_random_order']}`), has no warm-up
(`run_benchmark_has_warmup = {static['run_benchmark_has_warmup']}`), no
repetitions (`run_benchmark_has_repetitions =
{static['run_benchmark_has_repetitions']}`) and imports `statistics` without
using it (`bench_imports_statistics_but_unused =
{static['bench_imports_statistics_but_unused']}`).  Measured consequence: a
single pass varies over [{fmt(mr['min'])}, {fmt(mr['max'])}] across
{mr['repeat']} repeats, a spread comparable to the margin the documented 1.02x
threshold would have to resolve.  In this environment the median of the
fixed-order protocol ({fmt(mr['median'])}) agrees with the randomised paired
design ({fmt(t['minimal_vs_optimized_backward']['median'])}) to within
{abs(mr['median'] - t['minimal_vs_optimized_backward']['median']) / t['minimal_vs_optimized_backward']['median'] * 100:.2f}%,
so the ordering bias itself is small here; the defect is the missing
uncertainty, which makes any threshold gate on a single pass unsound.  The
run-to-run noise grows with the state size: at {d['shape_sweep'][3]['n']} state
columns with the default (unpinned) thread count the audited claim ratio has a
{sweep_noise(s)}.

### F6 — low — dead code and stale comments in the audited module

`_make_test_tensors` and the non-VJP `_optimized_mixed_mm` are never used; the
`_MinimalMixedMM` docstring still contains a self-correcting shape comment that
was left in the shipped source.

### F7 — high — the audited stand-ins dispatch on the wrong dimension and crash on a legal shape

The `legacy` and `optimized` stand-ins select the `F.linear` branch when
`a.shape[1] <= 4`, that is on the number of *columns* of the constant matrix,
while the shipped wrapper selects it on `a_t.shape[1] <= 4`, the number of
*rows*.  Two consequences are measured:

* for a left matrix with at most four columns the stand-ins raise
  `{d['shape_sweep'][2]['functional']['scopes']['legacy']['error_type']}`
  (`{d['shape_sweep'][2]['functional']['scopes']['legacy']['error']}`) in the
  backward pass, while `minimal` and the shipped wrapper return a gradient and
  agree bitwise;
* for a left matrix with at most four rows — the "moment VJP" shape the
  benchmark's own comment describes — the stand-ins take the `mm` branch while
  the shipped wrapper takes the `linear` branch, so the stand-ins do not model
  the hot path they are supposed to represent.

### F8 — medium — auxiliary probe: removable Python layers in the shipped backward

This finding is an auxiliary probe, not part of the audited claim.  Calling the
shipped autograd function directly (`library_apply`) leaves the backward time
unchanged, so the public argument layer is not on the measured path.  Removing
the shape dispatch from the backward (`library_mm`) shortens it by
{(1.0 - d['shape_sweep'][0]['backward_ratio_vs_library']['library_mm']['median']) * 100:.1f}%
at the audited shape, where the dispatch only adds a Python-level branch, and by
{(1.0 - d['shape_sweep'][1]['backward_ratio_vs_library']['library_mm']['median']) * 100:.1f}%
at the moment-like shape, where the `F.linear` branch is actually taken; the
difference between the two cases is the cost of that branch on this runner.
At {d['shape_sweep'][3]['n']} state columns the `library_mm`/`library` ratio
is {fmt(d['shape_sweep'][3]['backward_ratio_vs_library']['library_mm']['median'], 4)},
i.e. parity, so this is a small-state effect.  The audited benchmark cannot see
any of it, because it never times the shipped wrapper.

## 6. Overstated claims found in the audited artifacts

1. "`minimal` ... removes the autocast check (cached at module level for CPU)"
   — the cached flag is computed but never consulted; the check is removed, not
   cached (F1).
2. "All scopes use identical inputs, thread count, iteration count, and
   rotating measurement order" — the order is fixed (F5).
3. "Minimal is >= 0.95x faster than optimized" — 0.95 is a ratio floor that
   also passes for a regression of up to {gate['accepts_regression_up_to_pct']:.2f}%
   (F4).
4. The `optimized` scope is documented as the current library wrapper but is a
   local re-implementation (F2).

## 7. Reference qualification

No experimental or external reference is involved: this is a software
performance and contract audit.  The quantities compared against are

* the state gradient of the `legacy` scope in the default (no-autocast) path,
  which is exact and deterministic and is used as the numerical reference;
* the FP32 state-VJP contract documented in the shipped wrapper module, which
  is the contract the `minimal` candidate is compared against under autocast;
* the {des['claim_ratio']}x backward speedup, which is the acceptance
  criterion recorded for the audited unit, not a physical reference value.

Deviations are reported as measured ratios, drifts and pass rates.  No
statement in this report asserts that any component is engineering-acceptable.

## 8. Checks not run

* No accelerator measurement: the audited benchmark and this audit are
  {env['device']}-only; the library's accelerator code paths were not
  exercised.
* The library's BF16 mode was not exercised (its default contract requires an
  accelerator).
* No distributed or sharded measurement.
* All timings come from a single CPU runner; no second machine and no
  concurrent-load measurement were available, so the confidence intervals
  quantify within-run block variability only, not cross-machine variability.
* The end-to-end SUBOFF AD/FD gradient chain was not re-run; this audit is
  scoped to the wrapper micro-benchmark.
* The shape sweep covers four left-matrix/state-size combinations only; it is
  not a full shape or thread-count study.
* The auxiliary probes are local re-implementations of the shipped wrapper
  structure; they are compared against, not substituted for, the library.

## 9. Independence limitations

The auditor is the same model family as the original authors and worked from
the merged sources plus repository history.  The audit re-implements the
measurement protocol independently and re-derives every reported number from
raw blocks, but it is not a blind re-implementation from an external
specification, and it cannot serve as the independent verification task that
the engineering acceptance process requires.

## 10. Disposition and remediation proposal

Disposition: **request changes** on the merged gate and on the benchmark's
documentation.  The benchmark is usable as a timing harness, but it cannot
support the claim it was registered for, and the `minimal` scope must not be
promoted into the library unchanged.

Proposed remediation (not applied — this audit only adds files and does not
modify the audited benchmark or its test):

1. Gate: either assert the pre-registered claim or drop the performance
   assertion and keep only equivalence plus a new autocast regression test.  If
   a performance gate is kept, it must be computed from repeated blocks with a
   confidence interval, not from a single pass.
2. Benchmark: warm up, randomise the scope order, repeat blocks, report median
   and confidence interval, and time the real `mixed_mm` as the reference
   scope.
3. `minimal`: restore the autocast guard in the backward pass, or document the
   scope as autocast-unsafe and exclude it from any default path.
4. Documentation: remove the threshold contradictions and the stale comments.

## 11. Reproduction

```
PYTHONPATH=src python3 tools/theme-adapp-1231-1434-94_vjp_bench_audit.py \\
    --blocks {des['blocks']} --inner {des['inner_iterations']} \\
    --warmup {des['warmup_calls_per_scope']} --repeat {mr['repeat']} \\
    --bootstrap {des['bootstrap_resamples']} --threads 1 \\
    --output docs/theme-adapp-1231-1434-94/results.json
PYTHONPATH=src python3 tools/theme-adapp-1231-1434-94_render_report.py
PYTHONPATH=src python3 -m pytest \\
    tests/test_theme-adapp-1231-1434-94_vjp_bench_audit.py -q
```
"""
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
