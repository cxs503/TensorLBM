# Independent adversarial audit — merged 3-scope VJP wrapper benchmark

Audited artifacts (bound by content hash, current main line):

| artifact | sha256 |
|---|---|
| `examples/theme-adapp-1230-1509-39_vjp_bench.py` | `f407fea5db840ef6e54b433f7d48d35ac5c06b2a6c539e2f6b6e28c127c482b1` |
| `tests/test_theme-adapp-1230-1509-39_vjp_bench.py` | `41002dcf4bff382976c02c1621a0037851ff208047e712a4f38374d6cb0d6c8d` |
| `src/tensorlbm/mixed_ad.py` (shipped wrapper, read-only reference) | `7b3e0f599ad6e3eb7b09ee943bd2df4dea9fee6c7fa6d259d234c90244fad04a` |

Audited worktree commit: `15ab9d1622888976dc061470c8216c372141d64f`.
Raw evidence: `docs/theme-adapp-1231-1434-94/results.json` (primary) and
`docs/theme-adapp-1231-1434-94/results_threads_default.json` (secondary).
Every number below is injected from those files by
`tools/theme-adapp-1231-1434-94_render_report.py`; none is hand-copied.

This is a technical audit of a benchmark and its gate.  It is **not** an
engineering acceptance: no statement here should be read as "validated", and
any acceptance decision belongs to an independent verification task.

## 1. What was audited and how

The audited benchmark times three local autograd wrappers (`legacy`,
`optimized`, `minimal`) on a 4x4x4
D3Q19-shaped matmul in float64 on cpu and reports a
`minimal`-versus-`optimized` backward speedup.  Its test file gates that
speedup.

Predeclared audit design (fixed before any measurement was inspected):

* warm-up of 300 calls per scope, then
  40 paired blocks; inside every block the four scopes are timed
  once each in a random permutation per block, fixed seed;
* 50 timed forward+backward calls per scope per block;
* ratio statistics are medians over blocks with a percentile bootstrap 95 %
  confidence interval (10000 resamples);
* gradient equivalence tolerance 1e-12;
  autocast drift tolerance 1e-06;
* decision rule for the pre-registered claim (1.1x):
  supported if the 95% bootstrap CI lower bound of the median ratio >= claim_ratio; refuted if the upper bound < claim_ratio; otherwise inconclusive.

The audit adds a fourth scope: the real shipped wrapper
`tensorlbm.mixed_ad.mixed_mm(a, x, "float32")`, to test whether the
benchmark's conclusion transfers to the library.

## 2. Measured timing (primary configuration)

Environment: torch 2.7.1, 1 intra-op
thread(s), cpu, float64.

Backward per call:

| scope | median (us) | min (us) | max (us) |
|---|---|---|---|
| legacy | 160.78 | 153.53 | 165.14 |
| optimized | 144.60 | 138.53 | 148.22 |
| minimal | 136.97 | 131.23 | 140.98 |
| library | 128.51 | 122.64 | 150.86 |

Forward per call:

| scope | median (us) | min (us) | max (us) |
|---|---|---|---|
| legacy | 74.46 | 70.37 | 77.46 |
| optimized | 58.31 | 56.42 | 59.84 |
| minimal | 53.25 | 51.18 | 54.91 |
| library | 89.16 | 85.22 | 104.34 |

Paired ratios (`numerator/denominator` on the backward time; > 1 means the
denominator scope is faster):

| ratio | blocks | median | 95% CI of median | block range | blocks >= 1.1x | blocks < 1.0x |
|---|---|---|---|---|---|---|
| optimized/minimal (the audited claim) | 40 | 1.0542 | [1.0491, 1.0593] | [1.0254, 1.0957] | 0.0% | 0.0% |
| optimized/library | 40 | 1.1266 | [1.1167, 1.1326] | [0.9183, 1.1623] | 87.5% | 2.5% |
| minimal/library | 40 | 1.0674 | [1.0585, 1.0728] | [0.8766, 1.1161] | 5.0% | 2.5% |

Total (forward+backward) `optimized/minimal`: median
1.0664, 95% CI
[1.0608,
1.0705].

The audited single-pass protocol, repeated 20 times with
50 iterations per scope, reports a median ratio of
1.0554 with a run-to-run range of
[1.0235, 1.0949]; 0.0% of those
repeats reach the pre-registered 1.1x.

Secondary configuration (default intra-op thread count,
20 paired blocks): median
`optimized/minimal` backward ratio
1.0593, 95% CI
[1.0489,
1.0647],
0.0% of
blocks reach 1.1x.

## 3. Numerical contract

State-gradient equivalence against the `legacy` scope (default path, no
autocast):

| scope | max relative difference | bitwise equal | within 1e-12 |
|---|---|---|---|
| legacy | 0.000e+00 | yes | yes |
| optimized | 0.000e+00 | yes | yes |
| minimal | 0.000e+00 | yes | yes |
| library | 0.000e+00 | yes | yes |

Inside a `cpu` autocast region
(`bfloat16`, autocast actually enabled:
True), compared with the no-autocast
reference:

| scope | forward dtype | gradient dtype | max relative drift | within 1e-06 |
|---|---|---|---|---|
| legacy | torch.float64 | torch.float64 | 0.000e+00 | yes |
| optimized | torch.float64 | torch.float64 | 0.000e+00 | yes |
| minimal | torch.float64 | torch.float64 | 3.441e-03 | NO |
| library | torch.float64 | torch.float64 | 0.000e+00 | yes |

Divergent scopes: `['minimal']`.

## 4. Shape sweep and dispatch probe

The audited benchmark only exercises one left-matrix shape.  The sweep repeats
the functional and timing probe on four cases, adding two auxiliary probes of
the shipped wrapper: `library_apply` (its autograd function called directly,
i.e. no public argument layer) and `library_mm` (same structure with the
shape dispatch removed).  `dispatch` is the branch each scope takes, derived
from its own source condition.

| case | left matrix | state columns | dispatch (legacy/optimized/minimal/library) | failed scopes | claim ratio optimized/minimal | library_mm/library backward |
|---|---|---|---|---|---|---|
| `audited_19x29` | 19x29 | 64 | legacy:mm/optimized:mm/minimal:mm/library:mm | none | 1.0467 | 0.941 [0.934, 0.954] |
| `moment_like_4x29` | 4x29 | 64 | legacy:mm/optimized:mm/minimal:mm/library:linear | none | 1.0546 | 0.782 [0.768, 0.895] |
| `narrow_19x4` | 19x4 | 64 | legacy:linear/optimized:linear/minimal:mm/library:mm | legacy, optimized | n/a (scope failed) | 0.913 [0.895, 0.945] |
| `audited_19x29_n4096` | 19x29 | 4096 | legacy:mm/optimized:mm/minimal:mm/library:mm | none | 0.9937 | 1.001 [0.978, 1.060] |

Failure detail:

* `narrow_19x4` / `legacy`: RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x19 and 4x19)
* `narrow_19x4` / `optimized`: RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x19 and 4x19)

Auxiliary-probe reading (primary configuration, 10
paired blocks per case, 20 timed calls
per scope per block): removing the public argument layer changes nothing measurable
(`library_apply`/`library` ratios stay at 1.00), while removing the shape
dispatch from the backward shortens it at small state sizes and converges to
parity at 4096 state columns.  The dispatch condition
itself differs between the audited stand-ins and the shipped wrapper: the
stand-ins test `a.shape[1] <= 4` while the shipped wrapper tests
`a_t.shape[1] <= 4`, that is the number of *rows* of `a`.

## 5. Findings (severity ranked)

### F1 — high — the audited `minimal` candidate silently changes the numerical contract under autocast

`minimal` removes the autocast guard from the backward pass.  Its state VJP is
therefore evaluated in the autocast dtype instead of FP32 whenever the caller
is inside an autocast region, which is exactly the mixed-precision setting the
module targets.  Measured drift of the state gradient against the no-autocast
reference: 3.441e-03
(tolerance 1e-06), while `legacy`, `optimized` and the
shipped library wrapper are bitwise identical to the reference.  The merged
test file never mentions autocast (0 occurrences), so the candidate scope
passes all of its tests while not being semantics-preserving; promoting it
into the library unchanged would silently degrade the documented FP32 VJP
contract.  Reproduction:
`pytest tests/test_theme-adapp-1231-1434-94_vjp_bench_audit.py -k autocast`.

### F2 — high — the benchmark does not time the shipped library wrapper

The benchmark module imports ['__future__', 'argparse', 'json', 'os', 'pathlib', 'statistics', 'time', 'torch', 'torch.nn.functional', 'typing'] only; it never imports
the library.  Its `optimized` scope, documented as "current
``mixed_mm(..., "float32")``", is a local re-implementation
(`bench_scope2_is_local_reimplementation = True`).
The structures differ: the shipped wrapper precomputes the low-precision
transpose once in the forward pass
(`library_forward_precomputes_transpose = True`),
while the audited scopes recast the constant matrix inside every backward call
(6 occurrences of
`torch.mm(a.T.float(), g.float())`).  Measured consequence: the shipped wrapper
is 1.127x faster in backward
than the scope the benchmark calls "optimized" (95% CI
[1.117,
1.133]) and
1.067x faster than `minimal`
(95% CI [1.058,
1.073]).  Any statement
about "wrapper overhead" drawn from this benchmark does not transfer to the
library, and `minimal` is not the fastest available backward path.

### F3 — high — the pre-registered 1.1x speedup claim is refuted

Median `optimized/minimal` backward ratio
1.0542 with 95% CI
[1.0491,
1.0593];
0.0% of the
40 paired blocks reach 1.1x, and
0.0% of the 20 repeats of the audited
single-pass protocol do.  The confidence interval lies entirely below the
claimed ratio, so the claim is refuted under the predeclared decision rule.
This is consistent with the audited test's own docstring, which records an
observed band of 0.97-1.07x.

### F4 — medium — the merged performance gate cannot detect a regression and contradicts its own documentation

The gate asserts `speedup >= 0.95`.  The same file's
docstring states that the acceptance gate is 1.02x and that it was relaxed
from 1.1x (`gate_states_relaxed_from_claim =
True`), and the module docstring
describes the same number as "faster".  Because the ratio is
`optimized/minimal`, a value below 1.0 is a regression: the gate accepts
`accepts_no_speedup = True` and regressions up to
5.26%.  Measured pass rates on the
paired blocks: 100.0% at the asserted
threshold, 100.0% at the
documented 1.02x, and
0.0% at the
pre-registered 1.1x.

### F5 — medium — the protocol does not implement its documented design and reports no uncertainty

The module docstring promises a rotating measurement order
(`bench_docstring_claims_rotating_order =
True`), but `run_benchmark` uses a
fixed scope order (`run_benchmark_uses_random_order =
False`), has no warm-up
(`run_benchmark_has_warmup = False`), no
repetitions (`run_benchmark_has_repetitions =
False`) and imports `statistics` without
using it (`bench_imports_statistics_but_unused =
True`).  Measured consequence: a
single pass varies over [1.0235, 1.0949] across
20 repeats, a spread comparable to the margin the documented 1.02x
threshold would have to resolve.  In this environment the median of the
fixed-order protocol (1.0554) agrees with the randomised paired
design (1.0542) to within
0.12%,
so the ordering bias itself is small here; the defect is the missing
uncertainty, which makes any threshold gate on a single pass unsound.  The
run-to-run noise grows with the state size: at 4096 state
columns with the default (unpinned) thread count the audited claim ratio has a
per-block range [0.6840, 1.4725], 95% CI [0.8802, 1.1535], which spans 1.0 and therefore cannot decide any threshold.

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
  `RuntimeError`
  (`mat1 and mat2 shapes cannot be multiplied (64x19 and 4x19)`) in the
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
5.9%
at the audited shape, where the dispatch only adds a Python-level branch, and by
21.8%
at the moment-like shape, where the `F.linear` branch is actually taken; the
difference between the two cases is the cost of that branch on this runner.
At 4096 state columns the `library_mm`/`library` ratio
is 1.0005,
i.e. parity, so this is a small-state effect.  The audited benchmark cannot see
any of it, because it never times the shipped wrapper.

## 6. Overstated claims found in the audited artifacts

1. "`minimal` ... removes the autocast check (cached at module level for CPU)"
   — the cached flag is computed but never consulted; the check is removed, not
   cached (F1).
2. "All scopes use identical inputs, thread count, iteration count, and
   rotating measurement order" — the order is fixed (F5).
3. "Minimal is >= 0.95x faster than optimized" — 0.95 is a ratio floor that
   also passes for a regression of up to 5.26%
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
* the 1.1x backward speedup, which is the acceptance
  criterion recorded for the audited unit, not a physical reference value.

Deviations are reported as measured ratios, drifts and pass rates.  No
statement in this report asserts that any component is engineering-acceptable.

## 8. Checks not run

* No accelerator measurement: the audited benchmark and this audit are
  cpu-only; the library's accelerator code paths were not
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
PYTHONPATH=src python3 tools/theme-adapp-1231-1434-94_vjp_bench_audit.py \
    --blocks 40 --inner 50 \
    --warmup 300 --repeat 20 \
    --bootstrap 10000 --threads 1 \
    --output docs/theme-adapp-1231-1434-94/results.json
PYTHONPATH=src python3 tools/theme-adapp-1231-1434-94_render_report.py
PYTHONPATH=src python3 -m pytest \
    tests/test_theme-adapp-1231-1434-94_vjp_bench_audit.py -q
```
