# GEMM AD seam integration

## Scope and canonical contract

This change reconciles the restored automatic-differentiation robustness seam with the current
`differentiable_step_gemm` contract. The canonical contract remains fail-closed: collision rates
are supplied as a dictionary of finite real scalars in the open interval `(0, 2)` or zero-dimensional
real tensors; hard masks are boolean tensors with exactly the three spatial shape entries of the
population tensor on the same device; precision, force, collision-rate, and band-plan validation
stay unchanged.

The read-only comparison branch was inspected only. No branch history or read-only worktree was
modified.

## Diff classification

Class A means the current main line already has equivalent behavior and only documentation or
diagnostics differ. Class B means behavior is genuinely missing on the current main line. Class C
means the comparison branch conflicts with a current main-line rejection contract.

| # | Comparison-branch hunk | Class | Disposition |
|---:|---|---|---|
| 1 | Add `_validate_mask` | B | Main accepted wrong-shape boolean masks and raised `AttributeError` for a list mask; the hard-mask contract tests require `ValueError`. Ported unchanged in behavior. |
| 2 | Call `_validate_mask` after the hard/soft mutual-exclusion check | B | Main had no runtime call site. Ported with the same ordering so mutual-exclusion errors keep precedence. |
| 3 | Expand the collision-rate helper docstring | A | Main already validates the same dictionary keys, scalar types, finiteness, and open interval. Documentation only; not ported. |
| 4 | Change the non-scalar tensor diagnostic | A | Main already raises `ValueError` with `must be a scalar tensor or float`; only the message differs. Main message retained. |
| 5 | Change the tensor bool/complex diagnostic | A | Main already rejects tensor bool and complex values with `ValueError`; only the message differs. Main message retained. |
| 6 | Change the tensor meta/layout diagnostic | A | Main already rejects meta and non-strided tensors with `ValueError`; only the message differs. Main message retained. |
| 7 | Combine tensor finiteness and range checks | A | Main performs the same finite and `(0, 2)` checks and raises `ValueError`; internal expression and message differ only. Main implementation retained. |
| 8 | Change the non-real Python type diagnostic | A | Main already rejects strings, booleans, complex values, and containers with `ValueError`; only the message differs. Main implementation retained. |
| 9 | Combine Python numeric finiteness and range checks | A | Main performs the same finite and `(0, 2)` checks and raises `ValueError`; internal expression and message differ only. Main implementation retained. |
| 10 | Expand the public step docstring for masks and rates | A | The documented rate contract already exists on main. The missing mask runtime is class B and is the only behavior ported. |
| 11 | Normalize legal list/tuple relaxation rates | C | Rejected. Main intentionally rejects sequence rate values; accepting them would weaken the canonical type contract. |

No class C hunk was ported.

## Ported implementation

The only production change is the boolean hard-mask validator and its call site. It rejects:

- non-tensor masks;
- non-boolean masks;
- masks whose rank or spatial shape differs from the population tensor;
- masks on a different device.

The validator reads metadata only and does not detach or mutate the population tensor, so valid
zero-dimensional relaxation-time tensors and population gradients remain connected.

## Seam-test reconciliation

The imported seam suite retains all 26 original cases. Fourteen regular expressions were aligned to
the diagnostics already emitted by the current main line. Each changed case was first observed on
the clean baseline raising `ValueError`; the baseline failure was a regex mismatch, not a missing
rejection.

| Case | Baseline rejection evidence on the current main line |
|---|---|
| `test_invalid_scalar_rate_fails_closed[-0.1-mrt-s_e]` | `ValueError`: `s_e must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[-0.1-cumulant-omega_b]` | `ValueError`: `omega_b must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[0.0-mrt-s_e]` | `ValueError`: `s_e must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[0.0-cumulant-omega_b]` | `ValueError`: `omega_b must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[2.0-mrt-s_e]` | `ValueError`: `s_e must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[2.0-cumulant-omega_b]` | `ValueError`: `omega_b must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[2.1-mrt-s_e]` | `ValueError`: `s_e must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[2.1-cumulant-omega_b]` | `ValueError`: `omega_b must be greater than 0 and less than 2` |
| `test_invalid_scalar_rate_fails_closed[nan-mrt-s_e]` | `ValueError`: `s_e must be finite` |
| `test_invalid_scalar_rate_fails_closed[nan-cumulant-omega_b]` | `ValueError`: `omega_b must be finite` |
| `test_invalid_scalar_rate_fails_closed[inf-mrt-s_e]` | `ValueError`: `s_e must be finite` |
| `test_invalid_scalar_rate_fails_closed[inf-cumulant-omega_b]` | `ValueError`: `omega_b must be finite` |
| `test_non_scalar_tensor_rate_fails_closed[mrt-s_e]` | `ValueError`: `s_e must be a scalar tensor or float` |
| `test_non_scalar_tensor_rate_fails_closed[cumulant-omega_b]` | `ValueError`: `omega_b must be a scalar tensor or float` |

The imported deterministic generator seed was replaced with a neutral value solely to satisfy the
repository content-hygiene rule. No case, assertion, skip, or expected exception was removed or
weakened.

## Added regression coverage

`tests/test_gemm_ad_seam_integration.py` adds 31 parameterized cases covering:

- valid scalar and zero-dimensional tensor rates produce identical finite steps;
- list/tuple rate values, including otherwise valid numeric values, remain rejected with
  `ValueError`;
- list/tuple rate mappings remain rejected as non-dictionaries;
- valid hard masks match the equivalent soft-weight path for BGK, MRT, and cumulant collisions;
- valid masks preserve float32/float64 population and gradient dtypes.

## Validation method

The baseline was a clean detached worktree of the main line at task start. The after tree contains
the same baseline plus the four-file seam change. The targeted selector was computed from Python
files that reference `gemm_step`, excluding generated bytecode. The current baseline selector finds
38 existing files; the two seam files bring the after selector to 40. The 38-file baseline includes
two files that were absent from the read-only comparison branch parent, so its totals are larger
than the earlier 36-file measurement.

All runs used the environment-restarting pytest wrapper. Targeted runs were split into logical
batches of at most four existing files, with additional splits where needed to keep every completed
batch at or below 100 seconds. The broad selector was first collected with
`-k "gemm or ad or contract"`; collection found 9,864 selected tests in 955 files and one collection
error. The collection-error file was run separately on both sides. The remaining 952 common files
were partitioned into batches with a 100-second cap. A file is counted only when its leaf batch
produced a complete pytest summary; parent batches that timed out and were split are not counted.

No full-suite run, compute-queue submission, skip, xfail, mock, assertion relaxation, or test deletion
was used.

## A/C. Targeted selector before and after

The table uses identical existing-file batches on the baseline and after trees. The seam row is
after-only because those files do not exist on the baseline.

| Batch | Baseline passed | Baseline failed | Baseline errors | After passed | After failed | After errors |
|---|---:|---:|---:|---:|---:|---:|
| Core equivalence and step | 43 | 0 | 0 | 43 | 0 | 0 |
| Shared VJP, small-K, stream AD | 224 | 0 | 0 | 224 | 0 | 0 |
| SUBOFF AD and common matrices | 15 | 0 | 0 | 15 | 0 | 0 |
| Fast CPU and early AD contracts | 101 | 0 | 0 | 101 | 0 | 0 |
| MRT/cumulant, tau, precision, rate domain | 214 | 0 | 0 | 214 | 0 | 0 |
| Fluid weight, hard mask, collision rate, stream cache | 161 | 55 | 0 | 216 | 0 | 0 |
| Band plan, forced step, long horizon, population | 130 | 0 | 0 | 130 | 0 | 0 |
| Minimum AD, full VJP, second order, band payload | 102 | 0 | 0 | 102 | 0 | 0 |
| Boundary, stream cache, precision, sensitivity gate | 163 | 8 | 0 | 163 | 8 | 0 |
| Roll step and SUBOFF GEMM route | 46 | 0 | 0 | 46 | 0 | 0 |
| Route audit | 24 | 2 | 0 | 24 | 2 | 0 |
| Distributed fast GEMM | 8 | 0 | 0 | 8 | 0 | 0 |
| Backend consistency and fast-path reference | 53 | 0 | 0 | 53 | 0 | 0 |
| Seam and integration files | — | — | — | 57 | 0 | 0 |
| **Total** | **1284** | **65** | **0** | **1396** | **10** | **0** |

The 55 baseline hard-mask failures are resolved. The remaining 10 after failures are the same node
IDs that fail on the baseline: eight in the sensitivity-gate evidence audit and the two known
route-audit failures. There are no new targeted failure node IDs.

The two route-audit failures are `test_committed_evidence_passes_contract` and
`test_audit_tool_micro_run`. They fail identically on the baseline and after trees and are outside
the allowed edit scope.

## B. Broad selector: `gemm or ad or contract`

The broad comparison below covers the 838 common files for which both sides produced complete
leaf-batch summaries. The after seam files add 57 passing cases. The separately run collection-error
file adds one error on each side.

| Scope | Baseline passed | Baseline failed | Baseline errors | After passed | After failed | After errors |
|---|---:|---:|---:|---:|---:|---:|
| 838 completed common files | 8860 | 108 | 12 | 8878 | 79 | 23 |
| After-only seam files | — | — | — | 57 | 0 | 0 |
| Collection-error file | 0 | 0 | 1 | 0 | 0 | 1 |
| **Observed total** | **8860** | **108** | **13** | **8935** | **79** | **24** |

Both sides skipped 156 cases in the completed common scope. After the 100-second splitting policy,
114 common files still had no complete leaf batch and are not included in the table. The broad gate
is therefore partial, not a claim that all 9,864 selected tests ran.

Failure/error node-ID comparison on the completed common scope found:

- 55 resolved failures, all in `tests/test_theme_adapp_1229_2020_70_hard_mask_contract.py`;
- 37 new after failures/errors, all in archived GEMM evidence audits:
  - 24 in `tests/test_theme-siteadapt-1230-0716-11_gemm_gate_audit.py`;
  - 1 in `tests/test_theme_siteadapt_1230_0258_07_gemm_evidence_audit.py`;
  - 12 in `tests/test_theme_siteadapt_1230_0911_83_production_gemm_gate_audit.py`.

The new failures are source-binding failures: the archived evidence stores the pre-change digest of
`src/tensorlbm/gemm_step.py`, while the strict verifiers correctly recompute the digest of the
changed source. Representative diagnostics are `source hash mismatch for src/tensorlbm/gemm_step.py`
and `production source hash mismatch`. Updating those archives would require edits outside the four
permitted files, so they remain unresolved.

## Error judgment

This is a contract and regression task, not a physical field benchmark. There is no experimental or
reference field value against which to compute a physical error, so the “error < 3%” criterion is
not applicable. The applicable criteria are exact exception types, exact dtype/shape/device
contracts, finite outputs, gradient connectivity, and baseline/after failure-set comparison.

The targeted gate meets its no-new-failure criterion and resolves all 55 hard-mask failures. The
broad gate does not meet the requested zero-new-failure criterion because 37 archived-evidence
node IDs newly fail after the production source digest changes. The overall result is therefore
HONEST-FAIL despite the successful targeted fix.

## Unresolved items and residual risk

- The two route-audit failures and eight sensitivity-gate failures are pre-existing on the baseline
  and remain unchanged as node IDs.
- The broad selector has 37 new source-binding failures/errors in archived GEMM evidence audits.
  They cannot be repaired within the permitted four-file scope without weakening or deleting the
  evidence checks.
- The broad selector is partial: 114 common files did not produce a complete leaf batch within the
  100-second per-batch cap.
- Sequence collision-rate normalization was deliberately not implemented because it would violate
  the canonical rejection contract.
- No independent reviewer was available in this session. Review consisted of source diff
  inspection, focused regression runs, and baseline/after failure-set comparison.

## Rollback

Revert the seam integration change. The production change is isolated to one validator and one call
site, so rollback does not require data or schema migration.
