# Independent adversarial audit — the merged `solver3d` no-LAPACK import gate

* Audited artifact: `tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py` (merged)
* Comparison gate: `tests/test_theme-siteadapt-1230-1815-50_no_lapack.py` (pre-existing, same repository)
* Commits: audited file last touched in `c9f7be1fc`; audit executed on `43d4fa9b9`
* Environment: torch 2.7.1, numpy 2.4.6, python 3.11
* Audited artifact and every existing test were left untouched; all mutants
  lived in a throw-away copy of the source tree.
* **Disposition: request changes** (see §7). The audited gate is not
  worthless — it catches two regression classes the comparison gate misses —
  but it does not exercise the code path it is named after, its premise is
  inaccurate, and it can break an unrelated test in the same session.

## 1. Independently reconstructed execution path

`import tensorlbm.solver3d` runs `_build_d3q19_mrt_matrices()` at module
level, which builds the 19x19 MRT matrix and then calls
`linalg_safe.inverse_f64` and the roundoff-aware rank helper.  Both helpers
collect LAPACK candidates first and only fall back to pure torch when no
candidate passes the residual gate:

1. `inverse_f64` tries `torch.linalg.inv`, then `np.linalg.inv`, and
   returns the **first** candidate whose equilibrated identity residual
   passes; the pure-torch Gaussian elimination runs only if both fail.
2. the rank helper tries `torch.linalg.svdvals` and falls back to a
   one-sided Jacobi SVD; it has no numpy candidate.

Consequence: a mask that blocks only numpy leaves the torch candidate
available, and a mask that blocks only torch leaves the numpy candidate
available for the inverse.  Only a double block reaches the fallbacks.

## 2. Blocking-arm measurements

| arm | blocked | import | residual L | residual R | rank | LAPACK entry-point attempts (blocked ones included) | pure-torch fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | nothing | ok | 3.553e-15 | 3.192e-16 | 19 | — | — |
| A1 | numpy inv+rank (audited gate) | ok | 3.553e-15 | 3.192e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A1i | numpy inv+rank, instrumented | ok | 3.553e-15 | 3.192e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A1x | numpy inv+rank (literal None) | ok | 3.553e-15 | 3.192e-16 | 19 | {'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A2 | torch.linalg | ok | 8.882e-16 | 4.580e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A3 | torch.linalg + numpy LAPACK | ok | 2.132e-14 | 9.714e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A3b | same, linalg_safe preloaded | ok | 2.132e-14 | 9.714e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | — |
| A3i | same, instrumented | ok | 2.132e-14 | 9.714e-16 | 19 | {'np.linalg.inv': 1, 'torch.linalg.inv': 1, 'torch.linalg.svdvals': 1} | {'fallback.tensorlbm.linalg_safe._inverse_f64_pure_torch': 1, 'fallback.tensorlbm.theme_siteadapt_1230_0753_29_rank._column_norms_f64_pure_torch': 2, 'fallback.tensorlbm.theme_siteadapt_1230_0753_29_rank._singular_values_f64_pure_torch': 1} |

Deviation of each arm from the unblocked baseline:

| arm | max abs diff of M | max abs diff of M^-1 | max rel diff of M^-1 |
| --- | --- | --- | --- |
| A1 | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| A1i | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| A1x | 0.000e+00 | 0.000e+00 | 0.000e+00 |
| A2 | 0.000e+00 | 1.735e-16 | 5.204e-16 |
| A3 | 0.000e+00 | 8.882e-16 | 2.665e-15 |
| A3b | 0.000e+00 | 8.882e-16 | 2.665e-15 |
| A3i | 0.000e+00 | 8.882e-16 | 2.665e-15 |

Measured: under the audited gate's own mask the instrumented fallbacks are invoked 0 times, while the double-block positive control invokes them 4 times.

## 3. Pre-registered mutant matrix

Expectations were written into the harness before any gate was run; a gate
`caught` a mutant when its pytest run reported at least one failure.

| id | kind | audited gate | comparison gate | matches expectation |
| --- | --- | --- | --- | --- |
| M0 | control | pass (exp pass) | pass (exp pass) | yes |
| M1 | numpy-lapack-dependence | caught (exp caught) | pass (exp pass) | yes |
| M2 | torch-lapack-dependence | pass (exp pass) | caught (exp caught) | yes |
| M3 | torch-lapack-dependence | pass (exp pass) | caught (exp caught) | yes |
| M4 | vacuous-contract | pass (exp pass) | pass (exp pass) | yes |
| M5 | module-level-torch-lapack | pass (exp pass) | caught (exp caught) | yes |
| M6 | silent-numerical-corruption | caught (exp caught) | pass (exp pass) | yes |

Mutant descriptions:

* **M0** — unmutated control
* **M1** — import chain calls np.linalg.inv directly (`src/tensorlbm/solver3d.py`)
* **M2** — import chain calls torch.linalg.inv directly (`src/tensorlbm/solver3d.py`)
* **M3** — rank check calls torch.linalg.matrix_rank directly (`src/tensorlbm/solver3d.py`)
* **M4** — import-time rank contract weakened to a vacuous bound (`src/tensorlbm/solver3d.py`)
* **M5** — linalg_safe gains a module-level torch.linalg call (`src/tensorlbm/linalg_safe.py`)
* **M6** — production MRT inverse silently scaled by (1 + 1e-7) (`src/tensorlbm/solver3d.py`)

Coverage: the audited gate catches ['M1', 'M6'], the comparison gate catches ['M2', 'M3', 'M5']; no gate catches ['M4'].

## 4. Session-level side effects

* After the **merged** gate runs in the same session the process-wide capability registry holds 4 ids instead of 14 (10 lost), and `sys.modules['tensorlbm.solver3d']` is a different object (`test_module_identity_preserved`: FAILED).
* After the **preexisting** gate runs in the same session the process-wide capability registry holds 4 ids instead of 14 (10 lost), and `sys.modules['tensorlbm.solver3d']` is a different object (`test_module_identity_preserved`: FAILED).

Effect on a real repository test (fixed file order, no mutation):

| session order | return code | passed | failed | failing test |
| --- | --- | --- | --- | --- |
| audit_then_registry | 0 | 14 | 0 | — |
| merged_then_registry | 1 | 14 | 1 | tests/test_capability_registry.py::test_import_mode_matches_static_mode |
| preexisting_then_registry | 1 | 14 | 1 | tests/test_capability_registry.py::test_import_mode_matches_static_mode |
| registry_alone | 0 | 10 | 0 | — |

## 5. Assertion inventory of the audited gate (AST-derived)

| test | asserts | numeric comparison |
| --- | --- | --- |
| `test_collide_mrt3d_callable` | 3 | no |
| `test_import_without_lapack` | 2 | no |
| `test_inverse_identity_residual` | 2 | yes |
| `test_m_d3q19_data_finite` | 3 | no |
| `test_m_d3q19_inv_data_finite` | 3 | no |

Total asserts: 13; tests carrying a numeric comparison: 1 of 5.

## 6. Claims checked

| claim (source) | verdict | measured |
| --- | --- | --- |
| "5/5 pytest pass" (task headline) | reproduced | unmutated control: 5 passed, 0 failed |
| "verifies that the no-LAPACK path works for solver3d" (docstring) | not supported | pure-torch fallback invocations under the gate's own mask: 0; double-block positive control: 4 |
| "the coverage gap left by test_no_lapack_import.py ... but not solver3d" (docstring) | partially true | the named file does not cover solver3d, but `tests/test_theme-siteadapt-1230-1815-50_no_lapack.py` already does |
| "M @ M^-1 residual < 1e-10" (assertion) | holds | 3.553e-15 under the gate's mask; 2.132e-14 with every LAPACK entry point blocked |

## 7. Findings

### F1 (high) — The gate never executes the no-LAPACK fallback it is named after

* Impact: A regression that breaks the pure-torch inverse or the pure-torch SVD is invisible to this gate; M2, M3 and M5 all survive it.
* Likelihood: certain for the current mask (measured, not inferred)
* Scope: the audited gate only; the comparison gate covers the torch side
* Evidence: probe.json (A1i vs A3i counters), matrix/M2.json, matrix/M3.json, matrix/M5.json

### F2 (high) — Running the gate first breaks an unrelated existing test in the same session

* Impact: tests/test_capability_registry.py::test_import_mode_matches_static_mode fails when the gate runs earlier in the session; the comparison gate has the same defect, the audited gate triggers it five times per session.
* Likelihood: certain for that file order (measured); unknown for the default full-suite order (not run)
* Scope: any test in the same session that reads process-wide module or registry state
* Evidence: session/merged_then_registry.json, session/registry_alone.json, pollution.json

### F3 (medium) — The stated coverage gap does not exist

* Impact: solver3d no-LAPACK import was already covered, with a stronger mask (whole torch.linalg blocked) and a full module purge; the new file reads as a gap filler and can be mistaken for the only coverage.
* Likelihood: certain (both files exist on this commit)
* Scope: documentation of the audited gate
* Evidence: tests/test_theme-siteadapt-1230-1815-50_no_lapack.py::test_solver3d_import_no_lapack

### F4 (medium) — Assertions are weak and the rank contract is unpinned

* Impact: Only one of five tests carries a numeric comparison; no gate re-checks the module's own import-time rank contract, so a vacuous rank assertion (M4) survives both gates.
* Likelihood: certain for the current assertions (AST-derived and mutation-tested)
* Scope: the audited gate and the comparison gate
* Evidence: matrix/M4.json, AST assertion inventory (§5)

### F5 (low) — linalg_safe stays cached while everything else is purged

* Impact: A module-level LAPACK dependency introduced inside linalg_safe is not re-executed under this gate, so it cannot be observed.
* Likelihood: certain for the current purge policy (M5 survives)
* Scope: the audited gate only
* Evidence: matrix/M5.json

### F6 (informational) — The underlying contract holds and is better than the gates suggest

* Impact: A fresh interpreter with every LAPACK entry point blocked imports solver3d successfully and builds matrices whose identity residuals and rank match the LAPACK path; the deviation is quantified in §2.
* Likelihood: measured on this container only
* Scope: the production 3D import chain
* Evidence: probe.json (A3, A3b, A3i)

## 8. Remediation proposed (not applied)

1. Block `torch.linalg` as a whole in addition to the numpy entry points, so
   the gate actually reaches the pure-torch fallbacks (F1).
2. Purge `tensorlbm.linalg_safe` as well, or run the import in a subprocess, so
   module-level dependencies are re-executed and no session state is destroyed
   (F2, F5).
3. Replace the finiteness-only assertions with the rank contract and the
   fallback-versus-LAPACK deviation (F4).
4. Correct the docstring: the coverage gap is not real (F3).

`tests/test_theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py` already
provides the missing coverage as a new file, without touching the audited
artifact or any existing assertion.

## 9. Checks not run and independence limitations

* No full-suite run was performed, so whether the order-dependent failure of
  F2 occurs under the repository's default file order is **not measured**.
  By file name the registry test sorts before the audited gate, which would
  hide it; that is an inference, not a measurement.
* No wheel without LAPACK was available.  The blocking arms replace
  `torch.linalg` with an attribute-raising proxy and the numpy LAPACK entry
  points with raising stubs.  Every `torch.linalg` use in the import chain is
  an attribute access, so the proxy is faithful for this chain, but a wheel
  whose numpy fails to import entirely is not simulated.
* No measurement was taken on the production CPU runner; all numbers come from
  the container used for editing.
* The auditor read the audited file and the repository sources, not the
  author's self-assessment, but the audit was performed by an agent from the
  same model family as the author, so it is not an independent-model review.

## 10. Reproduce

```
python3 tools/theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py \
    --mode all --outdir docs/theme-siteadapt-1231-1633-33_no_lapack_gate_audit
python3 -m pytest tests/test_theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py -q
```
