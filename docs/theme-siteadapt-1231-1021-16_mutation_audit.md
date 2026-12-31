# GEMM collision mutation-survival audit (theme-siteadapt-1231-1021-16)

Scope: `src/tensorlbm/gemm_collision.py`. This is a **test-strength measurement**, not a
physics validation. It quantifies how many semantic implementation errors the existing
GEMM-consistency test family detects; it does not claim that the operators are correct.

## Method

* 12 existing test modules that bound the GEMM collision operators against an
  eager / cross-backend / analytic reference are used unchanged as the detector set
  (listed in `tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py`).
* 25 semantic source-level mutations + 2 plumbing controls
  + 1 mutation that is expected to be exactly equivalent are injected
  one at a time. Each mutant is a single textual replacement inside one function, applied to a
  copy of the module source that is installed into `sys.modules` by a pytest plugin, so the
  detector files themselves are never modified.
* A mutant is **killed** when the detector run exits non-zero or reports failures/errors.
  Baseline (unmutated) detector run: `{'passed': 103}` (rc=0).

## Result with the existing consistency family only

* semantic mutants killed: **20/25**
* plumbing controls killed: **2/2** (the harness can see a broken operator)
* exactly-equivalent mutation survived: 1/1 (as predicted)
* survivors: `trt_opposite_identity`, `backend_split_route`, `backend_packed_route`, `cumulant_one_stress`, `cumulant_omega_inverted`

| mutant | kind | function | killed | rc | counts | note |
|---|---|---|---|---|---|---|
| `control_bgk_identity` | control | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 87}` | control: collision removed entirely; must be detected |
| `control_mrt_no_relax` | control | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 99}` | control: MRT relaxation removed entirely; must be detected |
| `mixed_no_promote` | equivalent-expected | `collide_bgk_gemm_mixed` | False | 0 | `{'passed': 103}` | promotion to FP32 removed; FP32 state minus BF16 equilibrium promotes back |
| `backend_packed_route` | semantic | `collide_bgk_backend` | False | 0 | `{'passed': 103}` | dispatch table routes the packed backend to the unfused GEMM operator |
| `backend_split_route` | semantic | `collide_bgk_backend` | False | 0 | `{'passed': 103}` | dispatch table routes the split backend to the packed GEMM operator |
| `bgk_quadratic_features_zero` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 87}` | second-order equilibrium terms dropped |
| `bgk_relax_sign` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 17, 'passed': 86}` | sign error in the relaxation increment |
| `bgk_rho_floor` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 4, 'passed': 99}` | density floor raised to 1.0: velocity wrong wherever rho < 1 |
| `bgk_tau_scale` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 87}` | relaxation rate off by 0.1 % |
| `conservative_sign` | semantic | `restore_collision_moments` | True | 1 | `{'failed': 3, 'passed': 100}` | moment restoration applied with the wrong sign |
| `conservative_skip` | semantic | `collide_bgk_gemm_mixed_conservative` | True | 1 | `{'failed': 3, 'passed': 100}` | conservation correction silently skipped |
| `cumulant_omega_inverted` | semantic | `collide_cumulant_gemm` | False | 0 | `{'passed': 103}` | stress relaxation factor (1 - omega) -> omega |
| `cumulant_one_stress` | semantic | `collide_cumulant_gemm` | False | 0 | `{'passed': 103}` | one off-diagonal stress component never relaxed |
| `d2q9_diag_weight` | semantic | `_matrices` | True | 1 | `{'failed': 7, 'passed': 96}` | D2Q9 diagonal weight 1/36 -> 1/18 (mass not conserved) |
| `eq_cross_coeff` | semantic | `_matrices` | True | 1 | `{'failed': 22, 'passed': 36, 'errors': 45}` | off-diagonal equilibrium coefficient missing the factor 2 |
| `eq_linear_coeff` | semantic | `_matrices` | True | 1 | `{'failed': 31, 'passed': 27, 'errors': 45}` | first-order equilibrium coefficient 3 -> 3.5 |
| `fused_missing_eye_scale` | semantic | `_fused_matrix` | True | 1 | `{'failed': 6, 'passed': 97}` | fused matrix forgets the (1 - omega) population block |
| `fused_tau_cache_key` | semantic | `collide_bgk_gemm_fused` | True | 1 | `{'failed': 6, 'passed': 97}` | fused relaxation uses a 0.1 % wrong tau |
| `hermite_weight_drop` | semantic | `_hermite_matrices` | True | 1 | `{'failed': 6, 'passed': 97}` | Hermite reconstruction loses the lattice weights |
| `mixed_moments_lowp` | semantic | `collide_bgk_gemm_mixed` | True | 1 | `{'failed': 6, 'passed': 97}` | macroscopic moments leak into the low-precision operand dtype |
| `mrt_no_equilibrium` | semantic | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 99}` | relaxation towards zero instead of towards the equilibrium moments |
| `mrt_rate_swap` | semantic | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 99}` | shear and third-order relaxation rates swapped (historical defect shape) |
| `rlbm_relax_factor` | semantic | `regularized_relax_gemm` | True | 1 | `{'failed': 6, 'passed': 97}` | non-equilibrium relaxation factor (1 - 1/tau) -> (1 - tau) |
| `split_drop_quadratic` | semantic | `collide_bgk_gemm_split` | True | 1 | `{'failed': 6, 'passed': 97}` | split backend drops the quadratic equilibrium GEMM |
| `split_tau_invert` | semantic | `collide_bgk_gemm_split` | True | 1 | `{'failed': 6, 'passed': 97}` | relaxation divides by tau -> multiplies by tau |
| `trt_opposite_identity` | semantic | `_opposite_matrix` | False | 0 | `{'passed': 103}` | opposite-direction matrix degenerates to the identity |
| `trt_rate_swap` | semantic | `trt_relax_gemm` | True | 1 | `{'failed': 6, 'passed': 97}` | symmetric/antisymmetric rate pair swapped |
| `trt_sm_formula` | semantic | `trt_relax_gemm` | True | 1 | `{'failed': 6, 'passed': 97}` | magic-parameter relation uses tau_plus instead of tau_plus - 0.5 |

### Why the survivors survived

* `trt_opposite_identity` — the existing TRT test builds its reference index with
  `_opposite_matrix(...).argmax(1)`, i.e. from the function under test, so a degenerate
  opposite matrix is invisible to it.
* `backend_split_route`, `backend_packed_route` — the split/packed/unfused BGK operators agree
  to round-off, so no tolerance-based comparison can observe a mis-routed dispatch table; and
  `packed` is not exercised by any dispatch test at all.
* `cumulant_one_stress`, `cumulant_omega_inverted` — the only existing test that touches
  `collide_cumulant_gemm` differentiates `f_col.sum()`, which is the total mass; the stress
  relaxation leaves mass invariant, so that gradient test cannot observe a wrong stress
  relaxation at all.

### Targeted re-check against other repository tests

The survivors were re-run against every other test module that imports the GEMM collision
module (outside the consistency family). None of them killed a survivor either.

| mutant | detectors outside the consistency family | rc | counts |
|---|---|---|---|
| `__baseline__` | test_ad_mrt_cumulant_gemm_m35967.py | 0 | `{'passed': 4}` |
| `cumulant_one_stress` | test_ad_mrt_cumulant_gemm_m35967.py | 0 | `{'passed': 4}` |
| `cumulant_omega_inverted` | test_ad_mrt_cumulant_gemm_m35967.py | 0 | `{'passed': 4}` |
| `__baseline__` | test_theme_siteadapt_1230_1903_84_gemm_finite_rate_contract.py<br>test_common_trt_gemm.py | 0 | `{'passed': 63}` |
| `trt_opposite_identity` | test_theme_siteadapt_1230_1903_84_gemm_finite_rate_contract.py<br>test_common_trt_gemm.py | 0 | `{'passed': 63}` |
| `__baseline__` | test_quadtree_level_collision.py | 0 | `{'passed': 3}` |
| `backend_split_route` | test_quadtree_level_collision.py | 0 | `{'passed': 3}` |
| `backend_packed_route` | test_quadtree_level_collision.py | 0 | `{'passed': 3}` |
| `__baseline__` | test_theme-siteadapt-1230-2104-76_bf16_collision_bound.py | 0 | `{'passed': 15}` |
| `mixed_no_promote` | test_theme-siteadapt-1230-2104-76_bf16_collision_bound.py | 0 | `{'passed': 15}` |

## Result after adding the guard module

`tests/test_theme-siteadapt-1231-1021-16_gemm_mutation_guards.py` adds the missing assertions
(dispatch contract, independent opposite-direction reference, forward cumulant equivalence,
mass/tau invariants, promotion equivalence).

* combined detector baseline: `{'passed': 126}` (rc=0)
* semantic mutants killed: **25/25**
* plumbing controls killed: **2/2**
* exactly-equivalent mutation still survives: 1/1
  (bitwise-equality test pins the equivalence)
* survivors: none

| mutant | kind | function | killed | rc | counts | note |
|---|---|---|---|---|---|---|
| `control_bgk_identity` | control | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 110}` | control: collision removed entirely; must be detected |
| `control_mrt_no_relax` | control | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 122}` | control: MRT relaxation removed entirely; must be detected |
| `mixed_no_promote` | equivalent-expected | `collide_bgk_gemm_mixed` | False | 0 | `{'passed': 126}` | promotion to FP32 removed; FP32 state minus BF16 equilibrium promotes back |
| `backend_packed_route` | semantic | `collide_bgk_backend` | True | 1 | `{'failed': 1, 'passed': 125}` | dispatch table routes the packed backend to the unfused GEMM operator |
| `backend_split_route` | semantic | `collide_bgk_backend` | True | 1 | `{'failed': 1, 'passed': 125}` | dispatch table routes the split backend to the packed GEMM operator |
| `bgk_quadratic_features_zero` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 110}` | second-order equilibrium terms dropped |
| `bgk_relax_sign` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 17, 'passed': 109}` | sign error in the relaxation increment |
| `bgk_rho_floor` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 4, 'passed': 122}` | density floor raised to 1.0: velocity wrong wherever rho < 1 |
| `bgk_tau_scale` | semantic | `collide_bgk_gemm` | True | 1 | `{'failed': 16, 'passed': 110}` | relaxation rate off by 0.1 % |
| `conservative_sign` | semantic | `restore_collision_moments` | True | 1 | `{'failed': 3, 'passed': 123}` | moment restoration applied with the wrong sign |
| `conservative_skip` | semantic | `collide_bgk_gemm_mixed_conservative` | True | 1 | `{'failed': 3, 'passed': 123}` | conservation correction silently skipped |
| `cumulant_omega_inverted` | semantic | `collide_cumulant_gemm` | True | 1 | `{'failed': 6, 'passed': 120}` | stress relaxation factor (1 - omega) -> omega |
| `cumulant_one_stress` | semantic | `collide_cumulant_gemm` | True | 1 | `{'failed': 6, 'passed': 120}` | one off-diagonal stress component never relaxed |
| `d2q9_diag_weight` | semantic | `_matrices` | True | 1 | `{'failed': 7, 'passed': 119}` | D2Q9 diagonal weight 1/36 -> 1/18 (mass not conserved) |
| `eq_cross_coeff` | semantic | `_matrices` | True | 1 | `{'failed': 22, 'passed': 59, 'errors': 45}` | off-diagonal equilibrium coefficient missing the factor 2 |
| `eq_linear_coeff` | semantic | `_matrices` | True | 1 | `{'failed': 31, 'passed': 50, 'errors': 45}` | first-order equilibrium coefficient 3 -> 3.5 |
| `fused_missing_eye_scale` | semantic | `_fused_matrix` | True | 1 | `{'failed': 6, 'passed': 120}` | fused matrix forgets the (1 - omega) population block |
| `fused_tau_cache_key` | semantic | `collide_bgk_gemm_fused` | True | 1 | `{'failed': 6, 'passed': 120}` | fused relaxation uses a 0.1 % wrong tau |
| `hermite_weight_drop` | semantic | `_hermite_matrices` | True | 1 | `{'failed': 6, 'passed': 120}` | Hermite reconstruction loses the lattice weights |
| `mixed_moments_lowp` | semantic | `collide_bgk_gemm_mixed` | True | 1 | `{'failed': 9, 'passed': 117}` | macroscopic moments leak into the low-precision operand dtype |
| `mrt_no_equilibrium` | semantic | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 122}` | relaxation towards zero instead of towards the equilibrium moments |
| `mrt_rate_swap` | semantic | `collide_mrt_gemm` | True | 1 | `{'failed': 4, 'passed': 122}` | shear and third-order relaxation rates swapped (historical defect shape) |
| `rlbm_relax_factor` | semantic | `regularized_relax_gemm` | True | 1 | `{'failed': 6, 'passed': 120}` | non-equilibrium relaxation factor (1 - 1/tau) -> (1 - tau) |
| `split_drop_quadratic` | semantic | `collide_bgk_gemm_split` | True | 1 | `{'failed': 6, 'passed': 120}` | split backend drops the quadratic equilibrium GEMM |
| `split_tau_invert` | semantic | `collide_bgk_gemm_split` | True | 1 | `{'failed': 6, 'passed': 120}` | relaxation divides by tau -> multiplies by tau |
| `trt_opposite_identity` | semantic | `_opposite_matrix` | True | 1 | `{'failed': 9, 'passed': 117}` | opposite-direction matrix degenerates to the identity |
| `trt_rate_swap` | semantic | `trt_relax_gemm` | True | 1 | `{'failed': 9, 'passed': 117}` | symmetric/antisymmetric rate pair swapped |
| `trt_sm_formula` | semantic | `trt_relax_gemm` | True | 1 | `{'failed': 9, 'passed': 117}` | magic-parameter relation uses tau_plus instead of tau_plus - 0.5 |

## Reference agreement pinned by the guards

Measured deviations between the GEMM operators and independently rebuilt references
(`docs/theme-siteadapt-1231-1021-16_reference_agreement.json`, produced by `--measure`):

| quantity | case | max abs diff |
|---|---|---|
| cumulant GEMM vs eager forward | float32, tau=0.6 | 0.000e+00 |
| cumulant GEMM vs eager forward | float32, tau=0.8 | 0.000e+00 |
| cumulant GEMM vs eager forward | float32, tau=1.5 | 0.000e+00 |
| cumulant GEMM vs eager forward | float64, tau=0.6 | 0.000e+00 |
| cumulant GEMM vs eager forward | float64, tau=0.8 | 0.000e+00 |
| cumulant GEMM vs eager forward | float64, tau=1.5 | 0.000e+00 |
| TRT GEMM vs independent opposite-index reference | D2Q9 | 2.220e-16 |
| TRT GEMM vs single-rate BGK (must differ) | D2Q9 | 2.980e-01 |
| TRT GEMM vs independent opposite-index reference | D3Q19 | 2.220e-16 |
| TRT GEMM vs single-rate BGK (must differ) | D3Q19 | 2.803e-01 |
| TRT GEMM vs independent opposite-index reference | D3Q27 | 2.220e-16 |
| TRT GEMM vs single-rate BGK (must differ) | D3Q27 | 3.020e-01 |

## Reproduction

```
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py --check
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py --measure docs/theme-siteadapt-1231-1021-16_reference_agreement.json
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py --baseline --out /tmp/audit.jsonl
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py --jobs 7 --threads 2 --out /tmp/audit.jsonl
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py \
    --extra-detector tests/test_theme-siteadapt-1231-1021-16_gemm_mutation_guards.py \
    --jobs 7 --threads 2 --out /tmp/audit_guards.jsonl
python3 tools/theme-siteadapt-1231-1021-16_gemm_mutation_audit.py \
    --summarize /tmp/audit_guards.jsonl --json docs/theme-siteadapt-1231-1021-16_mutation_audit_with_guards.json
```

## Limitations

* Mutants were chosen by hand from the operator source; the set is not exhaustive and is not a
  random sample of the mutation space.
* Detection is measured on a single CPU-only environment; no accelerator or multi-node run was
  performed, and no remote job was used.
* A killed mutant shows that *some* assertion observes the change; it does not show that the
  assertion is tight, and a surviving mutant shows only that the chosen detector set is blind
  to it.
* The audit does not replace an independent verification of the operators themselves.
