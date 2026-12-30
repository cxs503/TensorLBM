# X126 - X115 sensitivity-admissibility adversarial audit

## Scope and decision

The decision is whether X115 is sufficient as a fail-closed stationarity-aware gate for SUBOFF drag sensitivities. The unmodified X56 snapshot is the positive control; fourteen predeclared isolated mutations challenge physical flow-through provenance, perturbation tags, exact run identity, geometric area, and JSON types.

## Method

- Independently reconstructed all 100 C_T histories from raw force, inflow, and recomputed variant wetted area.
- Independently implemented the frozen stationarity metrics, including decimal flow-through blocks and full-window trend.
- Reconstructed all 126 elasticities and 18 rankings without calling X115's numerical helpers.
- Presented the real source and each mutation to both X115 and the strict X126 reference.
- No solver step, remote job, GPU job, or experimental-anchor comparison was used.

## Results

| Quantity | Result |
|---|---:|
| Real runs independently replayed | 100/100 |
| Real nonstationary runs | 100/100 |
| Real elasticities reproduced as WITHHELD | 126/126 |
| Real rankings reproduced as WITHHELD | 18/18 |
| Maximum run-metric relative difference | 0.000e+00 |
| Maximum elasticity relative difference | 0.000e+00 |
| X115 false accepts | 14/14 |
| X126 strict rejections | 14/14 |

## Severity-ranked findings

- **HIGH F1 - Physical flow-through time is trusted rather than derived.** Confirmed=True; evidence=`forge_physical_ftt_coherently`. Remediation: Derive FTT as domain_Lf * length_lu / u_in and reject metadata that disagrees before assessing stationarity.
- **HIGH F2 - Tagged perturbation metadata is not bound to the run identity.** Confirmed=True; evidence=`change_tagged_re_metadata`. Remediation: Validate u_in, re, eps, and mults against the frozen tag grammar and baseline factors.
- **HIGH F3 - Exact run-set and inner-tag identity are not enforced.** Confirmed=True; evidence=`duplicate_repeat_identity`. Remediation: Require the exact 100-tag set and require each inner tag to equal its dictionary key.
- **HIGH F4 - Wetted-area provenance is not recomputed from geometry.** Confirmed=True; evidence=`coherent_area_forgery_on_repeat`. Remediation: Recompute variant wetted area from length and mults before using it in the C_T denominator.
- **MEDIUM F5 - JSON numeric strings and fractional integers are coerced.** Confirmed=True; evidence=`numeric_string_elasticity_metric`. Remediation: Require JSON real/integer types without bool, string, or truncating conversion.
- **MEDIUM F6 - Boolean eps_rank is accepted as integer one.** Confirmed=True; evidence=`boolean_eps_rank_promoted_to_one`. Remediation: Type-check eps_rank as a non-boolean JSON integer.
- **MEDIUM F7 - Ignored metadata can contradict the computed verdict.** Confirmed=True; evidence=`contradictory_stationarity_verdict`. Remediation: Validate stationarity_verdict, reasons, finite, normalization declaration, and design run_count against the frozen schema.

## Mutation evidence

| Mutation | X115 accepted | X126 accepted | X115 error | X126 rejection |
|---|---:|---:|---|---|
| forge_physical_ftt_coherently | True | False | - | GateError: L12_eps_h0.1_s-1_r1.flow_through_steps differs from reconstruction by 9.992e-01 |
| change_tagged_re_metadata | True | False | - | GateError: L12_re_h0.05_s+1_r0.re differs from reconstruction by 4.762e-02 |
| change_tagged_geometry_metadata | True | False | - | GateError: L12_l_over_d_mult_h0.05_s+1_r0.mults.l_over_d_mult differs from reconstruction by 4.762e-02 |
| duplicate_repeat_identity | True | False | - | GateError: L12_eps_h0.1_s-1_r1: inner tag 'L12_eps_h0.1_s-1_r0' does not match dictionary key |
| replace_base_end_with_forged_run | True | False | - | GateError: run set differs from frozen contract; missing=['L12_base_end'], extra=['forged_extra'] |
| numeric_string_elasticity_metric | True | False | - | GateError: elasticity.(12, 'u_in', 0.01, 'last1').log_central must be a JSON real number |
| fractional_length_truncated_to_12 | True | False | - | GateError: elasticity.length_lu must be a JSON integer |
| boolean_eps_rank_promoted_to_one | True | False | - | GateError: ranking.eps_rank must be a JSON integer |
| false_finite_flag | True | False | - | GateError: L12_eps_h0.1_s-1_r1: finite flag must be true |
| wrong_ct_normalization_declaration | True | False | - | GateError: L12_eps_h0.1_s-1_r1: ct_normalization declaration is not the frozen definition |
| contradictory_stationarity_verdict | True | False | - | GateError: L12_eps_h0.1_s-1_r1: stationarity_verdict contradicts recomputation |
| design_run_count_mismatch | True | False | - | GateError: source design differs from the frozen X56 contract |
| coherent_area_forgery_on_repeat | True | False | - | GateError: L12_eps_h0.1_s-1_r1.area_lu2 differs from reconstruction by 1.000e-02 |
| change_inner_run_tag | True | False | - | GateError: L12_eps_h0.1_s-1_r1: inner tag 'forged_inner_tag' does not match dictionary key |

## Interpretation and limitations

- The archived numerical conclusion is reproduced: every run is nonstationary, so every sensitivity and ranking remains WITHHELD.
- X115's current zero-admissible snapshot is not changed by these latent defects.
- The defects block production use for future candidates because coherent provenance mutations can pass the gate.
- This audit does not establish that archived forces were fabricated; it establishes that the gate does not bind them to physical and schema provenance.
- Same executor/model and working-tree context; independent second-model or human review remains not_run.

## Checks not run

- Flow-solver rerun and force-history regeneration: not_run.
- Remote or GPU computation: not_run.
- Future stationary candidate promotion: not_run.
- Full repository test suite: not_run; only targeted X126 and X115 regressions were executed.
- Independent second-model or human review: not_run.

## Overstated claims avoided

- No archived C_T is claimed physically accurate or stationary.
- No claim is made that the archived forces were fabricated.
- No claim is made that the current WITHHELD snapshot changes; the defects are latent for future candidates.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x126_x115_adversarial_audit.py --run
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x126_x115_adversarial_audit.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x126_test_x115_adversarial_audit.py
```

`--check` intentionally returns exit code 1 when the reproduced target gate has real defects, even when evidence reproduction itself passes.

## Disposition

**REQUEST_CHANGES** to X115 before production use as a confirmation-sensitivity gate. Preserve the current 100/100 nonstationary and 126/126 WITHHELD result. Status: pending independent review.
