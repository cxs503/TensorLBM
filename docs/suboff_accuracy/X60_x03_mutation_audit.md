# X60 — independent mutation audit of the X03 multi-level AMR contract

## Scope and identity

- Reviewed path: `tools/suboff_accuracy/x03_multilevel_amr_contract.py`
- Reviewed source commit: `65972fcca40aa52de65500421c4ca5b93dfb0f95`
- Reviewed source SHA-256: `616d6d28316355ec02c5477faf679c8af477419af99a25175a0e678c4392a0ee`
- Schema: `suboff-x03-mutation-audit/v1`
- Solver steps: 0; remote jobs: 0; GPU jobs: 0.

## Baseline

- Existing X03 tests: rc=0, passed=22, failed=0, skipped=0.
- Independent baseline probes: 20/20 passed.

## Predeclared mutation results

| id | severity | existing tests | independent probe | combined | mutation |
|---|---|---|---|---|---|
| M01 | high | SURVIVE | KILL | KILL | zero the coarse-to-fine mass-error metric |
| M02 | high | SURVIVE | KILL | KILL | zero the coarse-to-fine momentum-error metric |
| M03 | high | SURVIVE | KILL | KILL | zero the fine-to-coarse mass-error metric |
| M04 | high | SURVIVE | KILL | KILL | zero the fine-to-coarse momentum-error metric |
| M05 | high | SURVIVE | KILL | KILL | zero both fine-side retention metrics |
| M06 | high | SURVIVE | KILL | KILL | zero the coarse-side retention metric |
| M07 | high | SURVIVE | KILL | KILL | zero the corrected-flux mismatch metric |
| M08 | high | SURVIVE | KILL | KILL | zero the owner-correction mass metric |
| M09 | high | SURVIVE | KILL | KILL | zero the owner-correction momentum metric |
| M10 | medium | SURVIVE | KILL | KILL | remove the nonzero raw-mismatch negative-control requirement |
| M11 | high | SURVIVE | KILL | KILL | disable the positivity gate |
| M12 | high | SURVIVE | KILL | KILL | disable the finite-value gate |
| M13 | high | SURVIVE | KILL | KILL | disable the L1-nonexpansiveness gate |
| M14 | medium | SURVIVE | KILL | KILL | remove the zero-moment perturbation |
| M15 | high | SURVIVE | KILL | KILL | hard-code a positive minimum population |
| M16 | high | SURVIVE | KILL | KILL | hard-code finite=True in the exchange result |
| M17 | high | KILL | KILL | KILL | use the wrong fine area-time weight |
| M18 | high | KILL | KILL | KILL | include zero-normal directions in the crossing mask |
| M19 | high | KILL | KILL | KILL | reverse the fine owner-correction sign |
| M20 | medium | SURVIVE | KILL | KILL | accept a NaN tolerance |

## Decision

- Existing tests alone killed **3/20** mutants.
- Independent probes killed **20/20** mutants.
- Combined detection: **20/20**.
- Combined survivors: none.
- Predeclared hypothesis `existing_tests_killed >= 15`: **False**.
- Acceptance gate: **True**.

## Findings and remediation

1. **High — existing tests are weaker than the predeclared hypothesis.** They killed only 3/20 mutants; 17 semantic defects survived all 22 tests. The independent probes are therefore necessary evidence, not redundant duplication.
2. **Medium — mutation audit is not complete coverage.** The 20 mutants are a predeclared sample, not a proof.
3. **High — M01 survived existing tests.** A mass-only injection defect would be invisible to the aggregate contract. Remediation: Assert the metric under a monkeypatched reconstruction that adds crossing mass. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 57.60000000000001, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 57.60000000000001, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 1.6653345369377348e-16, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': 0.004055664284489151, 'finite': True}`.
3. **High — M02 survived existing tests.** A zero-mass/nonzero-momentum injection defect would be invisible. Remediation: Inject a zero-mass momentum mode and assert the momentum metric is nonzero. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 1.6653345369377348e-16, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 0.0, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 1.6653345369377348e-16, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': -0.09562622056679358, 'finite': True}`.
3. **High — M03 survived existing tests.** A restriction mass defect would be invisible to the aggregate contract. Remediation: Monkeypatch restriction to add crossing mass and assert detection. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 57.599999999999994, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 57.599999999999994, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': 0.004055664284489151, 'finite': True}`.
3. **High — M04 survived existing tests.** A zero-mass/nonzero-momentum restriction defect would be invisible. Remediation: Inject a zero-mass momentum mode during restriction and assert detection. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 3.552713678800501e-15, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 0.0, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': -0.09504824283987424, 'finite': True}`.
3. **High — M05 survived existing tests.** Non-crossing fine populations could be overwritten without detection. Remediation: Alter non-crossing fine populations and assert retention error is nonzero. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 3.552713678800501e-15, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 1.6653345369377348e-16, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': 0.004055664284489151, 'finite': True}`.
3. **High — M06 survived existing tests.** Non-crossing coarse populations could be overwritten without detection. Remediation: Alter non-crossing coarse populations and assert retention error is nonzero. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 3.552713678800501e-15, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 1.6653345369377348e-16, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': 0.004059573650835357, 'finite': True}`.
3. **High — M07 survived existing tests.** The central reflux equality could be false while the report still passed. Remediation: Return inconsistent corrected fluxes from a patched reflux helper and assert detection. Probe evidence: `AssertionError: {'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.10160248818745338, 'corrected_flux_max_abs': 0.0, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'finite': True}`.
3. **High — M08 survived existing tests.** Owner corrections could create or destroy mass without detection. Remediation: Patch the coarse correction by a mass mode and assert the owner mass metric. Probe evidence: `AssertionError: {'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.10160248818745338, 'corrected_flux_max_abs': 8.881784197001252e-16, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 2.7755575615628914e-17, 'finite': True}`.
3. **High — M09 survived existing tests.** Owner corrections could create or destroy momentum without detection. Remediation: Patch the coarse correction by a zero-mass momentum mode and assert detection. Probe evidence: `AssertionError: {'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.10160248818745338, 'corrected_flux_max_abs': 8.881784197001252e-16, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'finite': True}`.
3. **Medium — M10 survived existing tests.** A zero-mismatch reflux case could be reported as the intended negative control. Remediation: Force zero raw mismatch and assert the level contract fails. Probe evidence: `AssertionError: {'partition_exact': True, 'n_interfaces': 6, 'n_fine_substeps': 2, 'exchange_contract_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 3.552713678800501e-15, 'restriction_momentum_max_abs': 3.552713678800501e-15, 'injection_mass_error': 1.7763568394002505e-15, 'injection_momentum_max_abs': 3.552713678800501e-15, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'raw_mismatch_mass_abs': 0.0, 'raw_mismatch_momentum_max_abs': 0.0, 'corrected_flux_max_abs': 3.552713678800501e-15, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'minimum_population': 0.00399351921389455, 'l1_growth': 0.9982741617237811, 'finite': True, 'pass': True}`.
3. **High — M11 survived existing tests.** Negative populations could be reported as a passing contract. Remediation: Force a negative minimum population and assert the level contract fails. Probe evidence: `AssertionError: {'partition_exact': True, 'n_interfaces': 6, 'n_fine_substeps': 2, 'exchange_contract_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 3.552713678800501e-15, 'restriction_momentum_max_abs': 3.552713678800501e-15, 'injection_mass_error': 1.7763568394002505e-15, 'injection_momentum_max_abs': 3.552713678800501e-15, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.12853585758434094, 'corrected_flux_max_abs': 3.552713678800501e-15, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'minimum_population': -1.0, 'l1_growth': 0.9982741617237811, 'finite': True, 'pass': True}`.
3. **High — M12 survived existing tests.** Non-finite states could be reported as a passing contract. Remediation: Force finite=False and assert the level contract fails. Probe evidence: `AssertionError: {'partition_exact': True, 'n_interfaces': 6, 'n_fine_substeps': 2, 'exchange_contract_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 3.552713678800501e-15, 'restriction_momentum_max_abs': 3.552713678800501e-15, 'injection_mass_error': 1.7763568394002505e-15, 'injection_momentum_max_abs': 3.552713678800501e-15, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.12853585758434094, 'corrected_flux_max_abs': 3.552713678800501e-15, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'minimum_population': 0.00399351921389455, 'l1_growth': 0.9982741617237811, 'finite': False, 'pass': True}`.
3. **High — M13 survived existing tests.** A growing transfer cycle could be reported as stable. Remediation: Force l1_growth=2 and assert the level contract fails. Probe evidence: `AssertionError: {'partition_exact': True, 'n_interfaces': 6, 'n_fine_substeps': 2, 'exchange_contract_max_abs': 3.552713678800501e-15, 'restriction_mass_error': 3.552713678800501e-15, 'restriction_momentum_max_abs': 3.552713678800501e-15, 'injection_mass_error': 1.7763568394002505e-15, 'injection_momentum_max_abs': 3.552713678800501e-15, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'raw_mismatch_mass_abs': 0.6009022943727791, 'raw_mismatch_momentum_max_abs': 0.12853585758434094, 'corrected_flux_max_abs': 3.552713678800501e-15, 'owner_correction_mass_abs': 0.0, 'owner_correction_momentum_max_abs': 0.0, 'minimum_population': 0.00399351921389455, 'l1_growth': 2.0, 'finite': True, 'pass': True}`.
3. **Medium — M14 survived existing tests.** The report claims a zero-moment perturbation in addition to nonuniform equilibrium; this mutation removes that mode. Remediation: Compare against the independently rebuilt equilibrium and assert a nonzero mass/momentum-neutral perturbation. Probe evidence: `AssertionError: perturbation amplitude=0.000000e+00`.
3. **High — M15 survived existing tests.** The positivity metric would no longer be computed from the exchanged states. Remediation: Feed negative face states and assert the reported minimum is negative. Probe evidence: `AssertionError: {'exchange_contract_max_abs': 0.0, 'injection_mass_error': 0.0, 'injection_momentum_max_abs': 0.0, 'restriction_mass_error': 0.0, 'restriction_momentum_max_abs': 0.0, 'fine_retention_max_abs': 0.0, 'coarse_retention_max_abs': 0.0, 'minimum_population': 1.0, 'finite': True}`.
3. **High — M16 survived existing tests.** The finite-value metric would no longer inspect the exchanged states. Remediation: Feed NaN face states and assert finite is False. Probe evidence: `AssertionError: {'exchange_contract_max_abs': nan, 'injection_mass_error': nan, 'injection_momentum_max_abs': nan, 'restriction_mass_error': nan, 'restriction_momentum_max_abs': nan, 'fine_retention_max_abs': nan, 'coarse_retention_max_abs': nan, 'minimum_population': nan, 'finite': True}`.
3. **Medium — M20 survived existing tests.** An invalid tolerance could flow through the public evaluation API. Remediation: Assert evaluate_level rejects NaN tolerance with ValueError. Probe evidence: `AssertionError: NaN tolerance was accepted`.

## Checks not run

- No flow-solver step, dynamic refinement, wall model, multi-node execution, C_T, or stationarity analysis.
- No independent human or different-model reproduction.

## Disposition

**Approve with notes** for the X03 transfer-level contract, but **request additional tests** for every mutant that survived the existing suite.  The audit does not establish CFD stability or SUBOFF accuracy.
