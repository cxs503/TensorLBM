# BGK GEMM second-order AD evidence audit

All numbers in this report are injected from `results.json`; none are hand-copied.

## Scope

The audit independently recomputes the six main and two full-band supplemental rows from raw scalar losses, gradients, HVPs and finite-difference references. It also binds the record to the original harness and solver source hashes.

## Canonical JSON

- Strict JSON acceptance: True
- Maximum absolute difference between stored and recomputed metrics: 0.000e+00

## Legacy summary-only gate

- Predeclared mutations: 16
- Accepted by the legacy `summary.all_passed` gate: 16/16
- Rejected by the strict gate: 16/16
- Legal controls accepted: 4/4

| mutation | legacy accepted | strict accepted | strict rejection reason |
|---|---:|---:|---|
| main_hvp_raw | True | False | ('periodic', 'split').hvp_eager_relative_error mismatch: got=4.726184058108771e-13, expected=0.0012086792024225013 |
| main_eager_hvp_raw | True | False | ('periodic', 'split').hvp_eager_relative_error mismatch: got=4.726184058108771e-13, expected=0.0012101418766866418 |
| main_fd_raw | True | False | ('periodic', 'split').hvp_fd_relative_error mismatch: got=2.2235340671370424e-11, expected=0.0012101418985020678 |
| main_loss_raw | True | False | ('periodic', 'split').forward_relative_error mismatch: got=0.0, expected=3.930094281317817e-06 |
| main_gradient_raw | True | False | ('periodic', 'split').gradient_relative_error mismatch: got=1.7331106759648204e-12, expected=0.010272582506583978 |
| stored_metric | True | False | ('periodic', 'split').hvp_fd_relative_error mismatch: got=0.0, expected=2.2235340671370424e-11 |
| pass_flag | True | False | ('periodic', 'split').pass flag is inconsistent with recomputed gates |
| finite_flag | True | False | ('periodic', 'split').finite must be true for the canonical record |
| form_metric | True | False | ('periodic', 'split').form_hvp_relative_error mismatch: got=1.0, expected=4.1223274919089384e-13 |
| threshold_relax | True | False | thresholds.hvp_fd_relative_error mismatch: got=1.0, expected=1e-06 |
| config_seed | True | False | config.seed mismatch: got=47.0, expected=46.0 |
| source_hash | True | False | provenance.source_sha256.gemm_step.py mismatch |
| harness_hash | True | False | provenance.harness_sha256 mismatch |
| supplemental_hvp | True | False | supplemental split.hvp_fd_relative_error mismatch: got=1.1778170968046354e-10, expected=0.002847057484261885 |
| supplemental_fd | True | False | supplemental split.hvp_fd_relative_error mismatch: got=1.1778170968046354e-10, expected=0.002855186127395138 |
| summary_count | True | False | summary.main_passed mismatch: got=5.0, expected=6.0 |

## Markdown report binding

- Main table rows: reported 12, JSON evidence 6
- Supplemental table rows: reported 4, JSON evidence 2
- Row-count mismatches: 2/2
- Report accepted: False

The original report duplicates scope/form keys with different values. Those extra rows are not present in the JSON evidence and must not be cited as measured results.

## Reference qualification and limits

The FP64 eager AD chain is the numerical reference; the Richardson finite difference is a derivative consistency check.  This audit does not compare SUBOFF drag with experiments and does not establish mesh convergence, turbulence-model adequacy or engineering usability.  Independent engineering verification remains pending.
