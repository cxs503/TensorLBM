# Job status/checkpoint measured XVAL software history

Measured comparison of actual job status/checkpoint runtime against the recorded MF-LBM transition reference table; historical report includes injected-clock trigger checks and current probe deliberately does not. Software checkpoint parity is not a physical science acceptance or an external executable reproduction.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [evidence.json](../../../docs/evidence/xval_job_status_checkpoint_measured/evidence.json) | results | not declared | not declared |
| [fig_integrity_checks.png](../../../docs/evidence/xval_job_status_checkpoint_measured/fig_integrity_checks.png) | evidence | not declared | not declared |
| [fig_resume_parity.png](../../../docs/evidence/xval_job_status_checkpoint_measured/fig_resume_parity.png) | evidence | not declared | not declared |
| [fig_transition_matrix.png](../../../docs/evidence/xval_job_status_checkpoint_measured/fig_transition_matrix.png) | evidence | not declared | not declared |
| [parity_curve.json](../../../docs/evidence/xval_job_status_checkpoint_measured/parity_curve.json) | results | not declared | not declared |

Original blob and SHA-256: [migration/ownership ledger](../../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

A fresh CPU **software** compatibility replay on the candidate source (not physical acceptance) covers all 25 transition pairs and actual uninterrupted 200 vs 100+checkpoint+100 D3Q19 populations. The result is [here](../../../development/verification/engineering_evidence_history/replay-checkpoint-2026-12-01/current-checkpoint.json); [executed source](../../../development/verification/engineering_evidence_history/replay-checkpoint-2026-12-01/executed-probe.py.txt). No injected clock was used in the current replay, and injected-clock trigger cases or external MF-LBM executable replay were not run.
