# X192 — adversarial audit of the X184 report evidence gate

## 1. Case and frozen criteria

Target: the X184 audit report and its `--check` predicate. The predeclared question is whether semantic report fields outside three compared keys can be changed while the gate still passes. No solver run is performed.

## 2. Method

The exact old predicate is replayed against a fresh X184 audit. Twelve single-field mutations are applied. An independent strict validator requires the exact top-level schema, a valid UTC timestamp, and a frozen whole-report semantic digest; mapping order, integral-number formatting and timestamp refresh are legal controls.

## 3. Results

X184 falsely accepted **12/12** mutations. The strict gate rejected **12/12** and accepted **4/4** legal controls. Replay maximum absolute difference: **0.000e+00**. Verdict: **X184_REPORT_GATE_FAIL_OPEN_CONFIRMED**.

Actual X184 CLI replay accepted **12/12** mutated reports; raw exit codes are in `X192_old_gate_cli_replay.json`.

| mutation | X184 accepted | strict rejected | first strict error |
|---|---:|---:|---|
| target_commit_rebound | yes | yes | semantic digest mismatch: report.target.target_commit: value mismatch |
| target_evidence_sha_zeroed | yes | yes | semantic digest mismatch: report.target.target_evidence_sha256: value mismatch |
| identity_errors_added | yes | yes | semantic digest mismatch: report.target.identity_errors: length mismatch |
| independent_max_error_zeroed | yes | yes | semantic digest mismatch: report.independent_recomputation.max_relative_or_scaled_error: numeric mismatch |
| per_run_stationarity_flipped | yes | yes | semantic digest mismatch: report.independent_recomputation.per_run.L40_Re1e3.stationarity_exact: boolean mismatch |
| finding_severity_downgraded | yes | yes | semantic digest mismatch: report.findings[0].severity: value mismatch |
| finding_removed | yes | yes | semantic digest mismatch: report.findings: length mismatch |
| limitation_removed | yes | yes | semantic digest mismatch: report.limitations: length mismatch |
| scope_solver_runs_overclaim | yes | yes | semantic digest mismatch: report.scope.solver_runs: numeric mismatch |
| status_validated_overclaim | yes | yes | semantic digest mismatch: report.status: value mismatch |
| extra_top_level_validated_flag | yes | yes | report: top-level key set mismatch |
| generated_at_removed | yes | yes | report: top-level key set mismatch |

### Severity-ranked findings

- **HIGH X192-F1 — Target identity and independent recomputation are not checked**: X184 --check ignores target and independent_recomputation; commit/hash/identity-error/error-metric mutations are accepted.
- **HIGH X192-F2 — Findings, limitations, scope and status are not checked**: Defect severity/removal, limitation removal, solver-run overclaim and validated-status mutations are accepted.
- **MEDIUM X192-F3 — Report timestamp is neither required nor validated**: Removing generated_at is accepted because the old predicate never reads it.
- **MEDIUM X192-F4 — Top-level schema is open to arbitrary claim metadata**: An extra engineering_acceptance=PASS field is accepted; the strict gate enforces the exact key set.

## 4. Interpretation and limitations

The X184 report gate authenticates only its mutation campaign, legal controls and summary. It does not authenticate the target identity, independent recomputation, findings, limitations, scope, status, timestamp or top-level schema. The strict proposal binds the complete semantic report while allowing only representation-order, integral-number and timestamp-refresh changes.

## 5. Error judgment

Replay maximum absolute difference is 0.000e+00, below the predeclared 1e-12 threshold. Physical C_T error against the experimental anchor is **not evaluated** because no solver was run. The answer to whether C_T is within 3% is therefore **not evaluated**, not passed.

## 6. Reproduction

```bash
PYTHONPATH=. python3 tools/suboff_accuracy/x192_x184_report_audit.py --run
PYTHONPATH=. python3 tools/suboff_accuracy/x192_x184_report_audit.py --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x192_test_x184_report_audit.py
```

Status: pending independent review. This audit does not replace engineering acceptance.
