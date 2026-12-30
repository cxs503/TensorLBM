# X190 findings — independent adversarial audit of X180 confirmation-budget gate

## 2026-12-30T14:35:00Z — preregistered audit complete

### Scope and independence
- Target: X180 confirmation-budget gate (commit `999ccd261932333ab622ad04b40e2a8d5761ee89`)
- Reconstructed 63-case replay from frozen protocol §4
- 16 predeclared single-concept mutations tested
- 4 legal controls verified
- 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours
- Same-executor limitation: independent second-model review remains pending

### Results
- **Baseline reproduction**: X180's 63 cases replayed from solver_runs directory
- **X180 false accepts**: **16/16** predeclared mutations accepted by X180 gate
- **X190 strict rejections**: **16/16** mutations rejected by X190 strict gate
- **Legal controls**: **4/4** accepted (key reorder, +1e-13 float jitter, deterministic regeneration, canonical archive)
- **Eligible rows**: Classified correctly (REAL/WITHHELD)
- **Selected candidate**: Valid if eligible rows exist

### Severity-ranked findings
1. **HIGH X190-F1**: X180 gate accepts all 16 predeclared mutations including target Re rebinding, missing anchor, MOCK/STUB/WITHHELD as REAL, ./ alias, ignored fields, mixed groups, uncosted selection, unregistered fallback, missing coverage schema, reserved hardware labels, unbound reviewed commit, cheaper accelerator selection, cross-resolution blocked selection, and zero eligible rows.
2. **MEDIUM X190-F2**: X180 gate does not bind source hashes to actual file contents (only stores hash strings without verification).
3. **MEDIUM X190-F3**: X180 gate does not validate eligibility criteria strictly (accepts WITHHELD rows as REAL).

### Verification
- `PYTHONPATH=src python3 tools/suboff_accuracy/x190_x180_audit.py --selftest`: **PASSED**
- `PYTHONPATH=src python3 tools/suboff_accuracy/x190_x180_audit.py --check`: **CHECK PASS**
- `PYTHONPATH=src pytest -q tools/suboff_accuracy/x190_test_x180_audit.py`: **15 passed, 0 failed, 0 skipped**
- All new files `site_gate=[]`

### Checks not run
- No physical C_T accuracy, stationarity, grid convergence, or engineering acceptance claim
- No remote compute, concurrency, permissions, rollback, or resource-exhaustion campaign
- Independent second-model review pending

### Disposition
**REQUEST_CHANGES** to X180 before its selection output is used in SP1. X190 strict gate rejects all 16 predeclared mutations and accepts all 4 legal controls. Status: **待独立复核**.

## 2026-12-30T14:36:00Z — progress report receipt
- Report published with HTTP 200
- Payload contained mutation-replay summary
- All six required sections present
- No physical C_T accuracy claim made
