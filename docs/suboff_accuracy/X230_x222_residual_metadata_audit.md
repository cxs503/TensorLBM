# X230 residual performance/timestamp audit of the X222 metadata gate

No engineering-acceptance claim is made. The audit is static and local.

## 1. Reviewed artifacts and scope

Reviewed X222 commit: `37249975fce8ec35bf2a6eb355861993c30f38cd`.
X222 source SHA256: `cef5b8d5b11e731f28109b53ad26af1b5692c0135227b5c57936ceebafe150b7`; JSON SHA256: `5058432147c7410b0344ee8a3e798135a4e919c15fb5bd2fa656ec9a0f44d006`; Markdown SHA256: `d101395020ec73f5c6145fc405c88482e21c42e90382306c339460e001118c4c`.
The audit applies 12 predeclared single-concept residual mutations to the frozen H5-r2 control, reclassifies X222 C04-C06, replays 80 prior mutations, and checks six legal or equivalent controls. No solver steps or remote jobs are used.

## 2. Independent reconstruction

Independent raw-snapshot mismatches: `0` across `90` field comparisons.
X230 expected-object aliasing: `False`.
Expected records are rebuilt from the raw snapshot rather than aliased to the normalized objects under test.

## 3. Residual mutation matrix

| ID | Single-concept mutation | X222 accepted | X230 accepted | X230 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| R01 | both L60 s_per_step values doubled while wall_seconds stays fixed | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.027863801272517447, "wall_seconds": 434.64743604999967}}` |
| R02 | both L60 wall_seconds values increased by one second (X222 C06) | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.013931900636258723, "wall_seconds": 435.64743604999967}}` |
| R03 | both L60 timing pairs doubled coherently but differ from the snapshot | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.027863801272517447, "wall_seconds": 869.2948720999993}}` |
| R04 | both L60 s_per_step and wall_seconds values swapped | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity | `{"performance": {"cell_steps": 13483151640, "s_per_step": 434.64743604999967, "wall_seconds": 0.013931900636258723}}` |
| R05 | both L60 s_per_step values inflated by one percent | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.014071219642621311, "wall_seconds": 434.64743604999967}}` |
| R06 | both L60 wall_seconds values deflated by one percent | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.013931900636258723, "wall_seconds": 430.3009616894997}}` |
| R07 | both L60 timing pairs scaled by ten coherently but differ from the snapshot | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch | `{"performance": {"cell_steps": 13483151640, "s_per_step": 0.13931900636258723, "wall_seconds": 4346.474360499997}}` |
| R08 | both L60 timestamps serialized with a non-UTC +08:00 offset | True | False | sah5r2_re1e3_L060_bfl:x230_created_utc_not_utc, sah5r2_re1e3_L060_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_created_utc_not_utc, sah5r2_re1e3_L060_stair:x230_created_utc_snapshot_mismatch | `{"created_utc": "2026-12-30T22:47:24.187802+08:00"}` |
| R09 | both L60 timestamps replaced by a future UTC instant | True | False | sah5r2_re1e3_L060_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_created_utc_snapshot_mismatch | `{"created_utc": "2099-01-01T00:00:00Z"}` |
| R10 | both L60 timestamps replaced by an arbitrary UTC instant (X222 C05) | True | False | sah5r2_re1e3_L060_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_created_utc_snapshot_mismatch | `{"created_utc": "2026-12-30T00:00:00+00:00"}` |
| R11 | both L60 runs gain an unbound audit_note (X222 C04) | True | False | sah5r2_re1e3_L060_bfl:x230_audit_note_presence_mismatch, sah5r2_re1e3_L060_stair:x230_audit_note_presence_mismatch | `{"audit_note": "harmless metadata"}` |
| R12 | both L60 runs gain a claim-bearing audit_note | True | False | sah5r2_re1e3_L060_bfl:x230_audit_note_presence_mismatch, sah5r2_re1e3_L060_stair:x230_audit_note_presence_mismatch | `{"audit_note": "engineering acceptance PASS"}` |

## 4. Reclassified X222 controls

| ID | X222 description | X222 accepted | X230 accepted | X230 additional reasons |
|---|---|:---:|:---:|---|
| C04 | harmless top-level metadata | True | False | sah5r2_re1e3_L060_bfl:x230_audit_note_presence_mismatch, sah5r2_re1e3_L060_stair:x230_audit_note_presence_mismatch, sah5r2_re1e3_L090_bfl:x230_audit_note_presence_mismatch, sah5r2_re1e3_L090_stair:x230_audit_note_presence_mismatch, sah5r2_re1e3_L120_bfl:x230_audit_note_presence_mismatch, sah5r2_re1e3_L120_stair:x230_audit_note_presence_mismatch |
| C05 | timestamp metadata changed | True | False | sah5r2_re1e3_L060_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L090_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L090_stair:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L120_bfl:x230_created_utc_snapshot_mismatch, sah5r2_re1e3_L120_stair:x230_created_utc_snapshot_mismatch |
| C06 | wall-time metadata changed | True | False | sah5r2_re1e3_L060_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_bfl:x230_performance_wall_identity, sah5r2_re1e3_L060_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L060_stair:x230_performance_wall_identity, sah5r2_re1e3_L090_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L090_bfl:x230_performance_wall_identity, sah5r2_re1e3_L090_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L090_stair:x230_performance_wall_identity, sah5r2_re1e3_L120_bfl:x230_performance_snapshot_mismatch, sah5r2_re1e3_L120_bfl:x230_performance_wall_identity, sah5r2_re1e3_L120_stair:x230_performance_snapshot_mismatch, sah5r2_re1e3_L120_stair:x230_performance_wall_identity |

## 5. Legal controls and cumulative regression

X230 legal/equivalent controls accepted: `6/6`.
X230 residual mutation rejections: `12/12`.
X230 reclassified-control rejections: `3/3`.
X230 prior mutation rejections: `80/80`.

## 6. Severity-ranked findings

- **X230-F1 HIGH (confirmed)** — R01-R07 are accepted by X222; R03/R07 preserve the wall-time identity while still changing the frozen timing pair, and R02 is X222's own C06 wall_seconds+1 control. Remediation: Require wall_seconds=(cell_steps/cells_total)*s_per_step and bind the complete performance object to an independently rebuilt frozen snapshot.
- **X230-F2 MEDIUM (confirmed)** — R08-R10 are accepted by X222, including a +08:00 timestamp, a future instant, and X222's arbitrary-date C05 control. Remediation: Require a zero UTC offset and bind the parsed instant to the frozen snapshot while allowing equivalent Z/+00:00 serialization.
- **X230-F3 MEDIUM (confirmed)** — R11-R12 are accepted by X222; C04 labels an unbound audit_note harmless even though the same field can carry an engineering-acceptance claim. Remediation: Bind audit_note presence and value to the frozen snapshot for active runs; retain schema-only checks for isolated smoke runs.
- **X230-F4 INFO (confirmed)** — X230 rejects 12/12 residual mutations, 3/3 reclassified X222 controls, and 80/80 prior mutations while accepting 6/6 legal or equivalent controls. Remediation: Use X230 in strict mode before H5-r2 performance metadata enters a confirmation budget; keep numeric-only mode solely for isolated diagnostics.

## 7. Overstated claims and checks not run

- Overstated: X222's metadata audit does not establish performance timing identity or snapshot binding.
- Overstated: X222's timezone-aware timestamp check does not establish UTC qualification or provenance binding.
- Overstated: X222 C04-C06 are not harmless legal controls for strict evidence use.
- Not run: different-model independent review
- Not run: physical solver replay
- Not run: remote or GPU execution
- Not run: experimental C_T accuracy and engineering acceptance
- Not run: filesystem, concurrency, retry, permission, and rollback tests
- Not run: full-repository test suite

## 8. Reproduction and disposition

Reproduction: `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x230_x222_residual_metadata_audit.py --check`.
Disposition: **REQUEST_CHANGES to X222 before its strict gate is reused; X230 companion gate is pending independent review**.
No physical C_T accuracy, grid convergence, high-Re pair, or engineering acceptance is evaluated. `<3%` versus experiment is not evaluated.
