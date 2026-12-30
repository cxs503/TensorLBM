# X244 — TOCTOU and executable-tool content audit of X240

## 1 Case and contract

X240 rejects symbolic links, hard links, and non-regular files before calling X154. The reviewed contract is stronger: the bytes and file identities used by X154 must be the bytes and identities that were checked, and executable tools must not be substitutable by ordinary regular files.

## 2 Method

The X240 baseline is replayed on pinned X127/X62/X07 artifacts. Twelve invalid cases then cover regular-file tool substitution, mutation during X154 validation, and mutation after X154 returns. X244 reads every required file through no-follow directory descriptors, requires `nlink == 1`, pins X127/X62/X07 SHA-256 values, verifies manifest hashes, calls X240, and compares post-check byte and identity snapshots. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior.

## 3 Results

- X240 baseline reproduced: **True**; reviewed X240 hash matched: **True**.
- X240 false accepts: **12/12**.
- X244 invalid rejections: **12/12**; honest accepts: **4/4**; crashes: **0**.
- Audit thresholds passed: **True**; target gate pass: **False**.

| case | category | X240 ok | X244 ok | first X244 evidence |
|---|---|---:|---:|---|
| x127_regular_code_substitution | tool_content | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x127_x113_adversarial_audit.py |
| x62_regular_code_substitution | tool_content | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x07_regular_code_substitution_with_x62_bypass | tool_content | True | False | manifest hash mismatch: tools/suboff_accuracy/x07_throughput_ledger.py |
| x62_rewrites_x07_after_boundary_check | during_validation | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x62_rewrites_report_after_load | during_validation | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x62_rewrites_manifest_after_load | during_validation | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x62_replaces_report_with_symlink_after_check | during_validation | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x62_hardlinks_x07_after_check | during_validation | True | False | executable tool pinned SHA-256 mismatch: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| postcheck_report_mutation | after_validation | True | False | post-check manifest hash mismatch: docs/suboff_accuracy/X07_throughput_table.json |
| postcheck_manifest_mutation | after_validation | True | False | post-check snapshot hash changed: docs/suboff_accuracy/X62_x07_input_manifest.json |
| postcheck_markdown_mutation | after_validation | True | False | post-check manifest hash mismatch: docs/suboff_accuracy/X07_throughput_table.md |
| postcheck_x07_hardlink | after_validation | True | False | post-check snapshot tools/suboff_accuracy/x07_throughput_ledger.py: ValueError: hard-linked file is not allowed: tools/suboff_accuracy/x07_throughput_ledger.py: nlink=2 |
| own_git_baseline | honest_control | True | True | — |
| no_git_null_source_commit | honest_control | True | True | — |
| nested_no_git_null_source_commit | honest_control | True | True | — |
| canonical_utc_z_timestamp | honest_control | True | True | — |

## 4 Severity-ranked findings

- **F1 critical — regular-file executable-tool substitution.** X240 checks link type but not tool content. A regular X127 module returning `ok=true`, or a regular X62 module that bypasses checks and substitutes X07, is accepted.
- **F2 high — check/use gap inside X154.** A regular X62 module can rewrite the report, manifest, or X07 tool after X240's pre-check and after X154 has loaded some objects; X154 can return success while the final archive differs from the validated bytes.
- **F3 high — post-validation persistence drift.** X240 returns success after its core gate has returned, so a wrapper or concurrent writer can persistently change report, manifest, Markdown, or file-link identity without detection.
- **F4 medium — manifest hashes are not a snapshot contract.** X154 verifies hashes at one point in time, but X240 does not prove that the final archived bytes and identities still match that verification.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact X240 baseline reproduction, 12/12 X240 false accepts, 12/12 X244 invalid rejections, 4/4 honest accepts, and zero crashes.

## 6 Checks performed and not run

- Performed: pinned-artifact source review; X240 baseline replay; twelve regular-file/TOCTOU cases; four honest controls; no-follow single-link file-descriptor snapshots; executable-tool SHA-256 pinning; manifest hash verification; pre/post byte and identity comparison.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, transient mutate-and-restore races, retries, and rollback.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- The twelve cases demonstrate the tested persistent false accepts; they do not prove complete coverage of all filesystem or supply-chain attacks.
- X244 detects persistent drift. It does not claim to detect an adversary that restores every byte and inode before the post-check.
- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x244_x240_toctou_audit.py audit
python3 tools/suboff_accuracy/x244_x240_toctou_audit.py check
PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x244_test_x240_toctou_audit.py
```

X240 as a complete check/use boundary gate: **request changes**. X244 strict reference and evidence: **pending independent review**.