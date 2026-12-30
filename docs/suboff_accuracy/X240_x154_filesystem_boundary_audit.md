# X240 — filesystem-boundary audit of X154

## 1 Case and contract

X154 is a strict provenance gate for the X127/X07/X62 benchmark-result chain. This audit asks whether its archive boundary remains closed for hard links and whether executable tools are loaded only from in-root, single-link regular files.

## 2 Method

The reviewed artifacts are pinned and materialized in a temporary local Git fixture. The X154 baseline is replayed first. Twelve invalid cases then cover seven hard links, two exact-copy tool symlinks that X154 is predicted to accept, one malicious X127 tool symlink, one malicious X62 tool symlink, and one X07 tool symlink that X154 is predicted to reject. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior.

The X240 reference checks the manifest, report, Markdown, all manifest inputs, and the X127/X62/X07 executable tools before calling X154. Every path must be an in-root regular file with `nlink == 1` and no symlink component.

## 3 Results

- X154 baseline reproduced: **True**.
- X154 false accepts: **11/12**; correct rejections: **1/12**.
- X240 invalid rejections: **12/12**; honest accepts: **4/4**; crashes: **0**.
- Audit thresholds passed: **True**; target gate pass: **False**.

| case | expected | X154 ok | X240 ok | first X240 evidence |
|---|---|---:|---:|---|
| manifest_hardlink | invalid | True | False | hard-linked file is not allowed: docs/suboff_accuracy/X62_x07_input_manifest.json: nlink=2 |
| report_hardlink | invalid | True | False | hard-linked file is not allowed: docs/suboff_accuracy/X07_throughput_table.json: nlink=2 |
| markdown_hardlink | invalid | True | False | hard-linked file is not allowed: docs/suboff_accuracy/X07_throughput_table.md: nlink=2 |
| input_hardlink | invalid | True | False | hard-linked file is not allowed: docs/suboff_accuracy/SP0_analysis.json: nlink=2 |
| x127_tool_hardlink | invalid | True | False | hard-linked file is not allowed: tools/suboff_accuracy/x127_x113_adversarial_audit.py: nlink=2 |
| x62_tool_hardlink | invalid | True | False | hard-linked file is not allowed: tools/suboff_accuracy/x62_x07_mutation_audit.py: nlink=2 |
| x07_tool_hardlink | invalid | True | False | hard-linked file is not allowed: tools/suboff_accuracy/x07_throughput_ledger.py: nlink=2 |
| x127_tool_symlink_exact | invalid | True | False | symbolic link is not allowed: tools/suboff_accuracy/x127_x113_adversarial_audit.py |
| x62_tool_symlink_exact | invalid | True | False | symbolic link is not allowed: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x127_tool_symlink_malicious_stale_hashes | invalid | True | False | symbolic link is not allowed: tools/suboff_accuracy/x127_x113_adversarial_audit.py |
| x62_tool_symlink_malicious_stale_hashes | invalid | True | False | symbolic link is not allowed: tools/suboff_accuracy/x62_x07_mutation_audit.py |
| x07_tool_symlink_exact | invalid | False | False | symbolic link is not allowed: tools/suboff_accuracy/x07_throughput_ledger.py |
| own_git_baseline | valid | True | True | — |
| no_git_null_source_commit | valid | True | True | — |
| nested_no_git_null_source_commit | valid | True | True | — |
| canonical_utc_z_timestamp | valid | True | True | — |

## 4 Severity-ranked findings

- **F1 critical — executable-tool symlink bypass.** X154 loads `X127_TOOL` without a boundary check. A symlink to an external module returning `ok=true` makes X154 accept a report with `physical_validation=true` while the manifest still contains the old report hash.
- **F2 high — X62 tool symlink enables time-of-check/time-of-use replacement.** A malicious external X62 module rewrites the X07 tool during `check`; X127 then loads the rewritten tool and accepts the tampered report/Markdown with stale hashes. X154 accepts the complete scenario.
- **F3 high — hard links escape the archive boundary.** X154 rejects symlinks but accepts hard-linked manifest, report, Markdown, input, and X127/X62/X07 tool files. External inode changes can therefore alter evidence or executed code after validation.
- **F4 medium — exact-copy tool symlinks are accepted.** Even without malicious content, X127 and X62 tool symlinks to identical external files are accepted, so the validated archive is not self-contained.
- **F5 informational — X07 tool symlink is correctly rejected.** X07 is listed in the manifest, so X154's existing manifest path check catches this case; the other eleven invalid cases are false accepts.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact baseline reproduction, 11/12 X154 false accepts, 12/12 X240 invalid rejections, 4/4 X240 honest accepts, and zero crashes.

## 6 Checks performed and not run

- Performed: pinned-artifact source review; X154 baseline replay; seven hard-link mutations; five tool-symlink scenarios; stale-hash report tampering; malicious X127 and X62 modules; strict single-link/no-follow checks; four honest controls.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, concurrent writers, retries, and rollback.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- The twelve cases demonstrate the tested false accepts; they do not prove complete coverage of all filesystem or supply-chain attacks.
- The malicious-tool cases intentionally cross from a data-only mutation into executable-code substitution; they are reported separately from the exact-copy link cases.
- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py audit
python3 tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py check
PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x240_test_x154_filesystem_boundary_audit.py
```

X154 as a complete filesystem/provenance gate: **request changes**. X154 for its original ten-case audit: **approve with notes**. X240 strict reference and evidence: **pending independent review**.
