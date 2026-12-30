# X154 — independent adversarial audit of X127

## 1 Case and contract

X127 supplies a strict reference gate for X07/X62/X87 provenance. This audit asks whether that gate remains strict for required source fields, UTC timestamp syntax, non-finite JSON numbers, and archive file boundaries.

## 2 Method

The reviewed artifacts are pinned to a source commit and materialized in a temporary local Git fixture. The X127 baseline is replayed first. Ten invalid cases then change one trust boundary at a time; four honest controls exercise own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior. Both X127 and the X154 strict reference are called on every case.

## 3 Results

- X127 baseline reproduced: **True**.
- X127 false accepts: **10/10**.
- X154 strict invalid rejections: **10/10**; honest accepts: **4/4**; crashes: **0**.
- Audit thresholds passed: **True**; target gate pass: **False**.

| case | expected | X127 ok | X154 ok | first X154 evidence |
|---|---|---:|---:|---|
| no_git_missing_source_commit | invalid | True | False | report.source_commit is required |
| timestamp_naive | invalid | True | False | expected_generated_utc: timestamp must be timezone-aware UTC |
| timestamp_non_utc_offset | invalid | True | False | expected_generated_utc: timestamp must be timezone-aware UTC |
| timestamp_date_only | invalid | True | False | expected_generated_utc: timestamp must be timezone-aware UTC |
| timestamp_surrounding_whitespace | invalid | True | False | expected_generated_utc: timestamp must not contain surrounding whitespace |
| manifest_generated_utc_positive_overflow | invalid | True | False | strict manifest load: NonFiniteJSONError: JSON number overflowed to non-finite: 1e999 |
| manifest_source_commit_negative_overflow | invalid | True | False | strict manifest load: NonFiniteJSONError: JSON number overflowed to non-finite: -1e999 |
| manifest_input_symlink_escape | invalid | True | False | symbolic link is not allowed: docs/suboff_accuracy/SP0_analysis.json |
| report_symlink_escape | invalid | True | False | symbolic link is not allowed: docs/suboff_accuracy/X07_throughput_table.json |
| markdown_symlink_escape | invalid | True | False | symbolic link is not allowed: docs/suboff_accuracy/X07_throughput_table.md |
| own_git_baseline | valid | True | True | — |
| no_git_null_source_commit | valid | True | True | — |
| nested_no_git_null_source_commit | valid | True | True | — |
| canonical_utc_z_timestamp | valid | True | True | — |

## 4 Severity-ranked findings

- **F1 high — archive boundary escape.** X127 accepts manifest inputs, the report, or the Markdown as symbolic links to identical content outside the archive. The point-in-time hash passes, but the evidence bundle is not self-contained and can change after validation without changing the archived link.
- **F2 medium — non-finite JSON overflow bypass.** X127 rejects `NaN` and `Infinity` tokens but not `1e999` or `-1e999`; Python parses those literals as infinities. The mutated manifest is accepted even though its provenance timestamp or source field is non-finite.
- **F3 medium — timestamp syntax is not enforced.** X127 accepts naive, non-UTC-offset, date-only, and whitespace-padded values when the caller supplies the same explicit expectation. The field named `generated_utc` is therefore not guaranteed to be a UTC timestamp.
- **F4 medium — required source field can be absent.** In a no-Git archive, deleting `report.source_commit` and refreshing the X62 hashes is accepted because `report.get('source_commit')` returns `None` for both missing and explicit null.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact baseline reproduction, 10/10 X127 false accepts, 10/10 strict invalid rejections, 4/4 strict honest accepts, and zero crashes.

## 6 Checks performed and not run

- Performed: pinned-artifact source review; X127 baseline replay; ten invalid mutations; four honest controls; strict duplicate/non-finite parsing; UTC validation; required-field validation; symbolic-link and path-boundary checks; X127 core-gate replay.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- The ten cases demonstrate the tested false accepts; they do not prove complete coverage of all provenance attacks.
- The temporary Git fixture changes only the local source-commit anchor needed to exercise the own-Git branch; reviewed file contents come from the pinned commit.
- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x154_x127_adversarial_audit.py audit
python3 tools/suboff_accuracy/x154_x127_adversarial_audit.py check
PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x154_test_x127_adversarial_audit.py
```

X127 as a complete strict provenance gate: **request changes**. X127 for its original nine-case audit: **approve with notes**. X154 strict reference and evidence: **pending independent review**.
