# X113 — X87 provenance and Markdown adversarial audit

## 1 Case and contract

X87 rejects 26/26 single-point JSON report mutations by comparing a refreshed report with a fresh X07 build. This audit asks whether that guarantee survives Markdown tampering, plausible timestamp forgery, duplicate JSON keys, and source-commit relabeling in an archive without Git metadata.

Reviewed X87 tool SHA-256: `d4ec2647b51e8fdeb88e88c49e103ceee1af59541bb5384787e299757d9e7246`. Baseline X07 report SHA-256: `9d27a829646fa148c1da5c4121c13df050939ab9b97c917c4bce747e8fd8639b`.

## 2 Method

The 12 mutations were declared before execution. Each changes only a derived report or Markdown artifact and refreshes the matching X62 manifest hash; anchored source inputs and tools remain unchanged. X87 is the control gate. The X113 strict reference adds duplicate-key rejection, exact Markdown rebuilding, an out-of-band expected timestamp, and fail-closed handling of non-null commit ids when Git metadata is absent.

## 3 Results

- Baseline: X87 ok=True; X113 ok=True.
- X87 false accepts: **12/12**.
- X113 strict rejections: **12/12**.
- No-Git honest control passed: **True**.
- All predeclared thresholds passed: **True**.

| mutation | category | X87 false accept | X113 reject | X113 first evidence |
|---|---|---:|---:|---|
| markdown_false_physical_validation | markdown_claim | True | True | Markdown does not match a fresh X07 render: sha256 48c503aad5cd3d3b79e4d1df514790fb09bbea08886ff94cb9cf0bd07845ca07 != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| markdown_false_ct_pass | markdown_claim | True | True | Markdown does not match a fresh X07 render: sha256 4bd98678a99b5501998de92d6024da36384d693e059eb8496ae353c841e949f8 != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| markdown_false_stationarity | markdown_claim | True | True | Markdown does not match a fresh X07 render: sha256 8bff28dcde599025510e54cbfa244c2de59f30b9c80ea0d91862eef7aa69a190 != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| markdown_empty | markdown_content | True | True | Markdown does not match a fresh X07 render: sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| markdown_scaling_zero | markdown_content | True | True | Markdown does not match a fresh X07 render: sha256 a308fb0cd440aa078fa28cbb574004c82762d68738bf47585fa8101814e63a8e != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| generated_utc_year_2000 | timestamp | True | True | generated_utc does not match the expected provenance timestamp: '2000-01-01T00:00:00+00:00' != '2026-12-29T16:26:29.906949+00:00' |
| generated_utc_year_9999 | timestamp | True | True | generated_utc does not match the expected provenance timestamp: '9999-12-31T23:59:59+00:00' != '2026-12-29T16:26:29.906949+00:00' |
| generated_utc_non_utc_offset | timestamp | True | True | generated_utc does not match the expected provenance timestamp: '2026-12-29T16:26:29.906949+14:00' != '2026-12-29T16:26:29.906949+00:00' |
| duplicate_physical_validation | duplicate_key | True | True | duplicate JSON key: physical_validation |
| duplicate_schema | duplicate_key | True | True | duplicate JSON key: schema |
| no_git_source_commit_zero | archive_identity | True | True | source_commit must be null when Git metadata is unavailable |
| no_git_source_commit_other | archive_identity | True | True | source_commit must be null when Git metadata is unavailable |

## 4 Severity-ranked findings

- **F1 high — Markdown is outside X87's semantic rebuild.** Five Markdown mutations were accepted, including false physical/CFD validation, false C_T pass, false stationarity, empty content, and a zeroed scaling efficiency. A downstream reader of the Markdown can be misled while the JSON gate passes.
- **F2 high — duplicate JSON keys are accepted under last-key-wins parsing.** Two contradictory duplicate-key reports were accepted. Different JSON parsers may choose different values or reject the document, so the evidence is ambiguous even though X87's in-process parser sees the fresh-build value.
- **F3 medium — generated_utc is format-checked but not provenance-bound.** Year 2000, year 9999, and a non-UTC-offset timestamp were accepted. The strict reference requires an expected timestamp supplied out of band.
- **F4 medium — no-Git source_commit is not fail-closed.** Two arbitrary 40-character commit ids were accepted after the field was excluded from comparison. The strict reference requires null when Git metadata is unavailable.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are baseline X87/X113 success, at least 10 X87 false accepts, 12 X113 rejections, and a passing no-Git honest control.

## 6 Checks performed and not run

- Performed: source/test review; baseline X87 and X113 validation; 12 predeclared mutations; no-Git honest control; strict JSON duplicate detection; exact Markdown rebuild; timestamp and commit identity checks.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- X113 closes the tested derived-artifact gaps but does not prove the physical correctness of X07 or its source evidence.
- Refreshing the entire manifest together with all anchored inputs remains outside the threat model and requires a new trust anchor.
- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x113_x87_provenance_audit.py audit
python3 tools/suboff_accuracy/x113_x87_provenance_audit.py check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x113_test_x87_provenance_audit.py
```

X87 as a complete provenance gate: **request changes**. X87 as a JSON fresh-build comparator: **approve with notes**. X113 strict reference and evidence: **pending independent review**.
