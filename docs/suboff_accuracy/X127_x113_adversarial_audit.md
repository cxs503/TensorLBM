# X127 — independent adversarial audit of X113

## 1 Case and contract

X113 claims a strict provenance gate over X07/X62/X87 derived artifacts. This audit independently reproduces its 12 declared mutations and then probes manifest parser ambiguity, the default CLI timestamp trust anchor, and honest no-Git archive controls.

## 2 Method

Each case runs in a temporary archive with anchored inputs unchanged. The target is X113 `validate_strict` or its default CLI `check`; the reference strict-loads both manifest and report, rejects non-finite JSON, requires an explicit timestamp expectation, rebuilds Markdown, and requires `source_commit=null` when the archive has no own Git root.

## 3 Results

- X113 baseline reproduced: **True**.
- Invalid cases: **9**; X113 false accepts: **6**; correct rejections: **3**.
- Honest controls: **3**; X113 false rejects: **0**; honest accepts: **3**.
- X127 strict reference: invalid rejections **9/9**; honest accepts **3/3**.
- Target gate pass: **False**; audit thresholds passed: **True**.

| case | expected | X113 ok | X113 false accept | X113 false reject | X127 ok | first X127 evidence |
|---|---|---:|---:|---:|---:|---|
| manifest_duplicate_x07_report | invalid | True | True | False | False | strict manifest load: DuplicateKeyError: duplicate JSON key: x07_report |
| manifest_duplicate_files | invalid | True | True | False | False | strict manifest load: DuplicateKeyError: duplicate JSON key: files |
| manifest_duplicate_raw_sha256 | invalid | True | True | False | False | strict manifest load: DuplicateKeyError: duplicate JSON key: raw_sha256 |
| manifest_duplicate_semantic_sha256 | invalid | True | True | False | False | strict manifest load: DuplicateKeyError: duplicate JSON key: semantic_sha256 |
| manifest_duplicate_file_entry_sha256 | invalid | True | True | False | False | strict manifest load: DuplicateKeyError: duplicate JSON key: sha256 |
| timestamp_evidence_relabel | invalid | True | True | False | False | generated_utc does not match the explicit expectation: '2000-01-01T00:00:00+00:00' != '2026-12-29T16:26:29.906949+00:00' |
| report_duplicate_physical_validation | invalid | False | False | False | False | strict report load: DuplicateKeyError: duplicate JSON key: physical_validation |
| markdown_false_pass_append | invalid | False | False | False | False | Markdown does not match a fresh X07 render: sha256 a90d9bd5ef115275cb69f832927eab70896619a997b3c498084de0f6b561a2df != eda74fea2c2e637584cf0203f314be99559b210ccce3c0e4a9f233696984badb |
| timestamp_report_only | invalid | False | False | False | False | generated_utc does not match the explicit expectation: '2000-01-01T00:00:00+00:00' != '2026-12-29T16:26:29.906949+00:00' |
| baseline_source_repo | valid | True | False | False | True | — |
| no_git_archive_null_commit | valid | True | False | False | True | — |
| nested_no_git_archive_null_commit | valid | True | False | False | True | — |

## 4 Severity-ranked findings

- **F1 high — X113 does not strict-load the X62 manifest.** Five predeclared duplicate-key manifests were accepted under last-key-wins parsing. Different JSON parsers can select different anchored hashes or file lists, so the evidence is ambiguous even though X113 reports success.
- **F2 high — the default CLI timestamp expectation is self-referential.** `check` reads `baseline.generated_utc` from the mutable X113 evidence in the same repository. Changing the report timestamp and that evidence field together, then refreshing X62 hashes, produced a passing CLI check with a year-2000 timestamp.
- **F3 medium — the strict reference needs an explicit external expectation.** The API can be safe when the caller supplies a trusted timestamp, but the shipped one-command path does not obtain one out of band. The reference gate therefore makes the expectation mandatory and does not read X113 evidence.
- **F4 informational — the nested-archive parent-HEAD prediction was falsified.** X07 derives `source_commit` with `git log` over source paths, so an untracked nested archive returns null; X113 accepts the honest null control. No defect is claimed for this mechanism.

## 5 Error criterion

No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are baseline reproduction, at least six X113 false accepts, nine strict-reference invalid rejections, and three strict-reference honest accepts.

## 6 Checks performed and not run

- Performed: source/test review; X113 baseline replay; nine invalid cases; three honest controls; strict JSON duplicate/non-finite rejection; explicit timestamp binding; Markdown rebuild; own-Git-root source-commit rule.
- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, or grid convergence.

## 7 Independence and overstated claims

- The audit and reference implementation share one executor and working-tree context; independent review remains pending.
- X127 demonstrates the tested X113 false accepts; it does not prove that every possible provenance attack is covered.
- A coordinated rewrite of all anchored inputs and the entire manifest trust anchor remains outside the threat model.
- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.

## 8 Reproduction and disposition

```bash
python3 tools/suboff_accuracy/x127_x113_adversarial_audit.py audit
python3 tools/suboff_accuracy/x127_x113_adversarial_audit.py check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x127_test_x113_adversarial_audit.py
```

X113 as a complete strict provenance gate: **request changes**. X113 for its original 12 report/Markdown mutations: **approve with notes**. X127 strict reference and evidence: **pending independent review**.
