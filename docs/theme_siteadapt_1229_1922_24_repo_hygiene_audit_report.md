# DONE — Repository hygiene audit finds 247 tracked-ignored paths and 2 large files

## Selected task

- Task key: `theme-siteadapt-1229-1922-24`
- Code/test source commit: `14944b1f6a62d7c0b681a16211df0b023a9bb0e5`
- Title: 新增仓库大型文件与快照卫生对抗审计器：独立复算 tracked/ignored 状态，量化 .gitignore 对已跟踪大文件无效及嵌套检出快照漏检，并 fail-closed 拒绝预声明变异
- Acceptance: 真实仓扫描与 git ls-files/git check-ignore 独立复算逐项一致；合成 git 仓注入 >=12 类大型文件、已跟踪忽略文件、嵌套检出快照与畸形路径违规全部检出（>=12/12）；>=12 类语义/类型/路径突变被拒绝且 0 崩溃；新增 pytest>=18 通过；一键 JSON/MD 证据；全部新增文件 site_gate=[]

## 1. Case introduction

This is a software-supply-chain and repository-hygiene audit, not a physical
simulation. The object is the current Git index of TensorLBM. The risk is that
ignore rules are often mistaken for protection: a path that is already tracked
remains in the index and in history even when its name matches `.gitignore`.
Large tracked files and nested checkout snapshots create additional review and
portability burden.

| Parameter | Value |
|---|---:|
| Size threshold | 5242880 bytes |
| Tracked index entries | 22618 |
| Unique tracked paths | 22618 |
| Tracked paths matching ignore rules | 247 |
| Large tracked files | 2 |
| Nested checkout signatures | 2 |
| Snapshot-style tracked paths | 8 |
| Total findings | 259 |

No geometry, mesh, Reynolds number, or physical field is involved; those case
parameters are therefore not applicable.

## 2. Method

The read-only auditor combines four evidence sources:

1. `git ls-files -z --stage` for exact index entries, modes, and merge stages.
2. `git check-ignore -z --no-index --stdin` for ignore-rule matches without
   allowing tracked status to hide the match.
3. `os.lstat` for worktree size, symlink, and missing-path evidence.
4. Deterministic path and report validators for normalized relative UTF-8
   paths, exact schemas, count consistency, sorted findings, and duplicate
   rejection.

Nested checkouts are detected from tracked `pyproject.toml` plus
`src/*/__init__.py` signatures and from nested `.gitmodules` files. Snapshot-style
paths are a deliberately narrow heuristic: a directory component named
`snapshot`, `snapshots`, `checkpoint`, `checkpoints`, or `field_snapshots`, or a
filename ending in `.field.pt`.

The test suite uses temporary Git repositories and force-adds files when the
point is to prove that ignore rules do not untrack an existing index entry. An
independent test pass recomputes the core counts directly from Git and `lstat`,
without calling the auditor's helpers.

## 3. Results

### Real repository scan

| Metric | Audit | Independent recomputation | Mismatch |
|---|---:|---:|---:|
| gitlinks | 0 | 0 | 0 |
| large_tracked | 2 | 2 | 0 |
| missing_worktree_files | 0 | 0 | 0 |
| nested_checkouts | 2 | 2 | 0 |
| path_anomalies | 0 | 0 | 0 |
| snapshot_paths | 8 | 8 | 0 |
| symlinks | 0 | 0 | 0 |
| tracked_entries | 22618 | 22618 | 0 |
| tracked_ignored | 247 | 247 | 0 |
| unique_tracked_paths | 22618 | 22618 | 0 |
| unmerged_entries | 0 | 0 | 0 |

The independent pass reports `all_match=true` and
`mismatches=0`.

### Large tracked files

| Path | Bytes | Threshold bytes |
|---|---:|---:|
| `docs/assets/static-cut-cell-bgk/shear-64.json.gz` | 6313776 | 5242880 |
| `models/suboff_v0.3.pt` | 15901363 | 5242880 |

### Nested checkout signatures

- `development/archived/mission_workspaces/m29173/work/mm_stage`
- `development/legacy/TensorLBM`

### Test evidence

| Command summary | Result |
|---|---:|
| Passed test cases | 77 |
| Failed test cases | 0 |
| Errored test cases | 0 |
| Skipped test cases | 1 |
| Passed subtests | 300 |
| JUnit tests including subtests | 378 |
| Wall time | 3.509 s |

The new audit suite alone passed 54 tests with 1 environment-dependent skip. The
combined run with the existing repository-layout suite passed 77 tests, 1 skip,
and 300 subtests. The skip is the real-repository check when no Git worktree is
present; it ran in the recorded worktree.

### Adversarial mutations

The strict report validator rejected all 18 predeclared report mutations:
boolean-as-integer schema/count/size values, negative counts, inconsistent
totals and verdicts, unknown finding kinds, path traversal, duplicate findings,
missing or extra keys, unsorted allowlists, and malformed raw-path hexadecimal.
The synthetic repository tests cover large files, tracked-ignored files,
nested checkout signatures, nested `.gitmodules`, snapshot directories, field
snapshots, symlinks, missing worktree files, gitlinks, unmerged index stages,
invalid UTF-8 paths, and control-character paths.

## 4. Figures

No field cloud map or physical comparison curve is generated because this task
audits Git index and filesystem state rather than a computed physical field.
The machine-readable evidence is the JSON report, the independent-check JSON,
and the test-evidence JSON. The generated Markdown audit lists every finding.

## 5. Notes and limitations

- `.gitignore` cannot remove already tracked content. This audit reports the
  current index; it does not rewrite history or delete files.
- The scan is index/worktree based. It does not measure the full Git object
  database, packfiles, historical blobs, or external large-file storage.
- Nested-checkout and snapshot detection are review heuristics, not proofs that
  every matched path is unwanted. Exact-path allowlists are available, but no
  allowlist was used for the real-repository evidence.
- The real repository verdict is FAIL with 259 findings. That is
  the audit result, not a test failure. Remediation of existing repository debt
  is outside this read-only task.
- The strict validator is intentionally fail-closed for report semantics. It
  does not replace human review of whether a reported path should be retained.

## 6. Error judgment and disposition

There is no experimental or analytical physical baseline, so the question
“是否 <3%” is not applicable. The relevant correctness baseline is the
independent Git/filesystem recomputation: 45481 count
comparisons were made, with 0 mismatches. The audit CLI
returns exit code 1 for the real repository because findings exist; the test
command returns exit code 0.

Disposition: the auditor and tests are ready for independent review; the
repository hygiene state is FAIL and requires separate remediation. Executor
self-approval is not claimed. Status: 待独立复核.

## Reproduction

```bash
python3 tools/theme_siteadapt_1229_1922_24_repo_hygiene_audit.py \
  --root . \
  --out docs/theme_siteadapt_1229_1922_24_repo_hygiene_audit_evidence.json \
  --md-out docs/theme_siteadapt_1229_1922_24_repo_hygiene_audit.md
PYTHONPATH=src pytest -q \
  tests/test_theme_siteadapt_1229_1922_24_repo_hygiene_audit.py \
  tests/test_repository_layout.py
```

The audit command is expected to return 1 while the reported findings remain.
