# DONE — implementation complete, pending independent verification — 12/12 mutations rejected

## 1. Case introduction

The T09 SUBOFF geometric-sensitivity evidence gate binds a numerical result to four source files and one archived gradient file. The threat model is a misleading evidence bundle whose source path is a symbolic link: `git show` then hashes the link-target string while the worktree read hashes the linked file content. Before this change, both hashes could be satisfied simultaneously without binding the evidence to a regular source blob.

The audit uses the real T09 evidence payload and real source/archive bytes, but materialises them in isolated synthetic git repositories. No solver field is mocked and no numerical result is recomputed.

## 2. Method

- Predeclared 12 mutations: five source-symlink semantics and seven adjacent provenance rejection controls.
- Predeclared four legal controls: canonical regular files, executable git mode, an archive symlink that stays inside the repository, and an in-repository hardlink.
- Baseline contract: at least four of the five source-symlink mutations are accepted and all four legal controls are accepted.
- Fixed contract: all 12 mutations are rejected, all four legal controls are accepted, and summary counts must agree with row-level results.
- Fix: require git modes `100644`/`100755` for bound sources and reject every symbolic-link component on current-worktree source paths.

## 3. Numerical results

| metric | before | after |
|---|---:|---:|
| mutation accepts | 5 | 0 |
| mutation rejects | 7 | 12 |
| legal-control accepts | 4/4 | 4/4 |

Baseline false accepts: `source_symlink_escape`, `source_symlink_internal`, `source_symlink_chain`, `regular_commit_worktree_symlink_escape`, `regular_commit_worktree_symlink_internal`.

After the fix, every mutation has a non-empty failure list. The three committed-symlink cases are rejected by both git-mode and worktree-path checks; the two worktree-only symlink cases are rejected by the worktree-path check.

## 4. Result figure

No field cloud or comparison curve is included because this is a provenance/security audit, not a flow-field computation. The result table above is the appropriate visual evidence; the row-level evidence is in `source_provenance_before.json` and `source_provenance_after.json`.

## 5. Notes and limitations

- The audit changes filesystem and git metadata semantics only; it does not rerun the LBM solver.
- It cannot detect coherent fabrication of every raw numerical value.
- It does not establish SUBOFF engineering accuracy and does not replace independent verification.
- The related legacy test files still report 10 failures caused by pre-existing source drift in `src/tensorlbm/suboff_ad.py`. Loading the parent-version gate produces the same single root failure, recorded in `baseline_pre_existing.txt`; this change does not mask or relax that failure.
- Paths in captured test logs are normalised to keep the repository free of environment-specific paths.

## 6. Error judgment

- Physical/experimental benchmark: **not applicable**; no experimental C_T reference is used by this audit.
- Explicit answer to “whether error <3%”: **not applicable**, because there is no physical baseline. The relevant gate metrics are 5/5 baseline false accepts reproduced and 12/12 post-fix mutation rejects with 4/4 legal controls accepted.
- Disposition: **implementation complete, pending independent verification**. The executor does not self-approve engineering usability.

## Reproduction and checks

| command | exit code | wall s | evidence |
|---|---:|---:|---|
| `pytest -q tests/test_theme_adapp_1230_1110_34_source_provenance.py` | 0 | 24.981 | `pytest_new.txt` |
| `pytest -q tests/test_theme_adapp_1230_0834_53_sensitivity_gate.py tests/test_theme_adapp_1230_0722_12_sensitivity_audit.py` | 1 | 35.621 | `pytest_related.txt` |
| `python3 tools/theme_adapp_1230_1110_34_source_provenance_audit.py --check docs/theme-adapp-1230-1110-34/source_provenance_after.json` | 0 | 4.539 | `check.txt` |

The new regression suite reports 36 passed. The related legacy suites report 44 passed and 10 failed; the failures are the pre-existing source-drift cases described above. The one-click fixed-artifact check returns exit code 0.

## Deduplication

Checked the recent CLAIMS tail, the latest 30 repository commits, open pull-request titles, the existing T09 strict gate, and its tests. Existing X174/X175/X178/X179 audits target other evidence bundles. The incremental defect here is specific: source git-mode and worktree symbolic-link semantics were not bound by the T09 strict gate.

## Resource ledger

- Task wall clock from CLAIMS registration to report generation: 564.3 s.
- Recorded validation-command wall clock: 65.142 s.
- Remote jobs: none; no cluster or GPU resources were requested.
- Tool calls: approximately 25 groups, counting parallel calls as one group.

## Completion status

- 已实测: isolated-git mutation/control audit, fixed-artifact check, and 36 new regression tests.
- 部分实测: related legacy suites; 44 passed, 10 pre-existing source-drift failures remain.
- 未做: independent model review and physical SUBOFF C_T accuracy assessment.
- 待独立复核.

## CLAIMS registration (public copy)

The `mission` field is omitted here to comply with the repository rule against platform identifiers; the finish report carries the verbatim registration row.

```json
{
  "task_key": "theme-adapp-1230-1110-34",
  "theme": "AD_APP",
  "topic": "T12-supplement (AD evidence provenance hardening)",
  "title": "修复 SUBOFF 几何灵敏度证据门的源码符号链接逃逸假接受，并补 12 类对抗回归",
  "accept": "在隔离 git 仓复现源码 symlink 模式至少 4/4 假接受；修复后 strict gate 拒绝 12/12 预声明源码/归档变异，接受 canonical 与 4/4 合法控件；新增 pytest>=30 passed；一键 --check rc=0；全部新增/修改文件 site_gate=[]",
  "repo": "TensorLBM",
  "scenario": "infra-for:suboff",
  "serves": "pending-card + 工程指标: SUBOFF 几何灵敏度 AD/FD 证据溯源完整性——强制源码证据绑定 git 常规文件模式且当前工作树路径不得符号链接逃逸，防止伪造梯度工件进入 C_T 误差预算",
  "ts": "2026-12-30T11:15:23.530343+00:00"
}
```
