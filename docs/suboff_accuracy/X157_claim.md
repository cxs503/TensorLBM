# X157 claim — adversarial audit of the X153 analytic-basis strict gate

## CLAIMS registration row

```json
{"task_key":"theme-suboff-1230-0706-07","theme":"SUBOFF","topic":"Q6-audit (X157 adversarial audit of X153 strict gate)","title":"新增 X157 对 X153 解析面积严格门的独立对抗审计：复现标签、参考换算、汇总与内嵌检查的假接受，交付全字段严格参考门","accept":"预声明 14 类非法变异，X153 假接受 14/14；X157 严格门拒绝 14/14 并接受 9/9 合法控件；独立复算 4/4 案例关键系数最大相对差<=1e-12；pytest>=30 通过；一键 --check 与全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m36583","scenario":"suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——防止语义模糊的归一化标签、未校验参考换算因子、错误汇总与伪造内嵌检查进入阻力误差预算","ts":"2026-12-30T07:08:54Z"}
```

## Concrete task

Audit the merged X153 `strict_validate_case` implementation as an independent reviewer. Reconstruct its acceptance path from the pinned X153 commit, then test whether it enforces the semantic contract it claims: exact normalization labels, validated WSA-to-analytic reference conversion, recomputed summary fields, and authentic embedded checks. Deliver a new X157 fail-closed reference gate without modifying X153 or any existing test.

## Why this is worth doing

X153 correctly rejects X152's original 24 mutations, but its validator still uses a substring test for the two most important normalization labels and ignores several semantic fields. A gate can therefore accept a case whose label omits the dynamic-pressure factor, whose reference conversion factor is wrong, whose summary error fields are corrupted, or whose embedded checks are fabricated. Those defects can admit internally inconsistent evidence into the SUBOFF error budget even though the physical force migration itself is correct.

## Deduplication sources checked

- Theme claim ledger: no X157 claim and no audit of the X153 strict gate was found.
- Shared hypothesis ledger: X153 audits X152; no registered hypothesis covers X153 validator fail-open behavior.
- Shared findings and ledger: inspected X153, X152, X150, X149, X148, X124/X126/X137, and the latest X154-X156 entries.
- Repository history: inspected the latest 30 commits; X153 is merged at `122f49cde`, and no later merged commit audits it.
- Open pull requests: GitHub API returned one open governance PR (#4297) indexing X150/X152 evidence; it does not implement or audit the X153 strict gate.
- Lane availability: X157 is unused in claims, hypotheses, ledger, findings, filenames, and commit history.

## Acceptance

1. Pin X153 commit `122f49cde` and hash its code, tests, and evidence artifacts.
2. Before running the mutation campaign, freeze 14 invalid mutations and 9 legal controls in `X157_prereg.json`.
3. Reproduce X153 false accepts for all 14 invalid mutations and record exact outcomes without crashes.
4. Independently recompute the four X48 cases and require maximum physical-coefficient relative difference `<=1e-12`.
5. Deliver an X157 strict gate that rejects 14/14 invalid mutations and accepts 9/9 legal controls.
6. Add at least 30 passing tests, a deterministic one-command evidence check, and strict site scans returning `[]`.

## Budget

Local static arithmetic and tests only: 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours. Wall-clock target is under 1 hour.

## Workspace-boundary note

The controlling worker contract permits modifications only inside the worktree. External claim-ledger and shared-blackboard append operations are therefore not performed by this worker; the equivalent claim and blind preregistration are versioned here as `X157_claim.md` and `X157_prereg.json`.
