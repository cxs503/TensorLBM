# X152 claim — adversarial audit of the X150 wetted-area repair

## CLAIMS registration row

```json
{"task_key":"theme-suboff-1230-0604-80","theme":"SUBOFF","topic":"Q6 (X152 adversarial audit of X150 mixed-basis anchor comparison)","title":"新增 X152 对 X150 湿面积修复的独立对抗审计：复现 4/4 解析面积 C_T 与 WSA 参考混用导致的锚点误差漂移，交付严格参考门与 ≥12 项测试","accept":"直接执行钉死 X150 迁移函数复现 4/4 混用；正确解析面积参考=0.003145446292654411，原 X150 锚点误差最大漂移 146.472560 pp；严格门拒绝 ≥12 类预声明变异并接受 ≥4 合法控件；pytest ≥20 通过；一键 --check 与全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m36556","scenario":"suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——防止解析面积模拟 C_T 与 WSA 实验参考混用造成系统误差","ts":"2026-12-30T06:07:21Z"}
```

## Why this is worth doing

X150 repairs the X48 coefficient denominator from experimental WSA to the canonical analytic bare-hull area. That changes the basis of simulated `C_T`, but X150 leaves `ct_ref = 0.0031420662705313055` unchanged. The frozen reference is a WSA-basis transcription. Comparing analytic-basis simulated `C_T` directly against that WSA-basis reference changes the diagnostic relative error even though the physical force is unchanged. This is a material correctness defect in a repair proposal intended to protect the SUBOFF error budget.

## Deduplication sources checked

- `themes/CLAIMS.jsonl`: X150 is registered, but no X152 or mixed-basis anchor audit exists.
- `blackboard/suboff_acc/HYPOTHESES.jsonl`: X150 audits X55; no hypothesis covers reference-basis migration.
- `blackboard/suboff_acc/findings/`: read X150, X149, X148, X55, X48, and X145. X145 explicitly establishes that `0.003142` is the WSA-basis transcription and that the analytic-basis value is about `0.003145446`.
- Repository recent history: inspected the latest 30 SUBOFF accuracy commits and the X48/X55 source history.
- Open pull requests: unauthenticated GitHub API returned 0 open pull requests at audit time.
- Lane availability: X152 is unused in the blackboard, claims, filenames, and commit history.

## Acceptance

1. Pin and execute the X150 migration code at commit `ec1555786bf75a95545671999a3b15d2e8aac149`.
2. Reproduce mixed-basis anchor errors for all 4 archived X48 cases.
3. Independently compute the analytic-basis reference and show that the correct relative error is invariant to a consistent basis conversion.
4. Deliver a strict reference-basis validator that rejects at least 12 predeclared mutations and accepts at least 4 legal controls.
5. Add at least 20 passing tests, a one-command evidence check, and strict site scans returning `[]`.

## Budget

Local static arithmetic and tests only; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours. Wall-clock target is under 1 hour.

## Workspace-boundary note

The controlling workspace rule permits modifications only inside the worktree. Therefore the external CLAIMS/HYPOTHESES/blackboard append operations are not performed by this worker; the equivalent claim and preregistration artifacts are versioned here as `X152_claim.md` and `X152_prereg.json`.
