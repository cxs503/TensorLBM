# X153 claim — adversarial audit of the X152 analytic-basis strict gate

## CLAIMS registration row

```json
{"task_key":"theme-suboff-1230-0630-89","theme":"SUBOFF","topic":"Q6 (X153 adversarial audit of X152 analytic-basis strict gate)","title":"新增 X153 对 X152 解析面积证据门的独立对抗审计：预声明 24 类语义/来源/类型/汇总/几何变异，复现假接受与崩溃并交付严格参考门","accept":"X152 对 24 类预声明变异复现 23/24 假接受与 1/24 未捕获崩溃；X153 严格门 24/24 拒绝且 8/8 合法控件接受；独立复算 4/4 案例关键系数与源哈希；pytest≥30 通过；一键 --check 与全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m36565","scenario":"suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——防止 X152 严格门放行未校验的参考、面积、动压、汇总与源哈希字段进入阻力误差预算","ts":"2026-12-30T06:33:12Z"}
```

## Why this is worth doing

X152 correctly identifies that X150 mixes analytic-area simulated coefficients with a WSA-basis experimental reference. However, its own `validate_analytic_case` checks only a subset of the case artifact. It does not validate the WSA reference copy, the analytic reference alias, coefficient means/tails, the geometric `pi*D*L` area, dynamic pressure against `rho0` and `u_in`, source-file hashes, archived input metadata, stale embedded checks, or several derived summary fields. A gate that accepts these mutations can still admit mixed or internally inconsistent evidence into the SUBOFF error budget.

## Deduplication sources checked

- Theme claim ledger: X152 is registered and merged; no X153 or audit of the X152 strict gate exists.
- Shared hypothesis ledger: X152 audits X150; no hypothesis covers X152 validator fail-open behavior.
- Shared findings: inspected X152, X151, X150, X149, X148, X59, X55, X48, and X145 conclusions.
- Repository history: inspected the latest 30 commits; the newest related commit is X152 (`2282cba46c3a72da9d70ce3df7553ac4d74c3064`).
- Open pull requests: the GitHub API returned 0 open pull requests at registration time.
- Lane availability: X153 is unused in claims, hypotheses, findings, filenames, and commit history.

## Acceptance

1. Pin X152 commit `2282cba46c3a72da9d70ce3df7553ac4d74c3064` and hash its code/evidence artifacts.
2. Predeclare 24 mutations before executing them: 23 predicted X152 false accepts and 1 predicted uncaught `OverflowError`.
3. Independently recompute all four X48 cases from archived raw forces and the frozen reference inputs.
4. Deliver an X153 strict validator that rejects 24/24 mutations and accepts 8/8 legal controls.
5. Add at least 30 passing tests, a deterministic one-command evidence check, and strict site scans returning `[]`.

## Budget

Local static arithmetic and tests only; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours. Wall-clock target is under 1 hour.

## Workspace-boundary note

The controlling workspace rule permits modifications only inside the worktree. Therefore external claim-ledger and shared-blackboard append operations are not performed by this worker; the equivalent claim and blind preregistration are versioned here as `X153_claim.md` and `X153_prereg.json`.
