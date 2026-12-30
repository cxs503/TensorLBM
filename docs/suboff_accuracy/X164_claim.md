# X164 claim — adversarial audit of the X160 X158-evidence gate

## CLAIMS registration row

```json
{"task_key":"theme-suboff-1230-0819-43","theme":"SUBOFF","topic":"Q6-audit (X164 independent adversarial audit of X160 X158-evidence reproduction and protocol diagnostics)","title":"新增 X164 对 X160-X158 证据门的独立对抗审计：复现 prereg 错绑、陈旧复现、无 Git 与未提交漂移假接受及 FTT 分块语义缺陷，交付严格来源门","accept":"预声明 12 类非法探针与 4 类合法控件；复现 X160 当前 --check-evidence rc=1、10/10 可复现非法探针假接受、2/2 类型 coercion 假接受与 1/1 FTT-CI 假 eligible；X164 严格门拒绝 12/12 非法探针并接受 4/4 合法控件；pytest>=35 通过；一键 --check-evidence rc=0；全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m36620","scenario":"suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——阻止错误预注册、无来源提交、未提交代码漂移和非协议 FTT 置信区间进入阻力误差预算","ts":"2026-12-30T08:25:26Z"}
```

## Concrete task

Audit the merged X160 `x160_x158_strict_gate_audit.py` as an independent reviewer. Reconstruct its evidence-reproduction, artifact-type, and protocol-eligibility paths, then test whether the X158 audit bundle is bound to the correct preregistration, Git commit/content, input hashes, strict JSON types, streamwise domain length, and flow-through-time blocked CI95. Deliver a new X164 fail-closed reference gate without modifying X160 or any existing test.

## Why this is worth doing

The committed X158-audit evidence records a preregistration hash that matches neither the repository preregistration nor the registered X158 preregistration, and the repository preregistration describes X157. The current X160 `--check-evidence` therefore exits 1 and one existing X160 test fails. In addition, X160 regenerates evidence from whatever preregistration and target content are currently present, accepts null Git provenance, and uses equal-sized blocks plus the maximum grid dimension for protocol diagnostics. These defects can admit invalid provenance or a false stationarity diagnosis into the SUBOFF error budget.

## Deduplication sources checked

- Theme claim ledger: no X164 claim and no audit of X160 evidence reproduction or protocol diagnostics was found.
- Shared hypothesis ledger and findings: X160 audits X158; X161-X163 audit other gates. No registered lane challenges X160 itself.
- Repository history: inspected the latest 30 commits. X160 X158 evidence was added at `46d2f32645798bdf5c74dde930e81534798ea7bc`; no later merged commit repairs its preregistration binding.
- Open pull requests: the GitHub API returned one open governance PR (#4297) indexing normalization evidence; it does not modify or audit X160.
- Lane availability: X164 is unused in claims, hypotheses, ledger, findings, filenames, and commit history.

## Acceptance

1. Pin the X160 checker, X158 target, archived inputs, committed evidence, and registered X158 preregistration by SHA-256 in `X164_prereg.json` before running probes.
2. Reproduce the current broken X158-audit reproduction: CLI rc=1 and 1 failed existing X160 test.
3. Reproduce 10/10 predeclared false accepts: seven provenance/preregistration cases, two artifact type coercions, and one FTT-CI false eligibility; separately reproduce the streamwise-dimension diagnostic defect.
4. Deliver X164 strict gates that reject 12/12 invalid probes and accept 4/4 legal controls.
5. Add at least 35 passing tests, deterministic JSON/Markdown evidence, a one-command `--check-evidence`, and strict site scans returning `[]`.

## Budget

Local static arithmetic and tests only: 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours. Wall-clock target is under 1 hour.

## Workspace-boundary note

The controlling worker contract permits modifications only inside the worktree. External claim-ledger and shared-blackboard append operations are therefore not performed by this worker; the equivalent claim and blind preregistration are versioned here as `X164_claim.md` and `X164_prereg.json`.
