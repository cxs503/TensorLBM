# X160 claim — adversarial audit of the X157 strict evidence gate

## CLAIMS registration row

```json
{"task_key":"theme-suboff-1230-0747-25","theme":"SUBOFF","topic":"Q6-audit (X160 adversarial audit of X157 strict gate)","title":"新增 X160 对 X157 严格证据门的独立对抗审计：复现 canonical_case 注入、证据类型 coercion 与预注册语义漂移假接受，交付绑定提交与类型的严格门","accept":"预声明 15 类非法变异，X157 假接受 15/15；X160 严格门拒绝 15/15 并接受原始证据与 9/9 合法控件；pytest>=40 通过；一键 --check 对真实证据 rc=0、对代表性变异 rc=1；全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m36602","scenario":"suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——阻止调用方注入 canonical_case、布尔/数值类型 coercion 与未绑定预注册语义的证据进入阻力误差预算","ts":"2026-12-30T07:53:07Z"}
```

## Concrete task

Audit the merged X157 `strict_validate_case` and `check_evidence` implementation as an independent reviewer. Reconstruct the acceptance path from the pinned X157 commit, then test three high-impact failure modes: caller-supplied `canonical_case` bypass, Python equality type coercion in archived evidence, and preregistration semantic drift hidden by a self-computed hash. Deliver a new X160 fail-closed wrapper without modifying X157 or any existing test.

## Why this is worth doing

X157 correctly closes the X153 semantic mutations it tested, but its public validator exposes the canonical reference as an optional caller argument and its evidence checker compares parsed JSON with ordinary Python equality. It also hashes whatever preregistration file is currently present without pinning the registered prediction. A caller can therefore disable canonical authentication, coerce booleans and numbers without changing equality, or replace the preregistration with semantically unrelated content and regenerate a self-consistent evidence bundle. These defects can admit invalid provenance into the SUBOFF error budget.

## Deduplication sources checked

- Theme claim ledger: no X160 claim and no audit of the X157 strict gate was found.
- Shared hypothesis ledger: X157 audits X153; no registered hypothesis covers X157 validator or evidence-check fail-open behavior.
- Shared findings and ledger: inspected X153-X159 and the latest boundary, GEMM, and archive-stationarity entries.
- Repository history: inspected the latest 30 commits; X157 is merged at `9bc1e908241c74c92b37922878724eec919afad9`, and no later merged commit audits it.
- Open pull requests: the unauthenticated GitHub API returned one open governance PR (#4297) indexing X150/X152 evidence; it does not implement or audit the X157 strict gate.
- Lane availability: X160 is unused in claims, hypotheses, ledger, findings, filenames, and commit history.

## Acceptance

1. Pin X157 commit `9bc1e908241c74c92b37922878724eec919afad9` and hash its code, tests, preregistration, and evidence artifacts.
2. Before the recorded mutation campaign, freeze 15 invalid mutations and 9 legal case controls in `X160_prereg.json`.
3. Reproduce X157 false accepts for all 15 invalid mutations: 5 caller-injected canonical-reference bypasses, 5 evidence type coercions, and 5 preregistration semantic drifts.
4. Deliver an X160 strict gate that rejects 15/15 invalid mutations, accepts the original X157 evidence, and accepts 9/9 legal case controls.
5. Add at least 40 passing tests, a deterministic one-command evidence check, and strict site scans returning `[]`.

## Budget

Local static arithmetic and tests only: 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours. Wall-clock target is under 1 hour.

## Workspace-boundary note

The controlling worker contract permits modifications only inside the worktree. External claim-ledger and shared-blackboard append operations are therefore not performed by this worker; the equivalent claim and blind preregistration are versioned here as `X160_claim.md` and `X160_prereg.json`.
