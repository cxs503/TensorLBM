# Mixed-VJP second-order AD repair

## 1. Case and contract

This is a synthetic automatic-differentiation correctness task, not a physical flow simulation. The production path keeps an FP64 forward for a constant-left matrix product and uses an FP32 state VJP. Before the repair, `once_differentiable` silently truncated the graph: direct-matrix double backward returned `None`, while a two-step D3Q19 chain could return a materially wrong HVP.

| case | shape / grid | setting |
|---|---|---|
| direct short | 5x4 @ 4x6 | FP64 forward, FP32 VJP |
| direct tall | 6x7 @ 7x5 | FP64 forward, FP32 VJP |
| D3Q19 split | 19x4x4x4, 2 steps | tau=0.8, periodic, split |
| D3Q19 packed | 19x4x4x4, 2 steps | tau=0.8, periodic, packed |
| BF16 guard | 5x4 @ 4x6 | first-order allowed; double backward must raise |

## 2. Method

- Reproduced the defect against the parent-revision implementation and archived the raw JSON.
- Removed `once_differentiable` from the local mixed VJP so FP32 cast/matrix-product operations preserve the double-backward graph.
- Added an explicit BF16 double-backward rejection; BF16 remains first-order only.
- Added an exact FP32-promotion fallback when a build exposes `out_dtype` but raises `NotImplementedError`.
- Computed HVPs by double backward and compared them with two independent FP64 references: an HVP and a central difference of FP64 first-order gradients (step 1e-5).
- Predeclared gates: both relative L2 errors <=1e-6. FP32-gradient finite differences are retained only as a quantization-noise diagnostic.

## 3. Results

Baseline: 0/5 passed. After repair: 5/5 passed.

| case | HVP vs FP64 FD | HVP vs FP64 HVP | first-order FP32 vs FP64 | verdict |
|---|---:|---:|---:|---|
| direct_short_k4 | 9.095780614e-08 | 9.096657189e-08 | 3.762052318e-08 | PASS |
| direct_tall_k7 | 5.452412369e-08 | 5.450050176e-08 | 4.201842333e-08 | PASS |
| d3q19_split | 3.496373056e-07 | 3.496317516e-07 | 1.587038214e-07 | PASS |
| d3q19_packed | 3.525459786e-07 | 3.525456814e-07 | 1.623458942e-07 | PASS |

BF16 guard: `RuntimeError: BF16 mixed VJP does not support double backward`.

Test evidence:

- New regression file: 24 passed, 0 failed, 0 skipped.
- Related mixed/VJP tests: 18 passed.
- Small-k dispatch tests: 17 passed.
- Differentiable-step equivalence: 4 passed.
- SUBOFF FP32-gradient groups: 14 passed.
- Remote post-fix core suite: 61 passed, 0 failed, 2 skipped (rc=0).
- Remote pre-fix run: 57 passed, 2 failed, 2 skipped (rc=1); the two failures motivated the BF16 fallback.

## 4. Figure

No physical field cloud is produced because this task validates a synthetic AD operator and contains no flow field, geometry, or experimental observable. The platform report includes an error-comparison chart for the four numerical HVP cases; repository evidence is restricted to JSON/text/Markdown.

## 5. Notes and limitations

- Differencing rounded FP32 gradients has O(eps32/h) noise; it is not used as the acceptance reference. Double backward differentiates the smooth cast surrogate, while FP64 FD and FP64 HVP provide independent references.
- BF16 double backward is deliberately unsupported and fails explicitly. No GPU BF16 kernel was executed in this task.
- The external shared VJP backend was not modified; its double-backward contract remains external.
- The D3Q19 cases are two-step synthetic consistency checks, not a SUBOFF accuracy claim.
- A combined local run hit the 120 s command limit after 19 passing tests; the affected file was rerun in six selected groups and all 14 tests passed. The timeout is recorded and not counted as a pass.

## 6. Error judgment

- Maximum HVP relative L2 versus FP64 central difference: 3.525459786e-07 (0.000035255%).
- Maximum HVP relative L2 versus FP64 HVP: 3.525456814e-07 (0.000035255%).
- Maximum first-order FP32-versus-FP64 relative L2: 1.623458942e-07 (0.000016235%).
- Explicit answer to the <3% criterion: yes for these numerical AD references; all are below 3% by more than six orders of magnitude. No physical-versus-experiment <3% claim is made because no physical baseline is in scope.
- Independent review: pending.

## Claim record

```json
{
  "task_key": "theme-adapp-1229-2224-65",
  "theme": "AD_APP",
  "topic": "T10-supplement (mixed VJP double-backward fail-closed)",
  "title": "修复 mixed_mm 的 FP32 VJP 双阶 AD 静默截断：复现 HVP 返回 None，移除 FP32 路径 once_differentiable 并让 BF16 双阶显式拒绝，验证直接 GEMM 与可微 LBM 步的 HVP",
  "accept": "修复前确定性复现 FP32 mixed_mm 双阶 HVP 返回 None；修复后直接矩阵与 2 步 D3Q19 GEMM 链的 HVP 对一阶梯度中心差分相对 L2≤1e-6、对 FP64 参考≤1e-6，一阶梯度与修复前位级一致；BF16 内部路径双阶 100% 抛 RuntimeError；新增 pytest≥12 通过且全部新增/修改文件 site_gate=[]",
  "repo": "TensorLBM",
  "ts": "2026-12-29T22:27:59.002647+00:00"
}
```

## Commands and exit codes

| command | rc | result |
|---|---:|---|
| `PYTHONPATH=src python3 tools/theme-adapp-1229-2224-65_mixed_vjp_second_order.py --output .../theme-adapp-1229-2224-65_after.json --md .../theme-adapp-1229-2224-65_after.md` | 0 | 5/5 |
| `PYTHONPATH=src python3 tools/theme-adapp-1229-2224-65_mixed_vjp_second_order.py --verify .../theme-adapp-1229-2224-65_after.json` | 0 | 5/5 |
| `PYTHONPATH=src python3 -m pytest tests/test_theme_adapp_1229_2224_65_mixed_vjp_second_order.py -q` | 0 | 24 passed |
| related mixed/VJP pytest group | 0 | 18 passed |
| small-k dispatch pytest | 0 | 17 passed |
| differentiable-step pytest | 0 | 4 passed |
| six SUBOFF FP32-gradient pytest groups | 0 | 14 passed |
| remote post-fix core suite | 0 | 61 passed, 2 skipped |

## Resource account

- Local wall clock: approximately 20 minutes; approximately 130 tool calls.
- Remote compute: two 8-core runs, approximately 1.4 min and 1.5 min reported age; both rc recorded above. Total occupied wall time was under 0.1 node-hour; no GPU work.
- The first remote run failed on the pre-existing BF16 `out_dtype` fallback; the second passed after the localized fix.
