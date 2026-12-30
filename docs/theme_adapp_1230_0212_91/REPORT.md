# Differentiable GEMM precision-selector regression repair

## Reviewed identities

- Base commit: `bf298cff778b5afa46da0f1a498d8db201041f33`
- Post-fix `gemm_step.py` SHA-256: `fd8763830f4988ac32977605051014fd5ecd482b39ff3e084ae8e8c5ae683af6`
- Raw post-fix record: `results.json`

## 1. Case and contract

`differentiable_step_gemm` is the AD-facing D3Q19 step used by differentiable SUBOFF rollouts. The public `backward_precision` selector must fail closed when the requested mode is unknown, when mixed precision is requested for MRT/cumulant (only the FP64 backward is implemented), or when a mixed backward is requested for a non-FP64 state. Silent acceptance would let an optimizer believe a precision policy was active when the collision path ignored it.

The deterministic audit uses a periodic `(6, 6, 6)` D3Q19 field, two steps, `tau=0.85`, FP64 populations, and target `ux=0.04`. The physical setting is a software-contract regression in the SUBOFF gradient path; no continuum or experimental accuracy claim is made.

## 2. Method

1. Reproduced the regression on the current main: the existing precision audit rejected 0/6 invalid non-BGK requests (accepted 6/6) and exited 1; the existing pytest suite failed.
2. Restored the validation before collision-rate handling, force validation, kernel construction, and collision execution. Updated the public docstring to state the BGK-only mixed-VJP contract.
3. Added 14 invalid probes covering MRT/cumulant mixed and unknown modes, unknown BGK modes, FP32-state mixed requests, and force-path precedence. Sentinels record whether collision or force execution was reached.
4. Re-ran four legal precision paths and compared autograd directional derivatives with centered finite differences at `h=1e-06`; the predeclared relative-error gate is 1e-06.

## 3. Results

| metric | before | after | gate |
|---|---:|---:|---:|
| invalid non-BGK precision requests rejected | 0/6 | 14/14 (expanded probe set) | all |
| invalid requests reaching collision/force execution | not instrumented | 0/14 | 0 |
| legal precision paths passing AD/FD | 4/4 | 4/4 | all |
| maximum AD/FD relative error | 4.292850989015e-07 | 4.292850989015e-07 | <=1e-6 |

| legal case | AD directional derivative | FD directional derivative | relative error |
|---|---:|---:|---:|
| bgk-float64 | 5.154264070039e-06 | 5.154264032725e-06 | 7.240e-09 |
| bgk-float32 | 5.154261820076e-06 | 5.154264032725e-06 | 4.293e-07 |
| mrt-float64 | 5.340806220278e-06 | 5.340806227448e-06 | 1.342e-09 |
| cumulant-float64 | 5.489168619407e-06 | 5.489168588256e-06 | 5.675e-09 |

## 4. Figure

No field cloud map is applicable: this is an API-contract and discrete-gradient audit, not a flow-field convergence study. The completion report includes a count/error chart generated from `results.json`; the raw numerical evidence remains the JSON record.

## 5. Notes and limits

- The fix is validation-only; legal FP64 paths remain bitwise equal to the explicit selector in the new tests.
- BF16 backward execution is not run; the audit verifies that unsupported non-BGK BF16 requests are rejected before hardware-dependent work.
- The finite-difference reference is a directional derivative of the same discrete objective. It does not prove continuum sensitivity, boundary-condition correctness, or production stability.
- No remote compute or accelerator job was used.
- This is an author self-review. Independent verification remains pending.

## 6. Error judgment

The maximum checked AD/FD relative error is 4.292850989015e-07, therefore **<3%: yes** for the discrete gradient contract. There is no experimental or literature reference in this task, so no physical-error percentage is asserted and no engineering acceptance is claimed.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_0212_91_precision_regression.py \
  --output docs/theme_adapp_1230_0212_91/results.json \
  --markdown docs/theme_adapp_1230_0212_91/results.md
PYTHONPATH=src python3 tools/theme_adapp_1230_0212_91_precision_regression.py \
  --check docs/theme_adapp_1230_0212_91/results.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_adapp_1230_0212_91_precision_regression.py \
  tests/test_theme_adapp_1229_1846_94_precision_contract.py \
  tests/test_gemm_step.py tests/test_ad_mrt_cumulant_gemm_m35967.py \
  tests/test_mixed_ad.py tests/test_shared_vjp_collision.py \
  tests/test_theme_adapp_1229_2056_93_forced_step.py
```

## Checks and evidence

- New regression suite: 27 passed (`pytest_new.txt`, rc 0).
- Related suites: 62 passed (`pytest_related.txt`, rc 0).
- Forced-step suite: 54 passed (`pytest_force.txt`, rc 0).
- Combined run including forced-step coverage: 143 passed (`pytest_combined.txt`, rc 0).
- Existing precision suite included in the related run: 17 passed.
- Evidence verifier: `problems=[]`, `pass=true`.
- Ruff on new Python files: all checks passed.
- `git diff --check`: clean.
- Strict site-information scan: every changed file returned `[]` (`site_gate.json`).

## Checks not run

- Full repository test suite: not_run.
- Accelerator execution and BF16 backward: not_run.
- Performance, memory, distributed, boundary, soft-solid, and long-rollout validation: not_run; no such claim is made.

## Disposition

Implementation complete, pending independent verification. The author self-review found no blocking issue within the declared scope.

## Registered task row

```json
{
  "task_key": "theme-adapp-1230-0212-91",
  "theme": "AD_APP",
  "topic": "T12-supplement (backward_precision contract regression repair)",
  "title": "修复 differentiable_step_gemm 丢失 backward_precision 失活校验的回归：复现 MRT/cumulant 的 6 类非法精度请求被静默接受，恢复 fail-closed 合同并补 force 路径与校验顺序回归证据",
  "accept": "当前 main 复现 6/6 非法非 BGK 精度请求被接受且既有精度合同测试失败；修复后 6/6 在碰撞/力核前被 ValueError 拒绝，4/4 合法 BGK/MRT/cumulant 精度路径 AD-FD 相对误差<=1e-6，新增 pytest>=8 通过且相关既有精度合同 10/10 通过；一键 JSON 证据可复跑，全部新增/修改文件 site_gate=[]",
  "repo": "TensorLBM",
  "mission": "m36459",
  "scenario": "infra-for:suboff",
  "serves": "pending-card: SUBOFF 几何/壁面参数可微优化的梯度可信度；防止非 BGK 混合精度请求被静默忽略后把未实现的 VJP 当作已选精度进入阻力目标梯度与优化决策",
  "ts": "2026-12-30T02:16:20.508277+00:00"
}
```
