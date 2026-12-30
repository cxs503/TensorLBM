# theme-adapp-1230-2130-94 — public SUBOFF AD epsilon contract

## Headline

DONE — implementation complete, pending independent verification — AD epsilon gate rejects 32/32 invalid entries

## Selected task

加固 SUBOFF AD 公共几何/权重入口 epsilon 合同：复现 SuboffAdGeometry 与 suboff_fluid_weight 对零/负/非有限/非标量 epsilon 的静默接受，改为 SDF 计算前 fail-closed 并保持合法浮点/张量 epsilon 前向与梯度不变

Acceptance: 预声明 16 类非法 epsilon；修复前 SuboffAdGeometry 构造 16/16 接受且 suboff_fluid_weight 对数值非法至少 8/16 接受；修复后两入口均 16/16 在 SDF 调用前以 ValueError 拒绝且 0 崩溃；3 个合法浮点与 2 个合法张量控件前向逐位不变；张量 epsilon 的 AD 对中心差分相对误差≤1e-6；新增 pytest≥20 passed；一键 --check rc=0；全部新增/修改文件 site_gate=[]；0 远端作业

Scenario: `infra-for:suboff`  
Serves: pending-card: SUBOFF 主锚 C_T 相对实验偏差——移动 AD 几何/壁面参数优化链中公共 soft-geometry 入口的非法 epsilon 拒绝率与合法梯度可信度，防止零/负/非有限温度产生 NaN 或反转权重进入阻力梯度证据

## 1. Case introduction

`SuboffAdConfig` validates the soft-geometry temperature `epsilon`, but the public
`SuboffAdGeometry` constructor and `suboff_fluid_weight` function can be called
directly and previously bypassed that contract.  The controlled case uses the
SUBOFF bare-hull SDF on the `L=4` grid (`24 x 8 x 8` cells) with FP64 weights.
Zero, negative, non-finite, boolean, complex, string, `None`, and malformed tensor
temperatures are probed because they can create NaN weights, invert the intended
fluid/solid ordering, or leak backend exceptions into an AD geometry-gradient run.

## 2. Method

The probe declares 16 invalid epsilon cases before the repair.  It observes both
public entrypoints separately, records the pre-repair source hash, and archives
full valid-control weight tensors for three FP64 floats, one FP64 tensor, and one
split FP32/FP64 tensor case.  After the repair, the same probe requires:

- every invalid case to raise `ValueError` at the public boundary;
- valid controls to match the archived tensors bitwise and by SHA-256;
- tensor-epsilon AD gradients to match central differences with `h=1e-5`.

The implementation adds the existing detached-read scalar validator at the start
of both public entrypoints.  Valid tensor epsilon objects remain graph-connected.

## 3. Results

| entrypoint | invalid total | pre-repair accepted | post-repair accepted | post-repair ValueError |
|---|---:|---:|---:|---:|
| `SuboffAdGeometry` | 16 | 16 | 0 | 16 |
| `suboff_fluid_weight` | 16 | 13 | 0 | 16 |

Valid-control baseline comparison: bitwise equal `10/10`;
SHA-256 equal `10/10`.

| gradient entrypoint | AD | central difference | relative error | tolerance |
|---|---:|---:|---:|---:|
| geometry | -7.9746258845777165 | -7.974625883644392 | 1.170368e-10 | 1.0e-06 |
| function | -7.9746258845777165 | -7.974625883644392 | 1.170368e-10 | 1.0e-06 |

Machine-readable evidence:
`docs/theme_adapp_1230_2130_94/epsilon_contract_before.json`,
`docs/theme_adapp_1230_2130_94/epsilon_contract_after.json`.

## 4. Figure

No field cloud or physical comparison curve is included: this is a public-API
input-contract and gradient-preservation task, not a flow-field computation.  The
relevant comparisons are the invalid-acceptance table and the AD/FD table above.

## 5. Commands and test evidence

- `PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_2130_94_epsilon_contract_probe.py --out docs/theme_adapp_1230_2130_94/epsilon_contract_before.json --markdown-out docs/theme_adapp_1230_2130_94/epsilon_contract_before.md` — rc=0; recorded the pre-repair false accepts.
- `PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_2130_94_epsilon_contract_probe.py --out docs/theme_adapp_1230_2130_94/epsilon_contract_after.json --markdown-out docs/theme_adapp_1230_2130_94/epsilon_contract_after.md --baseline docs/theme_adapp_1230_2130_94/epsilon_contract_before.json --check` — rc=0.
- `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_2130_94_epsilon_contract.py --disable-warnings --maxfail=1` — 37 passed, 1 warning.
- `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_suboff_ad.py --disable-warnings --maxfail=1` — 8 passed, 1 warning.
- `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1229_2051_88_suboff_ad_config_contract.py --disable-warnings --maxfail=1` — 62 passed, 1 warning.
- `PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_suboff_shape_opt.py --disable-warnings --maxfail=1` — 7 passed, 1 warning.
- `python3 -m ruff check src/tensorlbm/suboff_ad.py tools/theme_adapp_1230_2130_94_epsilon_contract_probe.py tests/test_theme_adapp_1230_2130_94_epsilon_contract.py` — rc=0.
- `python3 -m py_compile src/tensorlbm/suboff_ad.py tools/theme_adapp_1230_2130_94_epsilon_contract_probe.py tests/test_theme_adapp_1230_2130_94_epsilon_contract.py` — rc=0.
- Site self-check: 8/8 changed or added files returned `[]`.

A combined regression invocation hit the 120 s command limit after 74 passing
dots; it is not counted as a completed run.  The three regression files were
then run separately and all completed successfully.

## 6. Notes and limitations

- The repair is intentionally limited to the two public SUBOFF AD entrypoints;
  it does not change the SDF, sigmoid, collision, or force formulas.
- The valid-control baseline was recorded from the pre-repair source and is
  bound by source SHA-256 in the JSON evidence.
- The gradient check is a small FP64 geometry-weight objective, not a SUBOFF
  drag-coefficient or engineering-accuracy validation.
- No remote compute or GPU job was used.
- A later attempt to capture pytest logs through shell redirection was blocked
  by the local compute policy; the successful direct pytest outputs above are
  the test evidence and the blocked log-capture attempt is not counted.

## 7. Error judgment

- Invalid epsilon acceptance changed from `16/16` to
  `0/16` for `SuboffAdGeometry`, and from
  `13/16` to `0/16` for
  `suboff_fluid_weight`.
- Maximum valid-control bitwise mismatch: `0/10`.
- Tensor-epsilon AD/FD relative error: `1.170368e-10`,
  below the predeclared `1e-6` tolerance and below 3%.
- A physical-error `<3%` statement is not applicable because this task has no
  experimental or analytical physical reference; it establishes input-contract
  rejection and numerical gradient preservation only.
- Engineering C_T accuracy and industrial usability are not evaluated here.
  Independent review remains pending.

## 8. Resource use

- Wall clock at report generation: approximately `8.6` minutes.
- Remote jobs: 0; remote node-hours: 0.
- Tool-call count: not instrumented; no numerical estimate is substituted.
