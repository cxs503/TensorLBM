DONE — implementation complete, pending independent verification — no-LAPACK GEMM: 3/3 lattices, 0 error

# 无 LAPACK conservative mixed-precision GEMM 运行时修复报告

## 0. 选定任务（CLAIMS 登记行逐字复制）

```json
{"task_key":"theme-siteadapt-1230-1055-23","theme":"SITE_ADAPT","topic":"T06-supplement (runtime no-LAPACK hole in mixed-conservative GEMM cache)","title":"修复 mixed-conservative GEMM 运行时缓存直调 torch.linalg.inv 的无 LAPACK 缺陷：改走 inverse_f64，并补 D2Q9/D3Q19/D3Q27 等价性与守恒门","accept":"修复前 3/3 晶格在同时禁用 torch/numpy inv 时抛 RuntimeError；修复后 3/3 有限输出，守恒矩阵对 LAPACK 参考相对 Frobenius 误差<=1e-12、碰撞输出最大绝对差<=1e-6、100 步质量/动量漂移<=5e-7；新增 pytest>=12 通过；一键证据 --check 可复跑；全部新增/修改文件 site_gate=[]","repo":"TensorLBM","mission":"m36703","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差——消除 mixed-conservative GEMM 在无 LAPACK 轮子上的运行时失败，保证质量/动量恢复矩阵可复算且不把错误逆送入碰撞与力证据链","ts":"2026-12-30T10:59:28.944796+00:00"}
```

## 1. 案例介绍

`collide_bgk_gemm_mixed_conservative` 在 FP32 状态上使用低精度平衡态 GEMM，并通过质量/动量投影恢复守恒。其投影矩阵由 `_conservation_matrices` 懒缓存构造；缓存首次运行时直接调用 `torch.linalg.inv`，因此模块导入和无 LAPACK 的 MRT/矩矩阵测试均不能覆盖这条运行时路径。本单服务 `infra-for:suboff`，目标是消除该路径在无 LAPACK 轮子上的确定性失败，避免错误或缺失的守恒恢复矩阵进入碰撞与力证据链。

算例覆盖 D2Q9、D3Q19、D3Q27；状态为 FP32，低精度 GEMM 为 BF16，守恒矩阵在 FP64 构造。每个晶格使用固定种子 `1729`、`4^d` 个格点、`tau=0.8`，守恒轨迹为 100 步。本单是数值兼容性实验，不是 SUBOFF 物理阻力算例。

## 2. 方法、对照与预声明阈值

- 控制组：LAPACK 可用时构造的守恒矩阵与碰撞输出。
- 实验组：清空懒缓存后同时令 `torch.linalg.inv` 与 `numpy.linalg.inv` 抛错，强制 `inverse_f64` 使用纯 torch 回退。
- 预声明阈值：守恒矩阵相对 Frobenius 误差 `<= 1e-12`；碰撞输出最大绝对差 `<= 1e-06`；单步与末态缩放质量/动量漂移 `<= 5e-07`。
- 停止规则：三类晶格全部满足上述阈值且输入不变、输出有限才计数通过；不调整阈值。
- 源码绑定：`gemm_collision.py` SHA-256 `c0e0edd7d10d1fa6bb3a67fc76b4b515ca95a6e0dd9dc906635eaf173cb14be1`。

修复仅将懒缓存中的直接逆调用替换为已验证的 `inverse_f64`，保留原矩阵公式、缓存键和返回 dtype/device 语义。

## 3. 计算结果

修复前，同一故障注入下旧实现 3/3 个晶格均抛 `RuntimeError`（`docs/theme_siteadapt_1230_1055_23_before.json`）。修复后结果如下，数字由 `docs/theme_siteadapt_1230_1055_23_evidence.json` 程序化注入：

| 晶格 | Q | 矩阵相对 Frobenius 误差 | 碰撞输出最大绝对差 | 碰撞输出相对误差 | 单步最大缩放漂移 | 末态缩放漂移 | 有限 | 输入不变 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| D2Q9 | 9 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.174e-07 | 1.174e-07 | True | True |
| D3Q19 | 19 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 3.523e-07 | 3.523e-07 | True | True |
| D3Q27 | 27 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 4.702e-07 | 3.526e-07 | True | True |

汇总：3/3 通过；最大矩阵相对误差 `0.000e+00`，最大碰撞输出绝对差 `0.000e+00`，最大单步漂移 `4.702e-07`，最大末态漂移 `3.526e-07`。

## 4. 结果图说明

本单为后端线性代数运行时兼容性实验，不产生物理场、解析色散曲线或实验对标曲线；增加云图会引入与判据无关的视觉信息。因此不嵌图，以上逐晶格数值表即为结果图替代物。该缺失不影响本单数值兼容性判据，但不构成任何物理场可视化能力。

## 5. 测试证据与复跑

```bash
PYTHONPATH=$PWD/src pytest -q tests/test_theme_siteadapt_1230_1055_23_no_lapack_conservative.py tests/test_conservative_mixed_gemm.py tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py tests/test_theme_siteadapt_1230_1003_05_inverse_scale.py tests/test_theme_siteadapt_1230_0619_84_no_lapack_remaining.py
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1055_23_no_lapack_conservative.py --out docs/theme_siteadapt_1230_1055_23_evidence.json
PYTHONPATH=$PWD/src python3 tools/theme_siteadapt_1230_1055_23_no_lapack_conservative.py --check docs/theme_siteadapt_1230_1055_23_evidence.json
```

pytest：53 passed，0 failed，0 errors，0 skipped，退出码 0，耗时 25.817 s。新增 13 项测试分别断言矩阵误差、输出误差、输入不变、有限性、100 步守恒、回退辅助函数确实被调用、源码无直接 LAPACK 逆调用以及非法晶格 fail-closed；不是仅执行代码。证据脚本 `--check` 退出码 0，复算结果与存档逐字段一致。

## 6. 误差判定、局限与独立性

- 参考资格：控制组是同一实现开启 LAPACK 的数值结果，不是实验数据、解析物理解或独立求解器。
- 是否 `<3%`：是。最大数值对照误差为矩阵相对误差 `0.000e+00%`、碰撞输出相对误差 `0.000e+00`，末态守恒漂移 `3.526e-05%`；均低于 3%。此回答只适用于数值兼容性，不适用于 SUBOFF 工程精度。
- 未覆盖：真实无 LAPACK wheel 的完整安装包、远端多节点作业、非 CPU device、物理阻力精度与独立工程验收；均为 `not_run`，不得记为通过。
- 自审局限：执行者与测试作者相同，未进行异模型独立复核；故障注入是受控运行时探针，不等同于真实 wheel 认证。
- 安全声明：本结果不替代船舶工程领域的专业审查与签审。

## 7. 去重、资源与未完成项

- 去重：检查 `CLAIMS.jsonl` 全表与最近 60 条、仓内近 30 条提交、GitHub open PR 前 30 条。m36425 仅覆盖核心模块导入；m36685/m36694 针对 `linalg_safe` 极端尺度逆。本单增量是 mixed-conservative GEMM 懒缓存的运行时无 LAPACK 依赖，未发现重复登记或未合并 PR。
- 资源：容器 CPU 微型冒烟；无远端作业、无 GPU；登记至报告生成墙钟约 279 s；工具调用约 40 次。未申请节点机时。
- 未完成项：真实 wheel 认证、远端生产链复跑、异模型独立工程复核。
- 完成度：容器内数值兼容性 `已实测`；真实 wheel/远端/物理工程验收 `未做`；资源 `阻塞` 无。
- 处置：实现完成，待独立复核；执行者不自行宣布工程可用。
