# BGK 可微 GEMM 步二阶 AD 交叉验证报告

## 1. 案例介绍

本单验证 SUBOFF 几何优化链所依赖的默认 BGK 可微 GEMM 步的二阶导数正确性。二阶优化、Hessian 诊断和曲率感知步长都会使用 HVP；若手写伴随的 double-backward 存在缺陷，错误曲率会进入几何优化决策。

算例为小型合成流场，不声称代表真实 SUBOFF 阻力精度。三个 scope 覆盖周期碰撞-流线、软球几何带、以及自由滑移壁面/平衡入口/复制出口边界。

| 参数 | 值 |
|---|---:|
| 网格 (nz, ny, nx) | 6 × 8 × 10 |
| 每 scope 步数 | 2 |
| 精度 | float64 |
| 随机种子 | 46 |
| probe 混合系数 | 0.17 |
| FD 基础步长 | 0.0001 |
| 周期 scope 参数 | tau = 0.85 |
| 软几何 scope 参数 | 球半径 = 1.2，epsilon = 0.6 |
| 边界 scope 参数 | 入口 ux = 0.03 |

## 2. 方法

1. 以 eager `differentiable_step` 为独立参考路径，GEMM 路径测试 `split` 与 `packed` 两种形式。
2. 每步同时取 `f_new` 与 pre-bounce probe，并以 `f_new + 0.17 * probe` 进入下一步，确保手写伴随的 `g_new` 与 `g_probe` 两条反向路径都被激活。
3. 对标量损失计算一阶梯度与 HVP：`g = dL/dtheta`，`Hv = dg/dtheta`。
4. 以 eager 梯度在 `theta ± h` 与 `theta ± h/2` 的中心差分做 Richardson 外推，作为 HVP 的有限差分独立对照。
5. 附加全带权重用例：`w = sigmoid(theta)` 铺满网格，使 `band.full=True`，专门覆盖自定义伴随的 `w_full` 分支。

预注册阈值：

| 指标 | 阈值 |
|---|---:|
| forward_relative_error | 1e-10 |
| gradient_relative_error | 1e-10 |
| hvp_eager_relative_error | 1e-10 |
| hvp_fd_relative_error | 1e-06 |
| form_hvp_relative_error | 1e-12 |

## 3. 计算结果

下表由 `results.json` 程序化生成，未手抄数值。

| Scope | 形式 | 前向相对差 | 一阶梯度相对差 | HVP/eager 相对差 | HVP/FD 相对差 | split/packed HVP 相对差 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| periodic | split | 0.000e+00 | 1.733e-12 | 4.726e-13 | 2.224e-11 | 4.122e-13 | meets gate |
| periodic | packed | 1.117e-16 | 3.485e-12 | 8.849e-13 | 2.265e-11 | 4.122e-13 | meets gate |
| soft-band | split | 1.118e-16 | 2.237e-14 | 2.773e-14 | 1.413e-10 | 4.766e-15 | meets gate |
| soft-band | packed | 1.118e-16 | 2.552e-14 | 3.250e-14 | 1.413e-10 | 4.766e-15 | meets gate |
| boundaries | split | 2.266e-16 | 0.000e+00 | 0.000e+00 | 7.389e-13 | 0.000e+00 | meets gate |
| boundaries | packed | 2.266e-16 | 0.000e+00 | 0.000e+00 | 7.389e-13 | 0.000e+00 | meets gate |
| periodic | split | 2.234e-16 | 2.224e-11 | 7.673e-11 | 1.220e-09 | 0.000e+00 | meets gate |
| periodic | packed | 2.234e-16 | 9.002e-12 | 7.673e-11 | 1.220e-09 | 0.000e+00 | meets gate |
| soft-band | split | 0.000e+00 | 1.698e-14 | 2.301e-14 | 3.793e-11 | 1.950e-16 | meets gate |
| soft-band | packed | 2.235e-16 | 1.772e-14 | 2.321e-14 | 3.794e-11 | 1.950e-16 | meets gate |
| boundaries | split | 1.134e-16 | 0.000e+00 | 0.000e+00 | 7.389e-13 | 0.000e+00 | meets gate |
| boundaries | packed | 1.134e-16 | 0.000e+00 | 0.000e+00 | 7.389e-13 | 0.000e+00 | meets gate |

主组合：6/6 达到预注册阈值；最大 HVP/eager 相对差 8.849e-13，最大 HVP/FD 相对差 1.413e-10。

全带权重补充用例：

| 形式 | band.full | HVP | FD Richardson | 相对差 | 判定 |
|---|---:|---:|---:|---:|---|
| split | True | -3.512398491354e-01 | -3.512398491767e-01 | 1.178e-10 | meets gate |
| packed | True | -3.512398491354e-01 | -3.512398491767e-01 | 1.178e-10 | meets gate |
| split | True | -3.181904440207e-01 | -3.181904440276e-01 | 2.148e-11 | meets gate |
| packed | True | -3.181904440207e-01 | -3.181904440276e-01 | 2.148e-11 | meets gate |

## 4. 结果图说明

本单是导数契约验证，不是流场物理解算，因此不生成速度/压力云图；云图无法证明 HVP 正确。结果图职责由上面的 eager、GEMM、FD 三方对照表承担。平台进展报告另附 HVP 对照柱状图，仅用于可视化相对误差，不作为额外证据。

## 5. 注意点与局限

- 只覆盖 FP64、2 步、小网格和三类指定 scope；不能外推为所有网格、所有边界组合或长期 rollout 的二阶正确性证明。
- 软几何 scope 的 FD 对照对半径参数成立；全带权重用例没有 eager 的任意权重接口，采用 split AD 梯度做 FD，并以 packed/split HVP 一致性补充交叉检查。
- 未测试混合精度反向、checkpoint rollout、分布式分片或 GPU 路径。
- 本轮未复现源码缺陷，因此没有修改求解器；新增的是可复跑验证 harness、回归测试和原始 JSON 证据。
- 本单不宣称 SUBOFF 工程可用，也不替代涉及船舶安全的专业审查与签审。

## 6. 误差判定与结论口径

- HVP 对 eager：最大相对差 8.849e-13 ≤ 1e-10。
- HVP 对 FD Richardson：最大相对差 1.413e-10 ≤ 1e-6。
- 前向与一阶梯度也分别满足 1e-10 阈值；split/packed HVP 最大相对差为 0（主用例）或约 6.32e-16（全带补充用例）。
- 实验基准：无。本单不以 C_T 对实验偏差作为验收量，故无法回答“C_T 是否 <3%”；可回答的是所测 AD 二阶导数契约误差均远小于预注册阈值。
- 结论：实现与容器内测试完成，待独立复核；不得自证工程可用。

## 7. 复现命令

```bash
PYTHONPATH=src python3 examples/theme_adapp_1230_1529_46_bgk_gemm_second_order.py --output docs/theme-adapp-1230-1529-46/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_1529_46_bgk_gemm_second_order.py tests/test_gemm_step.py
```

实测：第一条退出码 0；第二条 `50 passed, 1 warning`，退出码 0。

## 8. 证据身份

- harness SHA-256：`10a1737db76495b83c2975846d8733d8f45b9243830f9f6a891585f9e8d8b466`
- autograd_path.py SHA-256：`fb7bf82c2306c61d5add6f59b6c75dca303f491b7476a898f53f4995bdeecafb`
- gemm_step.py SHA-256：`fd8763830f4988ac32977605051014fd5ecd482b39ff3e084ae8e8c5ae683af6`
- soft_geometry.py SHA-256：`857735695a3d8ed59d9f5696fb3409b9bec0ccb81fcce9aeef8ceea6a7bcfefe`
