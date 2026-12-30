# DONE — implementation complete, pending independent verification — D3Q27 wheel smoke 6/6 per mode, 208 tests passed

## 选定的具体任务

`{"task_key":"theme-siteadapt-1230-2114-83","theme":"SITE_ADAPT","topic":"T13-residual-d3q27-single-step","title":"T13 残余：为轮子冒烟套件新增 D3Q27 生产 BGK 单步与独立 NumPy 参考，覆盖 collide_bgk27+stream27_roll 并在无 LAPACK 注入下复跑","accept":"新增一键套件共 6 项检查（原 4 项+D3Q19+D3Q27）正常与无 LAPACK 均 6/6 PASS；D3Q27 对独立参考最大绝对差、gather/roll 一致差、质量相对漂移均≤1e-12；正常/无 LAPACK 输出相对差≤1e-12；新增 pytest≥20 passed；--check 对 canonical rc=0、对预声明变异 rc=1；0 远端作业；全部新增文件 site_gate=[]","repo":"TensorLBM","mission":"m37079","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 生产快速路径候选轮子的 D3Q27 单步可移植性——移动“无 LAPACK 轮子生产单步失败率/数值一致率”指标，防止 D3Q27 碰撞或流释路径在候选轮子上未被执行就进入 C_T 计算证据链","ts":"2026-12-30T21:17:26.630122+00:00"}`

## ① 案例介绍

本单是候选 torch 轮子的软件兼容性门，不是船舶阻力物理算例。现有套件覆盖 import、安全线性代数、FP64 GEMM、D2Q9 单步和 D3Q19 生产单步；另有 D3Q27 cumulant 无 LAPACK 碰撞冒烟，但没有把 D3Q27 的 `collide_bgk27 + stream27_roll` 作为轮子候选资格的生产单步门。SUBOFF 存在 D3Q27 生产链，因此该缺口可能让只在 cumulant 碰撞上通过的候选轮子进入 BGK/流释路径。

D3Q27 算例参数：27 方向，网格 `[6, 5, 4]`（z,y,x），FP64，`tau=0.8`，周期边界，单步；初始场由确定性密度/速度场加 `1e-4` 正弦非平衡扰动构造。控制与无 LAPACK 模式使用同一输入，输入 SHA-256 为 `ee2664f62c2884fc7f86be6f8b2107664bd62acc35153d83ecc82667bbfe8671`。

## ② 方法

1. 两个独立新进程分别运行控制模式和无 LAPACK 模式；无 LAPACK 模式在导入 TensorLBM 前替换公共 torch/numpy LAPACK 入口并逐一探针。
2. 每个进程执行 6 项有序检查：原 4 项、D3Q19 生产单步、D3Q27 生产单步。
3. D3Q27 生产路径调用 `collide_bgk27` 与 `stream27_roll`，并用预分配缓冲的 `collide_bgk27_inplace + stream27_inplace` 做第二生产路径对照。
4. 独立 NumPy 参考使用另一份 D3Q27 速度/权重表，重新计算宏观量、BGK 碰撞和周期 pull streaming，不调用生产参考函数。
5. 预声明门槛为 `1e-12`；任何异常、非有限值、跳过、哈希不一致、来源漂移或重放不一致均 fail-closed。
6. 来源清单绑定全部 `src/tensorlbm/**/*.py` 与所用工具，共 1594 个文件；`--check` 重放两个新进程并比较去除耗时字段后的完整语义报告。

## ③ 计算结果

环境记录：Python 3.11.6，torch 2.7.1，numpy 2.4.6，TensorLBM 0.3.0，线程数 1。

| 指标 | 控制模式 | 无 LAPACK 模式 | 门槛 |
|---|---:|---:|---:|
| 独立 NumPy 参考最大绝对差 | 2.2204460492503131e-16 | 2.2204460492503131e-16 | ≤ 1e-12 |
| roll/in-place 生产路径最大绝对差 | 0 | 0 | ≤ 1e-12 |
| 全局质量相对漂移 | 1.171655381711829e-16 | 1.171655381711829e-16 | ≤ 1e-12 |
| 全局动量相对漂移 | 3.5550146354154626e-16 | 3.5550146354154626e-16 | ≤ 1e-12 |
| 碰撞质量相对漂移 | 2.3433107634236581e-16 | 2.3433107634236581e-16 | ≤ 1e-12 |
| 宏观量最大绝对差 | 4.4408920985006262e-16 | 4.4408920985006262e-16 | ≤ 1e-12 |
| 平衡分布最大绝对差 | 1.6653345369377348e-16 | 1.6653345369377348e-16 | ≤ 1e-12 |

控制/无 LAPACK D3Q27 输出相对 L2 差：`0`；输入哈希一致=`True`；输出哈希一致=`True`；D3Q19 输出哈希一致=`True`。D3Q27 输出 SHA-256 为 `b79ab3a1783920e2906937c9f27e274307af98e40404dafb8e9e76b774e4a330`。

无 LAPACK 运行时计数：D3Q19 阶段 `torch.linalg.matrix_rank=1`、`torch.linalg.inv=4`、`numpy.linalg.inv=4`；D3Q27 阶段仅 `torch.linalg.svdvals=1`，随后走纯 torch 回退。

测试证据：新增 `43 passed / 0 failed / 0 skipped`；相关回归 `165 passed / 0 failed / 0 skipped`；合计 `208 passed`。`--check` 退出码 `0`，`ok=True`，mismatches=0。

## ④ 结果图

本单没有物理场量、收敛曲线或性能分布；生成云图会误导为物理验证。因此不提供图，改用完整原始 JSON（含 3,240 个 D3Q27 输出值）、输入/输出 SHA-256、独立参考复算测试和双模式对照表作为证据。

## ⑤ 注意点

- 无 LAPACK 模式是故障注入，不等于安装并运行了另一个真实 torch 轮子。
- D3Q27 生产模块没有 gather 流释后端；本题对照的是 `stream27_roll` 与 `stream27_inplace`，不声称 D3Q27 gather 一致性。
- 单步微小算例只证明软件路径可执行且数值一致，不证明长期稳定性、吞吐或 SUBOFF 工程精度。
- 开发自审发现并修正了全局动量应先对空间轴求和的问题；最终结果由原始 JSON 和独立复算测试绑定。
- 涉及船舶工程的结果仍需专业审查与签审；本单不替代工程验收。

## ⑥ 误差判定

参考资格：独立 NumPy 实现的同一 BGK/周期流释算法，不是实验数据，也不是独立物理模型。软件一致性门槛为 `1e-12`，所有记录误差均满足；控制与无 LAPACK 输出相对 L2 差为 `0`。

是否 <3%：**是**（软件一致性口径；最大参考差 `2.2204460492503131e-16`）。是否达到 SUBOFF 工程精度：**未评估**，因为没有物理基准、网格收敛或独立工程验收。结论仅为“实现完成，待独立复核”。

## 实际命令与退出码

完整命令见 `theme-siteadapt-1230-2114-83_commands.txt`。关键命令：

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py
# exit 0; 43 passed

PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme_siteadapt_1229_1625_80_wheel_smoke.py tests/test_theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py tests/test_theme_siteadapt_1229_2214_54_no_lapack_smoke.py tests/test_theme_siteadapt_1229_2256_86_cumulant_no_lapack.py tests/test_d3q27.py tests/test_theme_siteadapt_1229_1533_39_linalg_safe.py
# exit 0; 165 passed

PYTHONPATH=$PWD/src python3 tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py --check docs/theme-siteadapt-1230-2114-83/theme-siteadapt-1230-2114-83_evidence.json
# exit 0; ok=True
```

## 去重说明

检查了 CLAIMS 最近 60 条并全文检索 `D3Q27`/`wheel`；已有 D3Q27 cumulant 无 LAPACK、轮子隔离/清单/重放证据门和 D3Q19 单步扩展，但没有 D3Q27 BGK 生产单步集成进轮子冒烟套件。检查仓内近 30 条提交与未合并 PR，当前唯一未合并 PR 为无关的 BGK moment rounding。本单增量是 D3Q27 BGK 单步、双生产路径对照、正常/无 LAPACK 双进程复跑和累积严格证据门。

## 资源消耗

墙钟约 4 分钟（工具记录主套件 21.206 s；新增测试 43 项、相关回归 165 项）；工具调用约 45 次；远端作业 0，GPU 0。容器内仅微型冒烟和 focused pytest。

## 未完成项与完成度

- 已实测：容器内控制/无 LAPACK 6/6 检查、43 项新增测试、165 项相关回归、canonical `--check` 重放。
- 未做：真实候选轮子安装/执行、GPU、分布式、多节点、长期稳定性、全仓测试、SUBOFF 物理算例。
- 阻塞：无资源阻塞；独立异模型复核与工程验收未执行。

**待独立复核。**
