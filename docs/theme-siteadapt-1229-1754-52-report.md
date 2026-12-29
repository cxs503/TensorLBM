# DONE — Soft/hard auditor rejects 12/12 mutations, reproduces 3/3 legacy defects; 22 tests pass

## 1. 案例介绍

T11 软/硬 SUBOFF 几何对照使用同一个母体 SDF：软臂采用生产映射 `w=sigmoid(phi/epsilon)`（`|phi/epsilon|>30` 时饱和），硬臂采用 `w=1(phi>0)` 的二值映射。两者送入同一 D3Q19 生产快速路径，以尾窗平均力计算 `C_D`，再比较 `C_D_soft/C_D_hard`。本单不重复 L=60 物理测量，而是审计该对照的结果门：非有限统计、重复臂和超时是否可能造成假 PASS 或丢失 verdict。

几何与参数：L=60、epsilon=0.5、Re=1000、u_in=0.06；生产网格为 `126×126×360`。微型真实算例使用 L=20、5 步、warm=2、log_every=1、P=1、threads=1，仅验证证据链与诚实失败判定。

## 2. 方法

- 从 prior T11 harness 冻结旧门谓词，仅用于对抗回归；新验收路径从不调用旧门。
- 新增严格审计器：校验 schema、配置、几何、repeat/arm 唯一性、返回码、超时、严格布尔有限标志、有限数值、10% floor 尾窗、C_D 恒等式、比值区间与重复展宽。
- 开启 raw-evidence 模式时，重新读取 fx/stdout，复核 SHA-256、SRES 与全部尾窗统计，禁止“改了哈希仍改数”。
- 软图直接调用生产 `fluid_weight_slab`；硬图由同一母体 SDF 构造，记录阈值不一致格数。
- 对 12 个预声明单点篡改逐一判定；对旧逻辑复现 3 个高影响缺陷。

## 2.1 对抗审计范围、独立性与发现

审查范围：prior T11 harness 的配置、权重构造、力史分析、结果门、测试与预注册；独立重建执行路径；运行真实微型双算例；对旧门做三类反例复现；对新门做 12 类单点篡改。

独立性限制：本复核由同一模型执行，且与 prior 实现共享仓库上下文，不构成人类或异模型独立复核；未访问私有归档，未运行 L=60 全量物理对照。

| 严重度 | 发现 | 证据/复现 | 影响 |
|---|---|---|---|
| High | NaN 尾窗 CV 与 SRES/fx 差可绕过旧门 | `nan_tail_statistics_false_pass` | 非有限结果可假 PASS |
| High | 重复臂记录可掩盖失败臂 | `duplicate_arm_masks_failure` | 失败作业被正常记录覆盖 |
| High | 子进程超时直接逃逸，未落 verdict | `timeout_escapes_without_verdict` | 整单崩溃且无机器可判失败 |
| Medium | 旧测试未覆盖上述失败路径 | prior 测试仅正常/比例/微型路径 | 通过旧测试不能证明结果门 fail-closed |

未运行检查：L=60/8000 步物理比值、远端节点测量、候选轮子矩阵。Overstated claims：本单不宣称复现 1.94×，也不把旧 harness 标记为 approved。

## 3. 计算结果

| 检查 | 结果 | 证据 |
|---|---:|---|
| 旧缺陷复现 | 3/3 | `theme-siteadapt-1229-1754-52-legacy-defects.json` |
| 预声明篡改拒绝 | 12/12 | `theme-siteadapt-1229-1754-52-mutations.json` |
| 新测试 | 22 passed / 0 failed / 0 skipped | `theme-siteadapt-1229-1754-52-test-evidence.json` |
| 既有 fast-path 回归 | 6 passed | 同上 |
| L=60 几何门 | PASS | `theme-siteadapt-1229-1754-52-geometry.json` |

L=60 几何原始值：

| 量 | 值 |
|---|---:|
| grid | [126, 126, 360] |
| L/B | 8.57000008619949 |
| voxel block coefficient | 0.616741611898997 |
| soft fractional cells | 27909 |
| soft/hard threshold mismatch | 0 |
| soft vs production max abs diff | 0.0e+00 |

真实微型双算例（5 步瞬态，按设计应 FAIL）：

| arm | finite | rows | C_D | tail CV | SRES/fx rel diff | external wall_s |
|---|---:|---:|---:|---:|---:|---:|
| soft | True | 5 | 7.38250384141251 | 0.000e+00 | 7.223e-09 | 4.475268 |
| hard | True | 5 | -2.57482678708876 | 0.000e+00 | 1.221e-10 | 4.472964 |

微型 verdict 原始理由：

- voxel block coefficient outside the preregistered range
- repeat 1 hard C_D is not finite and positive
- no valid soft/hard C_D ratio

## 4. 结果图

本单是结果门/证据链审计，没有 dump 物理场，因此不生成场量云图；结果图为不适用。原始力史以 `.txt` 保留，所有摘要数字由 JSON 程序化注入，未手抄。

## 5. 注意点

- 旧门的 NaN 比较会走 False，导致 CV 与 SRES/fx 差检查被绕过；新门先要求有限数值。
- 旧门用字典推导覆盖重复臂，后出现的正常臂可掩盖先前的失败臂；新门要求恰好一软一硬。
- 旧 `subprocess.run(timeout=...)` 的 `TimeoutExpired` 会终止整单；新路径返回 `timed_out=true`、`returncode=124` 并落盘 FAIL。
- 微型硬臂在 5 步瞬态中 C_D 为负，且 L=20 的 voxel Cb 不在 L=60 预注册区间；这是预期诚实 FAIL，不是精度通过。
- 本单与 prior T11 物理对照是增量关系：不宣称复现 1.94×，也不把未运行的 L=60/8000 步标为 passed。

## 6. 误差判定与结论

- 旧缺陷检出：3/3，漏检 0。
- 预声明篡改拒绝：12/12，漏检 0。
- 测试：22 passed，0 failed，0 skipped。
- 是否 <3%：不适用。本单没有实验/文献物理参考值，微型瞬态也不用于精度判定；不把 100% 审计检出率误写成物理误差 <3%。
- 处置：旧 harness 应请求修改；新审计器在当前范围通过，待独立复核。

## 复跑

```bash
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1754-52-soft-hard-audit.py legacy --output docs/theme-siteadapt-1229-1754-52-legacy-defects.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1754-52-soft-hard-audit.py mutations --output docs/theme-siteadapt-1229-1754-52-mutations.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1754-52-soft-hard-audit.py geometry --L 60 --eps 0.5 --output docs/theme-siteadapt-1229-1754-52-geometry.json
PYTHONPATH=src python3 benchmarks/theme-siteadapt-1229-1754-52-soft-hard-audit.py run --out docs/theme-siteadapt-1229-1754-52-micro --L 20 --re 1000 --steps 5 --warm 2 --log-every 1 --P 1 --threads 1 --pin none --repeats 1 --timeout 120
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme-siteadapt-1229-1754-52-soft-hard-audit.py
```

## 资源与未完成项

- 容器测试墙钟：24.465 s；微型双臂 external wall 合计 8.948 s。
- 远端作业：0；未申请节点机时。
- 未完成：L=60、8000 步软/硬物理比值未运行；独立复核未执行。
