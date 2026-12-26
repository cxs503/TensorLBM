# BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED

方柱 Re=100 自由流涡街（Norberg 1993 校验）的**独立验证归档**。
本目录同时保留两轮独立重跑的证据，**当前权威判定见 `verdict.json`（mission 35475，Round 2）**。

## 轮次与文件

| 文件 | 轮次 / 作业 | 说明 |
|------|-------------|------|
| `case.json` | — | 案例规格：几何/无量纲参数、参考值与容差（物理参数两轮均未改动） |
| `run.py` | — | 求解器链 + 后处理（复用 TensorLBM 库原语）。R1 修掉 St 估计器 dt 单位缺陷并新增 `--device`；R2 新增 provenance（起止 UTC/主机/库版本/工件 sha256）、窗内 `cd_std` 与脱落周期数 |
| `verdict.json` | **R2 / cj16030** | **本轮判定（PASS）**，数字全部由 `make_verdict.py` 从工件注入 |
| `results_r2.json` / `series_r2.npz` | **R2 / cj16030**（节点 m22，48 线程，3311.6 s） | 本轮运行结果与 Cd/Cl 全时程 |
| `verdict_r1_m35460.json` | R1 / cj15997 | R1 判定留档（mission 35460） |
| `results.json` / `series.npz` | R1 / cj15997（节点 a100，48 线程，3243 s） | R1 独立重跑结果，**本轮仅作既往证据引用** |
| `case_sensitivity_D10.json` / `results_sensitivity_D10.json` / `series_sensitivity_D10.npz` | R1 / cj15998 | 分辨率敏感性（D=10），**既往证据** |
| `control_smoke_8x8.json` | R2 | 失败探测器阳性对照：故意误配的冒烟算例，必须被判 FAIL（实测 Cd=52.68，被拒） |
| `control_determinism.json` / `control_determinism.py` | R2 | 线程数确定性对照（缩减算例 16D×16D、1000 步）：线程 1 vs 4 只产生 float32 舍入级差异 |
| `make_verdict.py` / `make_figures.py` / `make_report_r2.py` | — | 零手抄的判定 / 图 / 报告生成器 |
| `audit.json` | m35449 | **历史记录**：更早一轮独立复核的 FAIL 结论（staging 权限 + 复用旧数据），保留作证据 |

## 复现

```bash
PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/run.py \
    --case benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json \
    --out runs/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED-r2 --threads 48
```

全算例 800×800 格点 × 60000 步：CPU 48 线程约 55 min（R2 实测 3311.6 s），须走集群队列；
`--device cuda` 可在 GPU 节点复跑（本轮未执行，见报告「生态摩擦」）。
判定/图/报告：

```bash
python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/make_verdict.py \
    --results benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/results_r2.json \
    --series  benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/series_r2.npz \
    --case    benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/case.json \
    --out     benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict.json \
    --mission-id 35475 --round 2 --job-id cj16030 --node m22 --threads 48
```

回归测试：`pytest tests/test_square_cyl_norberg_strouhal_dt.py tests/test_benchmark_verdict_provenance.py`
（St 估计器量纲 + 「判定必须有新鲜且摘要一致的工件」守卫）。

## 结果

| 轮次 | Cd（ref 1.48） | St（ref 0.147） | 判定 |
|------|----------------|-----------------|------|
| R1（cj15997） | 1.5093（+1.98%） | 0.1492（+1.50%） | PASS |
| **R2（cj16030）** | **1.5093（+1.98%）** | **0.1492（+1.50%）** | **PASS** |

两轮统计量一致到 4 位小数，但完整时程逐点不同（最大绝对差 Cd 1.8e-3、Cl 2.0e-3，非逐位一致）——
即独立重跑而非复用旧数据。St 按 2D 数值簇 0.147 计分（仓内 VERIFIED_TABLE 约定），非 3D 实验值 0.125。
