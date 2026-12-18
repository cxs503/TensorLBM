# LBM-SUBOFF-BENCH — SUBOFF 裸艇（S0 / AFF-1 构型 1）静水阻力基准

TensorLBM 对 DARPA SUBOFF **裸艇**（S0 = AFF-1 = 拖曳水池构型 1，Table 14 of
Liu & Huang 1998, CRDKNSWC/HD-1298-11 / ADA359226）的总阻力系数 C_T 行业基准验证。

> 锚点 slug `LBM-SUBOFF-BENCH`（TensorPlatform `tensor_benchmark_cases` 登记于本目录 verdict）。

## 目录内容（全部零手抄，数字均由脚本从仓内文件直读）

| 文件 | 内容 |
|---|---|
| `case.json` | **预注册案例**：决策、竞争方案、假设 H1–H5、指标 M1–M4、几何门 G1、参考门 G2、阈值与停止条款、混淆项与控制、环境与资源上限、已声明局限 |
| `run.py` | 一键复现：四路参考独立复算 → 几何门 G1 → 求解器对比 M1–M4 → `results.json` + `verdict.json` |
| `solver_run.py` | 求解器驱动（集群节点上单跑一个锚点/诊断跑批） |
| `make_figures.py` / `make_report.py` | 图与论文级报告生成器（数字全部从 JSON 注入） |
| `results.json` | 机器产出：参考四路、几何门、求解器结果、观测量链自检 |
| `verdict.json` | 机器产出：PASS/FAIL 判定（逐判据、逐锚点、显式回答「是否 <3%」） |
| `solver_runs/*.json` | 求解器原始工件（含逐报告步的 ct_time_series 与末步中平面场） |
| `figures/*.png` | 报告插图 |

## 一键复现

```bash
# 1) 参考值四路独立复算 + 几何门（秒级，无需求解器）
python benchmarks/LBM-SUBOFF-BENCH/run.py --refs-only

# 2) 求解器跑批（每个声明跑批一个集群作业，8 核）
python benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A1 --threads 8 --dump-fields
python benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A3 --threads 8 --dump-fields
python benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A5 --threads 8 --dump-fields
python benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A1-RE3E5 --threads 8 --dump-fields
python benchmarks/LBM-SUBOFF-BENCH/solver_run.py --run-id S0-A1-G0 --threads 8 --dump-fields

# 3) 判定 + 图 + 报告
python benchmarks/LBM-SUBOFF-BENCH/run.py
python benchmarks/LBM-SUBOFF-BENCH/make_figures.py
python benchmarks/LBM-SUBOFF-BENCH/make_report.py --out docs/m30437/REPORT.md
```

## 判定口径（预注册，未看结果前冻结）

- **M1（主门）**：`|C_T_sim − C_T_exp|/C_T_exp ≤ 5%`，≥2/3 锚点 → PASS；平台硬门 15%；严格报告带 3%。
- **G1（几何门，先验）**：解析艇体复算 Cb（±3%）、L/D（±1%）、WSA（±1%）、排水体积（±3%）。
- **G2（参考门）**：四路独立复算互差 ≤ 1%。
- **M2/M3/M4**：诊断（单调性、摩擦份额、ITTC-57 混合传递），**不参与判定**。
- 阻塞修正不进入主门（避免事后移动阈值），仅并列给出。

## 已知局限（见 case.json::declared_limits）

分辨率（艇径 5.8 格 vs 仓内建议 ≥24 格）与流经时间（1.2 vs 建议 ≥5）均低于仓内建议：
CPU-only 集群上按实测吞吐跑推荐配置需 ~1e5 CPU-hours，本单只能给出**可负担配置下的判定**，
并用 G0/G1 网格对与 resolved-Re 探针量化归因。参考数据为二次转录（锚等级 C / WITHHELD），
故即便 PASS 也只能声称「与仓内转录一致」。
