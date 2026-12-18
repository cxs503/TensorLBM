# XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED — 第 3 轮（mission 29172，返修轮 2）

## 0. 本轮任务与根因

maturity_gate 对 m18183 交付裁定 L1，缺口 = **tests（工件缺失）**。取证发现测试文件
`tests/test_xval_mpi_ghost_fused_tgv_reference.py` 在树内存在，但 **18 例中 4 例失败**：
`case.py` 与测试/报告规格发生 API 漂移——

| 规格（测试 + 第 2 轮报告 §② 声称） | 第 2 轮实际 `case.py` |
|---|---|
| `case.laplacian_eigenvalue` = 显式属性，连续值 `-3k²` | 方法 `laplacian_eigenvalue(discrete=True)`，返回正的离散值 `6(1-cos k)` |
| `case.decay_rate` = `3νk²`（参考解用） | 不存在（只有 `viscous_rate` = 离散率） |
| `case.decay_rate_2d` = `2νk²`（仅审计命名量） | 不存在 |
| `case.decay(t) = exp(-3νk² t)`（rel 1e-15 钉死） | `exp(-ν·6(1-cos k)·t)`（离散率） |

即第 2 轮报告 §⑥ 声称的「双钉测试 8 例全绿」与树内状态不符（honest 记录：报告声明被本轮证伪）。

## 1. 修复（最小改动，2 文件）

1. `src/tensorlbm/xval_mpi_ghost_fused/case.py`：
   - `laplacian_eigenvalue` 改为属性 = `-3k²`（连续、带符号；三轴各 `-k²`，第 1 轮 2D 之误的防复发钉）；
   - 新增 `discrete_laplacian_eigenvalue` 属性 = `6(1-cos k)`（离散符号，审计量）；
   - 新增 `decay_rate` 属性 = `3νk²`（参考解速率）、`decay_rate_2d` 属性 = `2νk²`（仅审计命名，永不默认）；
   - `decay(t)`/`energy_decay(t)` 改用连续 `decay_rate`；`tgv_error` 的 `analytic_decay_rate` 同步改用 `decay_rate`；
   - `viscous_rate`（离散率）保留为审计量，语义不变。
2. `scripts/xval_mpi_ghost_fused.py::make_figures`：
   - 四张图各加「所需 run 标签/fields 文件缺失则跳过」守卫（部分运行不再 KeyError 崩溃，
     与第 2 轮 §⑥「只落 n=32 五臂 + n=64 单体点」的部分运行语义一致）；
   - fig1 解析曲线标签由过期的 `U0√(3/8)·e^{-2νk²t}`（第 1 轮 2D 指数残留）改为 `U0/2·e^{-3νk²t}`。

## 2. 验证（机器可复核）

| 项 | 命令 | 结果 |
|---|---|---|
| 测试（18 例 = 10 语义/字节/包信息 + 8 参考钉） | `python -m pytest tests/test_xval_mpi_ghost_fused.py tests/test_xval_mpi_ghost_fused_tgv_reference.py -q` | **18 passed in 8.36 s**（工件 `artifacts/test_run_r3.txt`） |
| 参考审计脚本冒烟（补丁后无破坏） | `python scripts/xval_tgv_reference_audit.py --n 16 --steps 60 --out /tmp/audit_smoke_r3.json` | rc=0；λ_fit=0.023981、dev vs 3νk²=+3.67% 与第 2 轮审计 JSON 逐项一致 |
| n32_r2 预声明配置全臂重跑 | `python scripts/xval_mpi_ghost_fused.py --only n32_r2 --out xval/.../artifacts/r3_n32_r2` | 集群作业 **cj6927**（n315，2 核，rc=0，stage_dir=本工作树；前两次递交 cj6912 漏 PYTHONPATH、cj6921 命中 FileStore 相对路径缺陷，均已修复）；工件落 `artifacts/r3_n32_r2/`（results.json + fields_n32_r2.pt + figs/） |

## 3. 达标证据映射（按达标判断方案）

- **L2 impl_files**：`src/tensorlbm/xval_mpi_ghost_fused/{__init__,case,kernels,packinfo,transport,campaign}.py`
  （非占位：packinfo 复刻 lbmpy `_extend_dir` 推导穿越方向集，kernels 为融合 pack/unpack，
  transport 为 torch.distributed/gloo 真实 isend/irecv 交换）。
- **L2 entry**：`scripts/xval_mpi_ghost_fused.py`（CLI：`--only <tag> --out <dir>`）；
  包级入口 `benchmarks/cross_validation/mpi_ghost_exchange_reference/xval_history/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED/__main__.py`。
- **L2 run_artifacts**：`artifacts/r3_n32_r2/results.json`（5 臂 + 单体，本轮 cj6927 新鲜运行）、
  `artifacts/r3_n32_r2/fields_n32_r2.pt`、`artifacts/r3_n32_r2/figs/`、
  `artifacts/test_run_r3.txt`（测试证据）、`audit/reference_audit_n16_n32.json`（第 2 轮，本轮冒烟复现）。
- **L3 integration_callers**：入口脚本与测试均真实调用 `tensorlbm.xval_mpi_ghost_fused.campaign.run_config`
  → `SlabExchange`（gloo 点对点）+ `tensorlbm.d3q19.C`（主求解器 D3Q19 存根）；
  `tests/test_xval_mpi_ghost_fused.py` 与安装的 lbmpy 函数机器比对（H1 语义钉）。
- **L4 benchmark**：ref = 3D TGV 解析模态 `U0 e^{-3νk²t}(sin kx cos ky cos kz, …)`（Taylor 1937 / Brachet 1983），
  got = 各臂数值场 rel-L2（`results.json` 内 `tgv_rel_l2`）；第 2 轮 n32_r2 五臂 8.71%（<15% PASS，>5% 未达工程目标）；
  逐位一致性 max|arm−serial| = 0.0；字节比 5/19 = 0.263158（H4 PASS）。
- **L4 repro_cmd**：

```bash
PYTHONPATH=src python -m pytest tests/test_xval_mpi_ghost_fused.py tests/test_xval_mpi_ghost_fused_tgv_reference.py -q
PYTHONPATH=src python scripts/xval_tgv_reference_audit.py --n 16 32 --steps 400 \
  --out benchmarks/cross_validation/mpi_ghost_exchange_reference/xval_history/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED/audit/reference_audit_n16_n32.json
PYTHONPATH=src python scripts/xval_mpi_ghost_fused.py --only n32_r2 \
  --out benchmarks/cross_validation/mpi_ghost_exchange_reference/xval_history/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED/artifacts/r3_n32_r2
```

## 4. 未完成/局限（honest）

- n=64 全矩阵（n64_r2/n64_r4，含 4 rank 与 float64 臂）本轮未重跑：第 2 轮集群作业 cj2019
  排队未派发，`results.json`（n64 部分）保持第 2 轮状态；本轮只重跑 n32_r2 预声明配置。
- n=64 单体点 17.63%（>15%）的 honest FAIL 维持原判：残差为 O(U0²) 谐波 + 平衡态初值启动瞬态，
  非 ghost 交换缺陷（五臂逐位一致 = 0.0 已排除分解层）。
- 适用边界同第 2 轮 §⑥：gloo/CPU、周期 x-ring、slab 分解；非周期面、in-place AA、通信/计算重叠、GPU 未覆盖。


## 仓库中的 R3 工件

- [n32_r2 数值结果](../../evidence/m29172-r3/r3_n32_r2/results.json)
- [n32_r2 对照表](../../evidence/m29172-r3/r3_n32_r2/table.csv)
- [R3 原始测试记录](../../evidence/m29172-r3/test_run_r3.txt)

保留的图件清单是空数组。历史报告提及的场文件和图件未进入当前 Git 树。本目录下的历史运行命令保留其当时配置。重新执行时可把输出写入本地 `artifacts/`，以保留归档证据的原始校验和。


## 当前串行参考审计入口

上面的复跑流程记录了 R3 使用的路径。串行参考审计脚本迁移后，使用以下命令，输出位置沿用原约定。

```bash
PYTHONPATH=src python benchmarks/cross_validation/mpi_ghost_exchange_reference/tools/xval_tgv_reference_audit.py --n 16 32 --steps 400 \
  --out benchmarks/cross_validation/mpi_ghost_exchange_reference/xval_history/XVAL-LBM-MPI-GHOST-EXCHANGE-KERNEL-FUSED/audit/reference_audit_n16_n32.json
```
