# LBM-SQUARE-CYL-RE150-NORBERG — 方柱绕流 Re=150 涡脱落（Cd + St 对标）

benchmark 专项验证单 · mission m33167 · round 1 · 仓 TensorLBM

**物理**：二维 D2Q9 MRT 方柱自由来流涡脱落，Re=150、阻塞比 5%（H=20D），
验收平均阻力系数 Cd 与 Strouhal 数 St。

**参考（VERIFIED_TABLE 级，钉扎机审）**：arXiv 2411.03124v4 Table 1（Re=150,
α=0, Present 列）Cd=1.41 / St=0.159；Sohankar et al. 1998（1.41/0.162）与
Yoon et al.（1.40）交叉核对。钉扎与机审记录见
`benchmarks/verified/square_cylinder_re200/reference.json`。本单开工前对照：
任务规格 ref 与钉扎值逐项一致，无修正。

**容差**：Cd rel_tol 0.10（主），St rel_tol 0.08（次）。

## 一键复现

```bash
PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/run.py \
    --D 16 --re 150 --u-in 0.05 --periods 20 --blockage 20 \
    --out runs/lbm_square_cyl_re150_norberg
# 640x320 网格，40000 步（=20 个 St_seed 周期），8 线程 CPU，eager
# 本机口径 ~24.5 min（>10 min 门限 → 集群队列递交，作业 cj13005，m22）
```

## 文件

| 文件 | 作用 |
|---|---|
| `case.json` | 案例规格（任务入表原样 + 参考核对记录） |
| `run.py` | 薄封装：复用 `benchmarks/verified/square_cylinder/run.py::run_case`（D2Q9 MRT + far_field_bc_2d + 10D 海绵 + Ladd 测力 + FFT 测 St），固定 8 线程 CPU 口径，落盘 results.json |
| `make_verdict.py` | 由 results.json 程序化生成 verdict.json（零手抄） |
| `make_figures.py` | 报告图（Cd/Cl 时程、末步涡量场、ref 对照） |
| `build_report.py` / `submit_report.py` | 论文级报告组装与提交 |
| `verdict.json` | PASS/FAIL 判定（运行后生成） |

## 复用声明（不另起炉灶）

求解/边界/测力/测频全链 = 已验证案例 `benchmarks/verified/square_cylinder/`
（2026-09-29 在 Re=100 双网格对 2D 自由流数值簇验证通过，21 项测试全过）。
本单对已验证 runner 的唯一改动：`run_case` 增加可选 `field_dump_path`
参数（纯后处理场量落盘，默认 None，不触碰数值）。

## 生态摩擦（如实记录）

- 集群 m22 的 git 仓缓存权限故障（probe 作业 cj12999：
  `/nvmedata/test002/repos-cache/TensorLBM/.git/objects` Permission denied）
  → 本单用 `stage_dir` 本地工作树 tar 直达绕开。
