# LBM-SPHERE-DRAG-SN-RE25 — 球绕流 Re=25 阻力系数（Schiller–Naumann 对标）

Benchmark 专项验证单（锚点 `BENCH-LBM-SPHERE-DRAG-SN-RE25`，mission 33043，round 1）。

## 物理设置

均匀来流绕固定球，`Re = U·D/ν = 25`（定常、轴对称、低 Re 尾流）。观测量 = 总阻力系数

```
Cd = Fx / (½ ρ U² · π R²)
```

在 BFL 逐链动量账本（实验室系，`bfl_force_ledger_sparse`）上读取，取末 20% 采样窗均值。

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 | D3Q19 | `LatticeModel.D3Q19` |
| 碰撞 | BGK | `collide_bgk3d`（spec） |
| 壁面 | BFL 插值光滑壁（sub-cell） | `compute_q_sphere` + `bfl_bounce_back_sparse` |
| 力法 | wet-node 动量交换（Ladd / BFL ledger） | `bfl_force_ledger_sparse`（实验室系） |
| Re | 25 | 锚定：u_in·D/ν_lb = 0.0125·40/0.02 = 25.0 |
| D | 40 | 单档 |
| τ / ν_lb / u_in | 0.56 / 0.02 / 0.0125 | ν_lb=(τ−0.5)/3=0.02；Ma = 0.0217 |
| 域 | 280×280×320（lat 3.0 / up 3.0 / down 4.0） | 堵塞率 1.603%（已由 W8-A Re=100 档验证的几何） |
| 步数 | 20000 | = 6.25 D/U 对流时间 |
| 采样 | 每 10 步 | 400 样本窗 = 末 20% |

参考值（预注册，`case.json`）：

```
Cd_ref(Re=25) = 24/25 · (1 + 0.15 · 25^0.687) = 2.2744597   (Schiller & Naumann 1933, Eq. 1)
交叉：S-N(0.681)=2.2493，Clift–Gauvin(1972) 复合式=2.2749（族内散布 1.1%）
```

容差：`rel_tol = 0.08`（±8%）。

## 一键复现

```bash
# 需要 CUDA 节点（D=40 大域 25.1M 胞，CPU 上 20000 步不可行，见 REPORT）
PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/run.py \
    --D 40 --Re 25 --ulb 0.0125 --steps 20000 --collision bgk --sample 10 \
    --out runs/LBM-SPHERE-DRAG-SN-RE25/results.json
python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/verify.py   # 从原始力史独立重算 → verdict.json
python3 benchmarks/LBM-SPHERE-DRAG-SN-RE25/make_figures.py
```

`--quick` 为小域冒烟档（**非判定档**）。

## 文件

- `case.json` — 机器入表规格 + 参数自洽审计 + 参考值交叉核对
- `run.py` — 一键复现 runner（只用 TensorLBM 库入口，零手写核）
- `verify.py` — 从原始逐样本力史独立重算 Cd 并写 `verdict.json`
- `make_figures.py` — Cd(t) 收敛曲线 + 敏感性柱图（`figures/`；报告用缩小版在 `figures/rpt/`）
- `make_report.py` — 由 verdict/audit/tables 程序化拼报告并 POST 到平台的报告接口
- `data/*.json` — 四份原始逐样本力史（spec 档 / 40000 步收敛臂 / D24 同域比臂 / D24 域放大臂）
- `verdict.json` — PASS/FAIL 判定（机器生成）
- `audit.json` — 独立审计记录（参考值四路复算、参数一致性、防篡改）
- `REPORT.md` — 论文级报告（六要素）
- `tables.md` — 各臂数值表（程序化注入）
- `results/` → 原始力史在 `runs/LBM-SPHERE-DRAG-SN-RE25/`：`results.json`（spec 档 20000 步）、
  `results_bgk_40k.json`（收敛臂 40000 步）、`arm_D24_lat3.json`、`arm_D24_lat4.json`（域放大臂）

## 判定（round 1）

**FAIL** — 稳态收敛 Cd=2.4695 vs S-N 2.2745，rel_error=+8.58% > 8%；spec 档 20000 步读数
2.4468（+7.58%）未稳态（窗漂移 +0.85%）。失败模式=有限域截断（D=24 域放大 1D 误差降到 +6.78%）。
详见 `verdict.json` / `REPORT.md`。
