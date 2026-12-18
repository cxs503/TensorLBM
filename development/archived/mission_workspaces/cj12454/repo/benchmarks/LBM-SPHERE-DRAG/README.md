# LBM-SPHERE-DRAG — 球绕流阻力系数关联验证（Schiller-Naumann）

benchmark 专项验证单（mission 30428, round 1）。锚点 `BENCH-LBM-SPHERE-DRAG`。

## 物理与判据

- D3Q19 + BGK，均匀流绕 3D 球（参数化球体，half-way bounce-back，far-field BC）。
- 力：Ladd (1994) standard momentum exchange（`momentum_exchange_standard`，spec 指定 `force_method=momentum_exchange`）。
- 三案例（Re, D 配对，spec suggested_command）：(Re=10, D=40)、(Re=50, D=60)、(Re=100, D=80)。
- 域：引擎自动（几何 bbox×3，流向×3.5），横向 blockage ≈ 33%（局限，见报告）。
- 步数 = 1.25 × 域填充时间（3.5D/u_lb，u_lb=0.05）：3500 / 5250 / 7000。
- 判据：Cd_MEM（末 100 采样均值，每 10 步一采样）vs Schiller-Naumann，rel_tol = 8%。

## 参考值（R1 已核对，spec 原值有误）

| Re | spec 原值 | 核对值（计分） | 出处 |
|---|---|---|---|
| 10 | 41.52（10 倍小数点错位） | **4.151066** | Schiller & Naumann 1933，Clift/Grace/Weber 1978 Ch.2：Cd=24/Re·(1+0.15·Re^0.687) |
| 50 | —（spec 未给） | **1.538096** | 同上 |
| 100 | —（spec 未给） | **1.091731** | 同上 |

spec 原 ref 24.0 为 Stokes 极限（Re→0），不对应任一案例 Re，弃用。

## 一键复现

```
PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG/run.py \
    --Re 10,50,100 --D 40,60,80 --method mem --out runs/LBM-SPHERE-DRAG
```

约 2.0M / 6.8M / 16.1M 格点 × 3500 / 5250 / 7000 步，128 线程 CPU 合计约 2 h
（>10 min，走 cluster_queue，不指定节点；三案例可并行递交）。
`--smoke` 为 200 步管道自检（无判据意义）。

## 文件

- `case.json` — 案例规格（参数 + 核对后 ref + 容差，机器入表）
- `run.py` — 运行入口（复用 `tensorlbm.general_sim.GeneralSimEngine`，零手写内核）
- `make_verdict.py` — results.json → verdict.json（零手抄）
- `verdict.json` — 判定（PASS/FAIL + ref/got/rel_error）
