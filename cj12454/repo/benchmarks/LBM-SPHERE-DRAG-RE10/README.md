# LBM-SPHERE-DRAG-RE10 — 球绕流 Re=10 阻力系数（Schiller-Naumann 对标）

benchmark 专项验证单（mission 30929, round 1）。锚点 `BENCH-LBM-SPHERE-DRAG-RE10`。

## 物理与判据

- D3Q19 + BGK，均匀流绕 3D 球（参数化球体，half-way bounce-back，far-field BC）。
- 力：Ladd (1994) standard momentum exchange（`momentum_exchange_standard`，spec 指定 `force_method=momentum_exchange`）。
- 单案例：(Re=10, D=40)，显式 pad=1.5（域=4D，横向 blockage 25%）。
- 步数 = 1.25 × 域填充时间（3.5D/u_lb，u_lb=0.05）：3500。
- 判据：Cd_MEM（末 100 采样均值，每 10 步一采样）vs Schiller-Naumann，rel_tol = 8%。

## 参考值（R1 已核对，spec 原值有误）

| Re | spec 原值 | 核对值（计分） | 出处 |
|---|---|---|---|
| 10 | 41.52（10 倍小数点错位） | **4.151066** | Schiller & Naumann 1933，Clift/Grace/Weber 1978 Ch.2：Cd=24/Re·(1+0.15·Re^0.687) |

## 一键复现

```
PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-RE10/run.py \
    --Re 10 --D 40 --method mem --out runs/LBM-SPHERE-DRAG-RE10
```

约 4.1M 格点 × 3500 步，128 线程 CPU 约 1.5 h（>10 min，走 cluster_queue，不指定节点）。
`--smoke` 为 200 步管道自检（无判据意义）。

## 文件

- `case.json` — 案例规格（参数 + 核对后 ref + 容差，机器入表）
- `run.py` — 运行入口（复用 `tensorlbm.general_sim.GeneralSimEngine`，零手写内核）
- `make_verdict.py` — results.json → verdict.json（零手抄）
- `make_figures.py` — 报告图（Cd vs step、Cd vs Re）
- `verdict.json` — 判定（PASS/FAIL + ref/got/rel_error）

## 回归测试

`tests/test_sphere_drag_re10_case_config.py` — 6 项断言（BGK/D3Q19/bounce-back/standard MEM/25% blockage/ref 值），
修前（sphere_drag_bfl/TRT）失败、修后（GeneralSimEngine/BGK）通过。
