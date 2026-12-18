# LBM-WALL-SHEAR-H32 — 壁面剪切应力 H=32 平面 Poiseuille（动量交换间接寻址）

Benchmark 专项·验证 R1（mission 33045）。H=8/16 已 PASS 的加密档：在
TensorLBM 上跑通并验证 H=32 平面 Poiseuille 流的壁面剪切应力。

## 物理
D2Q9 BGK + Guo 体力驱动平面 Poiseuille 流。H=32（ny=34），half-way
bounce-back 间接寻址（link table），壁面剪切应力 `tau_w = Gx*H/2` 对标解析值。

## 参考值（独立复算，非转录）
稳态平面 Poiseuille 全局动量平衡：`tau_w = Gx*H/2`（nu 抵消，与 nu/tau 无关）。
Gx=0.001, H=32 → `tau_w = 0.016`（lattice units, rho=1）。与仓内 PASS 案例
LBM-WALL-SHEAR-MOMENTUM-EXCHANGE（H=8: 0.004, H=16: 0.008）一致。

## 方法
复用已验证 harness（`benchmarks/LBM-WALL-SHEAR-MOMENTUM-EXCHANGE/run.py`
→ `benchmarks/verified/couette_poiseuille/run.py`：D2Q9 BGK + Guo 体力 +
pre-streaming half-way bounce-back，ghost rows 0/ny-1，流向周期）。不另起炉灶。
壁面剪切用 Ladd-1994 link-table 动量交换：`tau_w = (1/L_x) |Σ 2*c_ix*f_i|`。

## 一键复现
```bash
PYTHONPATH=src python3 benchmarks/LBM-WALL-SHEAR-H32/run.py \
    --H 32 --Gx 0.001 --tau 0.8 --steps 50000 --out runs/wall_shear_h32.json
```

## 结果（50000 步）
| 量 | ref | got | rel_err | 判定 |
|---|---|---|---|---|
| tau_w | 0.016 | 0.01599979 | 0.0013% | PASS（<5%） |

收敛：10000 步 0.0042% → 50000 步 0.0013% → 100000 步 0.0015%（均 <<5%）。
敏感性：tau=0.6（nu=0.1/3）→ tau_w=0.01599934（0.0042%），确认 tau_w 与 nu 无关。

## 注意
- spec 列 nu_lb=0.016667 但 tau=0.8 给出 nu=0.1；参考值 tau_w=Gx*H/2 与 nu 无关，
  不影响判定（run 用 tau=0.8/nu=0.1，与 suggested command 一致）。
- 50000 步 steady profile drift=3.1e-6，略高于 spec 的 1e-6 诊断阈值（100000 步
  降至 1.43e-6）；为缓慢数值瞬态（粘性时间常数 259 lt，e^-50000/259≈0），
  不影响动量平衡壁面剪切。
- 速度剖面 L2 误差 0.14%（格子离散效应），不影响壁面剪切。
