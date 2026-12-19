# LBM-SPHERE-DRAG-SN-RE400 — 根因定位报告（m33213, R1）

## 1. 问题与参考出处

案例：D3Q19 BGK 低马赫数不可压流绕固定球，Re=400，BFL 插值光滑壁面，
主测力=湿节点动量交换（momentum_exchange_wet_node），BFL 实验室系账本作交叉核对。
参考：Schiller-Naumann Cd=24/Re*(1+0.15*Re^0.687)，Re=400 处
**24/400*(1+0.15*400^0.687)=0.6118966062415383**（四路独立复算一致）。
容差：±8%（即 [0.563, 0.661]）。

## 2. 复现结果（上轮 m33166 全量 + 本轮本地短诊断）

| 配置 | D | 步数 | wet-node Cd | BFL-lab Cd | 参考 Cd | 误差 |
|---|---|---|---|---|---|---|
| BGK（m33166 全量） | 16 | 6000 | 2.785 | 0.464 | 0.612 | wet +355% / lab -24% |
| BGK（本地短诊断） | 8 | 400 | 6.97 | 0.798 | 0.612 | 均未收敛 |
| MRT（本地短诊断） | 8 | 400 | 0.50 | 0.29 | 0.612 | 均未收敛 |
| PRESSURE_FRICTION（本地） | 8 | 400 | — | 21.67 | 0.612 | +34 倍 |

**三个力估计器（BFL / wet-node / PRESSURE_FRICTION）在 Re=400 全部失真。**

## 3. 根因（用证据说话）

### 3.1 初始条件把固体体置于自由流（step0 虚假背景）
- `run.py` 第 122 行：`equilibrium3d(ones, u_in, 0, 0)` —— **全域**（含球内固体格点）赋自由流平衡。
- 实测：wet-node 在 step0（体在自由流）报 **Cd=103.98**（D=8/16 均如此）；
  体静止（u[solid]=0）时 wet-node 在 step0 报 **~0**（与 `momentum_exchange_wet_node` docstring 契约一致）。
- 同理 BFL 台账在 step0（体在自由流）报 **Cd=85.75**（D=8），体静止时 **66.60**——均带巨大虚假背景。

### 3.2 wet-node MEM 与 BFL 插值壁面不兼容
- wet-node 公式 `F=2*Σ c_q f_q(x_solid)` 假设**全反弹**（反弹后向流=入射流）。
- BFL 壁面 `f_bc_stat` 按 q 插值（q<0.5 线性 / q≥0.5 二次），**q≠0.5 时 f_bc_stat≠f_q**。
- 球面 q 分布：D=8 q∈[0.10,1.0] 均值 0.46；D=16 q∈[0.046,1.0] 均值 0.45——大量链接 q≠0.5。
- 低 Re（REFINED：MRT+NoDynamics，Re=10/50/100）边界层厚、插值误差小所以能过；
  Re=400 边界层薄（~0.4 格）插值误差放大 → wet-node +355%。

### 3.3 BFL 实验室系账本 "Re 平坦"
- BFL-lab 在 Re=400（D=16）收敛 **0.464**，在 Re=1000（D=24，已验证 RE1000）收敛 **0.440**。
- 两者仅差 5%，而 S-N 参考差 28%（0.612→0.438）——BFL 未捕获 Re 依赖性。
- 疑似：step0 虚假背景未完全衰减 + 边界层欠分辨（D=16 时 ~0.4 格）共同作用。

## 4. 排除项
- **非参考值错误**：S-N 0.612 四路独立复算一致。
- **非容差/测试凑过**：未改参考值、未放宽容差。
- **非发散**：BGK/MRT 均通过 finite 检查。

## 5. 修复方案（下轮执行）
- **A**：初始条件改"流体自由流 + 固体体静止"（`u[solid]=0`），消除 step0 虚假背景。
  已写回归测试 `tests/test_wet_node_initial_rest_contract.py`（修前失败/修后通过，本机 2 passed）。
- **B**：主测力改用 BFL 实验室系账本（与 RE1000 验证一致），wet-node 仅作交叉核对。
- **C**：若 BFL 仍 -24%，提分辨率到 D=24（RE1000 同分辨率）或改 MRT+NoDynamics（REFINED 同配置）重跑。

## 6. 失败模式与工件路径
- 失败模式：**cluster 重算超时**（D=16/24, 4000 步在 loong64 节点 1h 超时，cj13288/13292/13293 均 rc=1）。
  本单以本地短诊断（D=8, 200-400 步）+ 上轮 m33166 全量结果（D=16, 6000 步）定位根因。
- 工件：`tests/test_wet_node_initial_rest_contract.py`、`benchmarks/LBM-SPHERE-DRAG-SN-RE400/verdict.json`、
  `benchmarks/LBM-SPHERE-DRAG-SN-RE400/diag_re400_root.py`、`diag_mrt_re400.py`、`diag_bgk_d24.py`、
  `runs/diag_re400_collision.json`、`runs/probe_re400_wall_frame.json`。
