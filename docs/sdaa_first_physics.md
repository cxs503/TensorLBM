# SDAA 首个物理验证案例：2D Couette 流解析对照

> **设备证据行**：`torch.sdaa.get_device_name(0)` → **`/dev/tcaicard5`**（SDAA 卡，Torch-SDAA 后端，torch 2.7.1）

## 1. 案例概述

| 项目 | 值 |
|------|-----|
| 案例名 | 2D Couette 流（移动上壁剪切流） |
| 物理问题 | 两平行平板间剪切流：上壁以 U₀ 运动、下壁静止，x 方向周期 |
| 解析解 | u(y) = U₀ · y / H_eff（线性剖面，对任意 Re 精确成立） |
| 格子 | D2Q9 |
| 碰撞 | BGK（τ=0.8, ν=0.1） |
| 边界 | 半程反弹（pre-streaming 变体）+ 移动壁动量注入 |
| 驱动 | 移动壁（上板 u=U₀，x 周期通道） |
| 外推 | 无（extrap: none） |

## 2. 运行配置

| 参数 | 值 |
|------|-----|
| 网格 | 64×62（ny=64, nx=62, H_eff=62 流体行） |
| τ（松弛时间） | 0.8 |
| ν（运动粘度） | 0.1 |
| U₀（上壁速度） | 0.05 |
| Re | 31.0 |
| Ma | 0.087 |
| 主步进步数 | 500 |
| 时间平均步数 | 200 |
| 编译模式 | eager（纯 torch，无 triton，无 torch.compile） |

## 3. 设备证据

归档的[验证脚本](../development/verification/sdaa_first_physics/sdaa_first_case.py)曾在 SDAA 设备上执行，输出中包含：

```
torch.sdaa.get_device_name(0) = /dev/tcaicard5
device = sdaa
```

- 所有张量（分布函数 f、壁面掩码、速度场）均创建在 `torch.device("sdaa")` 上。
- 库函数 `tensorlbm.d2q9.equilibrium/macroscopic` 和 `tensorlbm.solver.collide_bgk/stream` 自动通过 `f.device` 将常量（C, W, OPPOSITE）放置到正确设备，无需修改库代码。
- **Triton 绕行**：本案例使用纯 torch eager 模式，不依赖 triton 内核。库的 `compile_route` 模块在 SDAA 上会自动回退到 eager（因 teco_inductor 后端不完整），本脚本直接跳过 compile 路径，从源头避免 triton 依赖。

## 4. 物理量 vs 解析解相对误差

| 指标 | 数值 | 判据 |
|------|------|------|
| **L2 相对误差** | **1.80 × 10⁻⁴**（0.018%） | ✅ ≪ 3% |
| **最大点相对误差**（掩码 u_ana > 0.2·U₀） | **0.0291%** | ✅ ≪ 3% |
| **上壁流体行速度误差** | **+0.0020%** | ✅ ≪ 3% |
| **壁面剪切应力误差** | **+0.0019%** | ✅ ≪ 3% |
| 数值有限性 | True（无 NaN/Inf） | ✅ |
| 质量漂移 | 2.77 × 10⁻⁴ % | ✅ 可忽略 |

### 剖面对比示例（前 10 个流体行）

| y（物理坐标） | u_数值 | u_解析 | 绝对差 |
|---------------|--------|--------|--------|
| 0.5 | 0.00040330 | 0.00040323 | 7.0e-08 |
| 1.5 | 0.00120988 | 0.00120968 | 2.0e-07 |
| 2.5 | 0.00201641 | 0.00201613 | 2.8e-07 |
| 3.5 | 0.00282288 | 0.00282258 | 3.0e-07 |
| 4.5 | 0.00362930 | 0.00362903 | 2.7e-07 |
| 5.5 | 0.00443572 | 0.00443548 | 2.4e-07 |
| 6.5 | 0.00524218 | 0.00524194 | 2.4e-07 |
| 7.5 | 0.00604869 | 0.00604839 | 3.0e-07 |
| 8.5 | 0.00685516 | 0.00685484 | 3.2e-07 |
| 9.5 | 0.00766157 | 0.00766129 | 2.8e-07 |

## 5. 墙钟时间

| 阶段 | 时间 |
|------|------|
| 主步进（500 步） | 2.06 s |
| 时间平均（200 步） | 1.02 s |
| **总墙钟** | **3.08 s** |

远低于 10 分钟限制。

## 6. 输出工件

| 文件 | 说明 |
|------|------|
| [验证脚本](../development/verification/sdaa_first_physics/sdaa_first_case.py) | 从仓库根目录运行的历史验证脚本 |
| `benchmarks/verified/couette_2d/evidence/sdaa/sdaa_couette_result.json` | 完整结果 JSON（含设备名、误差、剖面数据） |

## 7. 运行方式

从仓库根目录执行下列命令。原脚本路径、设备依赖和结果文件校验见[迁移台账](architecture/migrations/sdaa-first-physics-driver-placement-2026-12-30.json)。

```bash
cd /srv/tensor/agent/work/m10
PYTHONPATH=src python development/verification/sdaa_first_physics/sdaa_first_case.py \
    --H 62 --tau 0.8 --u0 0.05 --steps 500 --avg 200 \
    --out outputs/sdaa/couette_2d/sdaa_couette_result.json
```

## 8. 结论

- **SDAA 设备上首次跑通有解析对照的 LBM 物理案例**，设备证据行可溯源至运行输出。
- L2 相对误差 0.018%，远低于 3% 判据，与已验证的 CPU 结果（H=40: 0.0198%, H=80: 0.0146%）量级一致。
- 纯 torch eager 路径，无 triton 依赖，无需绕行开关。
- 总墙钟 3.08 秒，远低于 10 分钟限制。
