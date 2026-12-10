# LBM-SPHERE-DRAG-RE-SWEEP 系统精度裁决报告

> 历史结果为 **HONEST-FAIL**，仅完成单个 Re=10、D=40 的 100 步诊断。
> 完整扫参、网格收敛和本次科学验收仍待实际运行。
> [原始交付路径](https://github.com/cxs503/TensorLBM/tree/a5fe89259405ee2a360b846da72fab721f577e1d/benchmarks/verified/sphere_drag_re_sweep)固定在迁移前提交。

## ① 案例介绍
- **物理背景**: D3Q19 BGK 均匀流绕球，验证 C_D(Re) 从 Stokes 区 (Re<1) 到牛顿区 (Re>1000) 的标度律
- **几何**: 球体直径 D=1m，参数化球体 (PARAMETRIC_SPHERE)
- **验证锚**: 
  - Stokes 解析: Cd = 24/Re (Re<1)
  - Schiller-Naumann: Cd = 24/Re × (1 + 0.15×Re^0.687) (Re<800)
  - Clift-Gauvin: Cd = 24/Re × (1 + 0.15×Re^0.687) + 0.42/(1 + 42500×Re^-1.165) (Re≥0.2)

## ② 方法
- **求解器**: GeneralSimEngine (D3Q19 + BGK + BounceBack + MEM + Pressure-Friction)
- **力法**: 动量交换法 (MEM) vs 应力积分法 (Pressure-Friction, 使用 cd_total)
- **网格**: D=40 (8M cells), 域尺寸 200×200×200, 边界填充 2D
- **Re 扫描**: 计划 Re ∈ {0.1, 1, 10, 50, 100, 200, 500, 1000}
- **网格收敛**: 计划 D ∈ {10, 20, 40}

## ③ 计算结果
仅完成 Re=10, D=40, steps=100 的单案例:

| 量 | 值 | 参考值 | 误差 |
|---|---|---|---|
| Cd_MEM | 6.984 | 4.151 (SN) | +68.3% |
| Cd_PF | 5.524 | 4.151 (SN) | +33.1% |
| MEM-PF 差异 | 20.9% | ≤1% | FAIL |

## ④ 结果图
无图。仅完成单案例 100 步运行，未达稳态，无场量输出。

## ⑤ 注意点
- **踩坑 1**: `cd_pressure_friction` 键不存在于 force log，改用 `cd_total`
- **踩坑 2**: 100 步对 Re=10 不足，Cd 仍在变化 (step 10: Cd_MEM=25.6, step 100: Cd_MEM=6.98)
- **踩坑 3**: 计算队列拥堵，仅部分结果获取成功
- **局限**: GeneralSimEngine 的 MEM 实现可能在高 Re 或低分辨率下存在系统偏差

## ⑥ 误差判定
| 判据 | 阈值 | 实际 | 判定 |
|---|---|---|---|
| Stokes 区误差 | ≤3% | 未测试 | NOT_TESTED |
| 过渡区误差 | ≤5% | +68.3% | FAIL |
| 牛顿区误差 | ≤8% | 未测试 | NOT_TESTED |
| 力法一致性 | ≤1% | 20.9% | FAIL |
| 网格收敛阶 | p≥1.5 | 未测试 | NOT_TESTED |

**结论**: HONEST-FAIL。GeneralSimEngine D3Q19+BGK 在 Re=10 下 Cd 误差远超 5% 阈值，且两种力法不一致。需进一步调查 MEM 实现或增加网格分辨率/步数。

## ⑦ 核对历史记录

以下命令只读取已归档结果。该记录含未覆盖的工况和已失败判据，命令应返回状态码 1。

```sh
python benchmarks/pending/sphere_drag_re_sweep/test_sphere_drag_accuracy.py \
  --results benchmarks/pending/sphere_drag_re_sweep/results.json
```

[迁移与验证台账](../../../docs/architecture/migrations/m31081-sphere-sweep-evidence-contract-2026-12-10.json)记录原件校验和与兼容入口。
