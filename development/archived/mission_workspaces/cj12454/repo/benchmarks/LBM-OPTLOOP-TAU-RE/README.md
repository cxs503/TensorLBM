# LBM-OPTLOOP-TAU-RE — τ/Re 恢复基准（anchor GAP-PP-4-opt-loop）

论文牵引：JOUR-DIFFLBM 第 4 节反演实验。本目录是**平台侧基准 harness**（integration
caller）：`run.py` 真调用 `tensorlbm.opt_loop_tau_recovery.run_demo`（可微 LBM 步链上的
τ/Re 反演），对预声明的 3% 门打分，产出机读 `results.json`（ref vs got，零手抄）与
`verdict.json`（PASS/FAIL + 失败项）。

## 基准出处（ref）

Taylor–Green 衰减的不可压 Navier–Stokes 精确解
`u_x = A u0 sin(kx)cos(ky) e^{−2νk²t}`（Taylor & Green 1937, Proc. R. Soc. A 158:499；
衰减率 2νk² 见 Pope, *Turbulent Flows* ch.9）。同一模态即 BGK-LBM 衰减模态，
ν=(τ−1/2)/3（格距单位），故衰减率可反演 τ → Re=u0·L/ν（L=n 格距）。
ref 值：τ_true=0.55，ν_true=1/60，Re_true=48.0 (n=16) / 96.0 (n=32)。

## 判据（预声明，未中途改）

- 受门 5 臂（analytic16 / analytic32 / twin16 / twin16_noise0.2 / twin16_noise1.0）
  每 (track, seed) 的 |Re 相对误差| < 3% 且收敛；
- 控制臂 analytic16_fixed（幅值钉死）不入门，作为选型 A（幅值 nuisance 必需）的反证保留；
- 3 种子（0/1/2）可复现。

## 复现

```
# 全量（18 次反演，≈20 min/核；HPC 走 cluster 分片）
PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py \
    --out outputs/opt_loop_tau_recovery/results.json
# 冒烟（twin16 × seed0，≈40 s）
PYTHONPATH=$PWD/src python3 benchmarks/LBM-OPTLOOP-TAU-RE/run.py --quick \
    --out outputs/opt_loop_tau_recovery/smoke/results.json
```

退出码 0 表示本次运行范围通过。冒烟结果标记为 `scope: smoke`，
`full_acceptance_pass` 为 `false`。全量验收要求 15 个受门组合各出现一次，
且全部收敛、误差严格小于 3%。

本目录的 [results.json](results.json) 和 [verdict.json](verdict.json) 是历史交付。
[m30119 独立审计](../../docs/m30119/report.md) 核实其中有 12 个受门组合，
缺少 `analytic32` 的三个种子。[原始收敛 JSON](../../docs/m30021/artifacts/opt_loop_tau_recovery.json)、
[逐迭代记录](../../docs/m30021/artifacts/convergence/)和[收敛图](../../docs/m30021/opt_loop_tau_recovery.png)
可从[案例登记](../cross_validation/opt_loop_tau_recovery/README.md)查找。
