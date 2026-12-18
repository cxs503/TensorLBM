# LBM-SHAN-CHEN-TAU-MIX — Shan-Chen 混合粘度速度加权验证（anchor BENCH-LBM-SHAN-CHEN-TAU-MIX）

**平台侧基准 harness**（integration caller）：`run.py` 真调用
`tensorlbm.multiphase.collide_sc_two_component`（BGK）与 benchmark 内实现的
TRT 两组分碰撞（复用 `equilibrium` + TRT 分裂），对预声明的 3% 门打分，产出机读
`results.json`（ref vs got，零手抄）与 `verdict.json`（PASS/FAIL + 失败项）。

## 基准出处（ref）

- **REF-OSS 公式**（平台 `oss_solutions` id=35，
  `loliverhennigh/Lattice-Boltzmann-fluid-flow-in-Tensorflow` `Domain.py:151-153`）：

  ```
  vel_mix = Σ(Vel·Rho/τ) / Σ(Rho/τ)
  ```

  独立转写于 `src/tensorlbm/mcmp_tau_mixed.py::oss_vel_mix`。

- **解析混合粘度**（`mcmp_tau_mixed.py` 的 Chapman-Enskog 连续统极限）：

  ```
  ν_eff = Σ_k ρ_k ν_k / ρ ,   ν_k = c_s²(τ_k − ½)
  ```

  （密度加权**算术**平均，非 τ 平均/调和平均——判别力来自 τ 对远离等值时三种读法差 ≫15%。）

- **参考值 0.0 是「一致性」参考**：`velocity_field`/`mass_flux` 的 ref=0.0 表示
  「碰撞施加速度与公式的偏差应为 0（舍入级）」与「总动量应守恒」，不是「速度应为 0」。

## 判据（预声明，未中途改）

- 8 臂（collision ∈ {BGK, TRT} × tau_mixing ∈ {common, viscosity_weighted} ×
  density_ratio ∈ {2, 10}）× 5 种子（0–4），每臂 `max_rel_dev(velocity_field) ≤ 3%`
  且 `mass_flux_drift ≤ 3%`；
- 全部在舍入级（~1e-15）即 PASS；任一臂超 3% 即 FAIL（honest-FAIL，不调阈值）。

## TRT 关键设置（本单独立发现）

TRT 碰撞的**动量**（反对称部分）由 `τ₋ = ½ + Λ/(τ₊−½)` 松弛，故**守恒的粘度加权速度**
必须用 `τ₋` 权重（`u_visc = Σ(ρu/τ₋)/Σ(ρ/τ₋)`），而**粘度** `ν_eff` 仍由 `τ₊` 控制——
这是 REF-OSS 公式到 TRT 算子的正确推广。初版用 `τ₊` 权重导致 `viscous` 臂总动量漂移
0.48（不守恒），改用 `τ₋` 后回到 ~1e-16。

## 复现

```
# 全量（8 臂 × 5 种子，单步动量探针，<1 min/核）
PYTHONPATH=src python benchmarks/LBM-SHAN-CHEN-TAU-MIX/run.py \
    --out runs/lbm_shan_chen_tau_mix.json
# 图（场量奇偶散点 + 臂误差条 + 质量通量守恒）
PYTHONPATH=src python benchmarks/LBM-SHAN-CHEN-TAU-MIX/make_figures.py \
    --out docs/m30431/figures
```

## 工件

- `case.json`（机器入表规格）· `run.py`（一键复现）· `make_figures.py`（图）·
  `verdict.json`（PASS/FAIL）
- `runs/lbm_shan_chen_tau_mix.json`（零手抄数字源，gitignored）
- 历史清单中的 `docs/m30431/report.md` 和 `docs/m30431/figures/*.png` 未进入 Git 主线。现存的[审计报告](../../docs/m30464/audit_report.md)与[单步复跑凭据](evidence/2026-12-06-d7537b8a/receipt.json)可查阅。
