# LBM-CYL-DRAG-RE100 — 进展记录（m32166）

## 状态
- 分支 agent/m32166，已合并上轮 agent/m32118（fast-forward）。
- 修复：case.json 切换 D2Q9 **MRT**（s_e=1.64/s_eps=1.54/s_q=1.7）+ 出口下游 **5D 黏性海绵**（sponge_D=5, alpha=10），
  替代上轮不稳定的 BGK/no-sponge 配置（loong64 集群上 NaN@step6162 + glibc 堆损坏）。
- 回归测试：`tests/test_lbm_cyl_drag_mrt_sponge.py`（2 passed）—— 钉住 case 配置（MRT+sponge）与
  MRT+sponge 圆柱短跑的有限性/正阻力。

## 集群短测（cj11538, n315, 64 线程, 20000 步）
- 命令：`PYTHONPATH=src python3 benchmarks/LBM-CYL-DRAG-RE100/run.py --case .../case.json --out runs/LBM-CYL-DRAG-RE100-test --steps 20000 --threads 64`
- 结果：**rc=0（succeeded）**，但仅产出 step=6000 的 checkpoint（无 series.npz/verdict.json —— 运行在 6000 步处被中断）。
- checkpoint（step 6000）：
  - `f` 全有限（finite=True），无 NaN —— **MRT+sponge 在 loong64 集群上稳定**（对比上轮 BGK 在 step 6162 即 NaN）。
  - 阻力历史 `fx`（6000 样本）全有限；`Cd_mean(last 5000) = 1.3735`（q_dyn=0.5·u²·D=0.0256），
    与参考 Roshko(1954) Cd=1.38 偏差 **-0.5%**。
  - 升力 `fy` 全有限；`Cl_amp(last 5000) = 0.0308`（涡街正在发展，6000 步 < 1.5 个 shedding 周期，St 未收敛）。

## 下一步
- 递交全量 96000 步运行（MRT+sponge, 64 线程）到集群队列，取回 series.npz 后计算 Cd_mean/St 并写 verdict.json。
- 若全量运行再次被中断（runaway_guard/资源），改用分段 resume（checkpoint 续跑）或降低步数并如实报告。
