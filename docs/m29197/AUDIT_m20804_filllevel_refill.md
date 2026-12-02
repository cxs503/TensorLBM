# 交差审计 — m20804 · XVAL-LBM-FREE-SURFACE-FILLLEVEL-RECONSTRUCT-REFIL

**审计单** m29197（board-audit）· **对象** m20804（succeeded，PR 2412 merged）· **仓** TensorLBM
**日期** 2026-12-02 · **审计人** agent/m29197（独立复跑，非作者自述）

## 1. 对象交付物（mission result + git 取证）

m20804 目标=为已合并的 waLBerla free-surface fill-level/reconstruct/refill 功能补齐「验证欠账」。
changed_files（mission result 记录）：

| 文件 | 是否在 git | 取证 |
|---|---|---|
| tests/test_free_surface_filllevel_reconstruct_refill.py（169 行，5 测试） | ✅ 在 main | commit 757e6813f「m20804: matured mission deliverables」，PR 2412 merged |
| report_m20804.json | ❌ 不在 git | `git log --all -- report_m20804.json` 0 命中；仅存于已删除工作树 /root/tp-agent/work/m20804（本机已无该目录）→ **工件丢失** |

## 2. 验收三件套逐项核验（审计独立复跑）

| 件套 | 判据 | 结果 |
|---|---|---|
| run_artifacts 文件 | 报告/运行工件真实存在 | ⚠️ 部分：测试文件在 git；report_m20804.json 未入库即丢失；无运行输出工件 |
| benchmark ref vs got | tensor_benchmark_cases 锚点行 + got 在容差内 | ❌ 缺：`SELECT ... WHERE anchor_slug='XVAL-LBM-FREE-SURFACE-FILLLEVEL-RECONSTRUCT-REFIL'` → **0 行**（表共 177 行）；m20804 交付物本身不含任何 ref-vs-got 数值（5 个测试全部是**不变量断言**：守恒 rel<1e-6、独立质量台账重构、refill PDF 有界 [0,3]、单胞界面包络、重力前沿单调） |
| repro_cmd 可执行 | 审计独立复跑 | ✅ `pytest tests/test_free_surface_filllevel_reconstruct_refill.py -x -q` → **5 passed in 8.85s**（mission 自述 5 passed 10.14s，一致） |

**报告六段**：`GET /tensor/reports?mission_id=20804` → **0 条**；mission result 自认「报告发布 curl 被安全策略拦截（未完成，需补报）」。→ 六段报告**不存在**（本单 m29197 的补报见 tensor_reports，scenario_key=board-audit-m20804）。

## 3. 实现与集成指针（evidence 真指针）

- impl：`src/tensorlbm/free_surface_lbm_2d.py:770 free_surface_step_2d`（fill-level 重构 + `refill_policy`，:829-831 fill_out=mass/rho_out 重构式）；:92 `count_direct_liquid_gas_links_2d`；:105 `init_fill_rectangular_2d`；:125 `init_flags_from_fill_2d`；:152 `total_liquid_inventory_2d`
- 集成调用方（import free_surface_lbm_2d）：`src/tensorlbm/amr_free_surface.py`、`free_surface_dispersion.py`、`free_surface_init_modes.py`、`free_surface_vof.py`、`free_surface_zalesak.py`、`lng_sloshing/campaign.py`
- 外部锚：lssfau/waLBerla free-surface fill-level-reconstruct-refill 做法（测试 docstring 声明）；M&M(1952) dam-break 参考值仅存在于同锚点兄弟单 m17768（round 1 honest FAIL：max 逐点误差 22.8%）与 m20610（round 2：a≥40 通过 15% 门，a=48 时 12.01%），**亦未登记进 tensor_benchmark_cases**

## 4. 判级（L0-L5）

**判 L1（数学/单元验证）**。

- 非 L0：交付物是真代码（5 个不变量测试），且断言的是不变量（守恒/有界/单调/包络）而非仅执行代码。
- 非 L2：m20804 未实现新功能——free_surface_lbm_2d.py 系更早单已合并，本单只补验证。
- 非 L4：无「完整算例+对参考值误差分析+可复现」三要素——本单交付物无 ref-vs-got；基准对照在同锚点兄弟单 m20610（且未登记基准表）。
- 级别=功能实质：单元级不变量验证 = L1。

## 5. 缺口与处置建议（honest，不粉饰）

1. **基准欠账**：锚点 XVAL-LBM-FREE-SURFACE-FILLLEVEL-RECONSTRUCT-REFIL 在 tensor_benchmark_cases 0 行——m20610 round 2 的 M&M(1952) 收敛表（a=32/36/40/48，max|err| 18.26/15.99/14.34/12.01%）应登记为基准行，否则该锚点永远无机器裁判。
2. **报告欠账**：m20804 报告从未发布（安全策略拦截后未补）；report_m20804.json 随工作树删除丢失。
3. 建议派补单：(a) 登记基准行；(b) 补发 m20804 报告（本单补报已覆盖审计视角，原单视角可引用本单）。

## 6. 裁定

verdict 落表：`tensor_maturity_verdicts`（repo=TensorLBM, scope='m20804 XVAL-LBM-FREE-SURFACE-FILLLEVEL-RECONSTRUCT-REFIL', level=1, verdict_by=board-audit）。
maturity_gate 自动裁定：confirmed=消账 / reopened=返修（以 gate 机器复核为准）。
