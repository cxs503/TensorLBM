# 交差审计 m29159（XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN）——verdict L4 落表（m29290）

## ① 案例介绍（审计对象与物理背景）

本单为 **交差核验单**（owner 2026-11-11 任务榜令：结榜要回来交差），对象是
m29159（TensorLBM，状态 succeeded，PR #3146 已 merged，提交 d0d91137d / 71555a1b2）。
m29159 的物理内容：Allen-Cahn 相场 + CSF 表面张力**力链**
（`phi -> mu(phi) -> F = mu·grad(phi)`，含动态 `F_p`/`F_v` 项与密度偏差压力形式）
的跨实现交叉验证，参考实现为 OSS `lssfau/lbmpy` 2.0
（Fakhari / van der Graaf, PhysRevE.96.053301），参考值运行时从已安装 lbmpy
源码读出（sha256 溯源，零手抄）。

审计判据（任务书）：验收三件套（run_artifacts 文件 / benchmark ref-vs-got 数值 /
repro_cmd 可执行）逐项核真；基准裁判对照 `tensor_benchmark_cases`；判级 L0–L5；
verdict 落 `tensor_maturity_verdicts`。

## ② 怎么做的（审计流程）

1. **取证**：读 m29159 mission result（tensor_dev_missions id=29159）、
   工作树 /root/tp-agent/work/m29159、tensor_reports id=26517。
2. **基准裁判**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases
   WHERE anchor_slug='XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN'` → **0 行**
   （全表 198 行，ILIKE FORCE-CHAIN/FORCE_CHAIN 亦 0 行）→ 平台基准台账无此锚点，
   基准实际在仓内 `benchmarks/cross_validation/allen_cahn_csf_force_chain/`，
   外部锚点=lbmpy（sha256 钉死）。此为**台账缺口**，非功能缺口，已写入 verdict evidence。
3. **独立复算**（不复用被审方自述）：
   - `pytest tests/test_allen_cahn_csf_integration.py tests/test_ac_csf_force_chain_m22329.py -q`
     → **20 passed in 35.42s**（5 新集成测试 + 15 既有 m22329 测试）。
   - `python3 benchmarks/cross_validation/allen_cahn_csf_force_chain/xval_m17410_allen_cahn_csf_force_chain.py --quick` 实跑
     → decision 块与提交树内 evidence JSON **逐位一致**（见 ③）。
4. **集成核验**：`src/tensorlbm/allen_cahn_lbm.py:534` 主求解器公开入口
   `allen_cahn_step_csf`（line 87 导出）在 line 579 真实调用
   `tensorlbm.phasefield.ac_csf_force_chain.ac_csf_step`，非空壳。
5. **报告核验**：tensor_reports id=26517 六段齐全（①案例介绍 ②方法与实现
   ③计算结果 ④收敛性/参数敏感性 ⑤本仓 vs OSS 差异清单 ⑥失败模式、工件与误差判定）。

## ③ 计算结果（审计复算数字，程序化注入零手抄）

复跑 decision 块（2026-12-02 审计机）vs 提交树 evidence JSON，**逐位一致**：

| 量 | 审计复跑 | 提交 evidence | 一致 |
|---|---|---|---|
| C1-planar rel_L2 central7 | 5.019786988332667e-16 | 5.019786988332667e-16 | 是 |
| C1-planar rel_L2 isotropic | 2.9180863266704633e-16 | 2.9180863266704633e-16 | 是 |
| C2-droplet rel_L2 central7 | 0.1121475310319359 | 0.1121475310319359 | 是 |
| C2-droplet rel_L2 isotropic | 1.1696360685105806e-14 | 1.1696360685105806e-14 | 是 |
| C2 sigma_err isotropic | -0.0647029242852537 | -0.0647029242852537 | 是 |
| C2 sigma_err lbmpy_self | -0.0647029242852617 | -0.0647029242852617 | 是 |
| C2 spurious_frac isotropic | 0.0005029872099073951 | 0.0005029872099073951 | 是 |

全量 10 个 case-variant（7 case × 2 算子，C5 两 sigma 变体与 C2 同网格同值）：
**9/10 在 15% 容差内**；isotropic_d3q19 全族机器精度（1e-14~1e-16）；
central7：C2 11.2%、C3-W4 11.2%、C3-W6 3.99% 通过。

## ④ 结果图

图 1（m29159 提交树工件，本审计直接引用）：C2 液滴径向力剖面 ref(lbmpy) vs
got(TensorLBM)，isotropic_d3q19 与 central7 两算子。
（本单为审计任务，无新算例；图取自被审方已提交工件，未重新生成。）

## ⑤ 注意点（审计发现）

1. **台账缺口（非阻塞）**：`tensor_benchmark_cases` 无
   `XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN` 锚点行（0/198）。任务书指定的
   「基准裁判」无法从平台表执行，改以仓内基准 + lbmpy sha256 溯源裁判。
   建议后续单把 10 个 case-variant 注册进 tensor_benchmark_cases 消此缺口。
2. **decision 块口径**：JSON decision 块仅覆盖 C1/C2 主算例
   （`central7_within_15pct: true` 指 C1/C2 子集）；C3-W3 central7 的 FAIL
   在 CSV/README 中如实列出，无粉饰。
3. **honest FAIL（如实保留）**：C3-droplet-W3 central7 rel_L2 = **20.6% > 15%**，
   归因=各向异性 7 点算子族在薄界面（W=3）上的离散偏差，非移植错误
   （同算例 isotropic 变体 6.37e-15 机器精度）。
4. 前序同锚点 verdict（m17410→L3 id=567、m17515→L3 id=595）对应更早轮次；
   本轮新增主求解器集成 + 提交树工件 + 可复现基准，级别实质提升。

## ⑥ 误差判定（逐项，显式回答是否 <3% / 是否 <15%）

| 项 | 误差 | <3%? | <15%（owner 精度标准）? |
|---|---|---|---|
| C1-planar 两算子 | ~1e-16（机器精度） | 是 | 是 |
| C2-droplet isotropic | 1.17e-14 | 是 | 是 |
| C2-droplet central7 | 11.2% | 否 | 是 |
| C3-W4 central7 | 11.2% | 否 | 是 |
| C3-W6 central7 | 3.99% | 否 | 是 |
| C3-W3 central7 | **20.6%** | 否 | **否（honest FAIL，已如实记录）** |
| C3-W3 isotropic | 6.37e-15 | 是 | 是 |
| sigma 恢复 isotropic | -6.47%（与 lbmpy 自值逐位一致=共享离散偏差） | 否 | 是 |

**判级 = L4（基准验证：完整算例 + 误差分析 + 可复现）**。
依据：真代码力链（输入→计算→输出）+ 主求解器集成（allen_cahn_step_csf 真调用，
5 项集成测试钉住）+ 完整基准算例（7 case × 2 算子，ref-vs-got 逐项误差分析，
含 1 项如实 FAIL）+ 审计独立复跑逐位一致（repro_cmd 可执行）。
附百页报告不改变级别，级别=功能实质；L4 三要素全部由审计方独立复算证实。

**verdict 已落表**：tensor_maturity_verdicts id=1042
（repo=TensorLBM, scope='m29159 XVAL-LBM-ALLEN-CAHN-CSF-FORCE-CHAIN',
mission_id=29290, level=4, verdict_by=board-audit），evidence 八键齐
（impl_files/entry/run_artifacts/tests/integration_callers/benchmark/repro_cmd/external_anchor），
待 maturity_gate 机器复核裁定（confirmed=消账 / reopened=返修）。
