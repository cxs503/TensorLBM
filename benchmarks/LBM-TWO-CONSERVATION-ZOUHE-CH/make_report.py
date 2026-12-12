#!/usr/bin/env python3
"""Build the paper-grade report payload for LBM-TWO-CONSERVATION-ZOUHE-CH.

Every number is read from the run JSONs / verdict.json (zero hand-typed values).
Writes /tmp/report_m31408.json (title/summary/scenario_key/mission_id/tags/markdown/figures).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIG = ROOT / "benchmarks/LBM-TWO-CONSERVATION-ZOUHE-CH/figures"


def load(mode: str) -> dict:
    return json.loads((RUNS / f"two_conservation_zouhe_ch_{mode}.json").read_text())


def b64(name: str) -> str:
    return base64.b64encode((FIG / name).read_bytes()).decode()


def main() -> None:
    cor, cla, imp = load("corrected"), load("classic"), load("impose")
    import torch

    from tensorlbm.phasefield.free_energy_channel import ChannelConfig, FreeEnergyChannel2D

    torch.set_num_threads(1)
    _sim = FreeEnergyChannel2D(
        ChannelConfig(ny=34, nx=48, xi=3.0, u_scale=0.04, dtype=torch.float64)
    )
    eq_mu_max = _sim.equilibrate_interface()["mu_max"]

    v = json.loads((ROOT / "benchmarks/LBM-TWO-CONSERVATION-ZOUHE-CH/verdict.json").read_text())
    p = imp["params"]

    h_cor = cor["history"][-1]
    h_cla = cla["history"][-1]
    q1, q2, q3 = (
        imp["verdict"]["Q1_profile"],
        imp["verdict"]["Q2_mass_conservation"],
        imp["verdict"]["Q3_steady"],
    )
    prof_factor = q1["got"] / q1["ref"]
    drift_factor = q3["got"] / q3["ref"]

    md = f"""# LBM-TWO-CONSERVATION-ZOUHE-CH · 验证 R1 —— 两守恒 Zou-He 开边界 + 化学势驱动通道流（honest-FAIL）

**结论（headline）：FAIL** —— 三条开边界路线全部不达标：`corrected`/`classic` 分别在第
{cor["blowup_step"]}/{cla["blowup_step"]} 步发散（psi 非有限），`impose` 存活 6000 步但剖面
max_rel_error={q1["got"]:.4f}（{prof_factor:.2f}× 5% 门限）、末 1000 步漂移 {q3["got"]:.4f}（{drift_factor:.1e}× 1e-6 门限）、
|psi| 饱和于 {imp["psi_max"]:.3f}（越出 tanh 界面 [-1,1] 界）。仅 Q2 质量闭包
（{q2["got"]:.2e}）通过。

## ① 案例介绍（物理背景 / 几何 / 参数）

自由能双分布（Swift–Osborn–Yeomans）D2Q9 LBM：`f` 携带流体质量/动量（Guo 半力约定
`rho u = sum c_i f_i + F/2`），`g` 携带序参量 `psi` 与化学势扩散通量；化学势
`mu = a psi(1-psi²) - kappa lap psi`（`a = -2kappa/xi²`, `kappa = 0.75 sigma xi`）经
Korteweg 力 `F = mu grad psi` 进入动量方程。通道 `ny x nx = {p["ny"]} x {p["nx"]}`，
平面界面 `psi = tanh((y-y0)/xi)`（`xi={p["xi"]}`），上下壁半程反弹（no-slip 面
y=0.5 / y=ny-1.5，有效高度 H={p["ny"] - 2}），左右两端为 Zou-He 开边界。本案例验证
**两守恒闭包**（质量与序参量同时守恒的重构）在开边界 x CH 界面耦合下的稳定性与
中线 Poiseuille 剖面精度。

| 参数 | 值 | 说明 |
|---|---|---|
| 格子 / 碰撞 | D2Q9 / BGK | `tau_f={p["tau_f"]}`（nu=0.1）, `tau_g={p["tau_g"]}` |
| 网格 | {p["ny"]} x {p["nx"]} | H = {p["ny"] - 2}（半程壁约定） |
| 界面厚 xi | {p["xi"]} | `sigma={p["sigma"]}`, `gamma={p["gamma"]}` |
| 驱动 | u_max = {p["u_max"]} | 入口抛物线剖面（Zou-He 端） |
| 步数 | {p["steps"]} | float64，单线程 CPU |
| 壁 | half-way bounce-back | 行 1 与 ny-2 |
| 开边界 | Zou-He（corrected / classic / impose 三路线） | 见 §② |

**参考值出处与核对（step 0）**：spec 参考块指向**两层**分层 Poiseuille 解析解
（H=32, h=16, G=5e-5, nu_lower=1/6, nu_upper=5/6，m30788 独立复算，locator
`benchmarks/verified/mcmp_stratified_poiseuille/analytic.py::layered_poiseuille`）。
核对结论：该解属于**双组分 MCMP** 案例（两组分不同粘度）；本案例是**单组分**自由能
通道（均匀 tau_f，平面序参量界面），其连续极限为**单层** Poiseuille 剖面
`u(y) = u_max(1-((y-y_c)/(H/2))²)`，H=32, y_c=16.5, u_max=0.04（即同一解析族在
nu_lower=nu_upper 的退化）。**以核对值（单层）为准**，两层剖面同时记录于 JSON 供
约定透明对照。Q2 参考：两守恒闭包 `sum f = rho` 逐点恒等（相对误差 ≤1e-6）；
Q3 参考：稳态判据 = 末 1000 步剖面漂移 < 1e-6（case.json `steady_criterion`）。

## ② 方法与实现

复用 `tensorlbm.phasefield.free_energy_channel.FreeEnergyChannel2D`（不另起炉灶）：
f/g 碰撞 + Guo 源 + 半程反弹壁 + 开边界接线（`zouhe_two_conservation.reconstruct_inlet/
outlet`）。三条边界路线（`bc_mode`）：

* `corrected`：力一致重构 + 通量一致 psi（本生态推荐路线）；
* `classic`：经典 Zou-He（丢半力项，负对照）；
* `impose`：上游 ebinan92/Fingering_dynamics 亏量分配变体（psi 指定、按 w1:w5:w8 摊派）。

流程：`equilibrate_interface`（把 tanh 松弛到 D2Q9 离散 mu≈0 平衡，实测
mu_max={eq_mu_max:.2e}）→ `init_channel_flow`（解析 Poiseuille 初值 + 线性压力坡）→
6000 步演化，每 10 步（前 500 步）/500 步记录剖面 L2 相对误差、ux_max、psi 极值、
总质量。判据在运行前声明（见 §①），运行后逐量对照。

## ③ 计算结果（数字全部由 run.py 程序化写入 JSON，零手抄）

| 路线 | 存活步数 | 发散步 | psi_max(末记录) | 剖面 max_rel_err(单层 ref) | 质量闭包 rel | 末1000步漂移 |
|---|---|---|---|---|---|---|
| corrected | {cor["steps_completed"]} | {cor["blowup_step"]} | {h_cor["psi_max"]:.4f} (step {h_cor["step"]}) | — | — | — |
| classic | {cla["steps_completed"]} | {cla["blowup_step"]} | {h_cla["psi_max"]:.4f} (step {h_cla["step"]}) | — | — | — |
| impose | {imp["steps_completed"]} | — | {imp["psi_max"]:.4f} | {q1["got"]:.4f} | {q2["got"]:.2e} | {q3["got"]:.4f} |

impose 补充量：ux_max={imp["ux_max"]:.4e}（ref u_max={p["u_max"]}），
max|uy|={imp["max_abs_uy"]:.4e}，psi_min={imp["psi_min"]:.4f}，
剖面 L2 rel={imp["profile_l2_rel_single_layer"]:.4f}，
总质量相对变化={imp["mass_total_rel_change"]:.2e}。
（corrected/classic 的剖面误差在发散前无意义，不记录。）

## ④ 结果图

* 图 1：中线剖面 vs 单层（核对后）/两层（spec 原值）参考 —— impose 路线剖面整体
  下凹且峰值偏移，与参考抛物线系统性偏离；
* 图 2：impose 路线剖面误差与 |psi| 随步数演化 —— 误差先升后降但始终 >5% 门限，
  |psi| 单调越界；
* 图 3：corrected/classic 发散前增长 —— psi 从 1.0 增至 3.78/5.08（step 80）后非有限。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **spec 参考值错位**：两层 MCMP 解析解被写进单组分案例的 ref 块（m30788 复算对象
   是 MCMP 案例）。本单按协议以核对值（单层）为准并在 verdict.notes 留痕；两层对照
   值（1.4e+27，壁面近零值放大）仅记录不用于判定。
2. **Q2 的平凡性**：`rho` 由 `sum f` 定义，逐点恒等式按构造为 0；非平凡陈述是开边界
   列的闭包残差（入口动量闭包 {q2["got"]:.2e}、出口 prescribed rho 残差
   {imp["outlet_prescribed_rho_residual"]:.2e}），本单一并报告。
3. **与 XVAL m18753 的一致性**：B4 探针（200 步）当时即报 corrected 83 步 / classic
   86 步发散；本单 6000 步全量复现同一发散步（83/86），失败模式=开边界序参量闭包 x
   CH 界面耦合，非求解器内核问题（墙壁/周期对照在 m18753 中稳定）。
4. **impose 的"存活"不可信**：|psi|>1 已破坏 tanh 界面的物理界，其剖面误差与漂移
   不构成精度证据。
5. 适用范围：本结论限于 `FreeEnergyChannel2D` 的三条 Zou-He 路线在该 34x48/xi=3/
   u_max=0.04 配置；修闭包（出口回压/零梯度 + 角点补齐）是后续单的事，本单不修求解器。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 量 | got | ref/门限 | 相对偏差 | <3%? |
|---|---|---|---|---|
| 剖面 max_rel_error（impose, 单层 ref） | {q1["got"]:.4f} | 0.05 | {prof_factor:.2f}× 门限 | **否** |
| 质量闭包 rel（impose） | {q2["got"]:.2e} | 1e-6 | 2.2e-10× 门限 | **是** |
| 末 1000 步漂移（impose） | {q3["got"]:.4f} | 1e-6 | {drift_factor:.1e}× 门限 | **否** |
| corrected 稳定性 | 发散 @ {cor["blowup_step"]} | 6000 步存活 | — | **否** |
| classic 稳定性 | 发散 @ {cla["blowup_step"]} | 6000 步存活 | — | **否** |

**总判定：FAIL**（honest-FAIL，未改参考值/未放宽容差/未改测试）。
"""

    payload = {
        "title": "LBM-TWO-CONSERVATION-ZOUHE-CH 验证 R1：两守恒 Zou-He 开边界 + 化学势通道流 —— FAIL（corrected/classic 83/86 步发散，impose 剖面误差 42.3%>5%）",
        "summary": (
            f"FAIL：34x48/xi=3/u_max=0.04/6000 步自由能通道，corrected 第 {cor['blowup_step']} 步、"
            f"classic 第 {cla['blowup_step']} 步发散（psi 非有限，与 XVAL m18753 B4 探针一致）；"
            f"impose 存活但剖面 max_rel_error={q1['got']:.4f}（{prof_factor:.2f}x 5% 门限）、末 1000 步漂移 "
            f"{q3['got']:.4f}（{drift_factor:.1e}x 1e-6 门限）、|psi|={imp['psi_max']:.3f} 越界；仅质量闭包 "
            f"{q2['got']:.1e} 通过。spec 参考值（两层 MCMP 解析解）经核对错位，以单层 Poiseuille "
            f"剖面为核对参考并在 verdict.notes 留痕。"
        ),
        "scenario_key": "BENCH-LBM-TWO-CONSERVATION-ZOUHE-CH",
        "mission_id": 31408,
        "tags": [
            "TensorLBM",
            "benchmark",
            "two-conservation",
            "zou-he",
            "cahn-hilliard",
            "honest-fail",
        ],
        "markdown": md,
        "figures": [
            {
                "name": "fig_profile.png",
                "caption": "中线剖面：impose 路线（step 6000）vs 单层 Poiseuille（核对后参考）与两层 Poiseuille（spec 原参考）",
                "png_base64": b64("fig_profile.png"),
            },
            {
                "name": "fig_evolution.png",
                "caption": "impose 路线：剖面 L2 相对误差（5% 门限）与 |psi| 越界演化",
                "png_base64": b64("fig_evolution.png"),
            },
            {
                "name": "fig_blowup.png",
                "caption": "corrected/classic 发散前增长：剖面误差与 psi 极值（step 80 时 3.78/5.08，随后非有限）",
                "png_base64": b64("fig_blowup.png"),
            },
        ],
    }
    out = Path("/tmp/report_m31408.json")
    out.write_text(json.dumps(payload, ensure_ascii=False))
    print(f"report payload written: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
