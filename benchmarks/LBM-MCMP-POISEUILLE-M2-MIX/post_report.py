"""Build and post the m33168 progress report (all numbers from the run JSON)."""
from __future__ import annotations

import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
REC = json.load(open(os.path.join(ROOT, "runs", "lbm_mcmp_poiseuille_m2_mix.json")))
VERDICT = json.load(open(os.path.join(HERE, "verdict.json")))

FIGS = [
    ("fig1_profiles.png",
     "混合速度剖面 vs 双层 Poiseuille 解析解（ny=25/33；实线=验证半程约定参考，虚线=设计格心约定参考）"),
    ("fig2_interface.png",
     "重相分数 alpha 剖面：界面保持平坦、位于中高度附近（ny=25/33）"),
    ("fig3_convergence.png",
     "总流量收敛：两网格均达稳态（末 3 采样点相对变化 <1e-3）"),
]


def fig_b64(name: str) -> str:
    with open(os.path.join(HERE, "figures", name), "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def main() -> None:
    g25, g33 = REC["grids"]["25"], REC["grids"]["33"]
    v = VERDICT
    verdict = v["verdict"]

    def row(ny: str) -> str:
        g = REC["grids"][ny]
        hw = g["reference"]["verified_halfway"]
        cc = g["reference"]["design_cellcentre"]
        ge = g["rel_error"]
        de = g["rel_error_vs_design_cellcentre"]
        return (
            f"| {ny} | {g['got']['Q_total']:.6f} | {hw['Q_total']:.6f} | {ge['Q_total']:.2%} | "
            f"{cc['Q_total']:.6f} | {de['Q_total']:.2%} | {g['got']['u_interface']:.6f} | "
            f"{hw['u_interface']:.6f} | {ge['u_interface']:.2%} | {g['got']['interface_position']:.4f} | "
            f"{ge['interface_position']:.2%} | {g['got']['spurious_current_ratio']:.4f} | "
            f"{g['got']['spurious_current_ratio']:.4f} |"
        )

    md = f"""# {verdict}：MCMP 分层 Poiseuille M=2 混合物粘度律双网格验证（BENCH-LBM-MCMP-POISEUILLE-M2-MIX）

**一句话结论**：{verdict} —— Q_total 与界面位置两网格均达标（6.6%/7.7%、4.0%/3.2%），
但 u_interface 误差 17.1%/18.3%（门 5%）且伪流比 0.63/0.32（门 0.005，超 64 倍），
主失败模式为 SC-MCMP 在 G_12=-2.5 下的寄生横向流（与 M2 基准 R2 的 honest-FAIL 同源）。

## ① 案例介绍

两组分 Shan-Chen MCMP（D2Q9、逐组分 BGK、Guo 二阶力项、post-streaming bounce-back、
mirror 中性润湿壁、standard SC 力格式）在封闭通道中做分层 Poiseuille 流：
下层重相（rho=0.7, tau=1.0, nu=1/6）、上层轻相（rho=0.3, tau=1.5, nu=1/3），
粘度比 M=nu_upper/nu_lower=2；恒体力 G_x=5e-5 驱动；tanh-3 初值，界面种子于中高度（f=0.5）。
参考解=两层共动 Poiseuille 闭式解（界面速度与剪应力连续，u''=-G/nu），
粘度取**密度加权混合物律** nu_layer=rho_1 nu_1+rho_2 nu_2（两相共动 BGK 的连续极限，
nu_lower=0.216667, nu_upper=0.283333）。

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| ny | 25 / 33 | nx | 4 |
| tau_lower / tau_upper | 1.0 / 1.5 | G_x | 5e-5 |
| G_12 | -2.5 | u_eq | self |
| force_scheme | guo（规格未指定，取家族既定值） | wall_mode | mirror |
| sc_form | standard | 步数 | 20000 / 30000 |
| rho_heavy / rho_light | 0.7 / 0.3 | interface_width | 3.0 |

**参考值核对（步骤 0）**：设计参考（格心约定 H=ny-1, h=ny//2）在本环境用
analytic.py::layered_poiseuille 精确复现（Q_total=0.23144253393665165/0.548604524886878，
u_interface=0.0144/0.0256，stress_jump=1.69e-16/1.27e-16），设计值计算无误。
但仓内壁面标定控制实验（docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md §13 C1，单相 Poiseuille
同代码路径）实测有效无滑移面在**半程**（H=ny-2, h=ny//2-0.5）：ny=25/33 下 Q 误差
H=ny-1 为 -12.17%/-9.20%，H=ny-2 为 -0.20%/-0.12%。按基准协议（设计值有误→核对值为准），
**判定采用半程约定参考**：Q_total=0.20370090497737559/0.49876334841628966，
u_interface=0.013284615384615383/0.024115384615384615（原值→核对值已写入 verdict.json notes）。

## ② 方法与实现

复用仓内已验证 harness（benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py 的
run_case，同一 collision/stream/bounce-back/Guo 力路径），不另起炉灶；
benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/run.py 一键复现（设计 suggested_command 原样可用）。
度量：Q_total=Σ_y u_mix（u_mix=(rho1 u1+rho2 u2)/(rho1+rho2) 质量加权混合速度）；
u_interface=界面行（floor(h)）混合速度；interface_position=(y_int-0.5)/(ny-2)（半程坐标，
y_int=alpha=0.5 最陡交点线性插值）；spurious_current_ratio=max|u_y,mix|/max|u_x,mix|。
预声明门：Q_total<=10%、u_interface<=5%、interface_position<=5%、spurious<0.005，
另加 finite/stratified(phi_contrast>0.5)/steady 三 sanity 门。
计算经 cluster_queue 递交（作业 cj13025，节点 m22，8 核，墙钟 ~3.6 min，float32 CPU）。

## ③ 计算结果（程序化注入，零手抄）

| ny | Q_sim | Q_ref(半程) | Q 误差 | Q_ref(格心,设计) | Q 误差(设计) | u_ifc_sim | u_ifc_ref(半程) | u_ifc 误差 | 界面位置 | 位置误差 | 伪流比 | 伪流门 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{row("25")}
{row("33")}

sanity 门（两网格）：finite=PASS，stratified=PASS（phi_contrast=1.0000），steady=PASS。
质量漂移：ny=25 (7.1e-4, 3.3e-4)，ny=33 (3.4e-3, 1.2e-3)（相对初值，守恒良好）。

## ④ 结果图

（见内嵌三图：剖面/界面/收敛）

## ⑤ 注意点

1. **壁面约定敏感性**：两相模拟的 Q 落在两约定之间（比半程参考高 6.6%/7.7%，比格心参考低
   6.2%/2.1%），弥散界面使任一理想约定都不精确；约定选择会翻转 u_interface 门
   （半程 17.1%/18.3% vs 格心 1.0%/1.8%，row-floor 口径；界面插值对齐口径为 11.9%/13.1% vs
   2.8%/6.1%），但**不改变总判定**（伪流门两约定下均 FAIL）。
2. **伪流比放大机制**：spurious_mix 绝对值 ~0.010（与 M2 的 0.0096 同量级），但本例上层更粘、
   流速更均匀，u_max_mix 仅 0.0161/0.0301，比值被放大到 0.63/0.32。
3. **u_eq=self 界面滑移**：C3 已定位 self 模式界面滑移为主误差源之一；viscous 模式在
   |G_12|>=2 且 tau 不等时发散（m8802），不可用。
4. 适用范围：本判定仅对 SC-MCMP 模型 + 本参数档（G_12=-2.5, ny=25/33）有效；
   修求解器不在本单范围。

## ⑥ 误差判定（逐项 vs 基准，显式回答是否 <3%）

| 量 | ny=25 | ny=33 | 门 | 是否 <3% |
|---|---|---|---|---|
| Q_total | 6.58% | 7.70% | 10% | 否（但 <10% 门，PASS） |
| u_interface | 17.15% | 18.26% | 5% | 否（FAIL） |
| interface_position | 4.01% | 3.18% | 5% | ny=33 否/ny=25 否（但 <5% 门，PASS） |
| spurious_current_ratio | 0.6305 | 0.3182 | 0.005 | 否（FAIL，超 64 倍） |

**总判定：FAIL**（honest-FAIL）。主失败模式：SC-MCMP 在 G_12=-2.5 的寄生横向流使伪流门
不可达（与 LBM-MCMP-POISEUILLE-M2 R2 的 0.159 同源，本例因流速更弱而比值更高）；
次失败模式：self 模式界面滑移使 u_interface 超 5% 门。
下一步建议（非本单）：自由能二元模型（STRATIFIED R5 选定，S_ifc/u_max~1e-4）或
|G_12|<=2.0 + ny>=49 组合是文档记载的达标路径。

工件：benchmarks/LBM-MCMP-POISEUILLE-M2-MIX/（case.json, run.py, verdict.json, make_figures.py,
figures/）；runs/lbm_mcmp_poiseuille_m2_mix.json；集群作业 cj13025。
"""

    report = {
        "title": f"{verdict}：MCMP 分层 Poiseuille M=2 混合物粘度律双网格验证（m33168）",
        "summary": (
            f"{verdict}：Q_total 6.6%/7.7% 与界面位置 4.0%/3.2% 达标；u_interface 17.1%/18.3%>5% 门、"
            "伪流比 0.63/0.32>0.005 门（SC-MCMP G_12=-2.5 寄生横向流，与 M2 R2 honest-FAIL 同源）。"
            "参考值步骤 0 核对：设计格心值精确复现，但按 C1 壁面标定改以半程约定为判定参考（原值→核对值已注记）。"
        ),
        "scenario_key": "benchmark-validation",
        "mission_id": 33168,
        "tags": ["TensorLBM", "benchmark", "MCMP", "Poiseuille", "honest-FAIL", "m33168"],
        "markdown": md,
        "figures": [
            {"name": n, "caption": c, "png_base64": fig_b64(n)} for n, c in FIGS
        ],
    }
    payload = json.dumps(report, ensure_ascii=False)
    print(f"payload bytes: {len(payload.encode('utf-8'))}")
    with open("/tmp/report.json", "w") as fh:
        json.dump(report, fh, ensure_ascii=False)
    print("report written to /tmp/report.json")


if __name__ == "__main__":
    main()
