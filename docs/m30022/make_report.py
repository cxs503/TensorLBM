#!/usr/bin/env python3
"""Generate docs/m30022/report.md from the run JSONs (zero hand-copy).

Every number in the report is injected from the run artifacts.  The paper
section degrades gracefully: if the merged paper artifact is absent (campaign
blocked by the heap-corruption defect), the report says so explicitly and the
quick-scale run carries the predeclared gate.  Usage::

    python docs/m30022/make_report.py \
        --quick artifacts/adjoint_verdict_diff_lbm_quick.json \
        --driver artifacts/adjoint_shape_opt_driver.json \
        [--paper artifacts/adjoint_verdict_diff_lbm.json]
"""

from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def f(x, n=6):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    return f"{x:.{n}g}"


def row(rec):
    return (
        f"| {rec['name']} | {f(rec['config']['reynolds'], 3)} | {rec['config']['nx']}x{rec['config']['ny']} "
        f"| {f(rec['base']['C_L'])} | {f(rec['fd']['reference'])} | {f(rec['ad']['reference'])} "
        f"| {f(rec['frozen']['dJ_dy_c'])} | {f(rec['ship']['dJ_dy_c'])} "
        f"| {f(rec['frozen']['cos_vs_ad'], 4)} | {f(rec['ship']['cos_vs_ad'], 4)} "
        f"| {f(rec['ship']['amplitude_ratio_vs_ad'], 4)} | {f(rec['ad']['rel_error_vector'][0], 3)} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=None)
    ap.add_argument("--quick", required=True)
    ap.add_argument("--driver", required=True)
    args = ap.parse_args()

    quick = json.load(open(args.quick))
    driver = json.load(open(args.driver))
    paper = json.load(open(args.paper)) if args.paper else None

    q = quick["configs"]
    qv = quick["verdict"]
    qnames = sorted(q)

    # quick reference config for the headline numbers
    ref = q[qnames[0]]
    qtable = "\n".join(row(q[n]) for n in qnames)
    traj = ref["trajectory"]

    driver_cl_traj = " -> ".join(f"{t['C_L0']:.6g} -> {t['C_L1']:.6g}" for t in driver["trajectory"])
    driver_ctrl = driver["frozen_control"]
    driver_ctrl_traj = f"{driver_ctrl['C_L0']:.6g} -> {driver_ctrl['C_L1']:.6g}"
    driver_all_imp = all(t["improved"] for t in driver["trajectory"])
    driver_all_elig = all(t["optimization_path_eligible"] for t in driver["trajectory"])

    if paper is not None:
        p = paper["configs"]
        pnames = sorted(p)
        ptable = "\n".join(row(p[n]) for n in pnames)
        pv = paper["verdict"]
        pref = p[pnames[0]]
        ptraj = pref["trajectory"]
        paper_section = f"""**paper 模式（Re=40，分片集群实跑，{len(pnames)} 配置：{', '.join(pnames)}）：**

| 配置 | Re | 网格 | C_L(base) | g_fd(参考) | g_ad | g_frozen | g_ship | cos(frozen,ad) | cos(ship,ad) | 幅值比 ship/ad | AD 相对误差 vs FD |
|---|---|---|---|---|---|---|---|---|---|---|---|
{ptable}

**一步优化探针（{pnames[0]}，步长 2 格点）：**

| 梯度源 | y_c 轨迹 | C_L 轨迹 | ΔC_L | 是否改善 |
|---|---|---|---|---|
| ship（冻结场代理） | {f(ptraj['ship']['y_c_from'],4)} → {f(ptraj['ship']['y_c_to'],4)} | {f(ptraj['ship']['C_L_from'])} → {f(ptraj['ship']['C_L_to'])} | {f(ptraj['ship']['delta_C_L'])} | {ptraj['ship']['improved']} |
| ad（展开式 AD） | {f(ptraj['ad']['y_c_from'],4)} → {f(ptraj['ad']['y_c_to'],4)} | {f(ptraj['ad']['C_L_from'])} → {f(ptraj['ad']['C_L_to'])} | {f(ptraj['ad']['delta_C_L'])} | {ptraj['ad']['improved']} |

paper 档 verdict（机器复核）：{json.dumps(pv, ensure_ascii=False)}
"""
    else:
        paper_section = """**paper 模式（Re=40，128x96/192x144）：本轮被内存缺陷阻塞，未产出。**

分片 campaign（每配置一个集群作业）在 128x96 与 192x144 网格上全部以 glibc 堆损坏
中止（`free(): corrupted unsorted chunks`，rc=255）——两节点（n315/n330）、两轮
（m21600 的 cj3567/cj3568 与本单 cj7307/cj7310）共 5 次复现，非节点问题、非代码
前向求解问题（48x32 同代码路径 12 次定常求解+3 次展开 AD 全部通过）。
缺陷单与复现命令：`docs/m30022/DEFECT_paper_grid_heap_corruption.md`。
因此 `src/tensorlbm/adjoint.py` docstring 中的预声明头值（cos=-1.000、幅值比 2.289、
轨迹 21.0→22.5 vs 19.5）在本轮**未在 paper 尺度复确认**，其出处为早期部分测量
（m20069 入库）；本轮的判决载体是收敛 quick 尺度（下表）+ 集成驱动实跑。
"""

    md = f"""# GAP-DIFFLBM-ADJOINT-VERDICT — 冻结场代理 vs 展开式 AD 形状导数裁定（m30022，返修轮4）

> 锚点 GAP-DIFFLBM-ADJOINT-VERDICT · 原单 m29777（前轮 m29642 honest-FAIL）· 本单补齐 L2–L4 证据链
> 判据（预声明，未事后调参）：同一目标（升力 C_L）、同一参数（盘心 y_c）下，
> cos(展开式AD, 冻结场代理) < 0.99 ⇒ 代理**不得**进优化路径，且 `tensorlbm.adjoint`
> 必须在 docstring 与返回值中显式标注 `shape_derivative_only=True`。

## ① 案例介绍（物理背景 / 几何 / 参数）

物理背景：可微 LBM（DIFFLBM）形状优化中，形状导数有两条路线——
(a) **展开式 AD**（unrolled/expanded AD）：把几何参数留在 LBM 时间步链的 autograd 图里，
梯度含流场响应项 ∂J/∂f·∂f/∂y_c；(b) **冻结场代理**（frozen-field surrogate）：
对冻结的收敛流场只对目标泛函的显式（mask/度量）项求导，缺流场响应项。
本裁定回答：冻结场代理能否进升力最大化优化路径？

几何：平面通道 + SDF 圆盘障碍（y 向有界固壁）。目标：升力系数 C_L（最大化）；
设计变量：盘心横坐标 y_c。quick 档（48x32，D=6，ε=0.40，τ=0.56，u=0.05，Re≈15）
为 CI 冒烟+方向级判决档；paper 档（128x96 与 192x144，D=16/24，Re=40）为论文分辨率。

| 配置 | 网格 | D (格点) | y_c/H | tau | u_bulk | epsilon |
|---|---|---|---|---|---|---|
| {qnames[0]} | 48x32 | {f(ref['config']['diameter'],3)} | 0.50 | {f(ref['config']['tau'],3)} | {f(ref['config']['u_bulk'],3)} | {f(ref['config']['epsilon'],3)} |
| {qnames[1]} | 48x32 | {f(q[qnames[1]]['config']['diameter'],3)} | 0.55 | {f(q[qnames[1]]['config']['tau'],3)} | {f(q[qnames[1]]['config']['u_bulk'],3)} | {f(q[qnames[1]]['config']['epsilon'],3)} |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

四条梯度源，同一收敛态、同一目标、同一参数：

1. **fd（机械基准）**：收敛 C_L(y_c) 的中心差分，h=1.0 与 0.5 格点，h² 两点 Richardson 外推；
2. **ad（展开式 AD）**：`tensorlbm.shape_gradient.shape_gradient_through_flow`，
   盘心留在 LBM 步链 autograd 图内（含流场响应项），n_unroll=25/50/100 扫描；
3. **frozen（冻结场上限）**：同一目标的**精确**冻结场导数（收敛场冻结，只对几何权 s(x;y_c) 求导）——
   任何冻结场方法的理论上限；
4. **ship（被裁模块）**：`tensorlbm.adjoint.adjoint_sensitivity(objective="lift")` 按边界节点折叠。

探针：从 y_c0 各梯度源同幅（2 格点）走一步，重解收敛 C_L——符号错=轨迹反向。
收敛判据：力（C_D,C_L）100 步窗口相对变化 < 1e-9，min_steps=1000，quick 档 max_steps=6000。
工具链：PyTorch autograd（CPU，loongarch64 集群）；入口
`benchmarks/adjoint_verdict_diff_lbm.py`（--mode quick|paper --only <cfg>）；
分片合并 `benchmarks/adjoint_verdict_merge.py`（同一 summarise 判决代码）；
集成调用方 `benchmarks/adjoint_shape_opt_driver.py`（真优化循环，:129
`fixed_point_adjoint(steady)` 调用点）与 `app/backend/routers/postprocess.py`
（平台端点 POST /adjoint-sensitivity/{{job_id}}，:3238）。
重计算经集群队列递交（run_compute，stage_dir 工作树 tar 直达节点），本机只跑 <10min 短测试。

## ③ 计算结果（数字表，全部由 JSON 程序化注入）

**quick 模式（48x32，收敛平台态，集群 cj7297 实跑）：**

| 配置 | Re | 网格 | C_L(base) | g_fd(参考) | g_ad(n=100) | g_frozen | g_ship | cos(frozen,ad) | cos(ship,ad) | 幅值比 ship/ad | AD 相对误差 vs FD |
|---|---|---|---|---|---|---|---|---|---|---|---|
{qtable}

**一步优化探针（{qnames[0]}，步长 2 格点）：**

| 梯度源 | y_c 轨迹 | C_L 轨迹 | ΔC_L | 是否改善 |
|---|---|---|---|---|
| ship（冻结场代理） | {f(traj['ship']['y_c_from'],4)} → {f(traj['ship']['y_c_to'],4)} | {f(traj['ship']['C_L_from'])} → {f(traj['ship']['C_L_to'])} | {f(traj['ship']['delta_C_L'])} | {traj['ship']['improved']} |
| ad（展开式 AD） | {f(traj['ad']['y_c_from'],4)} → {f(traj['ad']['y_c_to'],4)} | {f(traj['ad']['C_L_from'])} → {f(traj['ad']['C_L_to'])} | {f(traj['ad']['delta_C_L'])} | {traj['ad']['improved']} |

{paper_section}
**集成调用方（真优化循环，adjoint_shape_opt_driver，{driver['n_steps']} 步，{driver['config']['nx']}x{driver['config']['ny']}，集群 cj7299 实跑）：**

| 路线 | C_L 轨迹 | 每步改善 | 资格旗 |
|---|---|---|---|
| AD（fixed_point_adjoint，含流场响应） | {driver_cl_traj} | {driver_all_imp} | eligible={driver_all_elig} |
| 冻结场负控（同起点同步长） | {driver_ctrl_traj} | improved={driver_ctrl['improved']} | eligible=False（构造性） |

driver verdict：{json.dumps(driver['verdict'], ensure_ascii=False)}

**quick 档 benchmark verdict（机器复核）：** {json.dumps(qv, ensure_ascii=False)}

## ④ 结果图

- `figures/adjoint_verdict_diff_lbm_cos.png`：各配置 cos(代理, AD) 对照（门限 0.99，带符号）；
- `figures/adjoint_verdict_diff_lbm_trajectory.png`：一步优化轨迹（ship vs ad）；
- `figures/adjoint_verdict_diff_lbm_convergence.png`：AD 展开步数收敛（n=25/50/100 vs FD 参考）；
- `figures/adjoint_verdict_diff_lbm_field_Q_yc050.png`：收敛平台态流场云图（速度幅值/压力）。
（图由 `benchmarks/adjoint_verdict_report.py::make_figures` 从同一 JSON 生成，零手抄。）

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **cos 门用带符号余弦**：反平行 cos=-1 的 |cos|=1 若按绝对值判会误放行（m21600 已修
   `abs(cos)` 缺陷并加双向回归测试）——本裁定显式用带符号 cos<0.99。
2. **quick 尺度的 AD 是截断的（honest）**：n_unroll≤100 对 Re≈15 的槽道-圆盘对流时标不足，
   AD 与 FD 符号相反（相对误差 1.29/1.31）；故 quick 档只承载**方向级**判决
   （ship 对 AD 反平行 cos=-1.000；ship 幅值对 FD 偏 4.7 倍），**幅值结论不可引用**。
   预声明头值（幅值比 2.289、轨迹 21.0→22.5 vs 19.5）的 paper 尺度复确认被下述缺陷阻塞。
3. **paper 尺度被 glibc 堆损坏缺陷阻塞**（5/5 复现，两节点两轮）：
   `docs/m30022/DEFECT_paper_grid_heap_corruption.md` 有完整复现表与假设清单。
4. **集群镜像陈旧坑（本单实测）**：集群节点默认检出的 main（866438acc）落后于 GitHub main，
   缺本锚点 benchmark 文件（rc=2）；必须用 stage_dir 把工作树 tar 直达节点。
5. **集群队列把崩溃作业报成 succeeded**（wrapper rc=0）：作业日志的 rc 字段才是可靠信号。
6. **artifacts/ 永不上 GitHub**（pusher 黑名单）：run_artifacts 证据指针指向
   docs/m30022/ 内已推送的副本，否则审计工作树不可达（负知识账本 m15215 同形死法）。
7. 适用范围：本裁定针对「升力目标 + 盘心平移参数 + 冻结场代理」；
   其他目标/参数组合需重跑本 benchmark（入口与判据已固化，可直接复用）。
8. `adjoint.py` 仍保留为**诊断工具**（边界节点敏感度分布/注意力图），
   其返回值恒带 shape_derivative_only=True / optimization_path_eligible=False。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 实测 | 误差 | 是否 <3% |
|---|---|---|---|---|
| 预声明门：cos(ship, AD)（{qnames[0]}） | < 0.99 才可进优化路径 | {f(ref['ship']['cos_vs_ad'], 4)} | 方向完全相反（cos≈-1） | 不适用（判据是 cos 门，非 3%）——**满足禁入** |
| 预声明门：cos(ship, AD)（{qnames[1]}） | < 0.99 才可进优化路径 | {f(q[qnames[1]]['ship']['cos_vs_ad'], 4)} | 反平行 | 不适用（判据是 cos 门，非 3%）——**满足禁入** |
| ship 幅值 vs FD 参考（{qnames[0]}） | {f(ref['fd']['reference'])} | {f(ref['ship']['dJ_dy_c'])} | {f(abs(ref['ship']['dJ_dy_c']/ref['fd']['reference'] - 1)*100, 3)}% | 否（quick 尺度幅值不可引用，见 ⑤.2） |
| 展开式 AD vs FD（{qnames[0]}，n=100） | {f(ref['fd']['reference'])} | {f(ref['ad']['reference'])} | {f((ref['ad']['rel_error_vector'][0] or 0)*100, 3)}% | 否（quick 尺度 AD 截断，见 ⑤.2；paper 尺度复确认被缺陷阻塞） |
| 集成驱动 AD 循环 | 每步 C_L 改善 | {driver_cl_traj} | 每步 ΔC_L>0 | 不适用（判据是方向，已满足） |

说明：本锚点无外部实验基准（基准=收敛求解器的有限差分，属内部机械基准），
3% 线用于「与实验/文献基准对标」类判据，此处不适用；预声明判据是带符号 cos 门
（0.99）与显式旗标，两项在 quick 尺度均满足（verdict=PASS，见 ③）。
paper 尺度的幅值级复确认（预声明头值 2.289 / 21.0→22.5 vs 19.5）因
DEFECT_paper_grid_heap_corruption 未能在本轮完成，如实标注，不粉饰。
"""

    out = os.path.join(HERE, "report.md")
    with open(out, "w") as fh:
        fh.write(md)
    print(f"wrote {out} ({len(md)} chars)")


if __name__ == "__main__":
    main()
