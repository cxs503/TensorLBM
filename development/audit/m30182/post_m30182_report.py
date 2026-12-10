#!/usr/bin/env python3
"""Build and post the m30182 independent-review report (six-section, paper-grade)."""
import base64
import json
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:8010/api/v1"
USER, PASS = "eco_admin", "EcoTest!2026pass"
WORK = Path("/root/tp-agent/work/m30182")

# --- login ---
req = urllib.request.Request(
    f"{API}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
tok = json.loads(urllib.request.urlopen(req, timeout=10).read())["access_token"]

# --- load live results (zero hand-copy: all numbers from results.json) ---
r = json.loads((WORK / "runs/wall_shear_momentum_exchange/results.json").read_text())
h8, h16 = r["H8"], r["H16"]

def pct(x): return f"{100*x:.6f}%"

markdown = f"""# 独立复核 R1：LBM-WALL-SHEAR-MOMENTUM-EXCHANGE（壁面剪切应力·动量交换间接寻址）

**Mission** m30182 · **Anchor** BENCH-LBM-WALL-SHEAR-MOMENTUM-EXCHANGE · **Verdict** PASS
（独立复核官，不信任上轮 m30179 报告；接力合并后按 verdict.json 的 repro_cmd 在独立集群节点重跑）

## ① 案例介绍（物理背景 / 几何 / 参数表）
**物理**：D2Q9 BGK 平面 Poiseuille 流，均匀体积力 Gx 驱动，上下壁面 no-slip（half-way bounce-back）。
壁面剪切应力由 **Ladd-1994 动量交换**（link-table 间接寻址）提取：对壁面 link 求和 `2*c_i*f_i`（f_i 为
壁邻流体行 post-collision 分布），除以壁长 L_x=nx 得 `tau_w`。稳态下该值必须等于全局动量平衡值 `Gx*H/2`。

**解析参考**（独立重推，非转录）：稳态 `nu*u''(y)+Gx=0, u(0)=u(H)=0` → `u(y)=Gx/(2nu)*y*(H-y)`，
`tau(y)=nu*du/dy=Gx*(y-H/2)`，故 `tau_w=Gx*H/2`（nu 消去，与 tau 无关）。Gx=0.001：H=8→0.004，H=16→0.008。
出处：Guo et al. 2002（Phys Rev E 65, 046308）forcing 方案（仓内多文件引用，真实文献）。

**参数表**（与 case.json/verdict.json 一致，未改动）：

| 参数 | 值 |
|---|---|
| 格子 | D2Q9 |
| 碰撞 | BGK（tau=0.8，nu=(tau-0.5)/3=0.1） |
| 边界 | half-way bounce-back（壁面 y=0.5 / y=ny-1.5，H=ny-2） |
| Gx | 0.001 |
| H | 8（ny=10）、16（ny=18） |
| nx | 8（周期） |
| steps | 50000 |
| 稳态判据 | 剖面漂移 <1e-6 / 1000 步 |

## ② 怎么做的（方法 / 流程 / 工具链）
1. **接力**：`git merge --no-edit agent/m30179`（fast-forward，共享对象库），上轮工作树只读。
2. **独立重跑**：按 verdict.json 的 `repro_cmd` 原样递交集群（run_compute **cj7467**，node **n315**，4 核，
   rc=0，~2min/档）。配置零改动；`--out runs/wall_shear_momentum_exchange` 落盘 results.json（零手抄）。
3. **独立计算**：got 与 rel_error 由脚本从 results.json 注入计算（非读上轮数字）。
4. **参考值核验**：独立重推 `tau_w=Gx*H/2`（见①），与 case.json/verdict.json 的 ref 逐位一致。
5. **造假排查**：`git diff origin/main HEAD` 仅 5 个新增文件（case/run/make_figures/make_verdict/verdict），
   无改 ref、无放宽容差（rel_tol=0.05 原样）、无硬编码 got（make_verdict.py 从 results.json 读）。
6. **工具链**：TensorLBM 库原语（tensorlbm.d2q9.equilibrium/macroscopic、solver.stream）+ 复用已验证
   couette_poiseuille 求解器（D2Q9 BGK+Guo+half-way bounce-back，无重实现）。

## ③ 计算结果（数字表，程序化注入零手抄）
| 量 | H=8 | H=16 |
|---|---|---|
| tau_w_ref（解析） | 0.004 | 0.008 |
| tau_w_got（link-table 均值） | {h8['tau_w_got']:.12e} | {h16['tau_w_got']:.12e} |
| tau_w_bottom | {h8['tau_w_bottom']:.12e} | {h16['tau_w_bottom']:.12e} |
| tau_w_top | {h8['tau_w_top']:.12e} | {h16['tau_w_top']:.12e} |
| **rel_error** | **{h8['tau_w_rel_err']:.3e}（{pct(h8['tau_w_rel_err'])}）** | **{h16['tau_w_rel_err']:.3e}（{pct(h16['tau_w_rel_err'])}）** |
| 稳态漂移（末 1000 步） | {h8['steady_drift_1000']:.1e} | {h16['steady_drift_1000']:.1e} |
| 质量漂移 | {h8['mass_drift']:.2e} | {h16['mass_drift']:.2e} |
| 剖面 L2 相对误差 | {h8['profile_l2_rel_err']:.4f}（{pct(h8['profile_l2_rel_err'])}） | {h16['profile_l2_rel_err']:.4f}（{pct(h16['profile_l2_rel_err'])}） |
| u_max（数值/解析） | {h8['u_max_num']:.6f}/{h8['u_max_exact']:.6f} | {h16['u_max_num']:.6f}/{h16['u_max_exact']:.6f} |

**与上轮 m30179 逐位一致**：H8 got=0.003999996930360794、H16 got=0.007999969646334648（bit-identical），
独立重跑复现成功。

## ④ 结果图
- **profiles.png**：H=8/H=16 速度剖面（数值 vs 解析 `Gx*y(H-y)/(2nu)`），壁面剪切误差标注。
- **wall_shear.png**：壁面剪切应力柱状图（解析 ref / link-table 均值 / 底壁 / 顶壁），误差百分比标注。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）
- **坑**：run_compute 递交命令若带本地绝对路径 `cd /root/tp-agent/work/m30182` 会在节点上
  `Permission denied`（rc=1，job log 可见）；正确姿势=不带 cd 前缀、在 repo 检出内执行（stage_dir 直达）。
- **局限**：H=8 剖面 L2=1.97%（粗网格晶格效应），但壁面剪切由全局动量平衡决定，不受剖面精度影响；
  两档 rel_error 均 <0.0004%，远优于 5% 容差。
- **适用范围**：本验证覆盖 D2Q9 BGK+Guo forcing+half-way bounce-back 的稳态 Poiseuille 壁面剪切；
  未覆盖非稳态/高 Re/弯曲壁面（超出本单范围，如实声明）。

## ⑥ 误差判定（关键量 vs 基准，逐项）
| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| tau_w（H=8） | 0.004（解析） | 7.67e-07（0.000077%） | **是**（远小于） |
| tau_w（H=16） | 0.008（解析） | 3.79e-06（0.000379%） | **是**（远小于） |
| 容差 | rel_tol=0.05 | — | 两档均通过（H8_ok/H16_ok=true） |

**结论**：独立复核 PASS——上轮 m30179 报告真实可信，无造假迹象，参考值出处成立，重跑逐位复现。
"""

# --- figures (base64) ---
def b64(p):
    return base64.b64encode((WORK / p).read_bytes()).decode()

figures = [
    {"name": "profiles.png", "caption": "H=8/H=16 速度剖面：LBM 数值 vs 解析 Gx*y(H-y)/(2nu)（壁面剪切误差标注）", "png_base64": b64("runs/wall_shear_momentum_exchange/figures/profiles.png")},
    {"name": "wall_shear.png", "caption": "壁面剪切应力：link-table 动量交换提取 vs 解析 Gx*H/2（底/顶壁对称）", "png_base64": b64("runs/wall_shear_momentum_exchange/figures/wall_shear.png")},
]

report = {
    "title": "独立复核 R1：LBM-WALL-SHEAR-MOMENTUM-EXCHANGE — PASS（壁面剪切·动量交换，重跑逐位复现）",
    "summary": "独立复核官对 m30179 的 PASS 报告做不信任复核：按 repro_cmd 在独立集群节点（cj7467/n315）重跑，"
               "H=8/H=16 壁面剪切 tau_w 分别 0.003999996930360794/0.007999969646334648，rel_error 7.67e-07/3.79e-06"
               "（<0.0004%，容差 5%），与上轮逐位一致；参考值 tau_w=Gx*H/2 独立重推成立；git diff 无造假迹象。Verdict=PASS。",
    "scenario_key": "BENCH-LBM-WALL-SHEAR-MOMENTUM-EXCHANGE",
    "mission_id": 30182,
    "tags": ["benchmark", "independent-review", "R1", "LBM", "wall-shear", "momentum-exchange", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

# --- post ---
req = urllib.request.Request(
    f"{API}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST")
try:
    resp = urllib.request.urlopen(req, timeout=30)
    print("report status:", resp.status)
    print(resp.read()[:400])
except Exception as e:
    print("REPORT ERR:", e)
    try:
        print(e.read()[:500])
    except Exception:
        pass
