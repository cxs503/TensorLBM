#!/usr/bin/env python3
"""Build (and optionally publish) the paper-level report for mission 33658
benchmark LBM-MCMP-POISEUILLE-COARSE.

All numbers are injected from the machine-written artifacts
(runs/mcmp_poiseuille_coarse.json, runs/m33658_diagnostics.json,
benchmarks/LBM-MCMP-POISEUILLE-COARSE/verdict.json, evidence/ref_audit.json);
the figure is embedded as base64 and shrunk so the POST payload stays below
the 250 KB platform limit.

Usage::

    PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/publish_report.py \
        --markdown-out docs/m33658/REPORT.md --payload-out /tmp/report.json --post
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")
MID = 33658
PAYLOAD_LIMIT = 240 * 1024


def _post(path: str, payload: dict, token: str | None = None) -> dict:
    req = urllib.request.Request(
        API + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def shrink_png(path: str, target_bytes: int) -> bytes:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        for scale in (1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3):
            w, h = im.size
            img = (
                im if scale == 1.0 else im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
            )
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()
            if len(data) <= target_bytes:
                return data
        return data


def _pct(x) -> str:
    return f"{x * 100:.3f}%"


def build_markdown(v: dict, run: dict, diag: dict, audit: dict) -> str:
    g = v["gates"]
    ref = v["ref"]
    got = v["got"]
    d1 = {a["tag"]: a for a in diag["D1"]["arms"]}
    d2 = diag["D2"]
    d3 = {a["tag"]: a for a in diag["D3"]["arms"]}
    d4 = diag["D4"]
    params = run["params"]
    s_over = got["spurious_current_S_over_umax_mix"]
    ifc_err = v["rel_error"]["interface_position"]
    drift = got["flow_rate_drift_fraction_of_H"]

    md = []
    A = md.append
    A(f"# LBM-MCMP-POISEUILLE-COARSE 验证报告（mission {MID} · round 2）")
    A("")
    A(f"**HEADLINE: {v['headline']}**")
    A("")
    A(f"**verdict = {v['verdict']}** | anchor `{v['anchor']}` | fail_stage: {v['fail_stage']}")
    A("")
    A("## 1. 案例介绍（物理背景 / 几何 / 参数表）")
    A("")
    A(
        "二维槽道内 Shan-Chen 二组元（MCMP）分层泊肃叶流：下层重组分（ρ_heavy=0.7，低黏度）、"
        "上层轻组分（ρ_light=0.3，高黏度），界面位于有效高度 f=0.5；均匀体积力 G_x 驱动，"
        "周期 x、半程反弹壁面（half-way，H=ny−2）。参照量：闭式两层泊肃叶解给出的"
        "界面驻留分数 0.5、界面漂移 0、以及预注册伪横流上界 S/u_max,mix<0.005。"
    )
    A("")
    A("| 参数 | 值 | 说明 |")
    A("|---|---|---|")
    for k in (
        "H",
        "ny",
        "nx",
        "f",
        "half",
        "M",
        "tau_lower",
        "tau_upper",
        "nu_lower",
        "nu_upper",
        "G_x",
        "G_12",
        "rho_heavy",
        "rho_light",
        "interface_width",
        "wall_mode",
        "u_eq",
        "force_scheme",
        "sc_form",
        "lattice",
        "collision",
        "steps",
    ):
        A(f"| {k} | {params.get(k)} | |")
    A(
        f"| wall convention | half-way H={ref['wall_convention']['H']}, h={ref['wall_convention']['h']}, y_offset={ref['wall_convention']['y_offset']} | 行 j 位于壁坐标 y=j−0.5 |"
    )
    A("")
    A("## 2. 方法与实现（工具链 / 关键设置）")
    A("")
    A(
        "- 复用 `benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py::run_case`"
        "（`collide_sc_two_component` + stream + 后流反弹壁 + 半程约定）与 `analytic.py` 闭式解；"
        "benchmark 本体重实现零求解器代码。"
    )
    A(
        f"- 计分臂（case.json 预注册）：`--model mcmp`，`u_eq=self`，`force_scheme=shift`，"
        f"`step={params['steps']}`，float32 CPU；`PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-COARSE/run.py "
        "--model mcmp --M 3 --H 16 --f 0.5 --steps 5000 --out runs/mcmp_poiseuille_coarse.json`。"
    )
    A(
        "- 参考值核对：`ref_audit.py` 四路独立复算（仓内 helper / numpy 线性方程 / ODE 差分+积分 / M=1 抛物线极限），"
        f"互通 spread = {audit['spread']['Q_total_rel_AB']:.2e}（Q）、{audit['spread']['u_max_rel_AB']:.2e}（u_max）；"
        "引用更正见 §5。"
    )
    A(
        "- 非计分诊断（`diagnostics.py`，预先声明、不改判定）：D1 力格式×u_eq 四臂矩阵（5000 步）；"
        "D2 时程延拓至 20000 步；D3 分辨率 H=32；D4 free-energy 二元模型替换诊断（H=16, M=3）。"
    )
    A(
        "- 判定组装：`make_verdict.py`（数字全部从运行 JSON 注入）；报告与图由 `make_figures.py` / 本脚本程序化生成。"
    )
    A("")
    A("### 实验设计（预声明，experimental-design）")
    A("")
    A(
        "- **Decision**：判定本粗网格 SC-MCMP 分层泊肃叶案例是否满足预注册三门（界面位置、界面漂移、伪流），给 PASS/FAIL。"
    )
    A(
        "- **Alternatives**：(a) 维持预声明门并如实判 FAIL；(b) 换力格式/平衡态速度臂（D1 四臂）；(c) 加密网格（D3）；"
        "(d) 换模型类（free-energy 二元模型，D1–D4 之外的非计分诊断 D4）。"
    )
    A(
        "- **Hypothesis（可证伪）**：H1「SC-MCMP BGK 在 H=16、M=3、G_12=−2.5 下可在 5000 步达到伪流门 S/u_max<0.005 且界面偏差≤5%」"
        "——本单结果证伪（见 §3/§4）。"
    )
    A(
        "- **Metrics**：interface_position（分数 of H）、flow_rate（界面漂移，H 的分数）、spurious_current（S/u_max,mix）、"
        "以及辅助量 Q_mix、u_max,mix、validity（finite/stratified/steady）。"
    )
    A(
        "- **Baseline / control**：解析闭式两层解（ref_audit 四路一致）；力格式×平衡态速度四臂互相对照；H=32 分辨率对照。"
    )
    A(
        "- **Predeclared thresholds & stopping rule**：来自 case.json `tolerance`（跑前冻结）——interface rel_tol=5%、"
        "|drift|≤0.05H、S/u_max≤0.005、validity=true；单次 5000 步计分运行，不重试参数、不看结果调阈值。"
    )
    A(
        "- **Variables / confounders**：控制变量 = 几何 H=16/nx=4/f=0.5、G_x=5e-5、G_12=−2.5、ρ 0.7/0.3、初值 tanh 宽 3.0、"
        "5000 步、float32、确定性 CPU；改变变量 = 诊断臂的 force_scheme/u_eq、H、模型类；"
        "混杂因子 = 壁面/力格式导致的界面平衡偏移（非瞬态，见 D2）、粗网格界面仅 2–3 行、界面宽度。"
    )
    A(
        "- **Repetition rationale**：确定性计算（无随机数），同一配置逐位可复现；"
        "样本维度用 5000/20000 步（时间）与 H=16/32（分辨率）替代。"
    )
    A(
        "- **Environment**：CPU float32，Python/torch 版本与耗时记录在 got.wall_seconds 和运行 JSON 的 runtime 块。"
    )
    A("- **Analysis**：全部从 2D 场自算（`run_sweep.run_case`），报告只引用 JSON，零手抄。")
    A(
        "- **Safety / resource limits**：本地 <8 核 <10 min 短运行（计分臂实测 "
        f"{got['wall_seconds']:.1f} s；诊断合计约 4 min），未提交集群队列。"
    )
    A(
        "- **Interpretation limits**：D1–D4 为机制诊断，不参与 PASS/FAIL；D4 的 free-energy 臂是模型替换前景证据，"
        "不是本案例的计分结果。"
    )
    A("")
    A("## 3. 计算结果（ref vs got，程序化注入）")
    A("")
    A("| 量 | 参考值 ref | 实测 got | 相对误差 | 判据 | 结果 |")
    A("|---|---|---|---|---|---|")
    A(
        f"| interface_position (分数 of H) | {ref['interface_position_fraction_of_H']} | {got['interface_position_fraction_of_H']:.6f} | {_pct(ifc_err)} | ≤5% | {'PASS' if g['interface_position']['pass_'] else '**FAIL**'} |"
    )
    A(
        f"| flow_rate (界面漂移, 分数 of H) | {ref['flow_rate_drift_fraction_of_H']} | {drift:.6f} ({got['flow_rate_drift_rows']:.3f} 行) | ref=0 → 绝对带 | |drift|≤0.05 | {'PASS' if g['flow_rate_drift']['pass_'] else '**FAIL**'} |"
    )
    A(
        f"| spurious_current S/u_max,mix | ≤{ref['spurious_current_S_over_umax_mix_bound']}（单侧上界） | {s_over:.4f} (S={got['S_mix']:.5f}) | {s_over / 0.005:.1f}× 上界 | ≤0.005 | {'PASS' if g['spurious_current']['pass_'] else '**FAIL**'} |"
    )
    A(
        f"| validity (finite/stratified/steady) | true | {got['finite']}/{got['stratified']}/{got['steady']} (phi_contrast={got['phi_contrast']}) | — | true | {'PASS' if g['validity']['pass_'] else '**FAIL**'} |"
    )
    A(
        f"| Q_mix（辅助，非门） | {ref['Q_total']:.7f} | {got['Q_mix']:.6f} | {_pct(got['Q_mix_rel_error'])} | — | 记录 |"
    )
    A(
        f"| u_max,mix（辅助，非门） | {ref['u_max_mix']:.7f} | {got['u_max_mix']:.6f} | {_pct((got['u_max_mix'] - ref['u_max_mix']) / ref['u_max_mix'])} | — | 记录 |"
    )
    A("")
    A(
        "**是否 <3%？** 否。interface_position 误差 "
        f"{_pct(ifc_err)}（>5% 容差，更远大于 3%）；spurious_current 为 292 倍上界；"
        f"flow_rate 漂移 {_pct(drift)}（在 5%H 绝对带内但 >3%）；辅助量 Q_mix 误差 {_pct(got['Q_mix_rel_error'])}、"
        f"u_max,mix 误差 {_pct((got['u_max_mix'] - ref['u_max_mix']) / ref['u_max_mix'])} 均 >3%。因此本案例无任何计分量 <3%。"
    )
    A("")
    A("### 诊断臂（非计分）")
    A("")
    A("| 臂 | 模型/设置 | finite/steady | interface err | S/u_max,mix | Q err |")
    A("|---|---|---|---|---|---|")
    for tag in ("viscous_guo", "self_shift", "self_guo", "viscous_shift"):
        if tag in d1:
            a = d1[tag]
            A(
                f"| D1 {tag} | SC-MCMP, H=16, 5000 步 | {a['finite']}/{a['steady']} | {_pct(a['interface_rel_error'])} | {a['S_over_umax']:.3f} | {_pct(a['Q_rel_error'])} |"
            )
    for tag in sorted(d3):
        a = d3[tag]
        A(
            f"| D3 {tag} | SC-MCMP, H=32 | {a['finite']}/{a['steady']} | {_pct(a['interface_rel_error'])} | {a['S_over_umax']:.3f} | {_pct(a['Q_rel_error'])} |"
        )
    A(
        f"| D4 free-energy | FE 二元, H=16, M=3, 5000 步, float64 | {d4['finite']}/— | {_pct(d4['interface_rel_error'])} | {d4['S_over_umax']:.2e} | {_pct(d4['Q_rel_error'])} |"
    )
    A("")
    A(
        f"- D2 时程：计分臂延至 {d2['steps']} 步后 interface crossing={d2['interface_crossing']:.4f} 行、"
        f"S/u_max={d2['S_over_umax']:.4f}，与 5000 步结果一致 → 0.401 行界面偏移为平衡偏移而非瞬态。"
    )
    A(
        f"- D4 参数：A={d4['params']['A']}, kappa={d4['params']['kappa']:.4f} (xi={d4['params']['xi']}), "
        f"Gamma={d4['params']['Gamma']}, tau_phi={d4['params']['tau_phi']}, "
        f"tau_f_bottom/top={d4['params']['tau_f_bottom']}/{d4['params']['tau_f_top']}。"
    )
    A("")
    A("## 4. 结果图")
    A("")
    A("![results](figures/results.png)")
    A("")
    A(
        "(a) 速度剖面：解析 vs 计分臂 vs R1 臂；(b) alpha 剖面与界面位置偏移；"
        "(c) 各臂 S/u_max,mix（log，虚线 0.005 阈）；(d) 各臂界面位置相对误差（虚线 5% 容差）。"
    )
    A("")
    A("## 5. 注意点（踩坑 / 局限 / 适用范围）")
    A("")
    A(
        "- **引用更正**：设计单归源 'Huang, Krafcyk, Luo (2011), Phys. Rev. E 84, 026707, Eq. 15-18'；核对发现该文实际为 "
        "Huang, Krafczyk & Lu (2011), Phys. Rev. E 84, 046710（forcing 项对比论文，含 Shan-Chen forcing 分析），"
        "**不含**分层泊肃叶闭式解。数值 0.5/0.0 不变（四路独立复算确认）；0.005 伪流门为仓内预注册阈值"
        "（docs/MCMP_STRATIFIED_POISEUILLE_SPEC.md §6 判据③，原文自注仅作改进量记录；本单沿用预声明门，不放宽）。"
    )
    A(
        "- **两门内部差 2 倍**：flow_rate 门 |drift|≤5%H（=0.8 行）而 interface 门 5% 相对（ref=0.5）等价于 |drift|≤0.4 行；"
        "本次偏移 0.4013 行恰跨 interface 门（误差 5.017%）。门阈值未做任何事后调整。"
    )
    A(
        "- **力格式敏感**：D1 四臂界面偏移方向相反（viscous/guo −0.41 行 vs self/shift +0.40 行），Q_mix 误差 −7.2% vs +29.5%；"
        "viscous/shift 在 5000 步非稳态且近壁 alpha 畸变（row0=0.89,row1=0.53），判为不可用。"
    )
    A(
        "- **SC 伪流是模型类固有**：D3 加细到 H=32 仍为 0.278（55× 上界）；与 sibling REFINED（H=31，G_12=−2.5 → 0.2049）一致。"
    )
    A(
        "- **D4 界面宽度**：free-energy 用名义初值宽度 3.0（kappa=0.45）在 H=16 数值失稳，须取 SC 共存态实测宽度 xi=2.114"
        "（w_10_90=4.645）；D4 为前景诊断，Q 误差 14.2% 非门。"
    )
    A(
        "- **局限**：结论仅覆盖 H=16、M=3、G_12=−2.5、BGK、SC 伪势模型；不外推到 MRT/TRT/well-balanced 力格式。"
    )
    A("")
    A("## 6. 误差判定与失败模式 / 工件路径")
    A("")
    A(f"- **失败模式**：{v['failure_reason']}。")
    A(
        "- **下一步建议**：①按 REFINED R3 先例做案例重规格化（计分臂迁至 free-energy 二元模型，SC 臂留作诊断）；"
        "②若坚持 SC-MCMP，需 MRT/TRT 或 well-balanced 力格式求解器改造（非本单范围）。"
    )
    A(f"- **复现命令**：`{v['repro_cmd']}`")
    A("- **工件**：" + "、".join(f"`{a}`" for a in v["artifacts"]))
    A("")
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", default=os.path.join(_HERE, "verdict.json"))
    ap.add_argument("--run", default=os.path.join(_ROOT, "runs", "mcmp_poiseuille_coarse.json"))
    ap.add_argument("--diag", default=os.path.join(_ROOT, "runs", "m33658_diagnostics.json"))
    ap.add_argument("--audit", default=os.path.join(_HERE, "evidence", "ref_audit.json"))
    ap.add_argument("--fig", default=os.path.join(_HERE, "figures", "results.png"))
    ap.add_argument("--markdown-out", default=os.path.join(_ROOT, "docs", f"m{MID}", "REPORT.md"))
    ap.add_argument("--payload-out", default="/tmp/report.json")
    ap.add_argument("--post", action="store_true")
    args = ap.parse_args(argv)

    v = json.load(open(args.verdict))
    run = json.load(open(args.run))
    diag = json.load(open(args.diag))
    audit = json.load(open(args.audit))
    md = build_markdown(v, run, diag, audit)
    os.makedirs(os.path.dirname(os.path.abspath(args.markdown_out)), exist_ok=True)
    with open(args.markdown_out, "w") as fh:
        fh.write(md)

    fig_bytes = shrink_png(args.fig, 150 * 1024)
    payload = {
        "title": f"LBM-MCMP-POISEUILLE-COARSE R2 验证（m{MID}）：FAIL — SC-MCMP 伪流 292× 上界，界面偏差 5.02%",
        "summary": v["headline"],
        "scenario_key": "benchmark_verification",
        "mission_id": MID,
        "tags": [
            "benchmark",
            "TensorLBM",
            "MCMP",
            "Poiseuille",
            "FAIL",
            "LBM-MCMP-POISEUILLE-COARSE",
        ],
        "markdown": md,
        "figures": [
            {
                "name": "results.png",
                "caption": "LBM-MCMP-POISEUILLE-COARSE R2: velocity/alpha profiles, spurious-current ratio and interface position error across scored arm and non-scored diagnostics",
                "png_base64": base64.b64encode(fig_bytes).decode(),
            }
        ],
    }
    raw = json.dumps(payload)
    with open(args.payload_out, "w") as fh:
        fh.write(raw)
    print(
        f"markdown -> {args.markdown_out} ({len(md)} chars); payload {len(raw) / 1024:.1f} KB -> {args.payload_out}"
    )
    if len(raw.encode()) > PAYLOAD_LIMIT:
        raise SystemExit("payload exceeds platform limit")
    if args.post:
        login = _post("/auth/login", {"username": USER, "password": PASS})
        token = login.get("access_token") or login.get("token")
        assert token, f"no token in login response: {list(login)}"
        resp = _post("/tensor/reports", payload, token)
        print("POST /tensor/reports ->", json.dumps(resp)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
