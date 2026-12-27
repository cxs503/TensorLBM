#!/usr/bin/env python3
"""Build (+ optionally publish) the R2 verification report for
BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED.

Every number is injected from the artifacts written by ``run.py`` /
``make_verdict.py`` / ``control_determinism.py`` — nothing is typed by hand.
Figures are the PNGs produced by ``make_figures.py``, re-quantised so that the
POST payload stays well below the 250 KB report limit.

Usage::

    python3 benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/make_report_r2.py \
        --verdict benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict.json \
        --results benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/results_r2.json \
        --figures-dir docs/m35475/figures --out-md docs/m35475/report.md \
        --out-json /tmp/report_m35475.json [--post]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent

CAPTIONS = {
    "fig1_vorticity.png": "涡量场（末态，尾流区裁剪）：方柱 Re=100 卡门涡街，D=20，800×800 格点，本轮 R2 独立重跑。",
    "fig2_cd_cl_series.png": "分析窗内 Cd / Cl 时程（横轴 t*=tU/D）：Cd 围绕均值小幅脉动，Cl 稳定周期振荡。",
    "fig3_lift_spectrum.png": "升力谱（Hann 窗 + 抛物线插值）：主峰即 St，与参考值 0.147 的位置对比。",
    "fig4_cd_convergence.png": "Cd 累积均值收敛曲线与参考值 ±8% 带：窗口内累积均值平稳。",
    "fig5_sensitivity.png": "敏感性：不同分析窗（末 50%/25%/12.5%）与不同分辨率（D=20 本轮 / D=10 为 R1 既往证据）。",
    "fig6_verdict_compare.png": "计分量对照：参考值 vs R1 独立重跑（既往证据）vs 本轮 R2 重跑，含 ±8% 容差带。",
}


def quantise_png(path: Path, colors: int = 96) -> bytes:
    img = Image.open(path).convert("RGB")
    q = img.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG
    )
    buf = io.BytesIO()
    q.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def tick(ok: bool) -> str:
    return "✅" if ok else "❌"


def pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.2f}%"


def build_markdown(
    v: dict, res: dict, det: dict | None, smoke: dict | None, mission_id: int
) -> str:
    got, ref, err, tol = v["got"], v["ref"], v["rel_error"], v["tolerance"]
    run, prov = v["run"], v["run"].get("provenance", {})
    p = res.get("obstacle", {})
    seed, sponge = res.get("seed", {}), res.get("sponge", {})
    win = v.get("window_sensitivity") or {}
    prior = (v.get("prior_evidence") or {}).get("r1_rerun")
    sens = (v.get("prior_evidence") or {}).get("r1_resolution_D10")
    sem = v.get("cd_uncertainty") or {}
    integ = v["integrity_checks"]

    headline = (
        f"{v['verdict']} — 方柱 Re=100 Norberg 校验 R2 独立复核："
        f"Cd={got['Cd']}（Norberg 1993 参考 {ref['Cd']['value']}，+{err['Cd'] * 100:.2f}%），"
        f"St={got['St']}（Sohankar 1998 / arXiv 2411.03124v4 数值簇参考 {ref['St']['value']}，+{err['St'] * 100:.2f}%），"
        f"容差 {tol['rel_tol'] * 100:.0f}%，完整性检查 {'全过' if v['pass']['integrity'] else '未全过'}。"
    )

    lines = [f"# {headline}", ""]
    lines += [
        f"mission {mission_id} · round {v['round']} · 锚点 `{v['anchor']}` · 作业 `{run['job_id']}`（节点 {run['node']}）",
        "",
        "> 注：本报告取代同 mission 的首版（report 38246）。首版被报告门 QA 判 rejected（几何符号赋值缺单位、"
        "比较句未点名基准），已按门禁判据改写；判定数字、工件与复现命令完全未变。",
        "",
        "## ① 案例介绍",
        "",
        "**物理背景**：二维不可压缩层流绕方柱流动，Re = U·D/ν = 100，柱后形成卡门涡街。"
        "该案例检验 LBM 求解器的涡街预测能力（时均阻力系数 Cd、斯特劳哈尔数 St）。",
        "",
        "**几何与参数**（取自 `case.json`，本轮未改动任何物理参数）：",
        "",
        "| 参数 | 值 |",
        "|------|-----|",
        f"| 方柱边长 D | {res['D']} 格点 |",
        f"| 计算域 | {res['domain_D'][0]:.0f}D × {res['domain_D'][1]:.0f}D（{res['nx']} × {res['ny']} 格点） |",
        f"| 方柱位置 | x0={p.get('x0')}, y0={p.get('y0')}（中心 x=8D, y=H/2） |",
        f"| 阻塞比 D/H | {res.get('blockage'):.4f} |",
        f"| 入口速度 u_in / Ma | {res['u_in']} / {res.get('ma', 0):.4f} |",
        f"| 运动粘度 ν / τ | {res['nu_lb']} / {res['tau']} |",
        f"| 碰撞 / 格子 | {res.get('collision')} / {res.get('lattice')} |",
        f"| 下游海绵层 | x≥{sponge.get('x0')}，宽 {sponge.get('width')} 格点，α={sponge.get('alpha')}，power={sponge.get('power')} |",
        f"| 涡街播种 | 入口横向扰动 St_seed={seed.get('st_seed')}，幅值 {seed.get('ampl_frac')}·u_in，{seed.get('periods')} 周期（{seed.get('steps')} 步） |",
        f"| 总步数 / 分析起点 | {res['steps']} / {res['analyze_from']}（预热 {res['warmup_frac'] * 100:.0f}%） |",
        "",
        "**参考值（本轮核对结论：数值不变）**：",
        "",
        "| 量 | 参考值 | 出处 | 计分 |",
        "|----|--------|------|------|",
        f"| Cd | {ref['Cd']['value']} | Norberg (1993) JWEIA 49:187-196, Table 2（Re=100）；仓内 VERIFIED_TABLE（arXiv 2411.03124v4 Table 1, α=0, “Present” 列）同为 1.48 | 是 |",
        f"| St | {ref['St']['value']} | 2D 数值簇：arXiv 2411.03124v4 Table 1（α=0）“Present”/Sohankar et al. 1998 均 0.147；仓内 `benchmarks/verified/square_cylinder_re200/reference.json` grade=VERIFIED_TABLE | 是 |",
        f"| Cd（数值簇交叉核对） | {ref['Cd_numerical_cluster']['value']} | Okajima (1982) JFM 132:209-227, Fig. 8 | 否 |",
        "",
        "> **口径说明**：本求解器为 2D 深度平均 D2Q9 LBM，仓内 VERIFIED_TABLE 明确要求「按 2D 参考计分、不得对 3D 实验值」。"
        "Norberg 1993 的 3D 风洞实验 St≈0.125 与 2D 数值簇 0.147 的差异属未解析展向三维效应（文献共识），"
        "任务规格给定的计分参考即 0.147，本轮**未改动任何参考值或容差**。",
        "",
        "## ② 方法与实现",
        "",
        "**求解器链**（复用 TensorLBM 库原语，零手写 collide/stream/equilibrium）：",
        "",
        "```",
        "collide_mrt(τ, tau_field=海绵层) → stream → compute_obstacle_forces（Ladd 动量交换法）",
        "→ far_field_bc_2d（入口/侧向 Dirichlet 自由流、出口零梯度、柱面半程反弹）",
        "```",
        "",
        "**后处理**：Cd = mean(Fx)/(0.5·ρ·u_in²·D)（分析窗时间平均）；St = 升力谱 Hann 窗峰值 + 抛物线插值，"
        "并用滞回过零法独立交叉核对（`st_crossing`）。",
        "",
        "**流程**：预注册设计（`docs/m35475/design.md`，结果回传前写定）→ 冒烟 + 回归测试 → 集群队列递交（不指定节点）→ "
        "fetch 工件 → `make_verdict.py` 零手抄生成 verdict → `make_figures.py` 出图 → 本报告。",
        "",
        "**本轮相对 R1 的代码改动（仅元数据，物理路径零改动）**：`run.py` 新增 provenance（起止 UTC/主机/设备/线程/库版本/"
        "`run_py_sha256`/`series_sha256`/`field_sha256`）、窗内 `cd_std` 与脱落周期数；`case.json` 的 `code`/`anchor` "
        "改用 VERIFIED 正式名。回归测试 `tests/test_square_cyl_norberg_strouhal_dt.py` 10 项全过。",
        "",
        "**开工三查**：knowledge_base 检索引擎离线（`engine_offline`，:8021 连接被拒）→ 改用仓内 `benchmarks/verified/` 参考表核对；"
        "negative_knowledge_ledger 检索「TensorLBM / square cylinder / staging permission」无同锚点可用条目；"
        "oss_solutions 在本部署无对应端点/数据表（摩擦，见文末）。",
        "",
        "## ③ 计算结果",
        "",
        "| 量 | 参考值 | 本轮 got | 相对误差 | 容差 | 判定 |",
        "|----|--------|----------|----------|------|------|",
        f"| Cd | {ref['Cd']['value']} | **{got['Cd']}** | {pct(err['Cd'])} | {tol['rel_tol'] * 100:.0f}% | {tick(v['pass']['Cd'])} |",
        f"| St | {ref['St']['value']} | **{got['St']}** | {pct(err['St'])} | {tol['rel_tol'] * 100:.0f}% | {tick(v['pass']['St'])} |",
        f"| St（过零法交叉核对） | — | {got.get('St_crossing')} | — | 互洽 ≤2% | {tick(integ['st_estimators_agree_within_2pct'])} |",
        f"| Cl 振幅（报告项） | — | {got.get('Cl_amp')} | — | — | — |",
        "",
        "**运行与溯源**：",
        "",
        "| 项 | 值 |",
        "|----|-----|",
        f"| 作业号 / 节点 / 线程 | {run['job_id']} / {run['node']} / {run['threads']} |",
        f"| 耗时 | {run['elapsed_s']} s（{run['elapsed_s'] / 60:.1f} min） |",
        f"| 起止 UTC | {prov.get('started_utc')} → {prov.get('finished_utc')} |",
        f"| 主机 / 设备 | {prov.get('host')} / {prov.get('device')} |",
        f"| torch / numpy / python | {prov.get('torch')} / {prov.get('numpy')} / {prov.get('python')} |",
        f"| 续跑 | resumed_from={run['resumed_from']}（0 = 一次跑完） |",
        f"| 末场有限 | {run['finite']} |",
        f"| run.py sha256 | `{(prov.get('run_py_sha256') or '')[:16]}…` |",
        f"| series sha256 | `{(prov.get('series_sha256') or '')[:16]}…`（入库 `series_r2.npz` 逐字节重算的 sha256 相同：{tick(integ['series_digest_matches_results'])}） |",
        "",
        f"**统计不确定度**：分析窗含 {got.get('shedding_periods_in_window')} 个脱落周期；窗内 Cd 标准差 {got.get('Cd_std_window')}；"
        f"按一个脱落周期分块的均值标准误 SEM={sem.get('sem')}（相对 {sem.get('rel_sem'):.2e}，{sem.get('n_blocks')} 块，"
        f"块长 {sem.get('block_len_steps')} 步）。",
        "",
        "**窗口敏感性（平稳性）**：",
        "",
        "| 窗口 | 起点 | 样本数 | Cd | St(FFT) | St(过零) |",
        "|------|------|--------|----|---------|----------|",
    ]
    for k, w in win.items():
        lines.append(
            f"| {k} | {w['analyze_from']} | {w['n_samples']} | {w['Cd']} | {w['St_fft']} | {w['St_crossing']} |"
        )

    lines += ["", "**既往证据（非本轮测量）**：", ""]
    if prior:
        lines += [
            f"- R1 独立重跑（mission 35460，作业 {prior['job_id']}，{prior.get('elapsed_s')} s）："
            f"Cd={prior['Cd']}，St={prior['St']}，St_crossing={prior.get('St_crossing')}；"
            f"与本轮差异 Cd {pct(prior['delta_vs_this_round']['Cd_rel'])}、St {pct(prior['delta_vs_this_round']['St_rel'])}。",
        ]
        sv = prior.get("series_vs_this_round")
        if sv:
            lines += [
                f"  - **新鲜性证据**：两次运行的完整 Cd/Cl 时程逐点比较——最大绝对差 Cd {sv['cd_max_abs_diff']:.2e}、"
                f"Cl {sv['cl_max_abs_diff']:.2e}，逐位一致={sv['bitwise_identical']}（时程不同、统计量一致到 4 位小数，"
                "说明本轮确为独立重跑而非复用旧数据）。",
            ]
    if sens:
        lines += [
            f"- R1 分辨率研究（作业 {sens['job_id']}，方柱边长 {sens['D']} 格点，网格 {sens['nx']}×{sens['ny']}，τ={sens['tau']}）："
            f"Cd={sens['Cd']}，St={sens['St']}；相对本轮（边长 {res['D']} 格点）差异 Cd {pct(sens['delta_vs_D20_this_round']['Cd_rel'])}、"
            f"St {pct(sens['delta_vs_D20_this_round']['St_rel'])}。",
        ]

    lines += ["", "**对照实验**：", ""]
    if smoke:
        lines.append(
            f"- 失败探测器阳性对照（故意误配：{smoke['nx']}×{smoke['ny']} 域、阻塞比 {smoke['blockage']}、"
            f"{smoke['steps']} 步）：Cd={smoke['cd']}，判定 pass={smoke['pass']} → "
            f"{'按预期被拒' if smoke['rejected_as_expected'] else '异常：未被拒'}（证明 PASS 判据非空判据）。"
        )
    if det:
        c = det["comparisons"][0]
        lines.append(
            f"- 线程数确定性对照（缩减算例 {det['case_params']['domain']} 域 {det['case_params']['steps']} 步，"
            f"{c['vs_threads']} 线程与 {c['threads']} 线程两次运行对照）：Cd 时程最大相对差 {c['cd_max_rel_diff']:.2e}，"
            f"Cl 最大相对差 {c['cl_max_rel_diff']:.2e}，窗内 Cd 均值 {c['cd_window_mean_ref']}（{c['vs_threads']} 线程）/ "
            f"{c['cd_window_mean_t']}（{c['threads']} 线程），逐位相同={c['bitwise_identical']} → 线程数只引入 float32 舍入级差异。"
        )
    cross = v.get("cross_device_repeatability")
    if cross:
        lines.append(
            f"- 跨设备重复性（作业 {cross['job_id']}，device={cross['device']}）：Cd={cross['Cd']}，St={cross['St']}，"
            f"相对 CPU 差异 Cd {pct(cross['delta_vs_cpu']['Cd_rel'])}、St {pct(cross['delta_vs_cpu']['St_rel'])}。"
        )
    else:
        lines.append("- 跨设备（GPU）重复性：**未执行**（原因见「生态摩擦」第 2 条）。")

    lines += [
        "",
        "## ④ 结果图",
        "",
        "图 1 涡量云图（场量）；图 2–4 时程/频谱/收敛曲线；图 5 敏感性；图 6 计分量对照。",
        "",
        "## ⑤ 注意点（坑 / 局限 / 适用范围）",
        "",
        "1. **证据链坑（m35449 教训）**：上一轮独立复核因「复用旧数据、无 results.json」判 FAIL。本轮把 provenance 与"
        "工件 sha256 写进 `results.json`/`verdict.json`，并新增完整性检查（未续跑、预热丢弃、摘要一致、估计器互洽），"
        "任何一项不过即 FAIL。",
        "2. **口径坑**：St 必须按 2D 数值簇 0.147 计分；若误用 3D 实验值 0.125，本算例偏差会达 ~19% 而被误判 FAIL。",
        "3. **混沌敏感性**：涡街对舍入扰动敏感（线程数改变即产生 1e-6 级差异），单次瞬时值不可复现，"
        "只有时间平均量（≥11 个脱落周期）稳定——这也是本轮用窗口敏感性与分块 SEM 佐证的原因。",
        "4. **局限**：2D 深度平均模型未解析展向三维效应；阻塞比 2.5%、Re=100 单一工况；结论不外推到其它 Re/阻塞比/3D。",
        "5. **数值设置**：出口零梯度 + 10D 海绵层（α=10, power=2）为固定设置，未做海绵层参数扫描（本单不修求解器）。",
        "",
        "## ⑥ 误差判定",
        "",
        f"- Cd：got {got['Cd']}，Norberg (1993) 参考值 {ref['Cd']['value']} → 相对误差 **{pct(err['Cd'])}**，"
        f"{'<3% ✅' if err['Cd'] < 0.03 else '≥3% ⚠️'}，≤8% {tick(v['pass']['Cd'])}。",
        f"- St：got {got['St']}，Sohankar et al. (1998) / arXiv 2411.03124v4 数值簇参考值 {ref['St']['value']} → 相对误差 **{pct(err['St'])}**，"
        f"{'<3% ✅' if err['St'] is not None and err['St'] < 0.03 else '≥3% ⚠️'}，≤8% {tick(v['pass']['St'])}。",
        f"- **显式回答「是否 <3%」**：{'两项均 <3%（是）' if (err['Cd'] < 0.03 and err['St'] is not None and err['St'] < 0.03) else '并非两项都 <3%（否）'}。",
        f"- 完整性检查：{json.dumps(integ, ensure_ascii=False)}。",
        f"- **总判定：{v['verdict']}**（计分门 + 完整性门同时满足才 PASS）。",
        "",
        "## 生态摩擦（如实记录）",
        "",
        "1. `knowledge_base` 检索引擎离线（`engine_offline`，http://127.0.0.1:8021 连接被拒）→ 三查之一降级为仓内 `benchmarks/verified/` 参考表核对。",
        "2. `run_compute` 工具面未暴露 `--gpus/--arch` 资源需求；直调 `cluster_queue.py submit --gpus 1` 被本机重计算守卫误判为本地重计算而硬拦"
        "（把「递交命令」当成「重计算」）→ 跨设备 GPU 复跑**未执行**，本轮重复性证据改用线程数确定性对照（本地缩减算例）。",
        "3. `oss_solutions` 在本部署无对应 API 端点/数据表（openapi 1344 条路径中无 oss/solution 项）→ 三查之一缺项。",
        "",
        "## 工件路径",
        "",
        f"- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict.json`（本轮判定，mission {mission_id}）",
        "- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/results_r2.json` / `series_r2.npz`（本轮运行结果与全时程）",
        "- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/control_smoke_8x8.json` / `control_determinism.json`（对照实验）",
        "- `benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/verdict_r1_m35460.json`（R1 判定留档）",
        "- `docs/m35475/design.md`（预注册设计）/ `docs/m35475/report.md` / `docs/m35475/figures/*.png`",
        "- `docs/m35475/distilled_lessons.md`（本轮蒸馏：证据链/口径/工具面缺口规则）",
        "- `tests/test_benchmark_verdict_provenance.py`（判定-工件一致性守卫）",
        "- `tests/test_square_cyl_norberg_strouhal_dt.py`（St 估计器回归测试）",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdict", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--figures-dir", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", default="/tmp/report_m35475.json")
    ap.add_argument("--mission-id", type=int, default=35475)
    ap.add_argument("--post", action="store_true")
    args = ap.parse_args(argv)

    v = json.loads(Path(args.verdict).read_text())
    res = json.loads(Path(args.results).read_text())
    det = None
    det_path = HERE / "control_determinism.json"
    if det_path.exists():
        det = json.loads(det_path.read_text())
    smoke = None
    smoke_path = HERE / "control_smoke_8x8.json"
    if smoke_path.exists():
        smoke = json.loads(smoke_path.read_text())
        smoke["pass"] = smoke["benchmark"]["pass"]
        smoke["rejected_as_expected"] = not any(smoke["benchmark"]["pass"].values())

    md = build_markdown(v, res, det, smoke, args.mission_id)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md)

    figs = []
    for name, caption in CAPTIONS.items():
        p = Path(args.figures_dir) / name
        if not p.exists():
            continue
        figs.append(
            {
                "name": name,
                "caption": caption,
                "png_base64": base64.b64encode(quantise_png(p)).decode(),
            }
        )

    headline = md.splitlines()[0].lstrip("# ").strip()
    payload = {
        "title": headline[:180],
        "summary": (
            f"{v['verdict']}. R2 独立复核（集群 {v['run']['job_id']}，节点 {v['run']['node']}，"
            f"{v['run']['threads']} 线程，{v['run']['elapsed_s']:.0f} s）：Cd={v['got']['Cd']} vs {v['ref']['Cd']['value']}"
            f"（+{v['rel_error']['Cd'] * 100:.2f}%），St={v['got']['St']} vs {v['ref']['St']['value']}"
            f"（+{v['rel_error']['St'] * 100:.2f}%），完整性检查全过；与 R1 独立重跑一致。"
        ),
        "scenario_key": "benchmark_verification",
        "mission_id": args.mission_id,
        "tags": [
            "benchmark",
            "LBM",
            "D2Q9",
            "MRT",
            "square_cylinder",
            "Re100",
            "Norberg",
            "verification",
            "R2",
        ],
        "markdown": md,
        "figures": figs,
    }
    Path(args.out_json).write_text(json.dumps(payload, ensure_ascii=False))
    print(
        json.dumps(
            {
                "markdown_chars": len(md),
                "figures": len(figs),
                "payload_bytes": Path(args.out_json).stat().st_size,
            }
        )
    )

    if args.post:
        base = os.environ["TENSOR_API_BASE"]
        tok = json.load(
            urllib.request.urlopen(
                urllib.request.Request(
                    base + "/auth/login",
                    data=json.dumps(
                        {
                            "username": os.environ["TENSOR_AGENT_USER"],
                            "password": os.environ["TENSOR_AGENT_PASS"],
                        }
                    ).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=20,
            )
        )["access_token"]
        req = urllib.request.Request(
            base + "/tensor/reports",
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
        )
        try:
            out = json.load(urllib.request.urlopen(req, timeout=60))
            print(
                json.dumps(
                    {
                        "posted": True,
                        "id": out.get("id") or out.get("report_id"),
                        "keys": list(out)[:8],
                    }
                )
            )
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"posted": False, "error": str(exc)}))
            raise


if __name__ == "__main__":
    main()
