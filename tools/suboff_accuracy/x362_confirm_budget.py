#!/usr/bin/env python3
"""X362 · Q1 确认算配置预算表（纯计算，0 远端投递）。

任务（SUBOFF 主题板 Q1，最优先）：在给定 GPU·小时预算下，达到
「≥2 流经(FTT)热身 + ≥5 FTT 采样 + 定常三件」的最便宜路径。
本脚本只用仓内/黑板已有吞吐读数（SP0 盘点表、H8 吞吐预算 findings）做算术，
输出 SP1 可直接引用的成本表（JSON + MD）。

读数来源（全部为已归档证据，脚本内逐条标注 source；无手抄新数字）：
  [SP0] findings/SP0.md 吞吐表（L=240 CPU 三行 + GPU 三行，2000 步计时）
  [H8]  findings/H8.md：L=240 慢批 6 次 0.585–0.648 s/步(564–626 MLUPS)、
        快批 0.245–0.34 s/步；「5 FTT @ L=240 = 120,000 步」(=> 1 FTT = 24,000 步, u_in=0.01)；
        GPU 嵌套单卡读数（coarse 300x60x60, 1,952,448 cells, peak 5.26 GiB,
        0.5138 s/root-step, 3.80 MLUPS(root), 1 FTT = 5000 root steps, u_in=0.06）；
        L=240 CPU 快路径 ~1e7 cells。
  [BOARD] SUBOFF 主题板「已知事实」行：L=120 P=16 ≈0.42 s/步（批次未记录，次级行）。

口径：
  - FTT = 一个流经时间 = L/u_in 步（u_in 为格子单位入口速度，c=1 时 Ma=u_in）。
  - 需求 = 2 FTT 热身 + 5 FTT 采样 = 7 FTT（主题板 Q1 下限）；
    另给 10 FTT 敏感性（X59 fail-closed 定常门引用口径：≥8 FTT 块 + 2 FTT 热身）。
  - checkpoint 拆分：单段 ≤900 s，段数 = ceil(total_steps / floor(900 / s_per_step))。
  - 成本单位：CPU 用 节点·时（wall_s × nodes / 3600）；GPU 用 h/卡。
  - 定常三件 = 协议 §4 统计定常三件（X59 fail-closed 门为参考实现）；
    本表只算「跑完 7/10 FTT 的算力成本」，定常判定本身由确认算运行时执行。

用法：python3 tools/suboff_accuracy/x362_confirm_budget.py
输出：docs/suboff_accuracy/X362_confirm_budget.json / .md
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = REPO / "docs" / "suboff_accuracy" / "X362_confirm_budget.json"
OUT_MD = REPO / "docs" / "suboff_accuracy" / "X362_confirm_budget.md"

CHECKPOINT_SEG_S = 900.0          # 单段上限（主题板 Q1）
N_FTT_BASE = 7                    # 2 热身 + 5 采样（Q1 下限）
N_FTT_GATE = 10                   # 2 热身 + 8 FTT 块（X59 门引用口径，敏感性）

# ---------------------------------------------------------------- 读数（带来源）
READINGS = [
    # ---- CPU L=240（SP0 表，P=16，2000 步计时；1 FTT = 24,000 步 [H8]）
    dict(id="cpu_L240_fast_1n", device="cpu", L=240,
         config="fast path, 1 node, P=16", batch="fast", nodes=1,
         s_per_step=0.244847, s_per_step_range=(0.245, 0.34),
         steps_per_ftt=24000, u_in=0.01, lattice="D3Q19", gemm="GEMM fast path",
         cells="~1e7 [H8]", vram_gib=None,
         source="SP0 表行1 + H8 快批区间", secondary=False),
    dict(id="cpu_L240_slow_1n", device="cpu", L=240,
         config="fast path, 1 node, P=16", batch="slow", nodes=1,
         s_per_step=0.628251, s_per_step_range=(0.585, 0.648),
         steps_per_ftt=24000, u_in=0.01, lattice="D3Q19", gemm="GEMM fast path",
         cells="~1e7 [H8]", vram_gib=None,
         source="SP0 表行2 + H8 慢批 6 次区间", secondary=False),
    dict(id="cpu_L240_slow_2n", device="cpu", L=240,
         config="fast path, 2 nodes, P=32 (16/node)", batch="slow", nodes=2,
         s_per_step=0.384829, s_per_step_range=None,
         steps_per_ftt=24000, u_in=0.01, lattice="D3Q19", gemm="GEMM fast path",
         cells="~1e7 [H8]", vram_gib=None,
         source="SP0 表行3（2 节点整机形态；X111 已定谳该形态在队列限额内不派发，仅作账）",
         secondary=False),
    # ---- CPU L=120（主题板已知事实行；批次未记录 => 次级行，不进裁决）
    dict(id="cpu_L120_board", device="cpu", L=120,
         config="P=16（批次未记录）", batch="未记录", nodes=1,
         s_per_step=0.42, s_per_step_range=None,
         steps_per_ftt=12000, u_in=0.01, lattice="D3Q19", gemm="GEMM fast path",
         cells="未记录", vram_gib=None,
         source="BOARD 已知事实行（u_in=0.01 由 H8 L=240 锚外推，L=120 流经定义仓内未直接记录）",
         secondary=True),
    # ---- GPU（SP0 表 + H8 单卡读数）
    dict(id="gpu_L60_nested_1card", device="gpu", L=60,
         config="nested, coarse 300x60x60, 3 levels, 1 card exclusive", batch="未记录",
         nodes=1, s_per_step=0.5138, s_per_step_range=None,
         steps_per_ftt=5000, u_in=0.06, lattice="D3Q19", gemm="nested runner",
         cells="1,952,448", vram_gib=5.26,
         source="H8 GPU 单卡读数（2026-12-29T16:45Z；1 FTT=5000 root steps, u_in=0.06）",
         secondary=False),
    dict(id="gpu_L120_4lvl_3dev", device="gpu", L=120,
         config="AFF-1 four-level, finest L960, 3 devices", batch="未记录",
         nodes=1, s_per_step=27.157058, s_per_step_range=None,
         steps_per_ftt=None, u_in=None, lattice="D3Q19", gemm="4-level AMR",
         cells="未记录", vram_gib=None,
         source="SP0 表行4（流经定义未记录 => 无法折算 FTT 成本）", secondary=False),
    dict(id="gpu_L90_4lvl_1dev", device="gpu", L=90,
         config="AFF-1 four-level mixed precision, Re=1e6", batch="未记录",
         nodes=1, s_per_step=4.438118, s_per_step_range=None,
         steps_per_ftt=None, u_in=None, lattice="D3Q19", gemm="4-level AMR mixed",
         cells="未记录", vram_gib=None,
         source="SP0 表行5（流经定义未记录 => 无法折算 FTT 成本）", secondary=False),
    dict(id="gpu_L80_tournament_1dev", device="gpu", L=80,
         config="tournament cumulant, Re=1000, 1 device", batch="未记录",
         nodes=1, s_per_step=0.396615, s_per_step_range=None,
         steps_per_ftt=None, u_in=None, lattice="D3Q19", gemm="cumulant",
         cells="未记录", vram_gib=None,
         source="SP0 表行6（流经定义未记录 => 无法折算 FTT 成本）", secondary=False),
]

# prereg/X362.json 盲预测（kind=audit, target=SP1；此处转录用于对照，非新数字）
PREREG_PREDICTIONS = {
    "cpu_L240_fast_1n": {"n_ftt": 7, "unit": "node_h", "lo": 11.0, "hi": 16.0},
    "cpu_L240_slow_2n": {"n_ftt": 7, "unit": "node_h", "lo": 34.0, "hi": 38.0},
    "gpu_L60_nested_1card": {"n_ftt": 7, "unit": "h_per_card", "lo": 4.5, "hi": 5.5},
}


def cost_row(r: dict, n_ftt: int) -> dict:
    """单读数 × 单 FTT 数的成本行（纯算术）。"""
    if r["steps_per_ftt"] is None:
        return dict(reading=r["id"], n_ftt=n_ftt, total_steps=None,
                    wall_s=None, cost=None, unit=None, segments=None,
                    note="流经定义未记录，无法折算 FTT 成本")
    total_steps = n_ftt * r["steps_per_ftt"]
    wall_s = total_steps * r["s_per_step"]
    unit = "node_h" if r["device"] == "cpu" else "h_per_card"
    cost = wall_s * r["nodes"] / 3600.0
    steps_per_seg = max(1, int(math.floor(CHECKPOINT_SEG_S / r["s_per_step"])))
    segments = math.ceil(total_steps / steps_per_seg)
    out = dict(reading=r["id"], n_ftt=n_ftt, total_steps=total_steps,
               wall_s=round(wall_s, 3), cost=round(cost, 3), unit=unit,
               segments=segments, steps_per_segment=steps_per_seg, note=None)
    if r.get("s_per_step_range"):
        lo, hi = r["s_per_step_range"]
        out["cost_range"] = [round(total_steps * lo * r["nodes"] / 3600.0, 3),
                             round(total_steps * hi * r["nodes"] / 3600.0, 3)]
    return out


def build() -> dict:
    rows = []
    for r in READINGS:
        for n_ftt in (N_FTT_BASE, N_FTT_GATE):
            rows.append(cost_row(r, n_ftt))
    # 裁决：基准分辨率（L=240, ~1e7 cells）内 7-FTT 最便宜（节点·时）
    base = [x for x in rows if x["n_ftt"] == N_FTT_BASE and x["cost"] is not None
            and not next(r for r in READINGS if r["id"] == x["reading"]).get("secondary")]
    cpu_base = [x for x in base if x["unit"] == "node_h"]
    gpu_base = [x for x in base if x["unit"] == "h_per_card"]
    cheapest_cpu = min(cpu_base, key=lambda x: x["cost"])
    cheapest_gpu = min(gpu_base, key=lambda x: x["cost"]) if gpu_base else None
    # prereg 对照
    checks = []
    for rid, p in PREREG_PREDICTIONS.items():
        row = next(x for x in rows if x["reading"] == rid and x["n_ftt"] == p["n_ftt"])
        c = row["cost"]
        checks.append(dict(reading=rid, predicted=[p["lo"], p["hi"]],
                           unit=p["unit"], actual=c,
                           inside=bool(c is not None and p["lo"] <= c <= p["hi"])))
    now = datetime.now(timezone.utc).isoformat()
    return dict(
        lane="X362", task="Q1 确认算配置预算表（纯计算）", generated_at=now,
        requirements=dict(warmup_ftt=2, sampling_ftt=5, base_ftt=N_FTT_BASE,
                          gate_ftt=N_FTT_GATE,
                          stationarity="协议 §4 定常三件（X59 fail-closed 门为参考实现），确认算运行时执行",
                          checkpoint_seg_s=CHECKPOINT_SEG_S),
        readings=[{k: r[k] for k in ("id", "device", "L", "config", "batch", "nodes",
                                     "s_per_step", "s_per_step_range", "steps_per_ftt",
                                     "u_in", "lattice", "gemm", "cells", "vram_gib",
                                     "source", "secondary")} for r in READINGS],
        rows=rows,
        verdict=dict(
            cheapest_cpu_7ftt=cheapest_cpu,
            cheapest_gpu_7ftt=cheapest_gpu,
            note=("GPU L=60 嵌套（1.95M cells）墙钟最便宜但分辨率约为 L=240（~1e7 cells）的 1/5，"
                  "按 H8 口径属成本指示、非精度等价；基准分辨率裁决以 CPU 行为准。"
                  "D3Q27 无仓内吞吐读数，不可预算（缺口，留给 SP1 前补测）。"),
        ),
        prereg_check=checks,
        prereg_all_inside=all(c["inside"] for c in checks),
    )


def render_md(d: dict) -> str:
    L = []
    L.append("# X362 · Q1 确认算配置预算表（SP1 可直接引用）")
    L.append("")
    L.append(f"生成：`tools/suboff_accuracy/x362_confirm_budget.py`（纯算术，0 远端投递）· {d['generated_at']}")
    L.append("")
    L.append("## 1 需求与口径")
    req = d["requirements"]
    L.append(f"- 需求：≥{req['warmup_ftt']} FTT 热身 + ≥{req['sampling_ftt']} FTT 采样 + 定常三件"
             f"（{req['stationarity']}）；基准 {req['base_ftt']} FTT，敏感性 {req['gate_ftt']} FTT。")
    L.append(f"- checkpoint 拆分：单段 ≤{req['checkpoint_seg_s']:.0f} s。")
    L.append("- FTT = L/u_in 步；CPU 成本单位 节点·时，GPU 单位 h/卡。")
    L.append("")
    L.append("## 2 吞吐读数（全部已归档证据）")
    L.append("")
    L.append("| id | 设备 | L | 配置 | 批次 | s/步 | 1 FTT 步数 | u_in(Ma) | 格子 | 来源 |")
    L.append("|---|---|---:|---|---|---:|---:|---:|---|---|")
    for r in d["readings"]:
        rng = f"（区间 {r['s_per_step_range'][0]}–{r['s_per_step_range'][1]}）" if r["s_per_step_range"] else ""
        L.append(f"| {r['id']} | {r['device']} | {r['L']} | {r['config']} | {r['batch']} | "
                 f"{r['s_per_step']}{rng} | {r['steps_per_ftt'] if r['steps_per_ftt'] else '未记录'} | "
                 f"{r['u_in'] if r['u_in'] is not None else '未记录'} | {r['lattice']} | {r['source']} |")
    L.append("")
    L.append("## 3 成本表（7 FTT 基准 / 10 FTT 敏感性）")
    L.append("")
    L.append("| reading | FTT | 总步数 | 墙钟 s | 成本 | 单位 | checkpoint 段数 | 段内步数 |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for x in d["rows"]:
        if x["cost"] is None:
            L.append(f"| {x['reading']} | {x['n_ftt']} | — | — | — | — | — | — |")
            continue
        rng = f"（{x['cost_range'][0]}–{x['cost_range'][1]}）" if "cost_range" in x else ""
        L.append(f"| {x['reading']} | {x['n_ftt']} | {x['total_steps']} | {x['wall_s']} | "
                 f"{x['cost']}{rng} | {x['unit']} | {x['segments']} | {x['steps_per_segment']} |")
    L.append("")
    v = d["verdict"]
    cc, cg = v["cheapest_cpu_7ftt"], v["cheapest_gpu_7ftt"]
    L.append("## 4 裁决（最便宜路径）")
    L.append("")
    L.append(f"- 基准分辨率（L=240, ~1e7 cells）最便宜：**{cc['reading']}**，"
             f"7 FTT = {cc['total_steps']} 步，墙钟 {cc['wall_s']} s，成本 {cc['cost']} 节点·时，"
             f"checkpoint {cc['segments']} 段（单段 ≤900 s）。")
    if cg:
        L.append(f"- GPU 墙钟最便宜：**{cg['reading']}**，7 FTT = {cg['total_steps']} root 步，"
                 f"墙钟 {cg['wall_s']} s，成本 {cg['cost']} h/卡（peak 5.26 GiB）。")
    L.append(f"- {v['note']}")
    L.append("")
    L.append("## 5 prereg 盲预测对照（prereg/X362.json, kind=audit, target=SP1）")
    L.append("")
    L.append("| reading | 预测区间 | 实际 | 单位 | 命中 |")
    L.append("|---|---|---:|---|---|")
    for c in d["prereg_check"]:
        L.append(f"| {c['reading']} | [{c['predicted'][0]}, {c['predicted'][1]}] | {c['actual']} | "
                 f"{c['unit']} | {'是' if c['inside'] else '否'} |")
    L.append("")
    L.append(f"全部命中：{'是' if d['prereg_all_inside'] else '否'}")
    L.append("")
    L.append("## 6 缺口（如实）")
    L.append("")
    L.append("- D3Q27 无仓内吞吐读数：不可预算，SP1 前需补一次计时。")
    L.append("- GPU 4-level 三行（L=120/90/80）流经定义未记录：只能给 s/步，不能折算 FTT 成本。")
    L.append("- L=120 CPU 行（0.42 s/步）批次未记录，列为次级行，不进裁决。")
    L.append("- 2 节点整机形态（X111 定谳：队列限额内不派发）仅作账，不作推荐路径。")
    L.append("")
    L.append("结论口径：本表为偏差/成本账，非「验证通过」；确认算是否达标留给 SP1 运行与异模型验证单。")
    L.append("")
    return "\n".join(L)


def main() -> None:
    d = build()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_MD.write_text(render_md(d), encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(REPO)} and {OUT_MD.relative_to(REPO)}")
    print(f"prereg_all_inside={d['prereg_all_inside']}")


if __name__ == "__main__":
    main()
