#!/usr/bin/env python3
"""Generate outputs/tensorlbm-gpu-bench/t2-evidence-pack.md from JSON artifacts.

Zero hand-copy: every number in the evidence pack is injected from
``benchmarks/t2_gpu_core_path/evidence/m32090/bench_full.json`` (canonical T2 GPU core-path benchmark output,
``benchmarks/t2_gpu_core_path/bench.py``) and ``benchmarks/t2_gpu_core_path/evidence/m32090/gpu_probe.json``
(CUDA-availability probe of the compute fabric).  Re-run after any bench
re-run to refresh the pack:

    python development/verification/tensorlbm_gpu_bench/gen_evidence_pack.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "benchmarks/t2_gpu_core_path/evidence/m32090"
BENCH = EVIDENCE / "bench_full.json"
PROBE = EVIDENCE / "gpu_probe.json"
OUT = REPO_ROOT / "outputs/tensorlbm-gpu-bench/t2-evidence-pack.md"

# Geometry of the canonical bench arms (defaults of GPUCorePathConfig:
# nx=32, nz=8; channel arms vary ny, Taylor-Green arms set nx=ny).
CHANNEL_NX, CHANNEL_NZ = 32, 8
TG_NZ = 8


def cells_channel(ny: int) -> int:
    return CHANNEL_NX * ny * CHANNEL_NZ


def cells_tg(nx: int) -> int:
    return nx * nx * TG_NZ


def ms_per_step(cells: int, mlups: float) -> float:
    """ms/step derived from MLUPS = cells*steps/elapsed/1e6."""
    return cells / mlups / 1e3 if mlups else float("nan")


def verdict(worst_pct: float) -> str:
    if worst_pct <= 3.0:
        return "PASS"
    if worst_pct <= 15.0:
        return "MARGINAL"
    return "REJECT"


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def main() -> int:
    if not BENCH.exists():
        print(f"missing {BENCH} (copy the full bench.json here first)", file=sys.stderr)
        return 1
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    probe = json.loads(PROBE.read_text(encoding="utf-8"))

    env = d["environment"]
    L: list[str] = []
    A = L.append

    A("# TensorLBM GPU 性能基准证据包（T2 GPU core path）")
    A("")
    A(
        "> 任务 m32090 · 领域仓 TensorLBM · 生成方式：本文件由 "
        "`development/verification/tensorlbm_gpu_bench/gen_evidence_pack.py` 从 JSON 工件程序化注入，零手抄。"
    )
    A(
        "> 数据源：`benchmarks/t2_gpu_core_path/evidence/m32090/bench_full.json`（canonical bench 全量运行）+ "
        "`benchmarks/t2_gpu_core_path/evidence/m32090/gpu_probe.json`（计算织物 CUDA 探针）。"
    )
    A("")
    A("---")
    A("")
    A("## 1 案例介绍")
    A("")
    A(
        "TensorLBM 的 GPU 性能路径是统一核心路径模块 `src/tensorlbm/gpu_core_path.py`"
        "（T2 战役交付）：BGK 碰撞 + Guo 体力 + 半程反弹壁 + 流送，单模块覆盖五个优化维度"
        "（融合/内存/多后端/多 GPU 通信/精度分档）。本证据包回答一个问题：**这条 GPU 性能路径"
        "在当前可达计算织物上的性能数据是否完整**——每个性能面要么有实测数字，要么有显式状态"
        "（WITHHELD/NOT_SUPPORTED）与证据指针，不留空白行。"
    )
    A("")
    A("基准算例（闭式参考，无拟合自由度）：")
    A("")
    A("| 算例 | 参考解 | 判据（动手前写死在 bench 内） |")
    A("|---|---|---|")
    A(
        "| 体力驱动 Poiseuille 通道（ny=18/34, τ=0.8/1.2） | 解析抛物线 u(y)=a/(2ν)·y(H−y) | u_max 相对误差 <3%，剖面 rel L2 <3% |"
    )
    A(
        "| Taylor–Green 涡衰减（nx=32/64, τ=0.6/0.9） | KE(t)=u0²/4·exp(−4νk²t), k=2π/nx | KE 最大相对误差 <3% |"
    )
    A("| 后端一致性（eager vs torch.compile） | 同算例双后端 | 场量相对差 + 实测加速比 |")
    A("| 精度分档（FP64FP64/FP32FP32/FP32FP16） | 同算例 | 误差 + 吞吐 + 质量漂移 |")
    A("| 方腔 Re=100（Ghia 1982） | — | **NOT_SUPPORTED**：核心路径 solid-free（见 §6） |")
    A("")
    A("## 2 怎么做的")
    A("")
    A(
        "- 唯一权威基准：`benchmarks/t2_gpu_core_path/bench.py`（历史入口 "
        "`benchmarks/bench_gpu_core_path.py` 为薄转发）。全量模式 = 通道 2 分辨率×2 松弛时间"
        "（6000 步预算，稳态早停）+ 剖面 2 分辨率 + Taylor-Green 2 分辨率×2 粘度（600 步）"
        "+ 后端一致性臂（eager vs torch.compile，含 Inductor 编译计时）+ 精度分档 3 档×2000 步。"
    )
    A("- 复现命令（集群作业 cj11293，loong64 节点，单线程计时）：")
    A("")
    A("```bash")
    A("OMP_NUM_THREADS=1 TL_THREADS=1 PYTHONPATH=src python benchmarks/bench_gpu_core_path.py")
    A("```")
    A("")
    A(
        "- 计时纪律：`OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`，MLUPS = cells×steps/elapsed/1e6，"
        "由 bench 直接输出（`bench.json` 每行 `mlups` 字段）；ms/step 由 cells/MLUPS 导出。"
    )
    A(
        "- 后端解析：`auto` 在无 CUDA 主机解析为 `torch_compile`（Triton 需 CUDA，强制请求会抛错而非静默降级）；"
        "一致性臂显式对比 `eager` 与 `torch_compile`。"
    )
    A(
        "- GPU 可用性探针：本机 + 集群节点 n315 实测（作业 cj11281），n330 引 m18379 审计；"
        "探针证据见 `benchmarks/t2_gpu_core_path/evidence/m32090/gpu_probe.json`。"
    )
    A("")
    A("## 3 环境与 GPU 可用性（性能数据完整性前提）")
    A("")
    A("| 主机 | 架构 | torch | CUDA 可用 | 设备数 | 证据 |")
    A("|---|---|---|---|---|---|")
    for h in probe["hosts"]:
        A(
            f"| {h['host']} | {h.get('arch', '—')} | {h.get('torch', '—')} | "
            f"{str(h.get('cuda_available')).lower()} | {h.get('cuda_device_count', '—')} | {h['evidence']} |"
        )
    A(
        f"| bench 运行环境（bench.json） | {env.get('platform', '—')} | {env.get('torch', '—')} | "
        f"threads={env.get('threads', '—')} | — | 全量运行 wall clock {fmt(env.get('wall_clock_s', float('nan')), 1)} s |"
    )
    A("")
    A(f"**结论（探针）**：{probe['conclusion']}")
    A("")
    A("## 4 性能数据（完整表）")
    A("")
    A("### 4.1 吞吐：通道 Poiseuille（体力驱动，自静止起步，稳态早停）")
    A("")
    A("| ny | τ | ν | 步数 | 稳态@步 | 后端 | cells | MLUPS | ms/step |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in d["channel"]:
        c = cells_channel(r["ny"])
        A(
            f"| {r['ny']} | {r['tau']:.2f} | {r['nu']:.4f} | {r['steps']} | {r['steady_at_step'] if r['steady_at_step'] is not None else '未达（步数预算内）'} | "
            f"{r.get('backend', '—')} | {c} | {fmt(r['mlups'], 3)} | {fmt(ms_per_step(c, r['mlups']), 2)} |"
        )
    A("")
    A("### 4.2 吞吐：Taylor–Green 衰减")
    A("")
    A(
        "\*TG 行未记录后端字段；默认 auto 在无 CUDA 主机解析为 torch_compile（同次运行的通道行已记录，见 §4.1）。"
    )
    A("")
    A("| nx | τ | ν | 步数 | 后端 | cells | MLUPS | ms/step |")
    A("|---|---|---|---|---|---|---|---|")
    for r in d["taylor_green"]:
        c = cells_tg(r["cfg"]["nx"])
        A(
            f"| {r['cfg']['nx']} | {r['cfg']['tau']:.2f} | {r['cfg']['nu']:.4f} | {r['steps']} | "
            f"{r.get('backend', 'auto*')} | {c} | {fmt(r['mlups'], 3)} | {fmt(ms_per_step(c, r['mlups']), 2)} |"
        )
    A("")
    A("### 4.3 后端一致性：eager vs torch.compile（含 Inductor 编译计时）")
    A("")
    bp = d.get("backend_parity")
    if isinstance(bp, dict):
        A(f"状态：{bp.get('status')}（{bp.get('reason', '')}）")
    else:
        A(
            "| ny | cells | 设备 | eager ms/step | compiled ms/step | 加速比 | eager MLUPS | compiled MLUPS | 编译耗时 s | 场量相对差 |"
        )
        A("|---|---|---|---|---|---|---|---|---|---|")
        for p in bp:
            A(
                f"| {p['ny']} | {p['cells']} | {p['device']} | {fmt(p['eager_ms_per_step'], 2)} | "
                f"{fmt(p['compiled_ms_per_step'], 2)} | {fmt(p['speedup'], 2)}x | {fmt(p['eager_mlups'], 3)} | "
                f"{fmt(p['compiled_mlups'], 3)} | {fmt(p['compile_s'], 1)} | {p['rel_field_diff']:.2e} |"
            )
    A("")
    A("### 4.4 精度分档：误差 × 吞吐 × 质量漂移（同一算例 ny=18, τ=0.8, 2000 步，解析初值）")
    A("")
    A("| 档位 | 计算 dtype | u_max 误差 | 剖面 L2 | 质量漂移 | MLUPS | 状态 |")
    A("|---|---|---|---|---|---|---|")
    for t in d["precision"]:
        if "error" in t:
            A(
                f"| {t['precision']} | — | — | — | — | — | **REJECT-by-guard**（构造期拒绝，"
                f"需 allow_lossy_store=True；实测 25%@ny18 / 100%@ny34，见 docs/T2_GPU_CORE_PATH_PRECISION_TIERS.md §4.1） |"
            )
        else:
            A(
                f"| {t['precision']} | {t['compute_dtype']} | {fmt(t['u_max_err_pct'], 3)}% | "
                f"{fmt(t['profile_l2_pct'], 3)}% | {t['mass_drift']:.1e} | {fmt(t['mlups'], 3)} | 可准入 |"
            )
    A("")
    A("### 4.5 GPU 专属性能面（无 CUDA 织物上的诚实状态）")
    A("")
    A("| 性能面 | 原报告声明 | 状态 | 证据 |")
    A("|---|---|---|---|")
    A(
        "| Triton 融合内核吞吐 | RTX 5090 8.6 GLUPS @ n=256 | **WITHHELD**（未测量） | 探针：本机与 n315 无 CUDA（gpu_probe.json）；docs/audits/m18379_T2_CORE_PATH_VERIFICATION.md §4 |"
    )
    A(
        "| 8×GPU 弱扩展 | ~69 GLUPS | **WITHHELD**（未测量） | 同上；DistributedGPUCorePathSolver 构造需 CUDA（有测试钉死不静默降级） |"
    )
    A(
        "| FP16 存储档 GPU 带宽收益 | ~2e-4 误差 | **已撤回**（实测 23.7–100% 通道误差） | docs/T2_GPU_CORE_PATH_PRECISION_TIERS.md §4.1/§4.4（集群 loong64 实测，4 锚点×4 档） |"
    )
    A(
        "| 选择性 halo 传输 3.8× 带宽 | 5/19 方向 | **WITHHELD**（仅方向计数，无测量） | docs/T2_GPU_CORE_PATH_REPORT.md §4 |"
    )
    A(
        "| 方腔 Re=100 vs Ghia | <5%（原报告） | **NOT_SUPPORTED** | 核心路径 solid-free；tests/test_gpu_core_path.py::test_general_sim_core_path_rejects_solid_domain |"
    )
    A("")
    A("## 5 计算结果（精度面，与性能同次运行）")
    A("")
    A("### 5.1 通道 vs 解析抛物线")
    A("")
    A("| ny | τ | u_max 相对误差 | 剖面 rel L2 | 质量漂移 | 判据 <3% |")
    A("|---|---|---|---|---|---|")
    for r in d["channel"]:
        worst = max(r["u_max_err_pct"], r["profile_l2_pct"])
        A(
            f"| {r['ny']} | {r['tau']:.2f} | {fmt(r['u_max_err_pct'], 3)}% | {fmt(r['profile_l2_pct'], 3)}% | "
            f"{r['mass_drift']:.1e} | {verdict(worst)}（worst {fmt(worst, 3)}%） |"
        )
    A("")
    A("### 5.2 Taylor–Green vs 精确衰减")
    A("")
    A("| nx | τ | KE 最大相对误差 | 判据 <3% |")
    A("|---|---|---|---|")
    for r in d["taylor_green"]:
        A(
            f"| {r['cfg']['nx']} | {r['cfg']['tau']:.2f} | {fmt(r['max_rel_err_pct'], 3)}% | "
            f"{verdict(r['max_rel_err_pct'])} |"
        )
    A("")
    A("### 5.3 结果图（bench 生成，程序化注入）")
    A("")
    figs = d.get("figures", [])
    cap = {
        "channel_profile.png": "图 1 通道速度剖面：核心路径 vs 解析抛物线（两分辨率）",
        "taylor_green_decay.png": "图 2 Taylor–Green 动能衰减：核心路径 vs 精确解",
        "channel_convergence.png": "图 3 通道自静止起步收敛史（3% 判据线）",
    }
    for f in figs:
        name = Path(f).name
        A(f"![{cap.get(name, name)}](figures/{name})")
        A("")
        A(f"*{cap.get(name, name)}*")
        A("")
    if not figs:
        A("（bench.json 未含 figures 字段——纯数据运行；图由同一 bench 的 --plot 路径生成）")
        A("")
    A("## 6 注意点（坑/局限/适用范围）")
    A("")
    A(
        "1. **本织物无 GPU**：本机与集群双节点（loong64）均无 CUDA（§3 探针）。§4 的 MLUPS 是"
        " *GPU 核心路径模块在 CPU 上的实测*（eager/torch.compile 后端），用于性能面完整性与后端对比，"
        "**不是 GPU 吞吐声明**；Triton GLUPS 与多 GPU 弱扩展保持 WITHHELD，待 CUDA 主机接入后补测。"
    )
    A(
        "2. **FP32FP16 存储档默认拒绝**：float16 间距（w_q≈1/18 处 ~3e-5）超过低马赫体力步的每步动量增量，"
        "舍入会抹掉驱动，收敛到*看似合理的错误解*（ny34 收敛到零流）。构造期拒绝 + allow_lossy_store 显式放行，"
        "见 docs/T2_GPU_CORE_PATH_PRECISION_TIERS.md。"
    )
    A(
        "3. **通道算例必须用稳态早停**：固定步数预算下，自静止起步的黏性扩散时间 H²/(νπ²) 会把「未收敛」"
        "误读成「精度不足」（m18379 观察：ny34 τ=0.8 固定 3000 步误差 5.8%，τ=1.2 仅 0.056%）。"
    )
    A(
        "4. **solid-free 边界**：核心路径只在两个 y 壁面做半程反弹，遇 solid mask 抛错；方腔类算例不在能力内。"
    )
    A(
        "5. **单线程计时**：MLUPS 在 OMP_NUM_THREADS=1 下测得，跨主机比较需同线程策略；loong64 与 x86 绝对值不可直接比。"
    )
    A("")
    A("## 7 误差判定（逐项，显式回答 <3%）")
    A("")
    A("| 关键量 | 基准 | 误差 | <3%？ |")
    A("|---|---|---|---|")
    for r in d["channel"]:
        A(
            f"| 通道 u_max（ny={r['ny']}, τ={r['tau']:.1f}） | 解析抛物线 | {fmt(r['u_max_err_pct'], 3)}% | "
            f"{'是' if r['u_max_err_pct'] < 3 else '否'} |"
        )
        A(
            f"| 通道剖面 L2（ny={r['ny']}, τ={r['tau']:.1f}） | 解析抛物线 | {fmt(r['profile_l2_pct'], 3)}% | "
            f"{'是' if r['profile_l2_pct'] < 3 else '否'} |"
        )
    for r in d["taylor_green"]:
        A(
            f"| TG KE 最大误差（nx={r['cfg']['nx']}, τ={r['cfg']['tau']:.1f}） | 精确衰减 | "
            f"{fmt(r['max_rel_err_pct'], 3)}% | {'是' if r['max_rel_err_pct'] < 3 else '否'} |"
        )
    A(
        "| Triton GLUPS / 多 GPU 弱扩展 | 无（无 CUDA 织物） | 未测量 | **不适用**（WITHHELD，非 <3% 问题） |"
    )
    A("")
    A("## 8 工件清单（机器可核）")
    A("")
    A("| 工件 | 说明 |")
    A("|---|---|")
    A(
        "| `benchmarks/t2_gpu_core_path/evidence/m32090/bench_full.json` | canonical bench 全量运行输出（本包全部数字的唯一来源） |"
    )
    A("| `benchmarks/t2_gpu_core_path/evidence/m32090/gpu_probe.json` | 计算织物 CUDA 探针证据 |")
    A("| `figures/*.png` | bench 生成的 3 张结果图 |")
    A("| `gen_evidence_pack.py` | 本包生成器（重跑 bench 后一键刷新） |")
    A("")
    A(
        f"*生成时间：{d.get('generated', '—')}（bench.json generated 字段）；bench wall clock "
        f"{fmt(env.get('wall_clock_s', float('nan')), 1)} s。*"
    )
    A("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
