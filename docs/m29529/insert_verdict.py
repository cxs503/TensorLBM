#!/usr/bin/env python3
"""m29529 落表：m23013（LBM-P0-DROPLET）交差核验结论写入 tensor_maturity_verdicts（board-audit 席位）。

evidence 全部指针来自本单实测（verify_output.json / 文件 sha256 / SQL 行 / 复跑命令），不含推断值。
裁定 L2：L1✅ L2✅ L3❌ L4❌（3000 步基准未执行 + 无注册基准 case + PREREG 判据未达）。
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "verify_output.json").read_text(encoding="utf-8"))
CH = {c["check"]: c for c in D["checks"]}
LEVEL = D["proposed_level"]

evidence = {
    "impl_files": [
        "examples/droplet_impact.py（f6091fe4c，+210/-15）：_apply_tank_boundaries:43（底/侧壁 bounce-back+顶部压力出口）/ _make_tank_wall_mask:94 / _resolve_density_params:229（cAC 通路 ρ_h=2r/(1+r), ρ_l=2/(1+r)）/ liquid_centroid_x:346（GH408-3 语义）/ gh408_fixes metadata:397",
        "scripts/analyze_droplet_impact.py（118 行，新）",
        "tests/test_gh408_droplet_impact.py（153 行，新，10 函数）",
        "docs/m23013/PREREG.json sha256=67a3443a7958086141d182c68684b27f9b47d518810080e966b7afa671b11e87 / REPORT.md sha256=4342d7880a2e7f82426278a00928077d0d20717625bf85f8efcac5635521e0b1 / analysis_summary.json sha256=fcabed01be8c8d24e8e4e5f178284f5105cfcadd3d30849265026389709df4af",
    ],
    "entry": [
        "PYTHONPATH=src python examples/droplet_impact.py（本单在 f6091fe4c worktree 实跑 3 条命令 rc=0）",
        "PR #2597/#2720 已合并 main（merge commit f6091fe4c，2026-11-16）",
    ],
    "run_artifacts": [
        "docs/m23013/comparison_curves.png sha256=407d440c0ea520846f324d54e7ffc4ce52afae11bc1407e2de9abb1b547b8987（201943B，仓内存留唯一图）",
        "原始短跑工件 outputs/droplet_impact/gh408_short/* 随 m23013 工作树剪除丢失（/root/tp-agent/work/m23013 不存在）；数值可经 f6091fe4c 复跑重建（本单已做，10/10 位级一致）",
        "完整 3000 步（gh408_full）工件不存在：cluster_jobs 4531 节点日志 /root/tp-agent/cluster/jobs/cj4531.log sha256=d4511ae8d19437a3e77650ee2e9c7818c2821a9d2ccbccf241a76d5497eeda7e 记 rc=1 'cd: /root/tp-agent/work/m23013: Permission denied'；取回 tarball /root/tp-agent/cluster/fetch/cj4531_n330.tar.gz sha256=0ee8eb68b49c2450e3841bc72a77627e61c25fd1ed5c4524d58773c76eceb5fe（467754276B）内无 gh408_full 输出；DB state=succeeded/rc=0 与节点日志矛盾（记账不一致）",
    ],
    "tests": [
        "tests/test_gh408_droplet_impact.py：本单复跑 python3 -m pytest tests/test_gh408_droplet_impact.py -v → 11 passed in 4.23s（10 函数，1 参数化×2）",
    ],
    "integration_callers": "none（src/ app/ benchmarks/ scripts/ 中 _apply_tank_boundaries/_make_tank_wall_mask/_resolve_density_params 0 调用方；仅 example 自身+测试引用）→ L3 不达",
    "benchmark": {
        "registered_case": "tensor_benchmark_cases WHERE anchor_slug='LBM-P0-DROPLET' → 0 行（anchor_slug LIKE 'LBM-P0%' 亦 0 行）→ 基准裁判缺失，ref vs got 无法核验",
        "got_vs_ref": {
            "ref": None,
            "got": "短跑 10 项指标复现偏差 0.0%（位级一致）；质量漂移 36.5%@300步 vs PREREG <1%@3000步（超判据 36×，完整 3000 步从未跑成）；冲击峰力未报告任何数值",
            "within_tolerance": False,
            "method": "本单在 f6091fe4c worktree 实跑 3 条短跑命令 + 集群日志/tarball 取证 + SQL 基准表查询",
        },
        "prereg_criteria": {
            "mass_conservation": "FAIL（36.5% vs <1%；报告称『模型特性』，但 PR #2753 lee_lin 约定后同参数漂移 ~4.6e-17 → 可修正）",
            "impact_force_peak": "NOT_VERIFIED（无任何峰力数值）",
            "interface_morphology": "φ∈[-1.0405,1.0029] 满足 [-1.1,1.1]；形态仅定性",
            "boundary_correctness": "单测守恒通过；交付态 300 步漂移 36.5% 主因 swift 约定 φ 扩散",
        },
    },
    "repro_cmd": "PYTHONPATH=src python examples/droplet_impact.py --fast --density-ratio 5.0 --overwrite（本单实跑 rc=0，位级一致）；--nx 240 --ny 160 --radius 14 --gap 8 --water-level 100 --g 2e-5 --n-steps 300 --output-interval 150（rc=0，位级一致）；完整 3000 步 cmd 设计缺陷：cd /root/tp-agent/work/m23013 为控制机路径，节点上不存在 → cj4531 rc=1",
    "external_anchor": "Worthington(1908)/Truscott(2014)/Swift(1996)/Lee&Lin(2005) 仅文献引用，无定量对标；无注册基准 case → 不构成 L4 裁判",
    "audit_report": "docs/m29529/VERDICT_m23013.md + docs/m29529/verify_output.json + docs/m29529/fig_reported_vs_reproduced.png",
    "findings": {
        "F1_full_run_never_executed": "cj4531 节点日志 rc=1 Permission denied；tarball 无 gh408_full 工件；DB succeeded/rc=0 与节点日志矛盾",
        "F2_no_registered_benchmark": "tensor_benchmark_cases 无 LBM-P0-DROPLET 行 → 基准裁判缺失",
        "F3_mass_drift_mischaracterized": "36.5% 漂移超 PREREG 判据 36×；『模型特性』定性部分属实（swift 约定 geq_diff 项）但 #2753 lee_lin 后 ~1e-16 → 可修正；报告 §6 未回答『是否<3%』",
        "F4_impact_force_missing": "PREREG impact_force_peak 判据无任何数值支撑",
        "F5_short_artifacts_lost": "gh408_short 原始工件随工作树剪除丢失，仅 comparison_curves.png 存留",
        "F6_report_stub_in_db": "tensor_reports id=20769 正文 42 字符指针，非论文级报告",
    },
    "level_rationale": D["level_rationale"],
    "checks_not_run": D["checks_not_run"],
}

payload = json.dumps(evidence, ensure_ascii=False)
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) VALUES "
    "('TensorLBM', 'm23013 LBM-P0-DROPLET', 29529, {lvl}, $json${ev}$json$::jsonb, 'board-audit') "
    "ON CONFLICT (repo, scope, verdict_by) DO UPDATE SET level=EXCLUDED.level, evidence=EXCLUDED.evidence, "
    "mission_id=EXCLUDED.mission_id RETURNING id, level, gate_state"
).format(lvl=LEVEL, ev=payload)

fd, path = tempfile.mkstemp(suffix=".sql", dir="/tmp")
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(sql + ";\n")
os.chmod(path, 0o644)
r = subprocess.run(
    ["su", "postgres", "-c", f"psql -d tensorplatform -t -A -F '|' -f {path}"],
    capture_output=True, text=True,
)
print("rc", r.returncode)
print(r.stdout.strip())
print(r.stderr.strip()[:500])
os.unlink(path)
