#!/usr/bin/env python3
"""m29122 交差审计落表（修正版）：m18081 CASE-RAYLEIGH-TAYLOR → tensor_maturity_verdicts (board-audit).

gate 机器复核契约（/root/tp-agent/maturity_gate.py JUDGE_SCHEME）：
  impl_files/entry/run_artifacts 逐串当字面路径做存在性检查 → 必须用干净路径（不带 :行号/描述）。
  行号/描述/审计发现放 detail 字段（gate 不核，供人读）。
判级 L3（系统集成）：真代码+测试+接入主求解器包；L4 基准验证不达（无登记基准行 + 循环参考假 PASS + 线性段 honest FAIL + λ=128 未完成）。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

DB = "tensorplatform"
VID = 954  # 本单已插入的 verdict id
LEVEL = 3  # L3 系统集成

# gate 核路径的键 → 干净路径（存在性可机器复核）
evidence = {
    "impl_files": [
        "src/tensorlbm/rayleigh_taylor.py",
    ],
    "entry": [
        "benchmarks/case_pool/rayleigh_taylor/run_case.py",
        "benchmarks/case_pool/rayleigh_taylor/ref/ref_lock.py",
    ],
    "run_artifacts": [
        "benchmarks/case_pool/rayleigh_taylor/artifacts/round2/acceptance.json",
        "benchmarks/case_pool/rayleigh_taylor/artifacts/round2/acceptance_table.md",
    ],
    "tests": [
        "tests/test_rayleigh_taylor.py",
    ],
    "integration_callers": [
        "rt_anchor",
        "mcmp_verification_surface",
    ],
    "benchmark": {
        "registered_case": "NONE — tensor_benchmark_cases WHERE anchor_slug='CASE-RAYLEIGH-TAYLOR' → 0 行（基准裁判无登记行可裁）",
        "ref_source": "Goncharov 2002 PRL 88:134502（arXiv:2009.14655 Eq.1 p.3 + arXiv:1910.03663 Fig.3 图注 p.6）；总账点名 He/Doolen/Ding（出版方 403 不可得）",
        "convention_conflict": "C=3（主, 2-D 专属源）vs C=1（备）；UNRESOLVED（Goncharov 2002 出版方 403）",
        "got_vs_ref": {
            "C3_primary": "4/4 FAIL (+64.1%…+100.7%) — round-3 (m23291) 对 round-2 已记录结果复判",
            "C1_alternate": "3/4 PASS (-5.3%…+5.7%) — 但 C=1 系从本求解器自身终速反解（循环参考, 假 PASS）",
            "linear_growth_rate": "-14.6%…-15.2% FAIL（>10% 门, 任务自认 honest FAIL）",
            "audit_repro_A033_l064_g2e-4": "u_b=0.036642（与 acceptance.json 一致, 可复现）, +72.2%(C=3) FAIL, sigma -14.7% FAIL, gates.all_pass=false",
        },
    },
    "repro_cmd": "python benchmarks/case_pool/rayleigh_taylor/run_case.py --only A033_l064_g2e-4 （本单实跑 rc=0, 68.3s, u_b=0.036642 可复现）",
    "external_anchor": "Goncharov 2002 PRL 88:134502（arXiv:2009.14655 Eq.1 p.3 / arXiv:1910.03663 Fig.3 图注 p.6）；He/Doolen/Ding（总账点名, 出版方 403 不可得）",
    # gate 不核此键；供人读的行号/描述/审计发现
    "detail": {
        "impl_files_lines": [
            "src/tensorlbm/rayleigh_taylor.py:98-180 (RTConfig, phase_scheme bgk/allen_cahn 校验)",
            "src/tensorlbm/rayleigh_taylor.py:286-327 (step_allen_cahn_2d + ac_parameters, 本轮新增 2-D 有界相场)",
            "src/tensorlbm/rayleigh_taylor.py:328-376 (rt_step, allen_cahn 分支)",
            "src/tensorlbm/rayleigh_taylor.py:416-434 (interface_zero_crossing 向量化)",
            "src/tensorlbm/rayleigh_taylor.py:495-583 (run_rayleigh_taylor 输入→计算→输出)",
        ],
        "entry_lines": [
            "benchmarks/case_pool/rayleigh_taylor/run_case.py:460-465 (main, argparse --only/--quick/--out)",
            "benchmarks/case_pool/rayleigh_taylor/ref/ref_lock.py (C_2D=3.0 主 / C_2D_ALT=1.0 备 / CONVENTION_CONFLICT, 唯一真源)",
        ],
        "run_artifacts_note": [
            "acceptance.json 9742 行, PR#2160 入 git, 含全量 history",
            "runs/m18081/suite{1,2,3}/*/{case.json,history.csv} — 仓内 ABSENT（.gitignore 滤除, 仅存原 worker 盘）",
            "figures/CASE-RAYLEIGH-TAYLOR_round2.png — 仓内 ABSENT（figures/ gitignored）",
            "本单独立复跑工件 /tmp/rt_repro_audit/A033_l064_g2e-4/case.json (u_b=0.036642 与 acceptance.json 一致)",
        ],
        "tests_note": "本单复跑 16 passed (34.75s, 含 AC2D 与 3-D 核逐位等价 / σ↔βκ 反演 / 参考速度关系)",
        "integration_callers_lines": [
            "src/tensorlbm/mcmp_verification_surface.py:52-56,535,551 (RTConfig + run_rayleigh_taylor 实调)",
            "src/tensorlbm/sc_phasechange/rt_anchor.py:48-53,105,117,123,150,151 (RTConfig + init_rt_state + rt_step + analytic/viscous_growth_rate 实调)",
        ],
        "pr": "PR#2160 (m18081) merged, head 995ca502a",
        "level_rationale": "L3=系统集成：真代码+16 测试+接入主求解器包（2 个实调调用方）；L4 不达：tensor_benchmark_cases 0 行 + 循环参考假 PASS（C=1 反解自求解器输出, round-3 复判 4/4 FAIL）+ 线性段 honest FAIL + λ=128 未完成",
    },
}

ev_sql = json.dumps(evidence, ensure_ascii=False).replace("'", "''")
sql = (
    f"UPDATE tensor_maturity_verdicts SET level={LEVEL}, evidence='{ev_sql}'::jsonb "
    f"WHERE id={VID} RETURNING id, level, gate_state;"
)

with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False, encoding="utf-8") as f:
    f.write(sql + "\n")
    sqlpath = f.name
os.chmod(sqlpath, 0o644)

cmd = ["su", "postgres", "-c", f"psql -d {DB} -t -A -F '|' -f {sqlpath}"]
r = subprocess.run(cmd, capture_output=True, text=True)
print("RC:", r.returncode)
print("STDOUT:", r.stdout.strip())
print("STDERR:", r.stderr.strip()[:1200])
Path(sqlpath).unlink(missing_ok=True)
