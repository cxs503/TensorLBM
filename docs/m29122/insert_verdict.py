#!/usr/bin/env python3
"""m29122 交差审计落表：m18081 CASE-RAYLEIGH-TAYLOR → tensor_maturity_verdicts (board-audit).

evidence 全部指针来自本单实测（独立复跑 / git 指针 / SQL 行 / 文件路径），不含推断值。
判级 L3（系统集成）：真代码+测试+接入主求解器包；L4 基准验证不达（无登记基准行 + 循环参考假 PASS + 线性段 honest FAIL + λ=128 未完成）。
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

DB = "tensorplatform"
MISSION_ID = 18081
LEVEL = 3  # L3 系统集成

evidence = {
    "impl_files": [
        "src/tensorlbm/rayleigh_taylor.py:98-180 (RTConfig, phase_scheme bgk/allen_cahn 校验)",
        "src/tensorlbm/rayleigh_taylor.py:286-327 (step_allen_cahn_2d + ac_parameters, 本轮新增 2-D 有界相场)",
        "src/tensorlbm/rayleigh_taylor.py:328-376 (rt_step, allen_cahn 分支)",
        "src/tensorlbm/rayleigh_taylor.py:416-434 (interface_zero_crossing 向量化)",
        "src/tensorlbm/rayleigh_taylor.py:495-583 (run_rayleigh_taylor 输入→计算→输出)",
    ],
    "entry": [
        "benchmarks/case_pool/rayleigh_taylor/run_case.py:460-465 (main, argparse --only/--quick/--out)",
        "benchmarks/case_pool/rayleigh_taylor/ref/ref_lock.py (C_2D=3.0 主 / C_2D_ALT=1.0 备 / CONVENTION_CONFLICT, 唯一真源)",
    ],
    "run_artifacts": [
        "benchmarks/case_pool/rayleigh_taylor/artifacts/round2/acceptance.json (9742 行, PR#2160 入 git, 含全量 history)",
        "benchmarks/case_pool/rayleigh_taylor/artifacts/round2/acceptance_table.md (入 git)",
        "runs/m18081/suite{1,2,3}/*/{case.json,history.csv} — 仓内 ABSENT（.gitignore 滤除, 仅存原 worker 盘）",
        "figures/CASE-RAYLEIGH-TAYLOR_round2.png — 仓内 ABSENT（figures/ gitignored）",
        "本单独立复跑工件 /tmp/rt_repro_audit/A033_l064_g2e-4/case.json (u_b=0.036642 与 acceptance.json 一致)",
    ],
    "tests": [
        "tests/test_rayleigh_taylor.py — 本单复跑 16 passed (34.75s, 含 AC2D 与 3-D 核逐位等价 / σ↔βκ 反演 / 参考速度关系)",
    ],
    "integration_callers": [
        "src/tensorlbm/mcmp_verification_surface.py:52-56,535,551 (RTConfig + run_rayleigh_taylor 实调)",
        "src/tensorlbm/sc_phasechange/rt_anchor.py:48-53,105,117,123,150,151 (RTConfig + init_rt_state + rt_step + analytic/viscous_growth_rate 实调)",
    ],
    "benchmark": {
        "registered_case": "NONE — SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='CASE-RAYLEIGH-TAYLOR' → 0 行（基准裁判无登记行可裁）",
        "ref_source": "Goncharov 2002 PRL 88:134502（经 arXiv:2009.14655 Eq.1 p.3 + arXiv:1910.03663 Fig.3 图注 p.6）；总账点名 He/Doolen/Ding（出版方 403 不可得，未引用其表）",
        "convention_conflict": "C=3（主, 2-D 专属源）vs C=1（备）；UNRESOLVED（Goncharov 2002 出版方 403）",
        "got_vs_ref": {
            "C3_primary": "4/4 FAIL (+64.1%…+100.7%) — round-3 (m23291) 对 round-2 已记录结果的复判",
            "C1_alternate": "3/4 PASS (-5.3%…+5.7%) — 但 C=1 系从本求解器自身终速反解（循环参考, 假 PASS, 见 ref_lock.py 政策注）",
            "linear_growth_rate": "-14.6%…-15.2% FAIL（>10% 门, 任务自认 honest FAIL）",
            "audit_repro_A033_l064_g2e-4": "u_b=0.036642（与 acceptance.json 一致, 可复现）, +72.2%(C=3) FAIL, sigma -14.7% FAIL, gates.all_pass=false",
        },
    },
    "repro_cmd": "python benchmarks/case_pool/rayleigh_taylor/run_case.py --only A033_l064_g2e-4 （本单实跑 rc=0, 68.3s, u_b=0.036642 可复现）",
    "external_anchor": "Goncharov 2002 PRL 88:134502（arXiv:2009.14655 Eq.1 p.3 / arXiv:1910.03663 Fig.3 图注 p.6）；He/Doolen/Ding（总账点名, 出版方 403 不可得）",
}

ev_sql = json.dumps(evidence, ensure_ascii=False).replace("'", "''")
sql = (
    "INSERT INTO tensor_maturity_verdicts "
    "(repo, scope, mission_id, level, evidence, verdict_by) VALUES "
    f"('TensorLBM', 'm18081 CASE-RAYLEIGH-TAYLOR', {MISSION_ID}, {LEVEL}, '{ev_sql}', 'board-audit') "
    "RETURNING id, level, gate_state, gate_level, gate_note;"
)

with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False, encoding="utf-8") as f:
    f.write(sql + "\n")
    sqlpath = f.name
import os
os.chmod(sqlpath, 0o644)

cmd = ["su", "postgres", "-c", f"psql -d {DB} -t -A -F '|' -f {sqlpath}"]
r = subprocess.run(cmd, capture_output=True, text=True)
print("RC:", r.returncode)
print("STDOUT:", r.stdout.strip())
print("STDERR:", r.stderr.strip()[:1200])
Path(sqlpath).unlink(missing_ok=True)
