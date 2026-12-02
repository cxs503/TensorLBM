#!/usr/bin/env python3
"""m29401 落表：m18090 交差核验 verdict 写入 tensor_maturity_verdicts（board-audit 席位）。

evidence 全部指针来自本单实测（git 取证 / postgres 直连 SQL / 独立冒烟复跑），不含推断值。
"""
from __future__ import annotations

import json
import os
import subprocess

LEVEL = 2
EVIDENCE = {
    "impl_files": [
        "src/tensorlbm/contact_angle_inversion/__init__.py:1-52（公开 API calibrate/invert/forward，merged 4ce16b84c）",
        "src/tensorlbm/contact_angle_inversion/calibration.py:132 young_prediction / :245 calibrate / :407 forward / :475 invert（452 行@merge；现 531 行含 m22841/m23004 扩展）",
        "src/tensorlbm/contact_angle_inversion/validate.py:162 main（252 行，m18090 后未再改动，git log 仅 4ce16b84c）",
        "docs/XVAL_LBM_HUANG2007_CONTACT_ANGLE_INVERSION.md:1-185（六段齐全）",
    ],
    "entry": [
        "python src/tensorlbm/contact_angle_inversion/validate.py（模块入口，写 artifacts/xval_huang2007_contact_angle_inversion/validation_result.json）",
        "docs/m29401/smoke_m18090.py（本单独立冒烟：48x24/R=6/1200 步/3 点，6.9 s，calibrate/invert/forward 闭环自洽，slope_ratio=4.3579，neutral_fw_measured=0.6309）",
    ],
    "run_artifacts": [
        "artifacts/xval_huang2007_contact_angle_inversion/validation_result.json —— 被门禁滤除，不在 origin/main（merge commit 4ce16b84c 明示 2 个文件被门禁滤除）；仅存于 pre-merge commit c28f01b4d（本单 git show 取回，127 行 JSON：calibration 7 点 + test_results 3 点 + summary max_error_pct=2.57）",
        "docs/m29401/fig_m18090_holdout_errors.png（本单由 c28f01b4d 工件 JSON 程序化生成）",
    ],
    "tests": [
        "m18090 merged commit 无本模块专属 pytest（tests/test_contact_angle_inversion_ambiguity.py 与 test_contact_angle_inversion_closure.py 系 m22841/m23004 后加，针对 closure.py/subcell.py）",
        "本单独立冒烟复跑 rc=0（见 entry）",
    ],
    "integration_callers": [
        "无——独立验证模块；wetting/__init__.py 未被 m18090 改动（报告生态摩擦节自认旧函数仍在且无告警）；零调用方接入主求解器/平台管线",
    ],
    "benchmark": {
        "db_rows": 0,
        "db_query": "SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION' -> 0 rows（postgres 直连，2026-12-02 本单实测）",
        "got_vs_selfdeclared": "工件 got 1.65/2.57/1.09% 在任务单自报 15% 判据内（最大 2.57% < 3% owner 线）；但 DB 无注册基准行，基准裁判无法逐项裁",
    },
    "repro_cmd": "cd /srv/tensor/agent/work/m18090 && python src/tensorlbm/contact_angle_inversion/validate.py —— 不可执行：工作树已回收（/root/tp-agent/work/ 无 m18090）；且当前 main validate.py main() 生产配置（128x64/R=15/8000 步/11+4 点）与工件配置（64x32/R=8/2000 步/7+3 点）不一致，工件数值不可按文档命令复现",
    "external_anchor": "Huang/Thorne/Schaap/Sukop, Phys. Rev. E 76, 066701 (2007)；je-santos/MPLBM-UT huang2007-contact-angle-inversion（oss_inventory id=2，line 级声明不可核，WITHHELD——承前判 id=658 取证）",
    "level_rationale": "L2=独立功能实现：真代码 输入(fw_values/网格)→计算(LBM 座滴松弛+角测量+插值反演)→输出(CalibrationResult/invert/forward)，本单独立冒烟证实可执行且物理量同量级（slope_ratio 4.36 vs 工件 3.17 vs 文献 4.17）。不授 L3：零 integration_callers。不授 L4：(a) tensor_benchmark_cases 0 行，基准门无判据；(b) run_artifact 被门禁滤除不在 main；(c) repro_cmd 指向已回收工作树且配置与工件不一致；(d) 全量 hold-out LBM 重跑超本地计算门未取证（WITHHELD）。与同锚点前判 id=658(m17845)/id=993(m23004) 均 L2 一致。",
    "auditor_limitations": "①未重跑全量 hold-out LBM 验证（128x64x8000 步x15 点超本地 10 min 门），工件 3/3 PASS 主张未经本单独立重跑背书；②工件数值取自 pre-merge commit c28f01b4d（merge 后不可在 main 取证）；③MPLBM-UT 源码 line 级对照不可得（承 id=658）。",
}

ev_json = json.dumps(EVIDENCE, ensure_ascii=False)
sql = (
    "INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) "
    f"VALUES ('TensorLBM', 'm18090 XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION', 18090, {LEVEL}, "
    f"'{ev_json.replace(chr(39), chr(39) * 2)}'::jsonb, 'board-audit') RETURNING id;"
)
sqlf = "/tmp/verdict_m29401.sql"
with open(sqlf, "w", encoding="utf-8") as f:
    f.write(sql)
os.chmod(sqlf, 0o644)

r = subprocess.run(["su", "postgres", "-c", f"psql -d tensorplatform -t -A -f {sqlf}"],
                   capture_output=True, text=True)
print("rc", r.returncode)
print("stdout", r.stdout.strip())
print("stderr", r.stderr.strip()[:500])
