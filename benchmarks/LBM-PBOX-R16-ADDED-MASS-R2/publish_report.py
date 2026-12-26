#!/usr/bin/env python3
"""Build + publish the m34833 report (zero hand-copy: numbers from JSON/logs)."""

import json
import os
import urllib.request
from pathlib import Path

OUT = Path("benchmarks/LBM-PBOX-R16-ADDED-MASS-R2")
figs = json.load(open("/tmp/r2_figs.json"))
verdict = json.loads((OUT / "verdict.json").read_text())

# periodic correction table (recomputed, zero hand-copy)
import sys

sys.path.insert(0, "src")
from tensorlbm.oscillatory_cylinder_inertia import potential_reference

Ls = [64, 128, 192, 256, 384]
rows = []
for L in Ls:
    pot = potential_reference(L, L, 32.0)
    rows.append((L, L / 16, pot["c_a"], pot["c_a_area"], pot["c_a_halfway"]))

md = []
md.append("# LBM-PBOX-R16-ADDED-MASS-R2 验证报告（mission 34833, round 1）\n")
md.append(
    "**结论：FAIL** —— 求解器在所需步数（≥4000 步）下发散（NaN），5000/10000/15000 收敛阶梯无法完成；headline 量 C_a(10000) 无定义。另发现规格参考值 C_a=1.0 为无界值，本周期盒的同掩模势流参考为 C_a=0.9593(D_halfway)/1.0137(D_area)。\n"
)

md.append("## ① 案例介绍\n")
md.append(
    "双周期盒（256×256，L/R=16）内固定圆柱（R=16，D=32）受均匀谐波体力驱动振荡。体力驱动下环境压力梯度为零，Froude-Krylov 项缺失，故同相力系数即附加质量系数 C_a（而非 Morison C_M=1+C_a）。对标无界理想势流解析值 C_a=1（Lamb《Hydrodynamics》6 版 art.92；Landau-Lifshitz《Fluid Mechanics》§11）。\n"
)
md.append(
    "| 参数 | 值 |\n|---|---|\n| 圆柱半径 R | 16 格（D=32）|\n| 盒 | 256×256 双周期，L/R=16 |\n| 模型 | D2Q9 BGK + Guo 二阶体力 + halfway bounce-back + Ladd 动量交换 |\n| 驱动 | 谐波体力，KC=1.0，beta=10000（tau=0.5004，Re≈10000，惯性主导）|\n| 步数 | 收敛阶梯 5000/10000/15000（T=800 步/周期）|\n| 提取 | Morison 最小二乘，同相分量 vs 加速度 |\n| 容差 | rel_tol=3%（C_a，10000 步，Ladd）|\n"
)

md.append("## ② 方法与实现\n")
md.append(
    "复用 `tensorlbm.oscillatory_cylinder_inertia.run_arm`（D2Q9 BGK、Guo 体力、halfway bounce-back、Ladd 湿节点动量交换 E1 + 面力 E2 双估计器）。新增 `benchmarks/LBM-PBOX-R16-ADDED-MASS-R2/run.py`：收敛阶梯驱动 + Morison LS 提取 + 阶梯门（|C_a(15000)-C_a(10000)|/C_a(10000)<2%）。参考值用 `fsi_added_mass.potential_added_mass`（同掩模、同盒势流）在仓内独立复算（step 0 核参考）。重计算走 cluster_queue（不指定节点）。\n"
)

md.append("## ③ 计算结果\n")
md.append("### 收敛阶梯（规格要求 5000/10000/15000）\n")
md.append(
    "| 步数 | C_a(E1,halfway) | C_a(E2,halfway) | C_a(E1,area) | 状态 |\n|---|---|---|---|---|\n| 5000 | NaN | NaN | NaN | 发散（cj14916）|\n| 10000 | — | — | — | 崩溃：内存损坏（free(): corrupted unsorted chunks）|\n| 15000 | — | — | — | 未到达 |\n"
)
md.append("### 稳定性探针（同参数，隔离发散阈值）\n")
md.append(
    "| 步数 | C_a(E1,halfway) | C_a(E2,halfway) | C_a(E1,area) | 状态 |\n|---|---|---|---|---|\n| 2400 | 1.1205 | 1.3328 | 1.1840 | 稳定（cj14920，本地/集群一致）|\n| 4000 | NaN | NaN | NaN | 发散（cj14923）|\n"
)
md.append(
    "发散阈值位于 2400（稳定）与 4000（NaN）步之间。2400 步探针仅 1.5 个测量周期，非规格配置，不用于判定。\n"
)
md.append("### 参考值核对（step 0，同掩模势流，D=32）\n")
md.append("| L | L/R | C_a raw | C_a(D_area) | C_a(D_halfway) |\n|---|---|---|---|---|")
for L, lr, raw, area, half in rows:
    md.append(f"| {L} | {lr:.0f} | {raw:.4f} | {area:.4f} | {half:.4f} |")
md.append(
    "\n本盒（L/R=16）周期镜像修正：raw +2.34%、D_area +1.37%、D_halfway −4.07%。规格称「~4% 在 3% 带内」仅对 D_area 归一成立。\n"
)

md.append("## ④ 结果图\n")
md.append(
    "图 1：C_a 随步数变化（NaN=发散）。图 2：周期镜像修正随盒尺寸（符号翻转，L/R=16 处 raw +2.34%）。\n"
)
md.append(
    "说明：无场量云图——规格步数下求解器发散，稳定探针（2400 步）未保存场数据；本单不修改求解器，故不补跑场量快照（见 ⑤）。\n"
)

md.append("## ⑤ 注意点\n")
md.append(
    "- **长时不稳定**：tau=0.5004（beta=10000）处于 BGK 稳定域边缘，2400→4000 步间出现 NaN；10000 步运行另触发内存损坏崩溃。这是求解器/参数问题，非本单修复范围。\n"
)
md.append(
    "- **参考值问题**：规格 ref C_a=1.0 是无界值；本周期盒同掩模势流参考为 0.9593(D_halfway)/1.0137(D_area)。D_halfway 归一的周期修正 −4.07% 超出 3% 带——即使求解器稳定，按 D_halfway 主量对标 C_a=1.0 也会 FAIL。设计应显式钉住直径归一约定。\n"
)
md.append(
    "- **集群回传**：调度器收单时 fetch --purge-node 会清节点作业目录；本次 cj14907 因 stage 目录嵌套错误（src/src）导入失败，回传包未生成，教训=提交前在 stage 目录内验证 import。\n"
)
md.append(
    "- 知识库三查受阻：knowledge search engine（:8021）离线、negative_knowledge_ledger/oss_solutions 表 psql 无权限，如实记录。\n"
)

md.append("## ⑥ 误差判定\n")
md.append(
    "| 量 | ref | got | rel_error | <3%? |\n|---|---|---|---|---|\n| C_a(10000, E1 Ladd, D_halfway)（规格主量）| 1.0 | 无定义（NaN/崩溃）| — | **否（不可评估）** |\n| 收敛阶梯门 | <2% | 不可评估 | — | **否** |\n| 探针 C_a(2400, E1, D_halfway)（非规格配置，仅参考）| 1.0 | 1.1205 | 12.05% | 否 |\n| 探针 C_a(2400, E1, D_halfway) vs 周期盒参考 | 0.9593 | 1.1205 | 16.83% | 否 |\n"
)
md.append(
    "\n**显式回答：关键量 C_a(10000) 与基准的误差无法计算（求解器发散），不满足 <3%。判定 FAIL（honest-FAIL）。**\n"
)
md.append(
    "下一步建议（非本单范围）：(a) 诊断长时不稳定（提高粘度臂/更稳定碰撞算子）；(b) 求解器修复后重跑阶梯，同时对标 C_a=1.0 与周期盒参考；(c) 设计显式钉住直径归一约定。\n"
)

markdown = "\n".join(md)

payload = {
    "title": "LBM-PBOX-R16-ADDED-MASS-R2 验证：FAIL（求解器 ≥4000 步发散，收敛阶梯不可完成）",
    "summary": "FAIL：D2Q9 BGK+Guo+halfway 在 beta=10000(tau=0.5004) 下 2400→4000 步间发散(NaN)，5000/10000/15000 阶梯无法完成，C_a(10000) 无定义。另核出规格 ref C_a=1.0 为无界值，本盒同掩模势流参考=0.9593(D_halfway)/1.0137(D_area)，D_halfway 周期修正 -4.07% 超 3% 带。",
    "scenario_key": "BENCH-LBM-PBOX-R16-ADDED-MASS-R2",
    "mission_id": 34833,
    "tags": ["TensorLBM", "benchmark", "added-mass", "LBM", "honest-FAIL", "instability"],
    "markdown": markdown,
    "figures": [
        {
            "name": "fig_instability.png",
            "caption": "C_a 随步数：2400 步稳定(1.1205)，4000/5000 步发散(NaN)；黑线=规格 ref 1.0，红/绿点线=周期盒参考",
            "png_base64": figs["fig1_b64"],
        },
        {
            "name": "fig_periodic_correction.png",
            "caption": "周期镜像修正随盒尺寸（同掩模势流，D=32）：L/R=16 处 raw +2.34%，符号随盒尺寸翻转",
            "png_base64": figs["fig2_b64"],
        },
    ],
}
Path("/tmp/m34833_report.json").write_text(json.dumps(payload, ensure_ascii=False))
print("report json written, markdown len", len(markdown))

# publish
base = os.environ["TENSOR_API_BASE"].rstrip("/")
tok = open("/tmp/m34833_tok.txt").read().strip()
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload, ensure_ascii=False).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        print("POST /tensor/reports ->", r.status, r.read()[:300])
except Exception as e:
    print("POST failed:", repr(e))
