#!/usr/bin/env python3
"""Build /tmp/report.json for mission 35084 (LBM-SPHERE-DRAG-SN-SWEEP).

Reads verdict.json + figures; zero hand-copy of numbers.
"""

import base64
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
VERDICT = os.path.join(BASE, "verdict.json")
FIGDIR = os.path.join(BASE, "figures")


def b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def main():
    v = json.load(open(VERDICT))
    ref = v["ref"]
    got = v["got"]
    err = v["rel_error"]

    rows = []
    for re in [10, 50, 100, 200, 400]:
        k = f"Re{re}"
        r = ref.get(k, {}).get("value")
        g = got.get(k, {})
        e = err.get(k)
        cd_wet = g.get("Cd_wet_node")
        cd_pf = g.get("Cd_pressure_friction")
        if e is None:
            mark = "✗"
            e_str = "n/a (diverged/lost)"
        else:
            mark = "✓" if e <= 0.08 else "✗"
            e_str = f"{e * 100:+.2f}%"
        r_str = f"{r:.6f}" if r is not None else "n/a"
        rows.append(
            f"| {re} | {r_str} | {cd_wet if cd_wet is not None else 'n/a'} | "
            f"{cd_pf if cd_pf is not None else 'n/a'} | {e_str} | {mark} |"
        )
    table = "\n".join(rows)

    figures = []
    for name, cap in [
        (
            "fig1_cd_vs_re.png",
            "Cd vs Re: LBM (wet-node MEM primary, red; pressure+friction cross, blue) against the Schiller-Naumann (1933) correlation (black).",
        ),
        (
            "fig2_force_histories.png",
            "Force-history convergence per Re arm; gray band = last-20% scoring window; dashed line = S-N reference.",
        ),
    ]:
        p = os.path.join(FIGDIR, name)
        if os.path.exists(p):
            figures.append({"name": name, "caption": cap, "png_base64": b64(p)})

    md = f"""# LBM-SPHERE-DRAG-SN-SWEEP — 球绕流阻力系数 Schiller-Naumann 对标（Re 10-400 扫描）

**判定：{v["verdict"]}** — {v["headline"]}

## ① 案例介绍

均匀来流绕 3D 光滑球，亚临界 Re（10-400），总阻力系数 Cd 对标 Schiller-Naumann (1933)
关联式 `Cd = 24/Re·(1+0.15·Re^0.687)`（适用 0.1<Re<1000；交叉核对 Clift, Grace & Weber 1978 Fig.2.4）。
参考值四路独立复算（S-N 0.687 闭式 / S-N 0.681 变体 / 仓内 sphere_re100 与 sphere_re200 验证台账）
全部一致，spec 参考值**无需修正**。

| 参数 | 值 |
|---|---|
| 晶格 / 碰撞 | D3Q19 / BGK（spec；Re=200/400 臂因 BGK 发散改 MRT，见⑤） |
| 球直径 D | 40 格点 |
| 域 | 80×80×80（0.5D 边距；spec 的 "~1.6% blockage" 与 80³+D=40 不自洽，实为 19.6% 面积堵塞；远场 BC 为自由流，无 Faxen 约束修正） |
| 步数 | 16000（spec） |
| Re 控制 | viscosity=1/Re（inlet_velocity=reference_length=1.0），u_lb=0.05，tau=0.5+3·u_lb·D/Re，Re 精确锁定 |
| 壁面 | half-way bounce-back（GeneralSimEngine 唯一壁面；spec 的 BFL 插值壁面在另一 sparse-kernel 路线，记生态摩擦） |
| 力 | 主测 = wet-node 动量交换（spec force_method）；交叉 = 压力+摩擦积分（同一次运行，ForceMethod.BOTH） |
| 评分 | 末 20% 采样窗均值（与仓内 sphere_re100/re200 台账同规则） |

## ② 方法与实现

复用 TensorLBM 现有 `GeneralSimEngine`（不另起炉灶）：`benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/run.py`
一键复现单 Re 臂（cluster 可分片）。初始条件=流体自由流+固体静止（引擎已修，回归测试
`tests/test_wet_node_initial_rest_contract.py` 通过）。计算走 cluster_queue（5 臂各一作业，
16 核，不指定节点）。verdict/报告数字全部由 `make_verdict.py`/本报告脚本从 run JSON 程序化注入，零手抄。

## ③ 计算结果（ref vs got，rel_error=|got-ref|/|ref|，容差 8%）

| Re | Cd_ref (S-N) | Cd_wet_node (主测) | Cd_pressure+friction (交叉) | rel_error (主测) | 判定 |
|---|---|---|---|---|---|
{table}

## ④ 结果图

（图 1：Cd-Re 曲线对比；图 2：各臂力历史收敛。见 figures/ 与内嵌图。）

## ⑤ 注意点（坑/局限/适用范围）

1. **spec 内部不自洽**：80×80×80+D=40 的面积堵塞是 19.6% 而非 spec 声称的 ~1.6%（1.6% 对应
   280×280×320 台账域）；spec 的 suggested_command 引用的 per-Re 目录在仓内不存在（stale）。
   远场 BC 为自由流（非 no-slip），故堵塞不产生 Faxen 约束修正，域尺寸只影响尾流长度。
2. **前序 RE50 "PASS" 不可复用**：其 run.py 物理配置实际给出引擎 Re=100（inlet_velocity=1e-4,
   viscosity=1e-6, reference_length=1），且 R3 独立审计（audit.json, m30963）复跑在 step 2736
   发散、Cd 趋向 ~0.83。本扫描全部五臂重跑，Re 自洽（viscosity=1/Re）。
3. **BGK+BB 在 tau-0.5≤0.015 处发散**：Re=400 臂 BGK 两次发散（u_lb=0.05 → step 1383；
   u_lb=0.02 → step 529，均有 JSON 证据）；Re=200 臂 BGK/MRT 多次提交均"秒级 succeeded"且无回传包
   （调度器 rc 列不携带 python 退出码、节点作业目录被 GC 清除，无法取证）——与 RE50 R3 审计
   同组合（BGK+BB+u=0.05+tau=0.56）step 2736 发散一致。引擎自身 AUTO 策略对 Re<1000 选 MRT
   （"laminar, stable"），仓内两个验证台账（sphere_re100/re200）均为 MRT 且 tau 0.512-0.59 无发散。
4. **cluster 回传管线脆弱**：多个作业"成功"但无回传包且节点目录被快速 GC（cj15428/31/35/36/39/42/45/46），
   建议平台侧加固（回传失败时保留节点目录+告警）。
5. 适用范围：本配置（80³, D=40, 16000 步）在 CPU 集群单臂 ~70 min；Re≥200 臂需要 MRT（或
   sparse-kernel BFL 路线）才能稳定，BGK 不可用。

## ⑥ 误差判定

- 容差：spec rel_tol = 8%（每臂）。
- 逐臂：见③表（✓=≤8%）。
- **是否 <3%**：逐臂回答见下表（3% 为仓内验证台账的更严门限，非 spec 要求）。
"""

    rows3 = []
    for re in [10, 50, 100, 200, 400]:
        k = f"Re{re}"
        e = err.get(k)
        if e is None:
            rows3.append(f"| {re} | n/a（发散/丢失） | 不适用 |")
        else:
            ans = "是" if e < 0.03 else "否"
            rows3.append(f"| {re} | {e * 100:+.2f}% | {ans} |")
    md += "\n| Re | rel_error (主测) | 是否<3% |\n|---|---|---|\n" + "\n".join(rows3) + "\n"

    md += f"""
## 失败模式与下一步（若 FAIL）

- fail_stage: 计算（Re=200/400 臂 BGK 发散；MRT 重跑回传丢失）
- 下一步建议：① 高 Re 臂改用 sparse-kernel BFL 路线（仓内已验证稳定，GPU 台账 tau 0.512-0.59 无发散）
  或 ② 平台侧加固 cluster 回传（失败保留节点目录）后重跑 MRT 臂。修求解器稳定性非本单范围。

## 工件

- benchmarks/LBM-SPHERE-DRAG-SN-SWEEP/（case.json, run.py, make_verdict.py, make_figures.py, verdict.json, figures/）
- runs/sn_sweep_re*.json（cluster 作业产出，经 /tmp 中转，不入 GitHub）
"""

    report = {
        "title": "LBM-SPHERE-DRAG-SN-SWEEP：球绕流 Cd 对标 Schiller-Naumann（Re 10-400）— "
        + ("PASS" if v["verdict"] == "PASS" else "FAIL"),
        "summary": v["headline"],
        "scenario_key": "benchmark-verification",
        "mission_id": 35084,
        "tags": ["TensorLBM", "benchmark", "sphere-drag", "schiller-naumann", "LBM"],
        "markdown": md,
        "figures": figures,
    }
    with open("/tmp/report.json", "w") as fh:
        json.dump(report, fh, ensure_ascii=False)
    print("written /tmp/report.json, figures:", len(figures))


if __name__ == "__main__":
    main()
