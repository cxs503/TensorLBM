#!/usr/bin/env python3
"""Build the audit report of the fast-path three-column ledger from the evidence JSON files.

Every number in the report is read from the evidence files produced by
``tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py`` and by the benchmark harness;
nothing is typed by hand.

Zero site information: no site / CPU / node / account / path / queue names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TASK_KEY = "theme-siteadapt-1231-1240-61"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def build(evidence_dir: Path) -> str:
    audit_a = _load(evidence_dir / "audit_run_a.json")
    audit_b = _load(evidence_dir / "audit_run_b.json")
    bench_a = _load(evidence_dir / "bench_run_a_affinity_full.json")
    bench_b = _load(evidence_dir / "bench_run_b_affinity_narrow.json")
    cmp_files = sorted(evidence_dir.glob("comparison_run*.json"))
    cmps = [(f.stem.replace("comparison_", ""), _load(f)) for f in cmp_files]
    if not cmps:
        raise SystemExit("no comparison_run*.json evidence found")
    ratios = [c["ratio_harness_over_canonical"]["effective_efficiency"] for _, c in cmps]
    outside = [c["cpu_decomposition"]["cpu_outside_fraction"] for _, c in cmps]
    mean_cores = [c["cpu_decomposition"]["mean_cores_in_stepping_window"] for _, c in cmps]
    cmp1 = cmps[0][1]
    cmp2 = cmps[-1][1]
    selftest = _load(evidence_dir / "auditor_selftest.json")

    lines: list[str] = []
    add = lines.append

    add(f"# SUBOFF 生产快速路径三列账独立对抗审计（{TASK_KEY}）")
    add("")
    add("被审计对象：`benchmarks/suboff_fast_cpu_node.py` 的三列账输出（利用率 / 有效效率 / 浪费），")
    add("即此前已合并的三列账补全提交（d1281ed4a）。本单是**独立复算 + 对抗检验**，不是功能开发。")
    add("")
    add("结论口径：只写**偏差**与**参考资格**；不写「验证通过」，工程验收留给异模型验证单。")
    add("")

    add("## 1 审计方法")
    add("")
    add("- 独立复算：从每条成功重复的原始字段（`wall_external_s` / `cpu_total_s` / `n_cpus_allowed` /")
    add("  `sres.wall_s` / `sres.setup_s_max`）重新推导三列，与基准存盘列逐条比对；")
    add("- 规范对照：调用仓内规范三列账模块 `tools/theme-siteadapt-1230-0416-37_three_col_ledger.py`；")
    add("- 相位探针：以与基准**完全相同**的求解器命令行直接运行，20 ms 轮询子进程树 CPU")
    add("  （`/proc/<pid>/task/*/children` 增量遍历，避免全量 `/proc` 扫描），并给求解器步日志打时间戳，")
    add("  把 CPU 分成「步进窗口内 / 窗口前 / 窗口后」三段，得到**同一次运行**的规范三列账；")
    add("- 变异自检：对合法记录施加语义/畸形变异，要求审计器 100% 拒绝且 0 崩溃。")
    add("")

    add("## 2 容器微冒烟实测（真实运行，非合成）")
    add("")
    add("配置：L=20、P=2、steps=20、warm=5、log-every=10、--threads 3、repeats=2（两次运行仅亲和掩码不同）。")
    add("")
    add("| 运行 | 重复 | 亲和核数 | 外部墙钟 s | 子树 CPU core·s | 步时 ms | 有效效率 | 浪费 | 违规标记 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for tag, bench in (("A 满掩码", bench_a), ("B 窄掩码", bench_b)):
        for rep in bench["repeats"]:
            sres = rep.get("sres", {})
            add(
                f"| {tag} | {rep['repeat']} | {rep['node_snapshot']['n_cpus_allowed']} | "
                f"{_fmt(rep['wall_external_s'], 3)} | {_fmt(rep['cpu_total_s'], 3)} | "
                f"{_fmt(sres.get('ms_per_step'), 3)} | {_fmt(rep['effective_efficiency'])} | "
                f"{_fmt(rep['waste'])} | {','.join(rep.get('ledger_violations', [])) or '无'} |"
            )
    add("")
    eff_a = [float(r["effective_efficiency"]) for r in bench_a["repeats"]]
    eff_b = [float(r["effective_efficiency"]) for r in bench_b["repeats"]]
    cpu_a = [float(r["cpu_total_s"]) for r in bench_a["repeats"]]
    cpu_b = [float(r["cpu_total_s"]) for r in bench_b["repeats"]]
    ratio = (sum(eff_b) / len(eff_b)) / (sum(eff_a) / len(eff_a))
    add(
        f"同一计算、同一命令行，仅基准进程亲和掩码不同（{bench_a['repeats'][0]['node_snapshot']['n_cpus_allowed']} 核 vs "
        f"{bench_b['repeats'][0]['node_snapshot']['n_cpus_allowed']} 核）：有效效率列相差 **{ratio:.2f}×**"
        f"（{_fmt(sum(eff_a) / len(eff_a))} → {_fmt(sum(eff_b) / len(eff_b))}），"
        f"而子树 CPU 只差 {abs(sum(cpu_b) / len(cpu_b) - sum(cpu_a) / len(cpu_a)):.3f} core·s。"
    )
    add("")

    add("## 3 算术自洽性（独立复算 vs 存盘列）")
    add("")
    add("| 运行 | 重复 | 复算利用率 | 存盘利用率 | 复算有效效率 | 存盘有效效率 | 复算浪费 | 存盘浪费 | 判定 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for tag, audit in (("A", audit_a), ("B", audit_b)):
        for rep in audit["repeats"]:
            m = rep["measurements"]
            add(
                f"| {tag} | {rep['index'] + 1} | {_fmt(m['recomputed']['utilization'], 6)} | "
                f"{_fmt(m['stored']['utilization'], 6)} | {_fmt(m['recomputed']['effective_efficiency'], 6)} | "
                f"{_fmt(m['stored']['effective_efficiency'], 6)} | {_fmt(m['recomputed']['waste'], 6)} | "
                f"{_fmt(m['stored']['waste'], 6)} | {'通过' if rep['ok'] else '拒绝'} |"
            )
    add("")
    add(f"审计器判定：run A ok={audit_a['ok']}，run B ok={audit_b['ok']}（阻断项：{audit_a['blocking'] + audit_b['blocking'] or '无'}）。")
    add("")

    add("## 4 语义偏差（相位探针，同一次运行内对照）")
    add("")
    add("| 探针 | 基准口径利用率 | 规范利用率 | 基准口径有效效率 | 规范有效效率 | 有效效率偏差 | 倍数 | 窗口外 CPU 占比 | 窗口内平均核数 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for tag, cmp_ in cmps:
        h = cmp_["harness_equivalent"]
        c = cmp_["canonical"]["ledger"]
        d = cmp_["delta_harness_minus_canonical"]
        r = cmp_["ratio_harness_over_canonical"]
        cd = cmp_["cpu_decomposition"]
        add(
            f"| {tag} | {_fmt(h['utilization'])} | {_fmt(c['utilization'])} | "
            f"{_fmt(h['effective_efficiency'])} | {_fmt(c['effective_efficiency'])} | "
            f"{_fmt(d['effective_efficiency'], 6)} | {_fmt(r['effective_efficiency'], 3)}× | "
            f"{_fmt(cd['cpu_outside_fraction'])} | {_fmt(cd['mean_cores_in_stepping_window'], 2)} |"
        )
    add("")
    cd1 = cmp1["cpu_decomposition"]
    cd2 = cmp2["cpu_decomposition"]
    add(
        f"{len(cmps)} 次独立探针：有效效率倍数 {_fmt(min(ratios), 2)}–{_fmt(max(ratios), 2)}×，"
        f"窗口外 CPU 占比 {_fmt(min(outside))}–{_fmt(max(outside))}，"
        f"窗口内平均核数 {_fmt(min(mean_cores), 2)}–{_fmt(max(mean_cores), 2)}。"
        f"以首末两次为例：子进程树 CPU 总量 {_fmt(cd1['cpu_total_s'], 3)} / {_fmt(cd2['cpu_total_s'], 3)} core·s，"
        f"其中步进窗口内只有 {_fmt(cd1['cpu_in_stepping_window_s'], 3)} / {_fmt(cd2['cpu_in_stepping_window_s'], 3)} core·s，"
        f"即 **{_fmt(cd1['cpu_outside_fraction'])} / {_fmt(cd2['cpu_outside_fraction'])} 的 CPU 发生在步进窗口之外**"
        f"（解释器启动、import、几何/分配初始化、收尾）。轮询得到的进程树 CPU 与内核子进程记账一致："
        f"{cd1['polled_vs_rusage_cpu_s']} / {cd2['polled_vs_rusage_cpu_s']}（core·s）。"
    )
    add("")

    add("## 5 发现（按严重度）")
    add("")
    add("**F1（material）有效效率列的分子包含非有用 CPU。** 基准把整段外部墙钟内的子进程树 user+sys CPU")
    add("全部计入分子，而利用率列的分子却排除了 setup。同一次运行内，基准口径有效效率是规范值的")
    add(f"{_fmt(min(ratios), 2)}×–{_fmt(max(ratios), 2)}×（{len(cmps)} 次探针），")
    add("浪费列相应被**低估**（偏差 = 有效效率偏差）。这在「不浪费算力」的记账里是方向性错误：把初始化算力记成有效算力。")
    add("")
    add("**F2（material）两列分母口径不一致。** 利用率除以求解器内部 `sres.wall_s`，有效效率除以外部墙钟；")
    adv = next(f for f in audit_a["repeats"][0]["advisory"] if f["code"] == "ADV_DENOMINATOR_MISMATCH")
    add(f"run A 第一次重复的墙钟差 = {_fmt(adv['wall_gap_s'], 3)} s（占外部墙钟 {_fmt(adv['wall_gap_fraction'])}），")
    add("两列因此不可直接相乘/相加解释。")
    add("")
    add("**F3（material）分母是亲和掩码而不是申请核数，该列跨运行不可比。** 记录里没有 `requested_cores`；")
    add(f"第 2 节的两次运行证明：同一计算在 {bench_a['repeats'][0]['node_snapshot']['n_cpus_allowed']} 核掩码与 "
        f"{bench_b['repeats'][0]['node_snapshot']['n_cpus_allowed']} 核掩码下有效效率相差 {ratio:.2f}×，")
    add("窄掩码反而「更高效」。该列衡量的是「占满亲和掩码的比例」，不是计算效率。")
    add("")
    add("**F4（material，fail-open）缺少越界护栏。** 有效效率 > 1 会让浪费列变成负数并被静默写入 JSON；")
    add("已合并的自带测试只在自产记录上断言 `0 <= eff <= 1`，没有对越界输入的护栏。")
    add("本单已补最小加性修复（见第 6 节）：越界/不闭合/负有用窗口会被 `ledger_violations` 标记。")
    add("")
    add("**F5（minor）无法满足规范三列账的成对要求。** 记录没有 `waited_s`，规范模块直接判 `MISSING_PAIR`；")
    add("本机基准没有排队语义，这一点如实记录为 `canonical_ledger_computable=false`，不伪造排队时间。")
    add("")
    adv_round = next(f for f in audit_a["repeats"][0]["advisory"] if f["code"] == "ADV_ROUNDING_GRANULARITY")
    add("**F6（minor）求解器自报墙钟/初始化只有 0.1 s 粒度。** 由此带来的利用率绝对误差上界在微冒烟尺度为")
    add(f"{_fmt(adv_round['utilization_abs_error_bound'], 6)}（run A 第一次重复）；生产尺度（墙钟 ~10^3 s）下该误差可忽略。")
    add("")
    add("**F7（minor）忙等未分离。** 步进窗口内平均核数约 "
        f"{_fmt(min(mean_cores), 2)}–{_fmt(max(mean_cores), 2)}（线程预算 P×threads = 6），")
    add("接近线程预算（P×threads），说明窗口内 CPU 含 barrier/线程忙等；基准文档已声明 `cpu_util` 不是有效算力。")
    add("本单未做指令级分离（无硬件计数器），如实记为未量化。")
    add("")
    add("**F8（material，已修复）合并的三列账改动打破了一个既有测试。** `summarize()` 无条件读取每条成功重复的三列，")
    add("而 `tests/test_theme_siteadapt_1230_0222_98_sres_contract.py::test_main_returns_failure_when_any_repeat_fails`")
    add("的合成重复早于三列存在 → `KeyError` 崩溃（该测试在三列账合并前通过、合并后失败，与本单改动无关，")
    add("已用合并前的文件版本复现）。本单在 `summarize()` 里做防御性修复：缺失该量的重复被跳过、")
    add("绝不伪造数值，条目留空并标记 `missing=true`，`ledger_columns_complete=false`；")
    add("审计器对缺列的 summary 仍然拒绝（`SUMMARY` 阻断项）。")
    add("")

    add("## 6 最小加性修复与测试")
    add("")
    add("- `benchmarks/suboff_fast_cpu_node.py`：新增 `ledger_provenance()` / `ledger_violations()` 两个模块级函数，")
    add("  在每条重复里写入 `ledger_provenance` 与 `ledger_violations`，在 `summary` 里写入")
    add("  `ledger_violations` / `ledger_columns_complete` / `ledger_clean`；")
    add("  `summarize()` 的聚合改为「缺该量的重复跳过、绝不伪造数值」，条目留空并标记 `missing=true`（F8 的修复）。")
    add("  既有三列的数值与语义**未改动**（diff 仅新增行 + 聚合函数的一行列表推导改为循环）。")
    add("- 新增 `tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py`：fail-closed 审计器 + 相位探针 + 变异自检。")
    add("- 新增 `tests/test_theme_siteadapt_1231_1240_61_fastpath_ledger_audit.py`。")
    add("")
    add(
        f"变异自检：{selftest['n_mutations']} 类变异，{selftest['n_rejected']} 类被拒绝，"
        f"{selftest['n_crashes']} 崩溃，合法记录 accepted={selftest['legitimate_accepted']}。"
    )
    add("")

    add("## 7 复现命令")
    add("")
    add("```")
    add("python3 benchmarks/suboff_fast_cpu_node.py --L 20 --P 2 --steps 20 --warm 5 --log-every 10 \\")
    add("    --threads 3 --repeats 2 --node-label run-a --tag auditA --out bench_run_a.json")
    add("python3 tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py --audit bench_run_a.json")
    add("python3 tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py --probe \\")
    add("    \"--L 20 --P 2 --steps 20 --warm 5 --log-every 10 --threads 3 --tag probe1\" --probe-out probe_run1.json")
    add("python3 tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py --compare-probe probe_run1.json")
    add("python3 tools/theme-siteadapt-1231-1240-61_fastpath_ledger_audit.py --selftest")
    add("python3 -m pytest tests/test_theme_siteadapt_1231_1240_61_fastpath_ledger_audit.py -q")
    add("```")
    add("")
    add("## 8 口径与限制")
    add("")
    add("- 微冒烟（L=20、20 步）下 setup 占比极高，窗口外 CPU 占比因此偏大；该比例**不能**外推到生产算例，")
    add("  但「分子含窗口外 CPU」这一语义偏差与尺度无关。")
    add("- 探针与基准各自独立运行（探针不经过基准驱动），同一次运行内的对照由探针自身的 `sres` 与子进程记账给出；")
    add("  跨运行的重复性由两次探针与两次基准重复给出。")
    add("- 容器为共享宿主（记录中的 load 字段可见），绝对耗时不作性能主张；三列账结论只依赖同一次运行内的比值。")
    add("- 本单不修改规范三列账模块，不修改既有测试断言，不放宽任何阈值。")
    add("")
    return "\n".join(lines) + "\n"


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    text = build(Path(args.evidence_dir))
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
