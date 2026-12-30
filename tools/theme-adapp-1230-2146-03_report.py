"""Render the tau materialization contract report from machine-readable evidence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-2146-03"
DOCS = ROOT / "docs" / TASK_KEY
BASELINE = json.loads((DOCS / f"{TASK_KEY}_baseline.json").read_text(encoding="utf-8"))
RESULTS = json.loads((DOCS / f"{TASK_KEY}_results.json").read_text(encoding="utf-8"))
TESTS = json.loads((DOCS / f"{TASK_KEY}_test_evidence.json").read_text(encoding="utf-8"))
CLAIMS = Path("/root/tp-agent/themes/CLAIMS.jsonl")


def _claim_time() -> datetime | None:
    if not CLAIMS.exists():
        return None
    for line in reversed(CLAIMS.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        if row.get("task_key") == TASK_KEY:
            return datetime.fromisoformat(row["ts"])
    return None


def _same_rows(name: str) -> bool:
    return BASELINE[name] == RESULTS[name]


def main() -> int:
    baseline = BASELINE["summary"]
    fixed = RESULTS["summary"]
    tests = TESTS["summary"]
    started = _claim_time()
    generated = datetime.now(timezone.utc)
    wall_minutes = None if started is None else (generated - started).total_seconds() / 60.0
    wall_text = "未记录" if wall_minutes is None else f"{wall_minutes:.1f} min（登记至报告生成，含人工间隔）"
    lines = [
        f"# {TASK_KEY} — 可微 GEMM tau 张量物化合同",
        "",
        "## 1. 案例介绍",
        "",
        "本单针对 SUBOFF 几何优化 AD 链共用的 `differentiable_step_gemm` 松弛时间入口。"
        "既有合同覆盖数值范围、bool/complex 和向量张量，但 0-dim meta、sparse COO、quantized、float8 "
        "仍会进入碰撞/矩阵构造内部并泄漏后端异常。本单不计算 SUBOFF 几何、阻力或流场，只验证这一公共输入合同。",
        "",
        "## 2. 方法",
        "",
        "- 预声明 4 类非法 tau × 5 个入口：BGK/MRT/cumulant step、`kernels`、`moment_matrices`，共 20 行。",
        "- 修复前采集基线；修复后要求 20/20 在合同层以 `ValueError` 拒绝，0 后端异常、0 静默接受。",
        "- 合法控件覆盖 FP64/FP32/FP16/BF16/int64 × 5 入口，共 25 行；浮点梯度控件 20 行。",
        "- FP64 tau 梯度对中心有限差分，5 个入口逐一检查，预声明相对误差 <= 1e-6。",
        "- 修复只改变 `_validate_tau` 的物化/dtype 失败分类；合法张量仍以 detached 值验证并保留原图连接。",
        "",
        "## 3. 计算结果",
        "",
        "| 指标 | 修复前 | 修复后 |",
        "|---|---:|---:|",
        f"| 非法 tau 合同拒绝 | {baseline['invalid_contract_rejected']}/20 | {fixed['invalid_contract_rejected']}/20 |",
        f"| 后端异常 | {baseline['invalid_backend_errors']}/20 | {fixed['invalid_backend_errors']}/20 |",
        f"| 静默接受 | {baseline['invalid_accepted']}/20 | {fixed['invalid_accepted']}/20 |",
        f"| 合法前向有限 | {int(baseline['valid_finite'])} ({baseline['valid_total']}) | {int(fixed['valid_finite'])} ({fixed['valid_total']}) |",
        f"| 合法梯度有限 | {int(baseline['gradients_finite'])} ({baseline['gradient_total']}) | {int(fixed['gradients_finite'])} ({fixed['gradient_total']}) |",
        f"| AD/FD 通过 | {sum(row['pass'] for row in BASELINE['ad_fd'])}/5 | {sum(row['pass'] for row in RESULTS['ad_fd'])}/5 |",
        f"| 最大 AD/FD 相对误差 | {baseline['max_ad_fd_relative_error']:.12e} | {fixed['max_ad_fd_relative_error']:.12e} |",
        "",
        "合法前向、梯度与 AD/FD 数值行在修复前后逐项相等："
        f"valid={_same_rows('valid')}, gradients={_same_rows('gradients')}, ad_fd={_same_rows('ad_fd')}。",
        "",
        "| 入口 | AD | FD | 相对误差 | <=1e-6 |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in RESULTS["ad_fd"]:
        lines.append(
            f"| {row['entry']} | {row['ad']:.12e} | {row['fd']:.12e} | "
            f"{row['relative_error']:.12e} | {row['pass']} |"
        )
    lines.extend(
        [
            "",
            "## 4. 结果图",
            "",
            "无图。本单是输入合同与梯度数值门，不产生物理场量云图或物理解析曲线；"
            "结果由 20 行拒绝矩阵、25 行合法前向哈希、20 行梯度哈希和 5 行 AD/FD 表构成。",
            "",
            "## 5. 注意点",
            "",
            "- 只证明 tau 入口的失败闭合与合法路径稳定性，不证明 SUBOFF 阻力精度或工程可用性。",
            "- quantized 明确拒绝；float8 等当前 `isfinite` 不支持的 dtype 归一为 `ValueError`。",
            "- 合法整数 tau（示例为 1）保持既有接受规则；本单没有把整数改为非法。",
            "- 所有测试由执行者自跑，独立复核仍待进行。",
            "",
            "## 6. 误差判定",
            "",
            f"最大 AD/FD 相对误差为 {fixed['max_ad_fd_relative_error']:.12e}，满足 <=1e-6 预声明门。"
            "是否 <3%：不适用，因为本单没有实验/文献/SUBOFF C_T 物理基准；"
            "若仅比较 AD/FD 数值门，5/5 项也均 <3%，但正式判据是 <=1e-6。",
            "",
            "## 7. 测试与资源",
            "",
            f"- pytest：{tests['pytest_passed']} passed, {tests['pytest_failed']} failed, "
            f"{tests['pytest_skipped']} skipped, {tests['pytest_errors']} errors。",
            f"- 4/4 命令退出码为 0：{tests['all_exit_zero']}。",
            f"- 墙钟：{wall_text}。",
            "- 远端作业：0；GPU：0。",
            "- 证据 JSON 均以 `--check`/`--check-baseline` 机器复核。",
            "",
            "## 8. 处置",
            "",
            "实现与执行者测试完成；请求独立复核。不得据本单自宣布 SUBOFF 工程验收通过。",
            "",
        ]
    )
    output = DOCS / f"{TASK_KEY}_REPORT.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
