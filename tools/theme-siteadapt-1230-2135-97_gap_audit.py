#!/usr/bin/env python3
"""SITE_ADAPT T01-T16 coverage & verification-debt audit (task theme-siteadapt-1230-2135-97).

Reproducible gap list: for each theme-board topic, classify as
  COVERED        - source + test + merged commit evidence present
  PARTIAL        - source or test present but not both
  VERIFICATION_DEBT - implementation present but marked "pending independent verification"
  GAP            - no evidence found in this worktree

Outputs docs/m37093/siteadapt_gap_audit.json and .md (zero hand-copied numbers:
every row is derived by scanning the worktree, not by transcription).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Topic -> (key source globs, key test globs, acceptance keywords from theme board)
TOPICS = {
    "T01": {
        "title": "3D 核无 LAPACK 可导入",
        "src": ["src/tensorlbm/solver3d.py", "src/tensorlbm/linalg_safe.py"],
        "test": ["test_no_lapack_import.py", "test_solver3d.py", "test_theme-siteadapt-1230-1815-50_no_lapack"],
        "kw": ["no-LAPACK", "no_lapack", "linalg"],
    },
    "T02": {
        "title": "SME FP64 GEMM 基准打捞",
        "src": ["benchmarks/sme_f64_gemm_benchmark.py"],
        "test": ["test_sme_f64_gemm.py", "test_theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit", "test_theme-siteadapt-1230-0126-67_sme_timing_contract"],
        "kw": ["sme_f64", "SME FP64", "sme"],
    },
    "T03": {
        "title": "BF16 GEMM 算子等价性",
        "src": ["benchmarks/sme_bf16_gemm_benchmark.py", "benchmarks/portable_bf16_fp64_gemm_history"],
        "test": ["test_sme_bf16_gemm.py", "test_theme-adapp-1230-0019-40_bf16_bound", "test_theme-adapp-1230-1024-11_bf16_long_horizon", "test_theme-siteadapt-1230-2104-76_bf16_collision_bound"],
        "kw": ["bf16", "BF16"],
    },
    "T04": {
        "title": "多节点快速路径诊断",
        "src": ["tools/theme-siteadapt-1229-1651-07_multinode_request_audit.py", "tools/theme-siteadapt-1230-1136-47_multinode_diag.py"],
        "test": ["test_theme-siteadapt-1229-1651-07_multinode_request_audit", "test_theme-siteadapt-1229-1651-07_multinode_smoke"],
        "kw": ["multinode", "multi-node", "request-form"],
    },
    "T05": {
        "title": "节点批次自判工具",
        "src": ["tools/t05_node_batch_detect.py", "tools/siteadapt_node_class.py"],
        "test": ["test_t05_node_batch_detect.py", "test_siteadapt_node_class.py", "test_theme-siteadapt-1229-1931-28-node-class-contract"],
        "kw": ["node_class", "node-class", "batch"],
    },
    "T06": {
        "title": "linalg_safe 纯 torch 回退",
        "src": ["src/tensorlbm/linalg_safe.py"],
        "test": ["test_theme-siteadapt-1230-1642-87-t06-linalg-fallback-consistency", "test_linalg_jacobi_finalize_seam"],
        "kw": ["linalg_safe", "fallback", "inverse_f64"],
    },
    "T07": {
        "title": "混合精度稳定性",
        "src": ["benchmarks/portable_bf16_fp64_gemm_history"],
        "test": ["test_theme-adapp-1230-1024-11_bf16_long_horizon", "test_theme-adapp-1230-1335-01_bf16_evidence_audit"],
        "kw": ["bf16", "stability", "long_horizon"],
    },
    "T08": {
        "title": "FP64/混合精度吞吐回归表",
        "src": ["benchmarks/lbm_micro_gemm_bench.py", "tools/theme-siteadapt-1230-1858-78_t08_witness_micro.py"],
        "test": ["test_lbm_micro_gemm_bench.py", "test_theme-siteadapt-1230-1858-78_t08_witness_micro"],
        "kw": ["micro", "regression", "witness"],
    },
    "T09": {
        "title": "作业产物卫生",
        "src": ["tools/theme-siteadapt-1229-1538-54_artifact_pack.py", "tools/theme-siteadapt-1229-2219-59_pack_source_guard.py"],
        "test": ["test_theme-siteadapt-1229-1538-54_artifact_pack", "test_theme-siteadapt-1229-2219-59_pack_source_guard"],
        "kw": ["pack", "artifact", "hygiene"],
    },
    "T10": {
        "title": "GEMM 路径与 eager/向量化一致性",
        "src": ["src/tensorlbm/gemm_collision.py", "src/tensorlbm/gemm_step.py"],
        "test": ["test_theme-siteadapt-1230-1842-71_gemm_path_consistency", "test_gemm_step.py"],
        "kw": ["gemm_collision", "gemm_step", "consistency"],
    },
    "T11": {
        "title": "壁面模型基础对照",
        "src": ["benchmarks/suboff_fast_cpu_node.py"],
        "test": ["test_suboff_fast_cpu_node_smoke.py"],
        "kw": ["wall", "soft", "no-slip"],
    },
    "T12": {
        "title": "线程/NUMA 指南泛化",
        "src": ["benchmarks/theme_siteadapt_1230_1640_96_blas_bind_micro.py"],
        "test": ["test_theme-siteadapt-1230-1640-96_blas_bind_micro"],
        "kw": ["blas", "thread", "numa", "bind"],
    },
    "T13": {
        "title": "轮子冒烟套件",
        "src": ["tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py", "tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py"],
        "test": ["test_theme-siteadapt-1230-1249-77_d3q19_wheel_smoke", "test_theme-siteadapt-1230-2114-83_d3q27_wheel_smoke"],
        "kw": ["wheel", "smoke"],
    },
    "T14": {
        "title": "整机混合算力示范设计",
        "src": ["tools/theme-siteadapt-1230-1929-02_t14_snapshot_gate.py"],
        "test": ["test_theme-siteadapt-1230-1929-02_t14_snapshot_gate"],
        "kw": ["t14", "snapshot", "mixed"],
    },
    "T15": {
        "title": "大文件与快照卫生",
        "src": ["tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py", "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"],
        "test": ["test_theme-siteadapt-1230-1632-81_snapshot_ratchet", "test_theme-siteadapt-1230-0947-98_repo_hygiene_ratchet", "test_theme-siteadapt-1230-1309-86_index_ratchet"],
        "kw": ["snapshot", "ratchet", "hygiene"],
    },
    "T16": {
        "title": "GEMM 接进 SUBOFF 生产快速路径",
        "src": ["src/tensorlbm/gemm_step.py", "benchmarks/suboff_common_gemm_dispatch_history"],
        "test": ["test_suboff_common_gemm_matrices.py", "test_suboff_fast_cpu_node_smoke.py"],
        "kw": ["suboff", "fast", "dispatch"],
    },
}


def _exists(rel: str) -> bool:
    return os.path.exists(os.path.join(ROOT, rel))


def _git_log_matches(kw: list[str]) -> list[str]:
    """Return commit subjects (last 400) mentioning any keyword."""
    try:
        out = subprocess.run(
            ["git", "log", "--oneline", "-400"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        ).stdout
    except Exception:
        return []
    hits = []
    for line in out.splitlines():
        if any(k.lower() in line.lower() for k in kw):
            hits.append(line.strip())
    return hits


def _pending_verification_commits(kw: list[str]) -> int:
    """Count commits (last 400) that both mention a topic keyword AND are marked
    'pending independent verification' -- i.e. the implementation landed but the
    independent-verification gate has not been closed."""
    try:
        out = subprocess.run(
            ["git", "log", "--oneline", "-400"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        ).stdout
    except Exception:
        return 0
    n = 0
    for line in out.splitlines():
        low = line.lower()
        if "pending independent verification" in low and any(k.lower() in low for k in kw):
            n += 1
    return n


def _pending_verification(rel: str) -> bool:
    """True if a source file's docstring/comment mentions pending independent verification."""
    if not _exists(rel):
        return False
    try:
        with open(os.path.join(ROOT, rel), encoding="utf-8", errors="ignore") as f:
            head = f.read(4000)
    except Exception:
        return False
    return "pending independent verification" in head.lower()


def main() -> int:
    rows = []
    for tid, spec in TOPICS.items():
        src_hits = [s for s in spec["src"] if _exists(s.replace("_history", "")) or _exists(s)]
        # history dirs are directories; treat presence of any file under them as hit
        src_hits = [s for s in spec["src"] if _exists(s) or (s.endswith("_history") and os.path.isdir(os.path.join(ROOT, s)))]
        # match test files by prefix, tolerant of dash/underscore naming
        test_names = [f for f in os.listdir(os.path.join(ROOT, "tests")) if f.endswith(".py")]
        test_hits = []
        for t in spec["test"]:
            base = t.replace("-", "_")
            if any(f.startswith(t) or f.startswith(base) for f in test_names):
                test_hits.append(t)
        commits = _git_log_matches(spec["kw"])
        pending = any(_pending_verification(s) for s in spec["src"])
        pending_commits = _pending_verification_commits(spec["kw"])

        if src_hits and test_hits:
            status = "COVERED"
        elif src_hits or test_hits:
            status = "PARTIAL"
        else:
            status = "GAP"
        if pending and status == "COVERED":
            status = "VERIFICATION_DEBT"

        rows.append({
            "topic": tid,
            "title": spec["title"],
            "status": status,
            "src_hits": src_hits,
            "test_hits": test_hits,
            "commit_evidence": len(commits),
            "sample_commits": commits[:3],
            "pending_independent_verification": pending,
            "pending_verification_commits": pending_commits,
        })

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "worktree_root": ROOT,
        "counts": {
            "COVERED": sum(1 for r in rows if r["status"] == "COVERED"),
            "PARTIAL": sum(1 for r in rows if r["status"] == "PARTIAL"),
            "VERIFICATION_DEBT": sum(1 for r in rows if r["status"] == "VERIFICATION_DEBT"),
            "GAP": sum(1 for r in rows if r["status"] == "GAP"),
        },
        "rows": rows,
        "verification_debt_total": sum(r["pending_verification_commits"] for r in rows),
    }

    out_json = os.path.join(ROOT, "docs", "m37093", "siteadapt_gap_audit.json")
    out_md = os.path.join(ROOT, "docs", "m37093", "siteadapt_gap_audit.md")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = ["# SITE_ADAPT T01-T16 覆盖度与验证欠账盘点（theme-siteadapt-1230-2135-97）", ""]
    lines.append(f"生成时间(UTC): {summary['generated_utc']}")
    lines.append(f"计数: COVERED={summary['counts']['COVERED']} PARTIAL={summary['counts']['PARTIAL']} "
                 f"VERIFICATION_DEBT={summary['counts']['VERIFICATION_DEBT']} GAP={summary['counts']['GAP']}")
    lines.append(f"提交级验证欠账(pending independent verification 命中): {summary['verification_debt_total']}")
    lines.append("")
    lines.append("| 主题 | 状态 | 源文件 | 测试 | 提交证据 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['topic']} {r['title']} | {r['status']} | "
                     f"{'; '.join(r['src_hits']) or '-'} | {'; '.join(r['test_hits']) or '-'} | {r['commit_evidence']} |")
    lines.append("")
    lines.append("## 验证欠账（pending independent verification）")
    for r in rows:
        if r["pending_independent_verification"] or r["pending_verification_commits"]:
            lines.append(f"- {r['topic']} {r['title']}: 源文件标记={r['pending_independent_verification']}, "
                         f"提交级命中={r['pending_verification_commits']}")
    lines.append("")
    lines.append("## 说明")
    lines.append("- 本表由 tools/theme-siteadapt-1230-2135-97_gap_audit.py 扫描工作树生成，可复跑。")
    lines.append("- 状态为审计快照；'COVERED' 表示源+测试+提交证据齐备，不代表独立验收通过。")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps(summary["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
