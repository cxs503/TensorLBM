"""X362 预算表算术一致性测试（fail-closed：任何不一致即失败）。

验证点：
  1. 输出 JSON 可解析且 schema 键齐全；
  2. 每行算术：total_steps == n_ftt * steps_per_ftt；wall_s == total_steps * s_per_step（1e-9 相对）；
     cost == wall_s * nodes / 3600（1e-9 相对）；
  3. checkpoint 段数 == ceil(total_steps / floor(900 / s_per_step))；
  4. 裁决行 = 表内对应单位的最小成本行（次级行除外）；
  5. prereg 对照的 actual 与表内对应行一致。
"""
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs" / "suboff_accuracy" / "X362_confirm_budget.json"
SEG_S = 900.0


@pytest.fixture(scope="module")
def data():
    assert OUT.exists(), "先运行 tools/suboff_accuracy/x362_confirm_budget.py"
    return json.loads(OUT.read_text(encoding="utf-8"))


def _reading(data, rid):
    return next(r for r in data["readings"] if r["id"] == rid)


def test_schema(data):
    for key in ("lane", "task", "generated_at", "requirements", "readings",
                "rows", "verdict", "prereg_check", "prereg_all_inside"):
        assert key in data, f"missing key {key}"
    assert data["lane"] == "X362"
    assert data["requirements"]["base_ftt"] == 7
    assert data["requirements"]["gate_ftt"] == 10
    assert len(data["readings"]) == 8
    assert len(data["rows"]) == 16  # 8 读数 × 2 FTT 数


def test_row_arithmetic(data):
    for x in data["rows"]:
        r = _reading(data, x["reading"])
        if x["cost"] is None:
            assert r["steps_per_ftt"] is None
            continue
        assert x["total_steps"] == x["n_ftt"] * r["steps_per_ftt"]
        assert math.isclose(x["wall_s"], x["total_steps"] * r["s_per_step"], rel_tol=1e-9, abs_tol=1e-3)
        assert math.isclose(x["cost"], x["wall_s"] * r["nodes"] / 3600.0, rel_tol=1e-9, abs_tol=1e-3)
        sps = max(1, int(math.floor(SEG_S / r["s_per_step"])))
        assert x["steps_per_segment"] == sps
        assert x["segments"] == math.ceil(x["total_steps"] / sps)
        # 单段墙钟确实 ≤900 s
        assert sps * r["s_per_step"] <= SEG_S + 1e-9


def test_verdict_is_min(data):
    base = [x for x in data["rows"] if x["n_ftt"] == 7 and x["cost"] is not None
            and not _reading(data, x["reading"]).get("secondary")]
    cpu = [x for x in base if x["unit"] == "node_h"]
    gpu = [x for x in base if x["unit"] == "h_per_card"]
    assert data["verdict"]["cheapest_cpu_7ftt"]["reading"] == min(cpu, key=lambda x: x["cost"])["reading"]
    if gpu:
        assert data["verdict"]["cheapest_gpu_7ftt"]["reading"] == min(gpu, key=lambda x: x["cost"])["reading"]


def test_prereg_check_consistent(data):
    assert len(data["prereg_check"]) == 3
    for c in data["prereg_check"]:
        row = next(x for x in data["rows"] if x["reading"] == c["reading"] and x["n_ftt"] == 7)
        assert c["actual"] == row["cost"]
        assert c["inside"] == (c["actual"] is not None and c["predicted"][0] <= c["actual"] <= c["predicted"][1])
    assert data["prereg_all_inside"] == all(c["inside"] for c in data["prereg_check"])


def test_known_anchors(data):
    """锚点数字（来自 SP0/H8 归档读数，防脚本回归）：
    L=240 快批单节点 7 FTT = 168,000 步 ≈ 11.43 节点·时；
    GPU 嵌套单卡 7 FTT = 35,000 root 步 ≈ 5.0 h/卡。"""
    row = next(x for x in data["rows"] if x["reading"] == "cpu_L240_fast_1n" and x["n_ftt"] == 7)
    assert row["total_steps"] == 168000
    assert math.isclose(row["cost"], 168000 * 0.244847 / 3600.0, rel_tol=1e-4, abs_tol=5e-4)  # cost 已舍入 3 位小数
    assert 11.0 <= row["cost"] <= 16.0
    row = next(x for x in data["rows"] if x["reading"] == "gpu_L60_nested_1card" and x["n_ftt"] == 7)
    assert row["total_steps"] == 35000
    assert 4.5 <= row["cost"] <= 5.5
