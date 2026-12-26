"""Regression guard: a benchmark verdict must be backed by fresh, matching artifacts.

Anchor: ``BENCH-LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED``
(``benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/``).

Failure mode this pins (mission 35449 audit): a verdict.json was committed that
carried numbers with **no** results artifact behind them, i.e. the numbers were
re-used from an earlier run instead of coming from the round being judged.  The
guard is mechanical and cheap:

* ``verdict.json`` must name its mission/round and a non-empty artifact list;
* every listed artifact must exist in the work tree;
* ``got`` / ``rel_error`` must be recomputable from ``results_r2.json`` and the
  case spec (no hand-typed numbers);
* ``results_r2.json`` must carry run provenance (host, UTC stamps, digests) and
  its recorded ``series_sha256`` must match the committed ``series_r2.npz``;
* the run must not have been resumed from a checkpoint and must have discarded
  the warm-up window;
* PASS requires both scored quantities inside tolerance **and** all integrity
  checks true.

The test is skipped (not failed) when the R2 artifacts are absent, so that the
suite stays green on branches that do not carry this round's artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks" / "LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED"
VERDICT = BENCH_DIR / "verdict.json"
RESULTS = BENCH_DIR / "results_r2.json"
SERIES = BENCH_DIR / "series_r2.npz"
CASE = BENCH_DIR / "case.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


pytestmark = pytest.mark.skipif(
    not (VERDICT.exists() and RESULTS.exists()),
    reason="R2 artifacts (verdict.json / results_r2.json) not present in this tree",
)


def test_verdict_has_identity_and_existing_artifacts() -> None:
    v = _load(VERDICT)
    assert isinstance(v["mission_id"], int) and v["mission_id"] > 0
    assert isinstance(v["round"], int) and v["round"] >= 1
    assert v["verdict"] in {"PASS", "FAIL"}
    assert v["repro_cmd"].strip()
    assert v["artifacts"], "verdict must list the artifacts that back it"
    for rel in v["artifacts"]:
        if rel.endswith("/"):
            assert (ROOT / rel).is_dir(), rel
        else:
            assert (ROOT / rel).exists(), rel


def test_got_and_errors_are_recomputable_from_results() -> None:
    v, res, case = _load(VERDICT), _load(RESULTS), _load(CASE)
    refs = {r["quantity"]: r for r in case["ref"] if r.get("scored", True)}
    tol = float(case["tolerance"]["rel_tol"])

    assert v["got"]["Cd"] == res["cd"]
    assert v["got"]["St"] == res["st"]

    err_cd = abs(res["cd"] - float(refs["Cd"]["value"])) / float(refs["Cd"]["value"])
    err_st = abs(res["st"] - float(refs["St"]["value"])) / float(refs["St"]["value"])
    assert math.isclose(v["rel_error"]["Cd"], round(err_cd, 4), abs_tol=1e-9)
    assert math.isclose(v["rel_error"]["St"], round(err_st, 4), abs_tol=1e-9)
    assert math.isclose(float(v["tolerance"]["rel_tol"]), tol)

    expect_pass = err_cd <= tol and err_st <= tol and all(v["integrity_checks"].values())
    assert (v["verdict"] == "PASS") == expect_pass


def test_results_carry_provenance_and_matching_digest() -> None:
    res = _load(RESULTS)
    prov = res["provenance"]
    for key in (
        "started_utc",
        "finished_utc",
        "host",
        "device",
        "threads",
        "torch",
        "run_py_sha256",
        "series_sha256",
    ):
        assert prov.get(key), f"provenance.{key} missing"
    assert res["resumed_from"] == 0, "a resumed run cannot be an independent verification"
    assert res["analyze_from"] == int(res["steps"] * res["warmup_frac"]), (
        "warm-up must be discarded"
    )
    assert res["finite"] is True
    if SERIES.exists():
        digest = hashlib.sha256(SERIES.read_bytes()).hexdigest()
        assert prov["series_sha256"] == digest, (
            "committed series does not match the digest recorded at run time"
        )


def test_series_artifact_matches_results_shape() -> None:
    if not SERIES.exists():
        pytest.skip("series_r2.npz not committed in this tree")
    import numpy as np

    ser = np.load(SERIES)
    res = _load(RESULTS)
    assert ser["cd"].size == res["steps"]
    assert ser["cl"].size == res["steps"]
    assert int(ser["analyze_from"]) == res["analyze_from"]
    w0 = int(res["analyze_from"])
    assert math.isclose(float(ser["cd"][w0:].mean()), res["cd"], abs_tol=5e-4)
