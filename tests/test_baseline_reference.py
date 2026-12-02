"""Unit tests for the pytest-baseline-reference engine (m29177).

Covers the upstream pylbm reference-regression semantics:
* per-point tolerance |got-ref| <= max(atol, rtol*|ref|)
* missing baseline = hard error (never a silent skip)
* sha256 fingerprint detects a tampered baseline
* generate mode round-trips a real block
* benchmark table is a pure function of (ref, got)
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorlbm.baseline_io import (
    BaselineBlockError,
    block_sha256,
    load_baseline_block,
    save_baseline_block,
)
from tensorlbm.verification.baseline_reference import (
    ATOL_DEFAULT,
    RTOL_DEFAULT,
    benchmark_table,
    compare_baseline,
    generate_baseline,
)


def _fields(scale: float = 1.0) -> dict[str, np.ndarray]:
    x = np.linspace(-1.0, 1.0, 17)
    return {
        "ux": np.sin(x)[None, :].repeat(5, axis=0) * scale,
        "uy": np.cos(x)[None, :].repeat(5, axis=0) * scale,
    }


class TestToleranceSemantics:
    def test_identical_blocks_pass(self) -> None:
        r = compare_baseline(_fields(), _fields())
        assert r.passed
        assert r.n_violations == 0
        assert r.max_abs_err == 0.0

    def test_machine_noise_within_atol_passes(self) -> None:
        got = _fields()
        ref = _fields()
        got["ux"] = got["ux"] + 1e-9  # below atol=1e-7
        r = compare_baseline(got, ref)
        assert r.passed

    def test_real_regression_fails(self) -> None:
        got = _fields()
        ref = _fields()
        got["ux"][2, 3] += 1e-3  # a genuine solver change
        r = compare_baseline(got, ref)
        assert not r.passed
        assert r.n_violations == 1
        assert r.fields["ux"]["n_violations"] == 1
        assert r.fields["uy"]["n_violations"] == 0

    def test_rtol_branch_for_large_reference(self) -> None:
        # |ref| = 1e6: tol = max(1e-7, 1e-14*1e6) = 1e-8 -> 1e-9 still passes
        ref = {"a": np.array([[1e6, -1e6]])}
        got_ok = {"a": np.array([[1e6 + 1e-9, -1e6 - 1e-9]])}
        got_bad = {"a": np.array([[1e6 + 1e-7, -1e6]])}
        assert compare_baseline(got_ok, ref).passed
        assert not compare_baseline(got_bad, ref).passed

    def test_defaults_match_upstream(self) -> None:
        assert ATOL_DEFAULT == 1e-7
        assert RTOL_DEFAULT == 1e-14

    def test_field_mismatch_is_error(self) -> None:
        with pytest.raises(BaselineBlockError):
            compare_baseline({"ux": np.ones((2, 2))}, {"uy": np.ones((2, 2))})

    def test_shape_mismatch_is_error(self) -> None:
        with pytest.raises(BaselineBlockError):
            compare_baseline({"ux": np.ones((2, 2))}, {"ux": np.ones((2, 3))})


class TestBaselineIo:
    def test_missing_baseline_is_hard_error(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="hard error|not found"):
            load_baseline_block(tmp_path / "nope.npz")

    def test_round_trip_and_sha256(self, tmp_path) -> None:
        p = tmp_path / "block.npz"
        save_baseline_block(p, _fields(), case="unit-case", config={"nx": 5})
        block = load_baseline_block(p)
        assert block["meta"]["case"] == "unit-case"
        assert block["meta"]["sha256"] == block_sha256(
            {k: v for k, v in block.items() if k != "meta"} | {"meta": block["meta"]}
        )
        np.testing.assert_allclose(block["ux"], _fields()["ux"])

    def test_tampered_payload_fails_sha256(self, tmp_path) -> None:
        p = tmp_path / "block.npz"
        save_baseline_block(p, _fields(), case="unit-case")
        with np.load(p) as data:
            payload = {k: data[k] for k in data.files}
        payload["ux"] = payload["ux"] + 1e-3
        np.savez(p, **payload)
        with pytest.raises(BaselineBlockError, match="sha256"):
            load_baseline_block(p)

    def test_generate_mode_round_trips(self, tmp_path) -> None:
        p = tmp_path / "gen.npz"
        generate_baseline(p, _fields(scale=2.0), case="gen-case")
        block = load_baseline_block(p)
        np.testing.assert_allclose(block["uy"], _fields(scale=2.0)["uy"])


class TestBenchmarkTable:
    def test_rows_carry_ref_and_got(self) -> None:
        ref = _fields()
        got = _fields()
        got["ux"] = got["ux"] + 1e-8
        rows = benchmark_table(ref, got, max_rows=8)
        assert rows
        assert all(set(r) == {"field", "index", "ref", "got", "abs_err", "rel_err"} for r in rows)
        ux_rows = [r for r in rows if r["field"] == "ux"]
        assert all(abs(r["abs_err"] - 1e-8) < 1e-12 for r in ux_rows)

    def test_downsampling_respects_max_rows(self) -> None:
        ref = _fields()
        rows = benchmark_table(ref, ref, max_rows=4)
        assert len([r for r in rows if r["field"] == "ux"]) <= 4
