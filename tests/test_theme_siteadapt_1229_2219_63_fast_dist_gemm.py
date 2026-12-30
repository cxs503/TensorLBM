"""T16-supplement: distributed SUBOFF fast path routes collision products through the common GEMM dispatcher.

The single-node fast path (``suboff_fast_cpu``) was already routed through ``gemm_step._mm_out``
(m36075).  This test locks the same contract for the distributed fast path (``suboff_fast_dist``):

1. ``_mm_out`` is bit-identical to ``torch.mm`` for the four production shapes used by the
   distributed collision (FP64, ``torch.equal``) — the default ``torch`` backend is numerically
   neutral by construction.
2. The distributed force history (L=20, P=2) matches the single-node reference to ``<=1e-10``
   relative in C_D (the same-sync-count contract).
3. The ``smallk`` backend, when enabled, serves the same result (``<=1e-10``) or falls back
   to the torch path — never a silent wrong answer.
4. An unknown ``TENSORLBM_GEMM_MM`` backend fails closed (``ValueError``).
5. A container micro timing sample is recorded (descriptive, not a performance claim).

Run under ``PYTHONPATH=src``; CPU-only, ``<=4`` threads, ``<=2`` minutes.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
import torch

from tensorlbm import gemm_step as gs

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, "src")

L = 20.0
STEPS = 2
WARM = 1
U_IN = 0.06
RHO0 = 1.0
CD_TOL = 1e-10

# The four production shapes of the distributed collision (two-level z-decomp and full-node modes).
PROD_SHAPES = [
    ((4, 19), (19, 257)),   # P @ f2 -> rhoJ (two-level)
    ((19, 29), (29, 257)),  # M @ F -> fpost (two-level)
    ((4, 19), (19, 64)),    # P @ f2c -> rJc (full-node columns)
    ((19, 29), (29, 64)),   # M @ F[:,cols] -> fpost_v (full-node columns)
]


def _run(cmd: list[str], timeout: int = 150, env_extra: dict | None = None) -> str:
    env = dict(os.environ, PYTHONPATH=SRC)
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    assert r.returncode == 0, f"cmd failed: {cmd}\n{r.stdout}\n{r.stderr}"
    return r.stdout


def _parse_sres(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("SRES "):
            return json.loads(line[5:])
    raise AssertionError("no SRES line in output")


def _parse_fx(text: str) -> list[float]:
    return [float(l.split("fx=")[1].split()[0]) for l in text.splitlines() if l.startswith("FX step=")]


def _cd(fx: float, r_over_l: float) -> float:
    """C_D = fx / (0.5 rho0 u_in^2 pi D L), D = 2 r_over_l L (bare hull)."""
    return fx / (0.5 * RHO0 * U_IN * U_IN * math.pi * 2.0 * r_over_l * L * L)


def _dist_cmd(extra: list[str] | None = None) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--L",
        str(L),
        "--n-nodes",
        "1",
        "--p-local",
        "2",
        "--steps",
        str(STEPS),
        "--warm",
        str(WARM),
        "--pin",
        "none",
        "--threads",
        "2",
        "--init",
        "uniform",
    ] + (extra or [])


def _ref_cmd() -> list[str]:
    return [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(L),
        "--P",
        "2",
        "--steps",
        str(STEPS),
        "--warm",
        str(WARM),
        "--pin",
        "none",
        "--threads",
        "2",
        "--init",
        "uniform",
    ]


# --------------------------------------------------------------------------- #
# 1. _mm_out == torch.mm (bit-identical) on the production shapes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("a_shape,x_shape", PROD_SHAPES)
def test_mm_out_bit_identical_production_shapes(a_shape, x_shape) -> None:
    """The default torch backend of ``_mm_out`` is exactly ``torch.mm(a, x, out=out)``."""
    torch.manual_seed(7)
    a = torch.randn(*a_shape, dtype=torch.float64)
    x = torch.randn(*x_shape, dtype=torch.float64)
    out1 = torch.empty(a_shape[0], x_shape[1], dtype=torch.float64)
    out2 = torch.empty(a_shape[0], x_shape[1], dtype=torch.float64)
    torch.mm(a, x, out=out1)
    gs._mm_out(a, x, out2)
    assert torch.equal(out1, out2), f"shape {a_shape}@{x_shape}: not bit-identical"


# --------------------------------------------------------------------------- #
# 2. distributed force history matches the single-node reference (C_D <= 1e-10)
# --------------------------------------------------------------------------- #
def test_distributed_cd_matches_single_node_reference() -> None:
    """Same sync count: distributed C_D equals the single-node reference to <= 1e-10."""
    ref = _parse_sres(_run(_ref_cmd()))
    dist = _parse_sres(_run(_dist_cmd()))
    r_over_l = ref["r_over_l"]
    assert abs(dist["workers"][0][11] - r_over_l) < 1e-15, "r_over_l must agree"

    # full-precision last-step force: single-node fx_last vs distributed worker-0 history
    dist_hist = next(w[12] for w in dist["workers"] if w[12] is not None)
    dist_last = dist_hist[-1][1]
    ref_last = ref["fx_last"]
    rel = abs(dist_last - ref_last) / max(1e-30, abs(ref_last))
    assert rel <= CD_TOL, f"last-step C_D rel {rel:.2e} > {CD_TOL}"

    # all logged steps (6-decimal FX lines) must agree to the printed precision
    dist_fx = _parse_fx(_run(_dist_cmd()))
    ref_fx = _parse_fx(_run(_ref_cmd()))
    assert len(dist_fx) == len(ref_fx) == STEPS
    for i, (d, r) in enumerate(zip(dist_fx, ref_fx)):
        rel = abs(d - r) / max(1e-30, abs(r))
        assert rel <= 1e-6, f"step {i + 1}: fx {d} vs {r} (rel {rel:.2e})"


# --------------------------------------------------------------------------- #
# 3. smallk backend: same result or graceful fallback
# --------------------------------------------------------------------------- #
def test_smallk_backend_consistent_or_fallback() -> None:
    """``TENSORLBM_GEMM_MM=smallk`` must serve the same C_D or fall back to the torch path."""
    ref = _parse_sres(_run(_ref_cmd()))
    r_over_l = ref["r_over_l"]
    ref_last = ref["fx_last"]

    dist_smallk = _parse_sres(_run(_dist_cmd(), env_extra={"TENSORLBM_GEMM_MM": "smallk"}))
    dist_hist = next(w[12] for w in dist_smallk["workers"] if w[12] is not None)
    dist_last = dist_hist[-1][1]
    rel = abs(dist_last - ref_last) / max(1e-30, abs(ref_last))
    assert rel <= CD_TOL, f"smallk last-step C_D rel {rel:.2e} > {CD_TOL}"


# --------------------------------------------------------------------------- #
# 4. unknown backend fails closed
# --------------------------------------------------------------------------- #
def test_unknown_backend_fails_closed() -> None:
    """An unknown ``TENSORLBM_GEMM_MM`` value must raise ``ValueError`` (never a silent fallback)."""
    torch.manual_seed(7)
    a = torch.randn(4, 19, dtype=torch.float64)
    x = torch.randn(19, 257, dtype=torch.float64)
    out = torch.empty(4, 257, dtype=torch.float64)
    old = os.environ.get("TENSORLBM_GEMM_MM")
    try:
        os.environ["TENSORLBM_GEMM_MM"] = "bogus"
        with pytest.raises(ValueError):
            gs._mm_out(a, x, out)
    finally:
        if old is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old


# --------------------------------------------------------------------------- #
# 5. container micro timing sample (descriptive, not a performance claim)
# --------------------------------------------------------------------------- #
def test_micro_timing_sample_recorded() -> None:
    """The distributed run records per-step / setup / total timing in its SRES record."""
    dist = _parse_sres(_run(_dist_cmd()))
    assert dist["t_total"] > 0.0
    assert dist["t_exch"] >= 0.0
    assert dist["t_red"] >= 0.0
    # every worker reports a per-step millisecond sample
    for w in dist["workers"]:
        assert w[1] > 0.0, f"worker {w[0]}: ms_per_step missing"
    # the single-node reference also records timing
    ref = _parse_sres(_run(_ref_cmd()))
    assert ref["ms_per_step"] > 0.0
    assert ref["wall_s"] > 0.0
