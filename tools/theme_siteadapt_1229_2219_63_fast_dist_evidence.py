"""One-shot evidence for m36315: distributed SUBOFF fast path via the common GEMM dispatcher.

Reproduces the four checks of ``tests/test_theme_siteadapt_1229_2219_63_fast_dist_gemm.py``
and writes a JSON evidence record (zero hand-copied numbers):

1. ``_mm_out`` == ``torch.mm`` bit-identical on the four production shapes (FP64);
2. distributed C_D (L=20, P=2) vs single-node reference, max relative diff;
3. ``TENSORLBM_GEMM_MM=smallk`` consistency (or graceful fallback);
4. unknown backend fails closed;
5. container micro timing sample (per-step / total, descriptive only).

Run: ``PYTHONPATH=src python tools/theme_siteadapt_1229_2219_63_fast_dist_evidence.py --out <path>``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm import gemm_step as gs  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
L = 20.0
STEPS = 2
WARM = 1
U_IN = 0.06
RHO0 = 1.0
CD_TOL = 1e-10
PROD_SHAPES = [
    ((4, 19), (19, 257)),
    ((19, 29), (29, 257)),
    ((4, 19), (19, 64)),
    ((19, 29), (29, 64)),
]


def _run(cmd: list[str], timeout: int = 150, env_extra: dict | None = None) -> str:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    if env_extra:
        env.update(env_extra)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def _parse_sres(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("SRES "):
            return json.loads(line[5:])
    raise AssertionError("no SRES line")


def _cd(fx: float, r_over_l: float) -> float:
    return fx / (0.5 * RHO0 * U_IN * U_IN * math.pi * 2.0 * r_over_l * L * L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ev = {"schema": 1, "task_key": "theme-siteadapt-1229-2219-63", "ts": time.time()}

    # 1. bit-identical on production shapes
    bit = []
    torch.manual_seed(7)
    for a_shape, x_shape in PROD_SHAPES:
        aa = torch.randn(*a_shape, dtype=torch.float64)
        xx = torch.randn(*x_shape, dtype=torch.float64)
        o1 = torch.empty(a_shape[0], x_shape[1], dtype=torch.float64)
        o2 = torch.empty(a_shape[0], x_shape[1], dtype=torch.float64)
        torch.mm(aa, xx, out=o1)
        gs._mm_out(aa, xx, o2)
        bit.append({"a": list(a_shape), "x": list(x_shape), "bit_identical": bool(torch.equal(o1, o2))})
    ev["bit_identical"] = bit

    # 2. distributed vs single-node C_D
    ref = _parse_sres(_run([sys.executable, "-m", "tensorlbm.suboff_fast_cpu", "--L", str(L),
                            "--P", "2", "--steps", str(STEPS), "--warm", str(WARM),
                            "--pin", "none", "--threads", "2", "--init", "uniform"]))
    dist = _parse_sres(_run([sys.executable, "-m", "tensorlbm.suboff_fast_dist", "--L", str(L),
                             "--n-nodes", "1", "--p-local", "2", "--steps", str(STEPS),
                             "--warm", str(WARM), "--pin", "none", "--threads", "2",
                             "--init", "uniform"]))
    r_over_l = ref["r_over_l"]
    dist_hist = next(w[12] for w in dist["workers"] if w[12] is not None)
    dist_last = dist_hist[-1][1]
    ref_last = ref["fx_last"]
    cd_rel = abs(dist_last - ref_last) / max(1e-30, abs(ref_last))
    ev["cd"] = {
        "r_over_l": r_over_l,
        "dist_last_fx": dist_last,
        "ref_last_fx": ref_last,
        "cd_rel": cd_rel,
        "cd_tol": CD_TOL,
        "pass": cd_rel <= CD_TOL,
    }

    # 3. smallk backend
    dist_smallk = _parse_sres(_run([sys.executable, "-m", "tensorlbm.suboff_fast_dist", "--L", str(L),
                                    "--n-nodes", "1", "--p-local", "2", "--steps", str(STEPS),
                                    "--warm", str(WARM), "--pin", "none", "--threads", "2",
                                    "--init", "uniform"],
                                   env_extra={"TENSORLBM_GEMM_MM": "smallk"}))
    sk_hist = next(w[12] for w in dist_smallk["workers"] if w[12] is not None)
    sk_last = sk_hist[-1][1]
    sk_rel = abs(sk_last - ref_last) / max(1e-30, abs(ref_last))
    ev["smallk"] = {"last_fx": sk_last, "rel_vs_ref": sk_rel, "pass": sk_rel <= CD_TOL}

    # 4. unknown backend fails closed
    old = os.environ.get("TENSORLBM_GEMM_MM")
    try:
        os.environ["TENSORLBM_GEMM_MM"] = "bogus"
        try:
            gs._mm_out(torch.randn(4, 19, dtype=torch.float64),
                       torch.randn(19, 257, dtype=torch.float64),
                       torch.empty(4, 257, dtype=torch.float64))
            ev["unknown_backend"] = {"raised": False}
        except ValueError:
            ev["unknown_backend"] = {"raised": True}
    finally:
        if old is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = old

    # 5. micro timing sample
    ev["timing"] = {
        "dist_t_total_s": dist["t_total"],
        "dist_t_exch_s": dist["t_exch"],
        "dist_t_red_s": dist["t_red"],
        "dist_worker_ms_per_step": [w[1] for w in dist["workers"]],
        "ref_ms_per_step": ref["ms_per_step"],
        "ref_wall_s": ref["wall_s"],
        "note": "descriptive container micro sample; not a cross-node performance claim",
    }

    out = a.out or str(REPO / "artifacts" / "theme_siteadapt_1229_2219_63_evidence.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
