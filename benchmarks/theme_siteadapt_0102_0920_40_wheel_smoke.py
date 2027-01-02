"""T13 wheel smoke suite (theme-siteadapt-0102-0920-40).

Generic health check for a candidate torch wheel before it is used to submit
production jobs on the CPU runner.  The suite runs seven checks in-process,
writes a JSON ledger (per-check status / detail / elapsed time / backend
evidence) and exits 0 iff no check failed.

Checks
------
c1_import              ``import tensorlbm`` succeeds.
c2_import_solver3d     ``import tensorlbm.solver3d`` succeeds (the D3Q19 MRT
                       build is lazy, so import must not require LAPACK).
c3_mrt_rank            D3Q19 MRT matrix rank is 19 (``linalg_safe.rank_f64``).
c4_mrt_inverse         two-sided identity residual of the production MRT
                       inverse is <= 1e-10 (max norm).
c5_gemm_path           ``gemm_step._mm_out`` matches the ``torch.mm``
                       reference to relative error <= 1e-12 (fp64).
c6_one_step            one periodic D3Q19 BGK step (8x8x8, kernel "ab") stays
                       finite and conserves mass to <= 1e-12.
c7_no_lapack_fallback  LAPACK entry points (``torch.linalg.inv``,
                       ``np.linalg.inv``, ``torch.linalg.matrix_rank``,
                       ``torch.linalg.svdvals``) are patched out to simulate a
                       wheel without LAPACK; the production MRT build must then
                       succeed through the pure-torch fallbacks, the rank must
                       still be 19, the inverse residual must still be <= 1e-10,
                       and the fallback calls must be recorded as evidence.

The suite is fail-closed: any exception inside a check is recorded as a
``fail`` with the exception type, never swallowed.

Usage
-----
    python benchmarks/theme-siteadapt-0102-0920-40_wheel_smoke.py --out <json>

Exit code 0 = all checks passed, 1 = at least one check failed.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "src"))

import argparse
import datetime
import json
import platform
import sys
import time
from pathlib import Path

SCHEMA = "wheel-smoke/v1"
TASK_KEY = "theme-siteadapt-0102-0920-40"
INVERSE_RESIDUAL_BOUND = 1e-10
GEMM_REL_ERR_BOUND = 1e-12
MASS_DRIFT_BOUND = 1e-12
EXPECTED_RANK = 19


def _check(check_id: str, fn):
    """Run one check; record status/detail/elapsed.  Fail-closed."""
    t0 = time.perf_counter()
    extra: dict = {}
    try:
        detail, extra = fn()
        status = "pass"
    except Exception as exc:  # noqa: BLE001 - fail-closed by design
        status = "fail"
        detail = f"{type(exc).__name__}: {exc}"
    return {
        "id": check_id,
        "status": status,
        "detail": detail,
        "elapsed_s": round(time.perf_counter() - t0, 6),
        "extra": extra,
    }


def _c1_import():
    import tensorlbm  # noqa: F401

    return "tensorlbm imported", {}


def _c2_import_solver3d():
    import tensorlbm.solver3d  # noqa: F401

    return "tensorlbm.solver3d imported (lazy MRT build intact)", {}


def _mrt_matrices():
    import numpy as np

    import tensorlbm.solver3d as s3d

    m_list, minv_list = s3d._get_d3q19_mrt_data()
    return np.array(m_list, dtype=np.float64), np.array(minv_list, dtype=np.float64)


def _c3_mrt_rank():
    import tensorlbm.linalg_safe as ls

    m, _ = _mrt_matrices()
    rank = int(ls.rank_f64(m))
    if rank != EXPECTED_RANK:
        raise AssertionError(f"MRT rank {rank} != {EXPECTED_RANK}")
    return f"rank_f64(MRT) = {rank}", {"rank": rank}


def _c4_mrt_inverse():
    import numpy as np

    m, minv = _mrt_matrices()
    ident = np.eye(m.shape[0], dtype=np.float64)
    residual = float(
        max(np.abs(m @ minv - ident).max(), np.abs(minv @ m - ident).max())
    )
    if residual > INVERSE_RESIDUAL_BOUND:
        raise AssertionError(
            f"two-sided identity residual {residual:.3e} > {INVERSE_RESIDUAL_BOUND:.1e}"
        )
    return f"two-sided identity residual = {residual:.3e}", {"residual": residual}


def _c5_gemm_path():
    import numpy as np
    import torch

    from tensorlbm import gemm_step as gs

    p_np, m_np = gs.build_mats(tau=0.05, dtype=np.float64)
    p_t = torch.as_tensor(np.asarray(p_np, dtype=np.float64))
    m_t = torch.as_tensor(np.asarray(m_np, dtype=np.float64))
    f = torch.rand(19, 128, dtype=torch.float64) + 0.5
    mom = torch.empty(p_t.shape[0], 128, dtype=torch.float64)
    gs._mm_out(p_t, f, mom, mode="float64")
    ref_mom = p_t @ f
    rel_mom = float((mom - ref_mom).abs().max() / ref_mom.abs().max())
    fp = torch.rand(m_t.shape[1], 128, dtype=torch.float64) + 0.5
    out = torch.empty(19, 128, dtype=torch.float64)
    gs._mm_out(m_t, fp, out, mode="float64")
    ref_out = m_t @ fp
    rel_out = float((out - ref_out).abs().max() / ref_out.abs().max())
    rel = max(rel_mom, rel_out)
    if rel > GEMM_REL_ERR_BOUND:
        raise AssertionError(f"rel err {rel:.3e} > {GEMM_REL_ERR_BOUND:.1e}")
    return (
        f"_mm_out vs torch.mm rel err = {rel:.3e} "
        f"(moments {rel_mom:.3e}, populations {rel_out:.3e})",
        {"rel_err": rel, "rel_err_moments": rel_mom, "rel_err_populations": rel_out},
    )


def _c6_one_step():
    import torch

    from tensorlbm.solver3d import step_stream_collide3d

    f0 = torch.rand(19, 8, 8, 8, dtype=torch.float64) + 0.5
    f1 = step_stream_collide3d(f0, 1.0, kernel="ab")
    if not bool(torch.isfinite(f1).all()):
        raise AssertionError("post-step populations contain non-finite values")
    mass0 = float(f0.sum())
    drift = abs(float(f1.sum()) - mass0) / mass0
    if drift > MASS_DRIFT_BOUND:
        raise AssertionError(f"mass drift {drift:.3e} > {MASS_DRIFT_BOUND:.1e}")
    return f"one BGK step finite, mass drift = {drift:.3e}", {"mass_drift": drift}


def _c7_no_lapack_fallback():
    """Simulate a wheel without LAPACK and require the pure-torch fallbacks."""
    import numpy as np
    import torch

    import tensorlbm.linalg_safe as ls
    import tensorlbm.solver3d as s3d
    import tensorlbm.theme_siteadapt_1230_0753_29_rank as rk

    calls = {"inv": 0, "rank": 0, "svd": 0}
    orig_inv = ls._inverse_f64_pure_torch
    orig_rank = ls._rank_f64_pure_torch
    orig_svd = rk._singular_values_f64_pure_torch

    def _rec_inv(m):
        calls["inv"] += 1
        return orig_inv(m)

    def _rec_rank(m, tol=None):
        calls["rank"] += 1
        return orig_rank(m, tol=tol)

    def _rec_svd(m):
        calls["svd"] += 1
        return orig_svd(m)

    def _missing(*_a, **_k):
        raise RuntimeError("simulated missing LAPACK")

    orig_t_inv = torch.linalg.inv
    orig_np_inv = np.linalg.inv
    orig_t_rank = torch.linalg.matrix_rank
    orig_t_svd = torch.linalg.svdvals
    torch.linalg.inv = _missing
    np.linalg.inv = _missing
    torch.linalg.matrix_rank = _missing
    torch.linalg.svdvals = _missing
    ls._inverse_f64_pure_torch = _rec_inv
    ls._rank_f64_pure_torch = _rec_rank
    rk._singular_values_f64_pure_torch = _rec_svd
    saved_cache = s3d._MRT3D_CACHE
    s3d._MRT3D_CACHE = None
    try:
        m_list, minv_list = s3d._get_d3q19_mrt_data()
        m = np.array(m_list, dtype=np.float64)
        minv = np.array(minv_list, dtype=np.float64)
        rank = int(ls.rank_f64(m))
        ident = np.eye(m.shape[0], dtype=np.float64)
        residual = float(
            max(np.abs(m @ minv - ident).max(), np.abs(minv @ m - ident).max())
        )
    finally:
        s3d._MRT3D_CACHE = saved_cache
        torch.linalg.inv = orig_t_inv
        np.linalg.inv = orig_np_inv
        torch.linalg.matrix_rank = orig_t_rank
        torch.linalg.svdvals = orig_t_svd
        ls._inverse_f64_pure_torch = orig_inv
        ls._rank_f64_pure_torch = orig_rank
        rk._singular_values_f64_pure_torch = orig_svd

    if calls["inv"] < 1 or calls["svd"] < 1:
        raise AssertionError(
            f"pure-torch fallbacks were not exercised (calls={calls}); "
            "the no-LAPACK simulation is inconclusive"
        )
    if rank != EXPECTED_RANK:
        raise AssertionError(f"no-LAPACK rank {rank} != {EXPECTED_RANK}")
    if residual > INVERSE_RESIDUAL_BOUND:
        raise AssertionError(
            f"no-LAPACK inverse residual {residual:.3e} > {INVERSE_RESIDUAL_BOUND:.1e}"
        )
    return (
        f"no-LAPACK sim: rank={rank}, residual={residual:.3e}, "
        f"fallback calls={calls}",
        {"rank": rank, "residual": residual, "fallback_calls": calls},
    )


CHECKS = (
    ("c1_import", _c1_import),
    ("c2_import_solver3d", _c2_import_solver3d),
    ("c3_mrt_rank", _c3_mrt_rank),
    ("c4_mrt_inverse", _c4_mrt_inverse),
    ("c5_gemm_path", _c5_gemm_path),
    ("c6_one_step", _c6_one_step),
    ("c7_no_lapack_fallback", _c7_no_lapack_fallback),
)


def run_suite(out_path: str | Path | None = None) -> tuple[int, dict]:
    """Run all checks, optionally write the JSON ledger.  Returns (rc, results)."""
    t0 = time.perf_counter()
    results: dict = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "torch_version": None,
        "numpy_version": None,
        "machine": platform.machine(),
        "checks": [],
    }
    try:
        import numpy as np
        import torch

        results["torch_version"] = torch.__version__
        results["numpy_version"] = np.__version__
    except Exception as exc:  # noqa: BLE001
        results["checks"].append(
            {
                "id": "c0_env",
                "status": "fail",
                "detail": f"torch/numpy unavailable: {type(exc).__name__}: {exc}",
                "elapsed_s": 0.0,
                "extra": {},
            }
        )
    for check_id, fn in CHECKS:
        results["checks"].append(_check(check_id, fn))
    statuses = [c["status"] for c in results["checks"]]
    results["summary"] = {
        "total": len(results["checks"]),
        "pass": statuses.count("pass"),
        "fail": statuses.count("fail"),
        "skip": statuses.count("skip"),
    }
    results["wall_s"] = round(time.perf_counter() - t0, 3)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return (1 if results["summary"]["fail"] else 0), results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=None,
        help="JSON ledger path (default: <script dir>/<task_key>_wheel_smoke_history/)",
    )
    args = parser.parse_args(argv)
    out = args.out
    if out is None:
        here = Path(__file__).resolve().parent
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        slug = TASK_KEY.replace("-", "_")
        out = here / (slug + "_wheel_smoke_history") / ("wheel_smoke_" + stamp + ".json")
    rc, results = run_suite(out)
    print(json.dumps(results["summary"], sort_keys=True))
    for c in results["checks"]:
        print(f"{c['id']}: {c['status']} ({c['elapsed_s']}s) {c['detail']}")
    print(f"ledger: {out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
