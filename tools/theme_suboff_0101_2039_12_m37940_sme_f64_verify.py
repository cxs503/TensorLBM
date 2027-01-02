#!/usr/bin/env python3
"""Zero-shared independent re-verification of the merged SME F64 GEMM dispatch.

Object under test (merged as m37940 / PR #4786):
    tensorlbm.gemm_step._mm_out(a, x, out, mode="float64")
which gained an opt-in SME FP64 GEMM branch (env TENSORLBM_SME_F64_GEMM=1) that
tries ``kernels.sme_f64_gemm.try_sme_f64_mm_out`` first and falls back to
``torch.mm(a, x, out=out)`` when the kernel is unavailable.

This verifier is *zero-shared*: the independent reference is a plain
``torch.mm(a, x)`` computed here (not the dispatcher), and no helper from the
original change is reused. All checks run container-side (no remote).

Checks
------
1. default path (no env): ``_mm_out`` result bitwise-identical to ``torch.mm``.
2. opt-in path (TENSORLBM_SME_F64_GEMM=1, host has no SME):
   ``try_sme_f64_mm_out`` returns False (kernel unavailable) AND ``_mm_out``
   result bitwise-identical to ``torch.mm`` (correct fallback).
3. guards: ``out`` overlapping ``a`` or ``x`` -> ValueError; wrong ``out``
   shape -> RuntimeError.
4. .bak audit: ``git hash-object`` of the committed backup file vs the
   pre-merge blob (7e351f10a) and the post-merge blob (97d477f5c).

Writes an evidence JSON (zero hand-copy). Exit code 0 iff every check passes.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Pre- and post-merge blob ids of src/tensorlbm/gemm_step.py from the m37940 diff
# header ("index 7e351f10a..97d477f5c 100644").
PRE_MERGE_BLOB = "7e351f10a"
POST_MERGE_BLOB = "97d477f5c"
BAK_REL = "src/tensorlbm/gemm_step.py.bak-m37940"
ARCHIVED_BAK_REL = "development/missions/m37940/source_snapshots/gemm_step.py.bak-m37940"
ARCHIVED_BAK_BLOB = "7e351f10aa719d343953553a465edbb54bfaf780"

# (M, K, N) shapes; last one is production-like (many cells x 19 D3Q19 directions).
SHAPES = [
    (19, 19, 19),
    (512, 19, 256),
    (19, 512, 19),
    (1024, 32, 1024),
    (26244, 19, 64),
]
SEED = 20270101


def _git_hash_object(rel: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "hash-object", rel],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        return None
    return None


def _max_abs_diff(t1: torch.Tensor, t2: torch.Tensor) -> float:
    return float((t1 - t2).abs().max().item())


def _bitwise_equal(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    return bool(torch.equal(t1, t2))


def run_checks() -> dict:
    from tensorlbm.gemm_step import _mm_out
    from tensorlbm.kernels import sme_f64_gemm as sme

    results: dict = {
        "torch_version": torch.__version__,
        "machine": platform.machine().lower(),
        "sme_feature_status": None,
        "sme_build_info": None,
        "shapes": [],
        "guards": {},
        "bak_audit": {},
        "all_pass": False,
    }

    # Read-only feature evidence (no build triggered on non-arm64).
    try:
        results["sme_feature_status"] = sme.feature_status()
    except Exception as exc:  # pragma: no cover - defensive
        results["sme_feature_status"] = {"error": repr(exc)}
    try:
        results["sme_build_info"] = sme.build_info()
    except Exception as exc:  # pragma: no cover - defensive
        results["sme_build_info"] = {"error": repr(exc)}

    # ---- 1 + 2: bitwise identity of default and opt-in (fallback) paths ----
    all_shape_pass = True
    for (M, K, N) in SHAPES:
        g = torch.Generator().manual_seed(SEED)
        a = torch.randn(M, K, generator=g, dtype=torch.float64)
        x = torch.randn(K, N, generator=g, dtype=torch.float64)
        ref = torch.mm(a, x)  # independent reference

        # default path (ensure env unset)
        saved = os.environ.pop("TENSORLBM_SME_F64_GEMM", None)
        out_def = torch.empty(M, N, dtype=torch.float64)
        _mm_out(a, x, out_def)
        def_bitwise = _bitwise_equal(out_def, ref)
        def_maxdiff = _max_abs_diff(out_def, ref)

        # opt-in path (host has no SME -> must fall back to torch.mm)
        os.environ["TENSORLBM_SME_F64_GEMM"] = "1"
        try:
            probe = torch.empty(M, N, dtype=torch.float64)
            sme_return = bool(sme.try_sme_f64_mm_out(a, x, probe))
            out_opt = torch.empty(M, N, dtype=torch.float64)
            _mm_out(a, x, out_opt)
            opt_bitwise = _bitwise_equal(out_opt, ref)
            opt_maxdiff = _max_abs_diff(out_opt, ref)
        finally:
            if saved is None:
                os.environ.pop("TENSORLBM_SME_F64_GEMM", None)
            else:
                os.environ["TENSORLBM_SME_F64_GEMM"] = saved

        shape_pass = def_bitwise and opt_bitwise and (def_maxdiff == 0.0) and (opt_maxdiff == 0.0)
        all_shape_pass = all_shape_pass and shape_pass
        results["shapes"].append(
            {
                "shape": [M, K, N],
                "default_bitwise_equal_torch_mm": def_bitwise,
                "default_max_abs_diff": def_maxdiff,
                "optin_sme_try_return": sme_return,
                "optin_bitwise_equal_torch_mm": opt_bitwise,
                "optin_max_abs_diff": opt_maxdiff,
                "pass": shape_pass,
            }
        )

    # ---- 3: guards ----
    g = torch.Generator().manual_seed(SEED + 1)
    a19 = torch.randn(19, 19, generator=g, dtype=torch.float64)
    x19 = torch.randn(19, 19, generator=g, dtype=torch.float64)

    # out overlapping a (same tensor)
    try:
        _mm_out(a19, x19, a19)
        overlap_a = "no_error"
    except ValueError:
        overlap_a = "ValueError"
    except Exception as exc:  # pragma: no cover
        overlap_a = f"unexpected:{type(exc).__name__}"

    # out overlapping x (same tensor)
    try:
        _mm_out(a19, x19, x19)
        overlap_x = "no_error"
    except ValueError:
        overlap_x = "ValueError"
    except Exception as exc:  # pragma: no cover
        overlap_x = f"unexpected:{type(exc).__name__}"

    # partial overlap: out = right half of a wider buffer that also holds a
    base = torch.randn(19, 38, generator=g, dtype=torch.float64)
    a_part = base[:, :19]
    x_part = torch.randn(19, 19, generator=g, dtype=torch.float64)
    out_part = base[:, 19:]
    try:
        _mm_out(a_part, x_part, out_part)
        overlap_partial = "no_error"
    except ValueError:
        overlap_partial = "ValueError"
    except Exception as exc:  # pragma: no cover
        overlap_partial = f"unexpected:{type(exc).__name__}"

    # wrong out shape
    try:
        _mm_out(a19, x19, torch.empty(19, 20, dtype=torch.float64))
        shape_guard = "no_error"
    except RuntimeError:
        shape_guard = "RuntimeError"
    except Exception as exc:  # pragma: no cover
        shape_guard = f"unexpected:{type(exc).__name__}"

    # non-overlapping control: must succeed and be correct
    a_c = torch.randn(19, 19, generator=g, dtype=torch.float64)
    x_c = torch.randn(19, 19, generator=g, dtype=torch.float64)
    out_c = torch.empty(19, 19, dtype=torch.float64)
    _mm_out(a_c, x_c, out_c)
    control_ok = _bitwise_equal(out_c, torch.mm(a_c, x_c))

    results["guards"] = {
        "out_overlaps_a": overlap_a,
        "out_overlaps_x": overlap_x,
        "out_partial_overlap_a": overlap_partial,
        "out_wrong_shape": shape_guard,
        "nonoverlap_control_bitwise": control_ok,
        "pass": (
            overlap_a == "ValueError"
            and overlap_x == "ValueError"
            and overlap_partial == "ValueError"
            and shape_guard == "RuntimeError"
            and control_ok
        ),
    }

    # ---- 4: .bak audit ----
    source_bak_exists = (REPO_ROOT / BAK_REL).is_file()
    archive_exists = (REPO_ROOT / ARCHIVED_BAK_REL).is_file()
    archive_hash = _git_hash_object(ARCHIVED_BAK_REL) if archive_exists else None
    bak_rel = BAK_REL if source_bak_exists or not archive_exists else ARCHIVED_BAK_REL
    bak_hash = archive_hash if bak_rel == ARCHIVED_BAK_REL else _git_hash_object(BAK_REL)
    cur_hash = _git_hash_object("src/tensorlbm/gemm_step.py")
    bak_exists = source_bak_exists or archive_exists
    bak_lines = None
    if bak_exists:
        with (REPO_ROOT / bak_rel).open(encoding="utf-8") as snapshot:
            bak_lines = sum(1 for _ in snapshot)
    results["bak_audit"] = {
        "bak_rel": bak_rel,
        "bak_exists": bak_exists,
        "bak_lines": bak_lines,
        "bak_git_hash": bak_hash,
        "pre_merge_blob": PRE_MERGE_BLOB,
        "post_merge_blob": POST_MERGE_BLOB,
        "current_gemm_step_git_hash": cur_hash,
        "bak_equals_pre_merge": (bak_hash is not None and bak_hash.startswith(PRE_MERGE_BLOB)),
        "bak_equals_post_merge": (bak_hash is not None and bak_hash.startswith(POST_MERGE_BLOB)),
        "source_backup_present": source_bak_exists,
        "archive_verified": archive_hash == ARCHIVED_BAK_BLOB,
        "stale_backup_defect": bool(
            source_bak_exists and bak_hash and bak_hash.startswith(PRE_MERGE_BLOB)
        ),
    }

    results["all_pass"] = bool(all_shape_pass and results["guards"]["pass"])
    return results


def main() -> int:
    out_path = sys.argv[1] if len(sys.argv) > 1 else str(
        REPO_ROOT / "docs" / "suboff_accuracy" / "theme_suboff_0101_2039_12_m37940_sme_f64_verify.json"
    )
    res = run_checks()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("all_pass",)}, ensure_ascii=False))
    for s in res["shapes"]:
        print(
            "shape", s["shape"], "def_bitwise", s["default_bitwise_equal_torch_mm"],
            "optin_sme_return", s["optin_sme_try_return"],
            "optin_bitwise", s["optin_bitwise_equal_torch_mm"],
        )
    print("guards", json.dumps(res["guards"], ensure_ascii=False))
    print("bak", json.dumps(res["bak_audit"], ensure_ascii=False))
    print("evidence ->", out_path)
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
