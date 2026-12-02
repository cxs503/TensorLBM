"""pytest-baseline-reference comparison engine (upstream pylbm-equivalent).

Implements the reference-regression semantics used by the upstream
``pylbm`` test suite (``tests/baseline`` + ``tests/reference``):

* per-point tolerance  ``|got - ref| <= max(atol, rtol * |ref|)``
  with the upstream defaults ``atol=1e-7``, ``rtol=1e-14`` (a
  bit-for-bit stable solver must reproduce its own baseline to
  machine precision; anything looser would hide a real regression);
* a **missing** baseline is a hard error (see :mod:`tensorlbm.baseline_io`);
* a *generate* mode that (re)creates the committed reference from a
  fresh production run, so the baseline is always a real run artifact;
* a benchmark table (``ref`` vs ``got`` per point, plus max/mean
  absolute and relative error) written to JSON for machine re-check –
  no hand-copied numbers.

The module is solver-agnostic: it operates on named numpy fields, so
any TensorLBM case (cavity, channel, TGV, …) can stand on it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..baseline_io import (
    BaselineBlockError,
    block_sha256,
    load_baseline_block,
    save_baseline_block,
)

__all__ = [
    "ATOL_DEFAULT",
    "RTOL_DEFAULT",
    "BaselineCompareResult",
    "benchmark_table",
    "compare_baseline",
    "generate_baseline",
    "run_baseline_regression",
]

ATOL_DEFAULT = 1e-7
RTOL_DEFAULT = 1e-14


@dataclass
class BaselineCompareResult:
    """Outcome of one baseline comparison (JSON-serialisable)."""

    case: str
    passed: bool
    n_points: int
    n_violations: int
    max_abs_err: float
    mean_abs_err: float
    max_rel_err: float
    atol: float
    rtol: float
    baseline_sha256: str
    fields: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "passed": self.passed,
            "n_points": self.n_points,
            "n_violations": self.n_violations,
            "max_abs_err": self.max_abs_err,
            "mean_abs_err": self.mean_abs_err,
            "max_rel_err": self.max_rel_err,
            "atol": self.atol,
            "rtol": self.rtol,
            "baseline_sha256": self.baseline_sha256,
            "fields": self.fields,
        }


def compare_baseline(
    got: dict[str, np.ndarray],
    ref: dict[str, np.ndarray],
    atol: float = ATOL_DEFAULT,
    rtol: float = RTOL_DEFAULT,
) -> BaselineCompareResult:
    """Compare *got* fields against *ref* fields point by point.

    Pass criterion per point: ``|got - ref| <= max(atol, rtol*|ref|)``.
    """
    names = sorted(set(got) & set(ref))
    if not names:
        raise BaselineBlockError("no common fields between got and ref")
    if set(got) != set(ref):
        raise BaselineBlockError(
            f"field mismatch: got={sorted(got)} ref={sorted(ref)}"
        )
    n_points = 0
    n_violations = 0
    max_abs = 0.0
    sum_abs = 0.0
    max_rel = 0.0
    per_field: dict[str, dict[str, float]] = {}
    for name in names:
        g = np.asarray(got[name], dtype=np.float64).ravel()
        r = np.asarray(ref[name], dtype=np.float64).ravel()
        if g.shape != r.shape:
            raise BaselineBlockError(f"field {name}: shape {g.shape} != {r.shape}")
        d = np.abs(g - r)
        tol = np.maximum(atol, rtol * np.abs(r))
        viol = int(np.count_nonzero(d > tol))
        n_points += g.size
        n_violations += viol
        max_abs = max(max_abs, float(d.max()))
        sum_abs += float(d.sum())
        rel = d / np.maximum(np.abs(r), 1e-300)
        max_rel = max(max_rel, float(rel.max()))
        per_field[name] = {
            "n_points": int(g.size),
            "n_violations": viol,
            "max_abs_err": float(d.max()),
            "mean_abs_err": float(d.mean()),
            "max_rel_err": float(rel.max()),
        }
    return BaselineCompareResult(
        case="",
        passed=n_violations == 0,
        n_points=n_points,
        n_violations=n_violations,
        max_abs_err=max_abs,
        mean_abs_err=sum_abs / max(n_points, 1),
        max_rel_err=max_rel,
        atol=atol,
        rtol=rtol,
        baseline_sha256="",
        fields=per_field,
    )


def benchmark_table(
    ref: dict[str, np.ndarray],
    got: dict[str, np.ndarray],
    max_rows: int = 64,
) -> list[dict[str, float]]:
    """Flat ``ref`` vs ``got`` rows (down-sampled to *max_rows* per field).

    This is the machine-checkable numerical comparison required for the
    L4 evidence tier: every row is produced by the program, never typed.
    """
    rows: list[dict[str, float]] = []
    for name in sorted(set(ref) & set(got)):
        r = np.asarray(ref[name], dtype=np.float64).ravel()
        g = np.asarray(got[name], dtype=np.float64).ravel()
        if r.size == 0:
            continue
        idx = np.unique(np.linspace(0, r.size - 1, min(max_rows, r.size)).round().astype(int))
        for i in idx:
            rows.append(
                {
                    "field": name,
                    "index": int(i),
                    "ref": float(r[i]),
                    "got": float(g[i]),
                    "abs_err": float(abs(g[i] - r[i])),
                    "rel_err": float(abs(g[i] - r[i]) / max(abs(r[i]), 1e-300)),
                }
            )
    return rows


def generate_baseline(
    path: str | Path,
    fields: dict[str, np.ndarray],
    case: str,
    config: dict[str, Any] | None = None,
) -> Path:
    """(Re)create the committed reference from a fresh production run."""
    return save_baseline_block(path, fields, case=case, config=config)


def run_baseline_regression(
    run_dir: str | Path,
    baseline_path: str | Path,
    out_json: str | Path,
    case: str,
    atol: float = ATOL_DEFAULT,
    rtol: float = RTOL_DEFAULT,
) -> dict[str, Any]:
    """Full regression pass: load run fields + baseline, compare, report.

    *run_dir* must contain ``reference_block.npz`` (written by the
    production solver) and ``run_metadata.json``.  The result JSON
    carries the compare result **and** the ref-vs-got benchmark table,
    so an independent reviewer can re-check every number.
    """
    run_dir = Path(run_dir)
    got_block = load_baseline_block(run_dir / "reference_block.npz")
    ref_block = load_baseline_block(baseline_path)
    fields = {k: v for k, v in got_block.items() if k != "meta"}
    ref_fields = {k: v for k, v in ref_block.items() if k != "meta"}
    result = compare_baseline(fields, ref_fields, atol=atol, rtol=rtol)
    result.case = case
    result.baseline_sha256 = ref_block["meta"].get("sha256", "")
    meta: dict[str, Any] = {}
    meta_path = run_dir / "run_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    payload = {
        "case": case,
        "run_dir": str(run_dir),
        "baseline": str(baseline_path),
        "baseline_sha256": result.baseline_sha256,
        "run_config": meta.get("config", {}),
        "ghia_errors": meta.get("ghia_errors"),
        "compare": result.to_dict(),
        "benchmark_table": benchmark_table(ref_fields, fields),
        "verdict": "PASS" if result.passed else "FAIL",
    }
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
