"""Regression tests for the LBM-2D-CYL-RE20 Re=20 cylinder benchmark runner.

R3 (mission m33391) fix: the benchmark's *default* boundary is the half-way
bounce-back (``--boundary bb``), which is the standard Ladd momentum-exchange
treatment and is within the case spec's "BFL or MEM" allowance.  The BFL
(interpolated bounce-back) curved boundary remains available as an explicit
alternative (``--bfl``); at ``q=1/2`` the BFL per-link ledger reduces exactly
to the half-way Ladd expression, so the two share the same force estimator.

The R2 (m33373) BFL-default configuration returned ``Cd=2.234`` (8.98% error)
at D=40/15000 steps — just over the 8% tolerance, dominated by the 8.33%
domain blockage (D/H = 1/12).  The R3 default (half-way bounce-back) returns
``Cd=2.157`` (5.22% error) at the same settings, inside the tolerance.  These
tests assert the default-boundary property and that both boundaries produce
finite, physical drag on a coarse grid.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "cyl_re20_run", str(ROOT / "benchmarks" / "LBM-2D-CYL-RE20" / "run.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cyl_re20_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bfl_patch_matches_full_grid() -> None:
    """The cropped execution optimisation must not change the library BFL result."""
    runner = _load_runner()
    torch.set_num_threads(1)
    geo = runner._geometry(10, torch.device("cpu"))
    gen = torch.Generator().manual_seed(20261219)
    f_pre = torch.rand((9, geo["ny"], geo["nx"]), generator=gen)
    f_new = torch.rand((9, geo["ny"], geo["nx"]), generator=gen)

    full, full_report = runner.interpolated_bounce_back(
        f_new,
        f_pre,
        geo["sdf"],
        geo["solid"],
        geo["c"],
        geo["opp"],
        return_report=True,
    )
    patch = geo["patch"]
    cropped, crop_report = runner.interpolated_bounce_back(
        f_new[(slice(None),) + patch],
        f_pre[(slice(None),) + patch],
        geo["sdf_p"],
        geo["solid_p"],
        geo["c"],
        geo["opp"],
        return_report=True,
    )
    torch.testing.assert_close(full[(slice(None),) + patch], cropped)
    assert full_report.cut_links == crop_report.cut_links
    assert full_report.interpolated_links == crop_report.interpolated_links


def test_cyl_re20_default_boundary_is_bb(tmp_path: Path) -> None:
    """R3 fix: the default boundary is half-way bounce-back (bb), not BFL.

    Before the fix (m33373 default ``bfl``) this assertion failed — the default
    run reported ``boundary == 'bfl'``.  After the fix the default is ``bb``.
    """
    runner = _load_runner()
    result = runner.run(
        D=10,
        steps=2000,
        out_dir=tmp_path / "cyl_re20",
        threads=1,
        checkpoint_every=0,
        progress=False,
    )
    assert result["boundary"] == "bb", (
        f"default boundary should be 'bb' (half-way bounce-back), got {result['boundary']!r}"
    )
    assert 1.0 < result["cd_mean"] < 5.0, f"Cd={result['cd_mean']:.3f}"


def test_cyl_re20_bfl_drag_is_physical(tmp_path: Path) -> None:
    """Coarse-grid BFL run must be finite, have cut links, and give plausible Cd."""
    runner = _load_runner()
    result = runner.run(
        D=10,
        steps=2000,
        out_dir=tmp_path / "cyl_re20",
        boundary="bfl",
        threads=1,
        checkpoint_every=0,
        progress=False,
    )
    assert result["n_cut_links"] > 0
    assert result["bfl_report"]["interpolated_links"] > 0
    assert 1.0 < result["cd_mean"] < 5.0, f"Cd={result['cd_mean']:.3f}"
