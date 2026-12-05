"""Pytest configuration: environment-dependent collection.

The hosted CI ``test`` job installs CPU-index PyTorch and the dev and fused
extras. Triton is present for import and dispatch coverage. CUDA execution
still requires a GPU. The platform-app dependencies are installed and
tested in a separate job.

Local environments with missing dependencies may omit some files from
collection. Pytest's ordinary skip count excludes those files. The terminal
summary reports them explicitly so coverage gaps remain visible.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent

# These modules load sibling/repo-root scripts via importlib or sys.path
# tricks; the loaded scripts import torch, which a keyword scan cannot see.
_DYNAMIC_LOADER_MODULES = [
    "test_assess_collision_viscosity_schedule.py",
    "test_assess_pressure_gradient_wall_channel.py",
    "test_assess_pressure_gradient_wall_mkm_dns.py",
    "test_bench_dam_break.py",
]


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _collect_ignore() -> list[str]:
    has_torch = _has("torch")
    has_triton = _has("triton")
    has_fastapi = _has("fastapi")
    ignore: list[str] = []
    for p in sorted(_TESTS_DIR.rglob("*test*.py")):
        if p.name == "conftest.py":
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if not has_fastapi and "fastapi" in text:
            _IGNORE_REASONS[str(p)] = "fastapi absent"
            ignore.append(str(p))
            continue
        if has_torch:
            if not has_triton and "triton" in text:
                _IGNORE_REASONS[str(p)] = "triton absent"
                ignore.append(str(p))
        elif any(k in text for k in ("torch", "triton", "tensorlbm")) or (
            p.name in _DYNAMIC_LOADER_MODULES
        ):
            _IGNORE_REASONS[str(p)] = "torch absent"
            ignore.append(str(p))
    return ignore


# Populated as a side effect of _collect_ignore() at import time, then read
# by pytest_terminal_summary() below.
_IGNORE_REASONS: dict[str, str] = {}

collect_ignore = _collect_ignore()


def pytest_terminal_summary(terminalreporter, exitstatus):  # noqa: ARG001
    """Report collection-ignored files so silent CI coverage gaps stay visible.

    ``collect_ignore`` entries never appear in pytest's skip counts: a file
    dropped there simply vanishes from the run, which is how PR #272's
    data-catalog test went unexecuted by CI for its entire life.  Echo the
    ignore list (grouped by reason) in the terminal summary, which is
    printed even under ``pytest -q`` as CI runs it.
    """
    terminalreporter.section("collection-ignore")
    if not _IGNORE_REASONS:
        terminalreporter.write_line("none (every test file under tests/ is collectable here)")
        return
    for reason in sorted(set(_IGNORE_REASONS.values())):
        names = sorted(Path(p).name for p, r in _IGNORE_REASONS.items() if r == reason)
        terminalreporter.write_line(f"({reason}): {len(names)} files: {', '.join(names)}")


@pytest.fixture
def float64_default_dtype():
    """Use float64 within a test without changing other tests or collection."""
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


_QUARANTINE_FILE = _TESTS_DIR / "ci_quarantine.txt"


def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    """Turn quarantined pre-existing failures into non-strict xfails."""
    if not _QUARANTINE_FILE.exists():
        return
    quarantined = {
        line.strip()
        for line in _QUARANTINE_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    for item in items:
        if item.nodeid in quarantined:
            item.add_marker(
                pytest.mark.xfail(
                    reason="quarantined pre-existing failure (see tests/ci_quarantine.txt)",
                    strict=False,
                )
            )
