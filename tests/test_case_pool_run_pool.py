"""Exercise case-pool discovery and dispatch through real benchmark entry points."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "benchmarks" / "case_pool"
DRIVER = POOL / "run_pool.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("case_pool_driver_ut", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


def test_driver_puts_case_pool_root_on_sys_path():
    driver = _load_driver()
    assert driver.POOL_ROOT == POOL.parent
    assert str(POOL.parent) in sys.path
    mod = importlib.import_module("case_pool.backward_step_armaly.run_case")
    assert Path(mod.__file__).resolve() == POOL / "backward_step_armaly" / "run_case.py"


def test_discover_lists_backward_step_case():
    assert "backward_step_armaly" in _load_driver().discover()


def test_run_case_forwards_arguments_to_real_armaly_parser(capsys):
    driver = _load_driver()
    with pytest.raises(SystemExit) as result:
        driver.run_case("backward_step_armaly", ["--help"])
    assert result.value.code == 0
    assert "--smoke" in capsys.readouterr().out

    with pytest.raises(SystemExit) as result:
        driver.run_case("backward_step_armaly", ["--unexpected-case-flag"])
    assert result.value.code == 2
    assert "--unexpected-case-flag" in capsys.readouterr().err


def test_run_case_isolates_sys_argv_for_real_zero_argument_case(tmp_path):
    # The no-argv Couette command writes alongside its own runner. Stage the
    # original scripts in an isolated directory so it generates fresh outputs.
    sources = (
        "benchmarks/case_pool/__init__.py",
        "benchmarks/case_pool/run_pool.py",
        "benchmarks/compile_route.py",
        "benchmarks/case_pool/couette_2d/__init__.py",
        "benchmarks/case_pool/couette_2d/run_case.py",
        "benchmarks/verified/couette_2d/run.py",
    )
    for source in sources:
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)

    command = """
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "benchmarks"))
from case_pool import run_pool
before = sys.argv[:]
assert run_pool.main() == 0
assert sys.argv == before
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-c", command, "--case", "couette_2d", "--smoke"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "main() takes no argv" in result.stdout
    summary = json.loads(
        (tmp_path / "benchmarks/case_pool/couette_2d/artifacts/summary.json").read_text()
    )
    assert summary["case_code"] == "COUETTE-2D"
    assert summary["route_a"] and summary["route_b"]


@pytest.mark.parametrize("name", ["couette_2d", "karman_re100", "mcmp_laplace"])
def test_zero_arg_case_signatures_are_discovered(name):
    driver = _load_driver()
    module = importlib.import_module(f"case_pool.{name}.run_case")
    assert not driver._main_accepts_argv(module.main)
