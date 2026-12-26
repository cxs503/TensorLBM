import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "delta", Path(__file__).resolve().parents[1] / "tools/check_kernel_inventory_delta.py"
)
delta = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delta)


def report(*names):
    return {
        "schema_version": 1,
        "files_scanned": 3,
        "parse_errors": [],
        "exact_body_groups": [[{"path": name + ".py", "symbol": "collide"} for name in names]],
    }


def test_existing_and_new_pairs():
    base = delta.pairs(report("a", "b"))
    assert not delta.pairs(report("b", "a")) - base
    assert len(delta.pairs(report("a", "b", "c")) - base) == 2


def test_invalid_inventory():
    bad = report("a", "b")
    bad["parse_errors"] = [{"path": "broken.py"}]
    with pytest.raises(ValueError):
        delta.pairs(bad)
