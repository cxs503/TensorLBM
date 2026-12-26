import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit_kernel_inventory",
    Path(__file__).resolve().parents[1] / "tools/audit_kernel_inventory.py",
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_inventory(tmp_path):
    (tmp_path / "a.py").write_text("def collide(f):\n    x = f + 1\n    return x\n")
    (tmp_path / "b.py").write_text(
        "class Solver:\n    def collide(self, f):\n        x = f + 1\n        return x\n"
    )
    result = audit.inventory(tmp_path)
    assert result["files_scanned"] == 2
    assert len(result["candidates"]) == 2
    assert len(result["exact_body_groups"]) == 1
    assert result["candidates"][1]["symbol"] == "Solver.collide"
    assert not result["parse_errors"]


def test_parse_error(tmp_path):
    (tmp_path / "broken.py").write_text("def invalid(")
    result = audit.inventory(tmp_path)
    assert len(result["parse_errors"]) == 1
    assert not result["candidates"]
