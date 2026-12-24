import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit",Path(__file__).resolve().parents[1]/"tools/audit_case_entrypoints.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_census(tmp_path):
    p = tmp_path/"examples"
    p.mkdir()
    (p/"a.py").write_text("from tensorlbm.solver import stream\nif __name__ == '__main__':\n    pass\n")
    (p/"b.py").write_text("import torch\n")
    result = audit.census(tmp_path)
    assert result["files_scanned"] == 2
    assert result["main_guard_count"] == 1
    assert result["no_static_package_import_count"] == 1
    assert result["rows"][0]["package_imports"] == ["tensorlbm.solver.stream"]
