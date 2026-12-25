import importlib.util
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("audit", TOOLS / "audit_case_entrypoints.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_census(tmp_path):
    p = tmp_path / "examples"
    p.mkdir()
    (p / "a.py").write_text(
        "from tensorlbm.solver import stream\nif __name__ == '__main__':\n    pass\n"
    )
    (p / "b.py").write_text("import torch\n")
    result = audit.census(tmp_path)
    assert result["files_scanned"] == 2
    assert result["main_guard_count"] == 1
    assert result["no_static_package_import_count"] == 1
    assert result["rows"][0]["package_imports"] == ["tensorlbm.solver.stream"]


def test_cli_reports_parse_failure_in_log_and_artifact(tmp_path):
    benchmark = tmp_path / "benchmarks"
    benchmark.mkdir()
    (benchmark / "invalid.py").write_text("def f(:\n")

    for script, root, path in (
        ("audit_case_entrypoints.py", tmp_path, "benchmarks/invalid.py"),
        ("audit_benchmark_common_contract.py", benchmark, "invalid.py"),
    ):
        output = tmp_path / f"{script}.json"
        result = subprocess.run(
            [sys.executable, str(TOOLS / script), "--root", str(root), "--output", str(output)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 1
        assert f"{path}: " in result.stderr
        data = json.loads(output.read_text())
        assert data["files_scanned"] == 1
        assert [error["path"] for error in data["parse_errors"]] == [path]
