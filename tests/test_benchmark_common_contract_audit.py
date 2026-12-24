import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from audit_benchmark_common_contract import audit


def test_benchmark_review(tmp_path):
    (tmp_path/"a.py").write_text("from tensorlbm.solver import stream as move\ndef run(f):\n    return move(f)\n")
    (tmp_path/"b.py").write_text("from tensorlbm.solver import stream\ndef collide(f):\n    return f*2\n")
    result = audit(tmp_path)
    assert result["files_with_local_candidates"] == 1
    assert result["files_without_named_package_calls"] == 1
    assert result["rows"][0]["named_package_calls"] == ["tensorlbm.solver.stream"]
    assert result["rows"][1]["review_required"]
