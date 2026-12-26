import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit", Path(__file__).resolve().parents[1] / "tools/audit_kernel_inventory.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_normalized_candidates(tmp_path):
    (tmp_path / "a.py").write_text("def collide(f,tau):\n    d=f/tau\n    return f-d\n")
    (tmp_path / "b.py").write_text("def collide(g,t):\n    x=g/t\n    return g-x\n")
    (tmp_path / "c.py").write_text("def collide(g,t):\n    x=g/t\n    return g+x\n")
    result = audit.inventory(tmp_path)
    assert not result["exact_body_groups"]
    assert len(result["normalized_body_groups"]) == 1
    assert {r["path"] for r in result["normalized_body_groups"][0]} == {"a.py", "b.py"}
