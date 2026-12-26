import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "summary", Path(__file__).resolve().parents[1] / "tools/summarize_kernel_inventory.py"
)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_counts():
    a = dict(path="a.py", symbol="step", calls=["mrt_relax"], classification="unreviewed")
    b = dict(
        path="b.py",
        symbol="step",
        calls=["mrt_relax", "advance_populations"],
        classification="unreviewed",
    )
    report = dict(
        schema_version=1,
        files_scanned=2,
        parse_errors=[],
        candidates=[a, b],
        exact_body_groups=[[a, b]],
    )
    result = summary.summarize(report)
    assert result["candidate_functions"] == 2
    assert result["exact_duplicate_members"] == 2
    assert result["direct_named_shared_callers"] == 2
    assert result["shared_call_sites_by_name"] == {"mrt_relax": 2, "advance_populations": 1}
    report["parse_errors"] = ["bad"]
    with pytest.raises(ValueError):
        summary.summarize(report)
