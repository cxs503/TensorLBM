from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
STRICT_PATH = ROOT / "tools" / "theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
AUDIT_PATH = ROOT / "benchmarks" / "theme-siteadapt-1230-0507-57_wheel_inventory_audit.py"
EVIDENCE_PATH = ROOT / "docs" / "theme-siteadapt-1230-0507-57" / "results.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


STRICT = _load("test_strict_inventory_gate", STRICT_PATH)
AUDIT = _load("test_strict_inventory_audit", AUDIT_PATH)


def _tiny_wheel(tmp_path: Path) -> tuple[Path, Path]:
    wheel = tmp_path / "tiny.whl"
    root = tmp_path / "site"
    root.mkdir()
    entries = {
        "tensorlbm/__init__.py": b"VALUE = 1\n",
        "tensorlbm/ice_properties.json": b'{"ice": true}\n',
        "lbm/__init__.py": b"VALUE = 2\n",
    }
    with ZipFile(wheel, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with ZipFile(wheel) as archive:
        archive.extractall(root)
    return wheel, root


@pytest.fixture(scope="session")
def clean_artifacts():
    wheel, root = AUDIT._build_wheel()
    old_pythonpath = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(root)
    try:
        report = STRICT.run_gate(wheel, root, threads=1)
    finally:
        if old_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pythonpath
    return wheel, root, report


def test_clean_inventory_passes(tmp_path):
    wheel, root = _tiny_wheel(tmp_path)
    inventory = STRICT.inspect_inventory(wheel, root)
    assert inventory["overall"] == "PASS"
    assert inventory["expected_runtime_files"] == 3
    assert inventory["installed_runtime_files"] == 3
    assert inventory["matched_runtime_files"] == 3
    assert inventory["errors"] == []


@pytest.mark.parametrize("mutation", AUDIT.MUTATIONS, ids=lambda item: item.identifier)
def test_predeclared_mutation_is_rejected_by_inventory(tmp_path, mutation):
    wheel, root = _tiny_wheel(tmp_path)
    changed_wheel = mutation.apply(root, wheel) or wheel
    inventory = STRICT.inspect_inventory(changed_wheel, root)
    assert inventory["overall"] == "FAIL"
    assert inventory["errors"]


def test_generated_pycache_is_not_an_extra_runtime_file(tmp_path):
    wheel, root = _tiny_wheel(tmp_path)
    cache = root / "tensorlbm" / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-311.pyc").write_bytes(b"generated")
    inventory = STRICT.inspect_inventory(wheel, root)
    assert inventory["overall"] == "PASS"
    assert inventory["extra_runtime_files"] == 0


def test_extra_legacy_pyc_is_not_ignored(tmp_path):
    wheel, root = _tiny_wheel(tmp_path)
    (root / "tensorlbm" / "extra.pyc").write_bytes(b"legacy")
    inventory = STRICT.inspect_inventory(wheel, root)
    assert inventory["overall"] == "FAIL"
    assert inventory["extra_runtime_paths"] == ["tensorlbm/extra.pyc"]


def test_real_clean_report_validates(clean_artifacts):
    _, _, report = clean_artifacts
    STRICT.validate_report(report)
    assert report["summary"] == {"total": 3, "passed": 3, "failed": 0, "overall": "PASS"}
    assert report["inventory"]["matched_runtime_files"] > 1000


def test_report_validator_rejects_summary_drift(clean_artifacts):
    _, _, report = clean_artifacts
    changed = copy.deepcopy(report)
    changed["summary"]["passed"] = 2
    with pytest.raises(ValueError, match="summary"):
        STRICT.validate_report(changed)


def test_report_validator_rejects_inventory_count_drift(clean_artifacts):
    _, _, report = clean_artifacts
    changed = copy.deepcopy(report)
    changed["inventory"]["extra_runtime_files"] += 1
    with pytest.raises(ValueError, match="accounting"):
        STRICT.validate_report(changed)


def test_report_validator_rejects_bool_integer_type_change(clean_artifacts):
    _, _, report = clean_artifacts
    changed = copy.deepcopy(report)
    changed["execution"]["threads"] = True
    with pytest.raises(ValueError, match="threads"):
        STRICT.validate_report(changed)


def test_report_validator_rejects_nonfinite_duration(clean_artifacts):
    _, _, report = clean_artifacts
    changed = copy.deepcopy(report)
    changed["base"]["duration_s"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        STRICT.validate_report(changed)


def test_report_validator_rejects_wheel_hash_drift(clean_artifacts):
    _, _, report = clean_artifacts
    changed = copy.deepcopy(report)
    changed["execution"]["wheel_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="wheel hash"):
        STRICT.validate_report(changed)


def test_check_report_accepts_clean_rebinding(clean_artifacts):
    wheel, root, report = clean_artifacts
    assert STRICT.check_report(report, wheel, root) == {"ok": True, "overall": "PASS"}


def test_check_report_rejects_changed_installed_tree(clean_artifacts, tmp_path):
    wheel, root, report = clean_artifacts
    changed_root = tmp_path / "changed-site"
    shutil.copytree(root, changed_root)
    (changed_root / "tensorlbm" / "_late_extra.py").write_text("VALUE = 9\n")
    with pytest.raises(ValueError, match="inventory differs"):
        STRICT.check_report(report, wheel, changed_root)


def test_check_cli_requires_wheel_and_root(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text("{}")
    with pytest.raises(SystemExit) as excinfo:
        STRICT.main(["--check", str(report_path)])
    assert excinfo.value.code == 2


def test_check_cli_accepts_valid_report(clean_artifacts, tmp_path, capsys):
    wheel, root, report = clean_artifacts
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    assert STRICT.main(
        ["--check", str(report_path), "--wheel", str(wheel), "--expected-tensorlbm-root", str(root)]
    ) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "overall": "PASS"}


def test_archived_audit_evidence_validates():
    evidence = json.loads(EVIDENCE_PATH.read_text())
    AUDIT.validate_evidence(evidence)
    assert evidence["summary"]["strict_rejected_count"] == 10
    assert evidence["summary"]["declared_false_accept_reproduced_count"] == 4


def test_archived_audit_check_cli(capsys):
    assert AUDIT.main(["--check", str(EVIDENCE_PATH)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {"ok": True, "mutation_count": 10, "strict_rejected_count": 10}


def test_markdown_contains_key_numbers_and_no_figure_reason():
    evidence = json.loads(EVIDENCE_PATH.read_text())
    markdown = AUDIT.render_markdown(evidence)
    assert "Declared companion false accepts reproduced: 4/4" in markdown
    assert "Strict rejections: 10/10" in markdown
    assert "No figure is included" in markdown


def test_evidence_validator_rejects_subject_hash_drift():
    evidence = json.loads(EVIDENCE_PATH.read_text())
    evidence["subject"]["files"][
        "tools/theme-siteadapt-1230-0507-57_wheel_inventory_gate.py"
    ] = "0" * 64
    with pytest.raises(ValueError, match="strict gate identity"):
        AUDIT.validate_evidence(evidence)


def test_evidence_validator_rejects_mutation_wheel_hash_drift():
    evidence = json.loads(EVIDENCE_PATH.read_text())
    evidence["mutations"][0]["wheel_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="wheel hash"):
        AUDIT.validate_evidence(evidence)
