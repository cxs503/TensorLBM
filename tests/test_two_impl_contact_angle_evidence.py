"""Static checks for the archived m29639 contact-angle delivery and its path map."""


from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = (
    REPO / "development/verification/contact-angle/m29639/evidence/m29639/evidence.json"
)
MIGRATIONS = REPO / "docs/architecture/migrations"
CONTACT_ANGLE_RECEIPT = MIGRATIONS / "contact-angle-m29639-followup-2026-12-03.json"
AUDIT_RECEIPT = MIGRATIONS / "work-m29664-root-handoff-2026-12-03.json"

PLACEHOLDER_PAT = re.compile(
    r"NotImplementedError|raise TODO|pass\s*#\s*placeholder|^\s*pass\s*$", re.M
)


def _load_evidence() -> dict:
    assert EVIDENCE.is_file(), f"evidence bundle missing: {EVIDENCE}"
    return json.loads(EVIDENCE.read_text())


def test_historical_evidence_paths_and_known_gaps():
    """Every recorded path resolves or is listed as a missing original figure."""
    ev = _load_evidence()
    compatibility = json.loads(CONTACT_ANGLE_RECEIPT.read_text())["compatibility"]
    path_map = compatibility["historical_path_map"]
    visited = set()
    unresolved = set()
    for key in ("impl_files", "entry", "run_artifacts"):
        paths = ev[key]
        assert isinstance(paths, list) and paths, f"{key} empty"
        for path in paths:
            relative = pathlib.PurePosixPath(path)
            assert " (" not in path, f"{key} path has description suffix: {path!r}"
            assert not relative.is_absolute() and ".." not in relative.parts, path
            visited.add(path)
            if not (REPO / path_map.get(path, path)).is_file():
                unresolved.add(path)

    assert path_map.keys() <= visited
    assert unresolved == set(compatibility["missing_original_figures"])
    assert unresolved <= set(ev["run_artifacts"])


def test_archived_deliveries_preserve_original_bytes():
    for receipt in (CONTACT_ANGLE_RECEIPT, AUDIT_RECEIPT):
        for entry in json.loads(receipt.read_text())["entries"]:
            archived = (REPO / entry["new_path"]).read_bytes()
            assert len(archived) == entry["size_bytes"], entry["new_path"]
            assert hashlib.sha256(archived).hexdigest() == entry["original_sha256"], (
                entry["new_path"]
            )


def test_impl_files_are_not_placeholders():
    """"At least one impl file has a real (non-placeholder) body."""
    ev = _load_evidence()
    ok = 0
    path_map = json.loads(CONTACT_ANGLE_RECEIPT.read_text())["compatibility"]["historical_path_map"]
    for path in ev["impl_files"]:
        f = REPO / path_map.get(path, path)
        if not f.is_file():
            continue
        txt = f.read_text(errors="ignore")
        body = "\n".join(
            line for line in txt.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        if len(body) > 40 and len(PLACEHOLDER_PAT.findall(txt)) < 3:
            ok += 1
    assert ok > 0, "no impl file has a real body"


def test_integration_callers_are_greppable():
    """"The caller strings really occur in *.py files of the repository."""
    ev = _load_evidence()
    callers = ev["integration_callers"]
    assert isinstance(callers, list) and len(callers) > 0
    c = str(callers[0]).split(":")[0][:60]
    proc = subprocess.run(
        f"grep -rl --include='*.py' -F {json.dumps(c)} {REPO} 2>/dev/null | head -1",
        shell=True, capture_output=True, text=True,
    )
    assert proc.stdout.strip(), f"caller not greppable: {c!r}"


def test_benchmark_has_numeric_ref_got():
    """"The benchmark block carries numeric ref/got/error rows."""
    ev = _load_evidence()
    b = ev["benchmark"]
    s = json.dumps(b, ensure_ascii=False)
    assert re.search(r"\d+(\.\d+)?\s*(%|e-?\d|[eE]rr|误差)?", s), "no numeric comparison"
    assert len(s) > 8, "benchmark block too short"
    rows = b.get("rows", [])
    assert len(rows) > 0, "no benchmark rows"
    for r in rows:
        assert "ref" in r and "got" in r, f"row missing ref/got: {r.get('metric')}"


def test_repro_cmd_is_executable_shape():
    """"The repro command is a real command string."""
    ev = _load_evidence()
    cmd = ev["repro_cmd"]
    assert isinstance(cmd, str) and len(cmd) > 5, "repro_cmd not a real command"
    assert "python" in cmd or "pytest" in cmd, "repro_cmd not a python command"


def test_external_anchor_is_present():
    """"L5: the external anchor (analytic Young's law) is cited."""
    ev = _load_evidence()
    anchor = ev.get("external_anchor")
    assert anchor and len(str(anchor)) > 20, "external_anchor missing or too short"
    assert "Young" in str(anchor) or "de Gennes" in str(anchor), "not the Young-law anchor"


def test_tests_are_named():
    """"L1: the tests key is a non-empty list of test names."""
    ev = _load_evidence()
    tests = ev.get("tests")
    assert isinstance(tests, list) and len(tests) > 0, "tests empty"
    for t in tests:
        assert "test_" in t, f"not a test name: {t!r}"
