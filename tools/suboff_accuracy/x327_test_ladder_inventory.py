"""Tests for x327_ladder_inventory.py using synthetic mini-repos.

No sibling checkouts are needed: the fixtures are tiny package trees built
in a temp directory. They verify the probe mechanics (file vs content,
scope, strict probes), the requirement verdict logic, the nested-worktree
exclusion, the hit cap, and output determinism.
"""

import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import x327_ladder_inventory as inv  # noqa: E402

TOOL = os.path.join(HERE, "x327_ladder_inventory.py")


def _make_repo(tmp_path, name, files):
    root = tmp_path / name
    root.mkdir()
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return str(root)


@pytest.fixture
def repos(tmp_path):
    fdm = _make_repo(tmp_path, "FDM", {
        "tensorfdm/navier_stokes.py":
            "incompressible MAC\n\ndef ns_step(v):\n    return v\n",
        "tensorfdm/wall.py": "no-slip ghost correction\n",
        "tensorfdm/euler.py": "compressible euler\n",
        "tests/test_ns.py": "def test_ns():\n    pass\n",
        "benchmarks/bench.py": "def bench():\n    pass\n",
    })
    dg = _make_repo(tmp_path, "DG", {
        "tensordg/euler_dg.py": "def solve():\n    pass\n",
        "tests/test_euler.py": "def test_e():\n    pass\n",
    })
    sph = _make_repo(tmp_path, "SPH", {
        "src/tensorsph/core.py": "def step(state):\n    return state\n",
        "src/tensorsph/walls.py": 'wall_model="adami"\n',
        "tests/test_sph.py": "def test_s():\n    pass\n",
    })
    return fdm, dg, sph


def _run(fdm, dg, sph, out):
    return subprocess.run(
        [sys.executable, TOOL, "--fdm-root", fdm, "--dg-root", dg,
         "--sph-root", sph, "--out", out],
        capture_output=True, text=True)


def test_schema_and_verdicts(repos, tmp_path):
    out = str(tmp_path / "out.json")
    r = _run(*repos, out)
    assert r.returncode == 0, r.stderr
    d = json.load(open(out, encoding="utf-8"))
    for k in ("task_key", "lane", "scope", "repos", "requirements",
              "gaps", "quality_notes"):
        assert k in d
    probe_ids = {p[0] for p in inv.PROBES}
    for rname in ("TensorFDM", "TensorDG", "TensorSPH"):
        rd = d["repos"][rname]
        assert rd["commit"] is None  # fixtures are not git repos
        assert set(rd["probes"]) == probe_ids
    # FDM fixture: NS file probe + content probe hit -> supported
    assert d["requirements"]["req_ns"]["verdicts"]["TensorFDM"] == "supported"
    assert d["requirements"]["req_wall_noslip"]["verdicts"]["TensorFDM"] == \
        "supported"
    # DG fixture: no NS evidence at all -> missing
    assert d["requirements"]["req_ns"]["verdicts"]["TensorDG"] == "missing"
    # DG fixture: compressible file probe hits euler_dg.py
    assert d["repos"]["TensorDG"]["probes"]["core_compressible"]["hits"]
    # SPH fixture: strict wall-model probe hits wall_model="adami"
    assert d["requirements"]["req_wall_model"]["verdicts"]["TensorSPH"] == \
        "supported"
    # validation surface: FDM has tests/ + benchmarks/
    assert d["requirements"]["req_validation"]["verdicts"]["TensorFDM"] == \
        "supported"
    # every gap entry references a real requirement and repo
    req_ids = set(d["requirements"])
    for g in d["gaps"]:
        assert g["requirement"] in req_ids
        assert g["repo"] in d["repos"]
        assert g["verdict"] in ("partial", "missing")


def test_determinism(repos, tmp_path):
    o1, o2 = str(tmp_path / "o1.json"), str(tmp_path / "o2.json")
    assert _run(*repos, o1).returncode == 0
    assert _run(*repos, o2).returncode == 0
    assert open(o1, "rb").read() == open(o2, "rb").read()


def test_nested_git_worktree_excluded(repos, tmp_path):
    fdm, dg, sph = repos
    nested = os.path.join(fdm, "tensorfdm", "nested")
    os.makedirs(nested, exist_ok=True)
    with open(os.path.join(nested, ".git"), "w", encoding="utf-8") as f:
        f.write("gitdir: /elsewhere\n")
    with open(os.path.join(nested, "navier_stokes_evil.py"), "w",
              encoding="utf-8") as f:
        f.write("incompressible evil\n")
    out = str(tmp_path / "out3.json")
    assert _run(fdm, dg, sph, out).returncode == 0
    d = json.load(open(out, encoding="utf-8"))
    files = [h["file"] for h in
             d["repos"]["TensorFDM"]["probes"]["core_ns_content"]["hits"]]
    assert files, "fixture should still produce NS content hits"
    assert not any("nested" in f for f in files)


def test_max_hits_cap(repos, tmp_path):
    fdm, dg, sph = repos
    with open(os.path.join(fdm, "tensorfdm", "many.py"), "w",
              encoding="utf-8") as f:
        f.write("incompressible\n" * 50)
    out = str(tmp_path / "out4.json")
    assert _run(fdm, dg, sph, out).returncode == 0
    d = json.load(open(out, encoding="utf-8"))
    hits = d["repos"]["TensorFDM"]["probes"]["core_ns_content"]["hits"]
    assert len(hits) <= inv.MAX_HITS


def test_strict_probe_rejects_prose(repos, tmp_path):
    """Prose mentions must not satisfy the strict probes.

    'mesh refinement' in a docstring, 'wall modelling' in a question and a
    'drag coefficient' for a source term are the three false-positive
    families observed on the real repos; the strict patterns must not fire
    on them.
    """
    fdm, dg, sph = repos
    with open(os.path.join(dg, "tensordg", "prose.py"), "w",
              encoding="utf-8") as f:
        f.write(
            '"""amplitude rescaling or a mesh refinement never pushes."""\n'
            '# "resolution or interior-wall modelling?" was left open\n'
            "# equivalent quadratic drag coefficient for a source term\n"
            "GAP-FVM-AMR-QUADTREE\n")
    out = str(tmp_path / "out5.json")
    assert _run(fdm, dg, sph, out).returncode == 0
    d = json.load(open(out, encoding="utf-8"))
    dg_probes = d["repos"]["TensorDG"]["probes"]
    assert dg_probes["amr_strict"]["hits"] == []
    assert dg_probes["wall_model_strict"]["hits"] == []
    assert dg_probes["force_strict"]["hits"] == []
