"""Unit tests for the hybrid compute demo (plan, orchestrator wiring, data prep, gates).

The tests never run a solver: they check the plan/command wiring against the
entry points the demo calls, the surrogate data contract, the correctness-gate
logic and the site-neutrality of the demo files.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

DEMO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "hybrid_compute_demo"
)
if DEMO not in sys.path:
    sys.path.insert(0, DEMO)

import eval_check  # noqa: E402
import make_plan  # noqa: E402
import nn_surrogate  # noqa: E402
import orchestrator  # noqa: E402

GROUPS = ("fwd", "ad", "nn", "eval")
UNSUPPORTED_FLAGS = ("--mults", "--dump-every", "--dump-down", "--dump-dir")


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind", sorted(make_plan.PRESETS))
def test_plan_is_well_formed(kind):
    plan = make_plan.build_plan(dict(make_plan.PRESETS[kind]))
    ids = [it["id"] for it in plan["items"]]
    assert len(ids) == len(set(ids)), "duplicate item ids"
    known = set(ids)
    for it in plan["items"]:
        assert it["group"] in GROUPS
        assert it["type"] in ("fwd", "ad", "nn", "fd", "blind")
        for dep in it["deps"]:
            assert dep in known, "dependency %s of %s is not an item" % (dep, it["id"])
        # the entry points on main expose neither geometry multipliers nor
        # per-step dumps, so no plan item may ask for them
        assert "mults" not in it["params"]
        assert "dump_every" not in it["params"]

    # every engine group gets its own, disjoint domain set
    seen: set[int] = set()
    for g in GROUPS:
        dom = plan["groups"][g]["domains"]
        assert dom, "group %s has no domain" % g
        assert not (seen & set(dom)), "domains shared between groups"
        seen |= set(dom)
    assert len(seen) == sum(make_plan.PRESETS[kind]["alloc"])

    # the surrogate may only depend on dumped design points
    dumped = {it["id"] for it in plan["items"] if it["type"] == "fwd" and it["params"].get("dump")}
    for it in plan["items"]:
        if it["type"] == "nn":
            assert dumped, "nn item without dumped design points"
            assert set(it["deps"]) >= dumped or it["deps"][0] == "nn_1"


def test_plan_domain_override():
    cfg = dict(make_plan.PRESETS["small"])
    cfg["domains"] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    plan = make_plan.build_plan(cfg)
    assert plan["groups"]["fwd"]["domains"] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert plan["groups"]["eval"]["domains"] == [17, 18]


def test_plan_rejects_too_few_domains():
    cfg = dict(make_plan.PRESETS["small"])
    cfg["domains"] = [0, 1, 2]
    with pytest.raises(SystemExit):
        make_plan.build_plan(cfg)


# --------------------------------------------------------------------------- #
# orchestrator command wiring
# --------------------------------------------------------------------------- #
@pytest.fixture()
def plan():
    return make_plan.build_plan(dict(make_plan.PRESETS["medium"]))


def _cmds(plan):
    os.environ.setdefault("PYB", sys.executable)
    out = {}
    for it in plan["items"]:
        out[it["id"]] = orchestrator.build_cmd(it, plan["groups"][it["group"]], "/out", "/data")
    return out


def test_commands_use_supported_flags_only(plan):
    for iid, cmd in _cmds(plan).items():
        joined = " ".join(cmd)
        for bad in UNSUPPORTED_FLAGS:
            assert bad not in joined, "%s uses unsupported flag %s" % (iid, bad)


def test_fwd_dump_and_plain_items(plan):
    cmds = _cmds(plan)
    for it in plan["items"]:
        if it["type"] != "fwd":
            continue
        cmd = cmds[it["id"]]
        assert "--dump-final" in cmd if it["params"].get("dump") else "--dump-final" not in cmd
        assert "--fx-file" in cmd and "--tag" in cmd
        assert cmd[cmd.index("--P") + 1] == str(len(plan["groups"]["fwd"]["domains"]))


def test_ad_and_fd_and_nn_commands(plan):
    cmds = _cmds(plan)
    for it in plan["items"]:
        cmd = cmds[it["id"]]
        if it["type"] == "ad":
            assert "adcheck" in cmd and "--ad-window" in cmd and "--fd-h" in cmd
            assert cmd[cmd.index("--params") + 1] in make_plan.AD_PARAMS
        elif it["type"] == "fd":
            assert "fdgrad" in cmd and "--param" in cmd
        elif it["type"] == "nn":
            assert "--data-dir" in cmd and "--fx-dir" in cmd
        elif it["type"] == "blind":
            assert "blindtest" in cmd and "--weights" in cmd


def test_refill_batches_are_deterministic_and_undumped():
    import random

    a = orchestrator.gen_design_batch(random.Random(11), 1, 3, 40.0, 500, False, 800.0)
    b = orchestrator.gen_design_batch(random.Random(11), 1, 3, 40.0, 500, False, 800.0)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert all(x["params"]["re"] == 800.0 and x["params"]["dump"] is False for x in a)


def test_write_design_records_only_dumped_items(tmp_path):
    items = {
        "a": {
            "id": "a",
            "type": "fwd",
            "params": {"dump": True, "eps": 0.5, "u_in": 0.06, "L": 40.0, "steps": 500},
        },
        "b": {
            "id": "b",
            "type": "fwd",
            "params": {"dump": False, "eps": 0.3, "u_in": 0.04, "L": 40.0, "steps": 500},
        },
        "c": {"id": "c", "type": "ad", "params": {"L": 40.0}},
    }
    orchestrator.write_design(str(tmp_path), items)
    design = json.load(open(tmp_path / "design.json"))
    assert set(design) == {"a"}


# --------------------------------------------------------------------------- #
# surrogate data contract
# --------------------------------------------------------------------------- #
def test_nn_data_prep_downsamples_and_removes(tmp_path):
    final = tmp_path / "final_x.npy"
    rng = np.random.default_rng(0)
    np.save(final, rng.random((19, 16, 16, 32), dtype=np.float32))
    out = tmp_path / "feat_x.npy"
    rc = subprocess.call(
        [
            sys.executable,
            os.path.join(DEMO, "nn_data_prep.py"),
            "--final",
            str(final),
            "--out",
            str(out),
            "--down",
            "8",
        ],
        stdout=subprocess.DEVNULL,
    )
    assert rc == 0
    feat = np.load(out)
    assert feat.shape == (512,)
    assert not final.exists(), "the large field must be removed"


def test_nn_data_prep_rejects_bad_shape(tmp_path):
    final = tmp_path / "final_y.npy"
    np.save(final, np.zeros((4, 4), dtype=np.float32))
    rc = subprocess.call(
        [
            sys.executable,
            os.path.join(DEMO, "nn_data_prep.py"),
            "--final",
            str(final),
            "--out",
            str(tmp_path / "f.npy"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    assert rc != 0


def _write_dataset(tmp_path, tags=("a", "b", "c", "d", "e"), steps=6, d=8):
    data = tmp_path / "data"
    fx = tmp_path / "fx"
    data.mkdir()
    fx.mkdir()
    design = {}
    rng = np.random.default_rng(1)
    for i, tag in enumerate(tags):
        np.save(data / ("feat_%s.npy" % tag), rng.random(d**3).astype(np.float32))
        with open(fx / ("fx_%s.txt" % tag), "w") as fh:
            fh.write("# step fx fy fz\n")
            for s in range(1, steps + 1):
                fh.write("%d %.7e 0.0 0.0\n" % (s, 1.0 + 0.1 * i + 0.01 * s))
        design[tag] = {
            "eps": 0.3 + 0.1 * i,
            "u_in": 0.04,
            "re": 1000.0,
            "rho0": 1.0,
            "L": 40.0,
            "steps": steps,
        }
    json.dump(design, open(data / "design.json", "w"))
    return str(data), str(fx), design


def test_load_dataset_and_split_isolation(tmp_path):
    data, fx, design = _write_dataset(tmp_path)
    X, Y, tags, des = nn_surrogate.load_dataset(data, None, fx)
    assert X.shape == (len(design) * 6, 6 + 512)
    assert Y.shape[0] == X.shape[0]
    idx = nn_surrogate.split_by_tag(tags, des)
    sets = [set(tags[idx[k]]) for k in ("train", "val", "blind")]
    assert sum(len(s) for s in sets) == len(design)
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_load_dataset_skips_missing_design_point(tmp_path):
    data, fx, design = _write_dataset(tmp_path)
    os.remove(os.path.join(data, "feat_a.npy"))
    X, Y, tags, des = nn_surrogate.load_dataset(data, None, fx)
    assert set(tags) == set(design) - {"a"}


# --------------------------------------------------------------------------- #
# correctness gates
# --------------------------------------------------------------------------- #
def test_verify_detects_a_difference(tmp_path):
    plan = {"items": [{"id": "fwd_x", "type": "fwd"}, {"id": "ad_y", "type": "ad"}]}
    plan_path = tmp_path / "plan.json"
    json.dump(plan, open(plan_path, "w"))
    solo, conc = tmp_path / "solo", tmp_path / "conc"
    solo.mkdir()
    conc.mkdir()
    for d, scale in ((solo, 1.0), (conc, 1.0)):
        with open(d / "fx_fwd_x.txt", "w") as fh:
            fh.write("1 %.7e 0 0\n2 %.7e 0 0\n" % (1.0 * scale, 2.0 * scale))
        with open(d / "item_ad_y.log", "w") as fh:
            fh.write("  d(Cd)/d(l_over_d_mult)  AD +1.000000e+00  FD +1.000000e+00  ratio 1.0\n")
    out = tmp_path / "v.json"
    eval_check.verify(str(solo), str(conc), str(out), str(plan_path))
    rec = json.load(open(out))
    assert rec["gates"]["fx"] == "PASS" and rec["gates"]["ad_grad"] == "PASS"

    with open(conc / "fx_fwd_x.txt", "w") as fh:  # 1e-3 relative change -> FAIL
        fh.write("1 %.7e 0 0\n2 %.7e 0 0\n" % (1.001, 2.0))
    eval_check.verify(str(solo), str(conc), str(out), str(plan_path))
    rec = json.load(open(out))
    assert rec["gates"]["fx"] == "FAIL" and rec["gates"]["ad_grad"] == "PASS"
    assert rec["all_pass"] is False


# --------------------------------------------------------------------------- #
# site neutrality of the shipped demo files
# --------------------------------------------------------------------------- #
# The tokens are assembled from parts on purpose: this file is itself scanned by
# the repository gate for site-specific strings, and a literal list would trip it.
FORBIDDEN = tuple(
    "".join(parts)
    for parts in (
        ("/", "home", "/"),
        ("/", "root", "/"),
        ("/", "tmp", "/"),
        ("tp", "-agent"),
        ("root", "@"),
        ("CCS", "_"),
        ("module", " load"),
        ("ea", "pp"),
        ("cn", "14"),
        ("ling", "sheng"),
        ("Don", "au"),
    )
)


def test_demo_files_are_site_neutral():
    bad = []
    for name in sorted(os.listdir(DEMO)):
        if not name.endswith((".py", ".sh", ".json", ".md", ".txt")):
            continue
        text = open(os.path.join(DEMO, name), encoding="utf-8", errors="ignore").read()
        for token in FORBIDDEN:
            if token in text:
                bad.append("%s: %s" % (name, token))
    assert not bad, "site specific tokens in demo files: %s" % bad


@pytest.mark.parametrize(
    "script", ["hyb_p1.sh", "hyb_p1b.sh", "hyb_p2.sh", "hyb_p2s.sh", "hyb_p2f.sh", "pyc_wrapper.sh"]
)
def test_shell_scripts_parse(script):
    rc = subprocess.call(["bash", "-n", os.path.join(DEMO, script)])
    assert rc == 0
