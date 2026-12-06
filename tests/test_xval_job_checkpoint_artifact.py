"""Machine re-check of the delivered XVAL artifacts (no self-declaration).

These tests generate and read a fresh evidence bundle using
``benchmarks/xval_job_checkpoint/run_xval.py`` and assert the properties a
reviewer would otherwise have to eyeball: the reference-vs-got table exists and
passes, bit-exact rows are *exactly* zero, every status state is present in the
delivered ``job_status.txt`` files, and the two checkpoint generations exist for
the restart cases.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.job_checkpoint import JOB_STATUSES  # noqa: E402


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("xval_job_checkpoint")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks" / "xval_job_checkpoint" / "run_xval.py"),
            "--out",
            str(out),
        ],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        check=True,
    )
    return out


def _summary(artifact_dir: pathlib.Path) -> dict:
    return json.loads((artifact_dir / "summary.json").read_text(encoding="utf-8"))


def test_ref_vs_got_bundle_exists_and_passes(artifact_dir: pathlib.Path) -> None:
    table = json.loads((artifact_dir / "BENCHMARK_REF_VS_GOT.json").read_text(encoding="utf-8"))
    assert table["all_pass"] is True, [r for r in table["rows"] if not r["pass"]]
    assert len(table["rows"]) >= 8
    for row in table["rows"]:
        assert row["rel_err_pct"] <= max(row["tolerance_pct"], 15.0)
        assert row["ref_source"], "every row must cite the OSS source location"
    refs = {row["ref_source"] for row in table["rows"]}
    assert any("IO_multiphase.F90" in r for r in refs)
    assert any("Main_multiphase.F90" in r for r in refs)


def test_bit_exact_claims_are_exactly_zero(artifact_dir: pathlib.Path) -> None:
    summary = _summary(artifact_dir)
    for row in summary["restart_study"]["rows"]:
        assert row["max_abs_df_vs_continuous"] == 0.0, row
        assert row["bit_exact"] is True
        assert row["steps_recomputed"] == 0
    overhead = summary["overhead_study"]
    assert overhead["steps"] >= overhead["requested_steps"] == summary["case"]["steps"]
    assert all(row["checkpoints"] >= 2 for row in overhead["rows"])
    automatic = overhead["auto_restart"]
    assert automatic["max_abs_df_vs_continuous"] == 0.0
    assert automatic["resumed_from_step"] > 0
    assert automatic["resumed_from_step"] + automatic["steps_replayed"] == overhead["steps"]
    assert summary["recovery"]["dual_backup"]["max_abs_df_vs_continuous"] == 0.0
    assert summary["recovery"]["dual_backup"]["resume_source"] == "backup"


def test_every_restart_arm_reaches_the_baseline_field(artifact_dir: pathlib.Path) -> None:
    summary = _summary(artifact_dir)
    digests = {row["final_digest"] for row in summary["restart_study"]["rows"]}
    assert digests == {summary["baseline"]["digest"]}
    assert summary["baseline"]["steps"] == summary["case"]["steps"]


def test_status_vocabulary_is_exercised_by_the_artifacts(artifact_dir: pathlib.Path) -> None:
    statuses = set()
    for path in artifact_dir.glob("cases/*/job_status.txt"):
        with path.open(encoding="utf-8") as handle:
            head = handle.readline().strip()
        assert head in JOB_STATUSES, path
        statuses.add(head)
    assert {"continue", "done", "reached_max_step"} <= statuses, statuses


def test_dual_backup_generations_present(artifact_dir: pathlib.Path) -> None:
    """Match the generated checkpoint generations against their manifest."""
    manifest = json.loads((artifact_dir / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
    by_case = {c["case"]: c for c in manifest["cases"]}
    for case in ("restart_04", "recovery_dual"):
        files = by_case[case]["files"]
        assert "checkpoint.pt" in files and "checkpoint_bak.pt" in files, files
        assert files["checkpoint.pt"]["bytes"] > 0
        assert files["checkpoint_bak.pt"]["bytes"] > 0
        # recovery_dual's primary was deliberately truncated by the experiment;
        # the other arm's two generations are complete files of the same schema.
        if case == "restart_04":
            assert files["checkpoint_bak.pt"]["bytes"] == files["checkpoint.pt"]["bytes"]
        for name in ("checkpoint.pt", "checkpoint_bak.pt"):
            generation = artifact_dir / "cases" / case / name
            assert hashlib.sha256(generation.read_bytes()).hexdigest() == files[name]["sha256"]


def test_generated_figures_and_repro_script(artifact_dir: pathlib.Path) -> None:
    figs = sorted((artifact_dir / "figures").glob("*.png"))
    assert len(figs) >= 4
    assert all(f.stat().st_size > 5_000 for f in figs)
    repro = (artifact_dir / "repro.sh").read_text(encoding="utf-8")
    assert "benchmarks/xval_job_checkpoint/run_xval.py" in repro
    docs = ROOT / "docs" / "xval" / "XVAL-LBM-JOB-STATUS-CHECKPOINT.md"
    assert docs.exists()
    text = docs.read_text(encoding="utf-8")
    for section in ("①", "②", "③", "④", "⑤", "⑥"):
        assert section in text
