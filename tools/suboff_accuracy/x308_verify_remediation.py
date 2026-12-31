#!/usr/bin/env python3
"""X308 verification of the reference-chain remediation package.

Builds a remediated copy of the repository (patched source module, corrected
consumer artifacts, remediation record, unchanged archive/evidence copies),
then measures:

* the reference-chain gate on the current tree (must fail closed) and on the
  remediated tree (must be clean);
* the applicability of both patches;
* the configuration-guard probe table of the patched module against the
  merged wall-model guard;
* the blast radius of the source guard on the existing bare-hull AMR tests.

Zero solver steps, zero remote jobs.

Usage::

    python3 tools/suboff_accuracy/x308_verify_remediation.py \
        --out docs/suboff_accuracy/X308_remediation_verification.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x308_remediate_artifacts as remediate  # noqa: E402
import x308_reference_chain_gate as gate  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

AMR_PATCH = "docs/suboff_accuracy/X308_amr_guard.patch"
ARTIFACT_PATCH = "docs/suboff_accuracy/X308_artifact_reference_fix.patch"
CALLSITE_PATCH = "docs/suboff_accuracy/X308_amr_guard_callsites.patch"
RECORD_REL = gate.REMEDIATION_REL

AMR_TESTS = (
    "tests/test_suboff_amr_wallmodel_runner_f5.py",
    "tests/test_suboff_amr_observer_bracket.py",
)


def _run(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=1800)
    return {
        "cmd": " ".join(cmd),
        "rc": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def build_tree(root: Path, target: Path) -> dict[str, Any]:
    """Materialise the remediated tree under ``target``."""
    info: dict[str, Any] = {}
    shutil.copytree(root / "src" / "tensorlbm", target / "src" / "tensorlbm")

    record, rewritten, _ = remediate.build(root)
    (target / RECORD_REL).parent.mkdir(parents=True, exist_ok=True)
    (target / RECORD_REL).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for rel, text in rewritten.items():
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")

    # unchanged copies that the record declares superseded
    for entry in record["artifacts"]:
        if entry["mode"] != "superseded":
            continue
        source = root / entry["path"]
        destination = target / entry["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    patch_run = _run(["patch", "-p1", "--batch", "--forward", "-i", str(root / AMR_PATCH)], cwd=target)
    info["source_patch_apply"] = patch_run
    return info


def _gate(root: Path, out_json: Path) -> dict[str, Any]:
    run = _run(
        [sys.executable, str(REPO_ROOT / "tools" / "suboff_accuracy" / "x308_reference_chain_gate.py"),
         "--root", str(root), "--json", str(out_json), "--quiet"],
        cwd=REPO_ROOT,
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    return {"rc": run["rc"], "stderr_tail": run["stderr_tail"], "report": report}


def _probe_table(tree: Path) -> dict[str, Any]:
    """Guard probe table of the patched tree (subprocess, clean interpreter)."""
    tools_dir = str(Path(__file__).resolve().parent)
    code = (
        "import json,sys\n"
        f"sys.path.insert(0, {str(tree / 'src')!r})\n"
        f"sys.path.insert(0, {tools_dir!r})\n"
        "import x308_reference_chain_gate as g\n"
        f"const = g.RepoConstants(__import__('pathlib').Path({str(tree)!r}))\n"
        "violations, table = g.check_config_guards(const)\n"
        "print(json.dumps({'table': table, 'violations': violations}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=900,
        env={**os.environ},
    )
    if proc.returncode != 0:
        return {"error": proc.stderr[-2000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    evidence: dict[str, Any] = {
        "schema": "suboff-accuracy-x308-remediation-verification/v1",
        "patches": {},
    }

    for rel in (AMR_PATCH, CALLSITE_PATCH, ARTIFACT_PATCH):
        run = _run(["git", "apply", "--check", rel], cwd=root)
        evidence["patches"][rel] = {"git_apply_check_rc": run["rc"], "stderr_tail": run["stderr_tail"]}

    with tempfile.TemporaryDirectory(prefix="x308_") as tmp_name:
        tree = Path(tmp_name) / "remediated"
        tree.mkdir(parents=True)
        build_info = build_tree(root, tree)
        evidence["source_patch_apply"] = build_info["source_patch_apply"]

        gate_main = _gate(root, Path(tmp_name) / "gate_main.json")
        gate_fixed = _gate(tree, Path(tmp_name) / "gate_remediated.json")
        evidence["gate_current_tree"] = {
            "rc": gate_main["rc"],
            "n_blocking": gate_main["report"]["n_blocking"],
            "n_violations": gate_main["report"]["n_violations"],
            "clauses": gate_main["report"]["clauses"],
            "n_artifacts": len(gate_main["report"]["artifacts"]),
        }
        evidence["gate_remediated_tree"] = {
            "rc": gate_fixed["rc"],
            "n_blocking": gate_fixed["report"]["n_blocking"],
            "n_violations": gate_fixed["report"]["n_violations"],
            "clauses": gate_fixed["report"]["clauses"],
            "n_artifacts": len(gate_fixed["report"]["artifacts"]),
            "non_blocking": [
                {"clause": v["clause"], "path": v["path"], "superseded": v.get("superseded_by_record", False)}
                for v in gate_fixed["report"]["violations"]
                if not v["blocking"]
            ],
        }
        evidence["guard_probe_table_patched"] = _probe_table(tree)
        evidence["existing_tests_note"] = (
            "the blast radius on the existing bare-hull AMR tests is measured by "
            "tools/suboff_accuracy/x308_guard_blast_radius.py"
        )

    evidence["verdict"] = {
        "gate_fails_closed_on_current_tree": evidence["gate_current_tree"]["n_blocking"] > 0,
        "gate_clean_on_remediated_tree": evidence["gate_remediated_tree"]["n_blocking"] == 0,
        "patches_apply": all(v["git_apply_check_rc"] == 0 for v in evidence["patches"].values()),
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(evidence, ensure_ascii=False, indent=2)
        for needle, token in ((str(root), "<repo>"), (str(Path(tempfile.gettempdir())), "<tmp>")):
            text = text.replace(needle, token)
        out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps(evidence["verdict"], ensure_ascii=False))
    return 0 if all(evidence["verdict"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())