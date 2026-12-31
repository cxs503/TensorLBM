#!/usr/bin/env python3
"""X308 consumer-side integration test of the artifact remediation.

Question: does rewriting the contaminated reference fields of the bare-hull
solver artifacts change any number that the benchmark aggregation publishes?

The test runs the repository's own aggregation script twice — once on the
current artifacts, once on the remediated artifacts — inside two isolated
copies of the repository layout, and compares every published leaf value
(``results.json`` and ``verdict.json``) field by field.

Zero solver steps: the aggregation only reads artifacts.  Zero remote jobs.

Usage::

    python3 tools/suboff_accuracy/x308_consumer_integration.py \
        --out docs/suboff_accuracy/X308_consumer_integration.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x308_remediate_artifacts as remediate  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_REL = "benchmarks/LBM-SUBOFF-BENCH"
SKIP_KEYS = {"generated_utc"}


def _link_farm(source: Path, target: Path, skip: set[str]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry.name in skip:
            continue
        (target / entry.name).symlink_to(entry)


def build_tree(root: Path, target: Path, rewritten: dict[str, str]) -> dict[str, Any]:
    target.mkdir(parents=True, exist_ok=True)
    (target / "src").symlink_to(root / "src")
    (target / "docs").symlink_to(root / "docs")
    _link_farm(root / "benchmarks", target / "benchmarks", {"LBM-SUBOFF-BENCH"})
    case = target / CASE_REL
    case.mkdir(parents=True, exist_ok=True)
    for entry in sorted((root / CASE_REL).iterdir()):
        if entry.name == "solver_runs":
            continue
        if entry.is_dir():
            shutil.copytree(entry, case / entry.name)
        else:
            shutil.copy2(entry, case / entry.name)
    runs = case / "solver_runs"
    runs.mkdir(parents=True, exist_ok=True)
    changed = []
    for source in sorted((root / CASE_REL / "solver_runs").glob("*.json")):
        rel = source.relative_to(root).as_posix()
        destination = runs / source.name
        if rel in rewritten:
            destination.write_text(rewritten[rel], encoding="utf-8")
            changed.append(rel)
        else:
            shutil.copy2(source, destination)
    return {"changed_artifacts": changed}


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in SKIP_KEYS:
                continue
            out.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            out.update(_flatten(value, f"{prefix}[{index}]"))
    else:
        out[prefix] = obj
    return out


def _compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(set(a) | set(b))
    changed = []
    max_rel = 0.0
    for key in keys:
        va, vb = a.get(key, "<missing>"), b.get(key, "<missing>")
        if va == vb:
            continue
        entry = {"field": key, "original": va, "remediated": vb}
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            denom = max(abs(va), abs(vb), 1e-300)
            rel = abs(va - vb) / denom
            entry["rel_diff"] = rel
            if math.isfinite(rel):
                max_rel = max(max_rel, rel)
        changed.append(entry)
    return {"n_fields": len(keys), "n_changed": len(changed), "max_rel_diff": max_rel, "changed": changed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    _, rewritten, _ = remediate.build(root)

    evidence: dict[str, Any] = {"schema": "suboff-accuracy-x308-consumer-integration/v1"}
    with tempfile.TemporaryDirectory(prefix="x308_consumer_") as tmp_name:
        tmp = Path(tmp_name)
        trees = {}
        for name in ("original", "remediated"):
            tree = tmp / name
            info = build_tree(root, tree, rewritten if name == "remediated" else {})
            out_dir = tree / "out"
            proc = subprocess.run(
                [sys.executable, str(tree / CASE_REL / "run.py"), "--out-dir", str(out_dir)],
                cwd=str(tree),
                capture_output=True,
                text=True,
                timeout=1800,
            )
            info["rc"] = proc.returncode
            info["stdout_tail"] = proc.stdout[-600:]
            info["stderr_tail"] = proc.stderr[-600:]
            trees[name] = (tree, info)
        evidence["runs"] = {name: info for name, (_, info) in trees.items()}

        comparisons = {}
        for filename in ("results.json", "verdict.json"):
            original = json.loads((trees["original"][0] / "out" / filename).read_text(encoding="utf-8"))
            remediated = json.loads((trees["remediated"][0] / "out" / filename).read_text(encoding="utf-8"))
            comparisons[filename] = _compare(_flatten(original), _flatten(remediated))
        evidence["comparison"] = comparisons
        evidence["changed_artifacts"] = evidence["runs"]["remediated"]["changed_artifacts"]
        evidence["artifact_inputs_differ"] = bool(evidence["changed_artifacts"])
        evidence["published_numbers_changed"] = any(
            comparisons[name]["n_changed"] > 0 for name in comparisons
        )
        evidence["verdict_original"] = json.loads(
            (trees["original"][0] / "out" / "verdict.json").read_text(encoding="utf-8")
        ).get("overall")
        evidence["verdict_remediated"] = json.loads(
            (trees["remediated"][0] / "out" / "verdict.json").read_text(encoding="utf-8")
        ).get("overall")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(evidence, ensure_ascii=False, indent=2)
        for needle, token in ((str(root), "<repo>"), (str(Path(tempfile.gettempdir())), "<tmp>")):
            text = text.replace(needle, token)
        out.write_text(text + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "changed_artifacts": len(evidence["changed_artifacts"]),
                "published_numbers_changed": evidence["published_numbers_changed"],
                "n_changed_results": evidence["comparison"]["results.json"]["n_changed"],
                "n_changed_verdict": evidence["comparison"]["verdict.json"]["n_changed"],
                "verdict": [evidence["verdict_original"], evidence["verdict_remediated"]],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())