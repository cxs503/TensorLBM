#!/usr/bin/env python3
"""X308 remediation of the SUBOFF reference chain (artifact side).

For every tracked artifact that reports ``result.ct_reference`` this tool

* derives the reference that belongs to the artifact's own declared anchor
  from the in-repo tow-tank registry (configuration 1, bare hull) — the value
  is never hard-coded;
* recomputes ``result.reference_error_pct`` with the runner's own formula
  ``|Ct - ref| / ref * 100`` from the artifact's own ``result.Ct_cv``;
* writes a remediation record (``docs/suboff_accuracy/X308_*.json``) that the
  reference-chain gate verifies;
* emits a minimal unified diff that rewrites only the two affected lines of
  the consumer-scope artifacts (frozen archive snapshots and evidence copies
  of earlier lanes are declared superseded instead of being rewritten);
* optionally materialises the corrected artifacts into a directory so the
  gate and the consumer-side integration test can be run against them.

Zero solver steps, zero remote jobs.

Usage::

    python3 tools/suboff_accuracy/x308_remediate_artifacts.py \
        --record-out docs/suboff_accuracy/X308_reference_chain_remediation.json \
        --patch-out docs/suboff_accuracy/X308_artifact_reference_fix.patch
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import x308_reference_chain_gate as gate  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_CT_REF_LINE = re.compile(r'^(\s*)"ct_reference":\s*(' + _NUMBER + r')(\s*,?\s*)$')
_ERR_LINE = re.compile(r'^(\s*)"reference_error_pct":\s*(' + _NUMBER + r')(\s*,?\s*)$')


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _expected_reference(blob: dict[str, Any], const: gate.RepoConstants) -> float:
    expected, problems = gate._expected_reference(blob, const)
    if expected is None or problems:
        raise RuntimeError(f"cannot derive the anchor reference: {problems}")
    return expected


def _rewrite(text: str, new_ref: float, new_err: float, rel: str) -> str:
    """Rewrite the two reference lines, leaving every other byte untouched."""
    lines = text.splitlines(keepends=True)
    ref_hits = [i for i, line in enumerate(lines) if _CT_REF_LINE.match(line.rstrip("\n"))]
    err_hits = [i for i, line in enumerate(lines) if _ERR_LINE.match(line.rstrip("\n"))]
    if len(ref_hits) != 1 or len(err_hits) != 1:
        raise RuntimeError(
            f"{rel}: expected exactly one ct_reference and one reference_error_pct line, "
            f"found {len(ref_hits)} and {len(err_hits)}"
        )
    for index, pattern, key, value in (
        (ref_hits[0], _CT_REF_LINE, "ct_reference", new_ref),
        (err_hits[0], _ERR_LINE, "reference_error_pct", new_err),
    ):
        raw = lines[index].rstrip("\n")
        match = pattern.match(raw)
        assert match is not None
        newline = "\n" if lines[index].endswith("\n") else ""
        lines[index] = f'{match.group(1)}"{key}": {repr(value)}{match.group(3)}{newline}'
    return "".join(lines)


def build(root: Path) -> tuple[dict[str, Any], dict[str, str], list[dict[str, Any]]]:
    const = gate.RepoConstants(root)
    entries: list[dict[str, Any]] = []
    rewritten: dict[str, str] = {}
    skipped: list[dict[str, Any]] = []
    for pattern in gate.ARTIFACT_GLOBS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(blob, dict):
                continue
            result = blob.get("result")
            if not isinstance(result, dict) or "ct_reference" not in result:
                continue
            meta_hull, cfg_hull, _ = gate._artifact_hull_type(blob)
            hull_types = [h for h in (meta_hull, cfg_hull) if isinstance(h, str)]
            if not any(h.upper() == "BARE_HULL" for h in hull_types):
                skipped.append({"path": rel, "reason": "not a bare-hull artifact"})
                continue
            numerator = result.get("Ct_cv")
            if not gate._finite(numerator):
                skipped.append({"path": rel, "reason": "result.Ct_cv missing or non-finite"})
                continue
            numerator = float(numerator)
            expected = _expected_reference(blob, const)
            corrected_err = abs(numerator - expected) / expected * 100.0
            scope = gate._scope(rel)
            mode = "in_place_patch" if scope == "consumer" else "superseded"
            entries.append(
                {
                    "path": rel,
                    "scope": scope,
                    "mode": mode,
                    "sha256": _sha256(path),
                    "hull_type": "BARE_HULL",
                    "anchor_speed_kn": float(blob["benchmark_meta"]["anchor_speed_kn"]),
                    "anchor_RT_N": float(blob["benchmark_meta"]["anchor_RT_N"]),
                    "normalisation": {
                        "rho_kg_m3": float(blob["benchmark_meta"]["rho_kg_m3"]),
                        "wsa_m2": float(blob["benchmark_meta"]["wsa_m2"]),
                        "formula": "C_T = R_T / (0.5 rho V^2 S)",
                    },
                    "stored_ct_reference": result.get("ct_reference"),
                    "stored_reference_error_pct": result.get("reference_error_pct"),
                    "corrected_ct_reference": expected,
                    "corrected_reference_error_pct": corrected_err,
                    "numerator_field": "result.Ct_cv",
                    "numerator": numerator,
                    "reference_basis": (
                        "in-repo tow-tank registry, configuration 1 (bare hull), point at the "
                        "artifact's own declared anchor speed"
                    ),
                }
            )
            if mode == "in_place_patch":
                text = path.read_text(encoding="utf-8")
                rewritten[rel] = _rewrite(text, expected, corrected_err, rel)
    record = {
        "schema": "suboff-accuracy-x308-remediation/v1",
        "generated_by": "tools/suboff_accuracy/x308_remediate_artifacts.py",
        "appended_hull_reference": const.full_hull_ct,
        "appended_hull_rel_tol": const.full_hull_rel_tol,
        "scope_policy": (
            "consumer-scope artifacts are remediated in place by the accompanying patch; "
            "frozen archive snapshots and evidence copies of earlier lanes are declared "
            "superseded and are not rewritten"
        ),
        "artifacts": entries,
        "skipped": skipped,
    }
    return record, rewritten, skipped


def make_patch(root: Path, rewritten: dict[str, str]) -> str:
    chunks: list[str] = []
    for rel, new_text in sorted(rewritten.items()):
        old_text = (root / rel).read_text(encoding="utf-8")
        diff = difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=3,
        )
        chunks.append("".join(diff))
    return "".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT))
    parser.add_argument("--record-out", default=None)
    parser.add_argument("--patch-out", default=None)
    parser.add_argument("--write-dir", default=None, help="materialise corrected consumer artifacts here")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    record, rewritten, skipped = build(root)
    if args.record_out:
        out = Path(args.record_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.patch_out:
        Path(args.patch_out).write_text(make_patch(root, rewritten), encoding="utf-8")
    if args.write_dir:
        target = Path(args.write_dir)
        for rel, text in rewritten.items():
            destination = target / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "n_records": len(record["artifacts"]),
                "n_in_place": len(rewritten),
                "n_skipped": len(skipped),
                "modes": sorted({e["mode"] for e in record["artifacts"]}),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())