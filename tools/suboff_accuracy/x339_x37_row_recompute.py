#!/usr/bin/env python3
"""X339 - zero-shared recompute of the X37 L=240 fast P=16 budget row.

Audit target
------------
The X37 supplementary row cited verbatim in
``docs/suboff_accuracy/X289_confirm_budget_rerun.md`` as
``L=240 fast P=16 total_h=16.49h seg=66``.  X289 established that the
claimed source script ``tools/suboff_accuracy/x37_confirm_budget.py`` is
absent from the repository (``x37_provenance.exists_in_repo=False``,
``reproducible_from_repo=False``), so the row "can only be treated as an
exploratory record".  This tool closes that residual gap with a
field-by-field verdict, using only in-repo inputs.

Recompute chain (all inputs in-repo, zero solver steps)
-------------------------------------------------------
anchor  = ``docs/suboff_accuracy/X119_confirm_budget.json``
          ``evidence_rows[2]``: s_per_step=0.244847, steps=240000,
          wall_s=58763.28, wall_h=16.323133333333335, nodes=1,
          budget_grade=C (the L=240 fast-reference rung).
wall_h  = steps * s_per_step / 3600
seg     = ceil(wall_s / 900)
          (900 s single-segment criterion, as implemented in
          ``tools/suboff_accuracy/sp1_build_budget.py``:
          ``jobs_900s = math.ceil(wall / 900.0)``)
cited   = total_h=16.49, seg=66 (parsed from the X289 markdown, verbatim)

Verdict
-------
``row_status`` is one of:
  PARTIALLY_REPRODUCIBLE  seg exact AND total_h gap inside the predeclared
                          band (consistent with an undocumented per-segment
                          overhead); SP1 must cite the in-repo wall_h.
  SEG_ONLY_REPRODUCIBLE   seg exact but total_h gap outside the band.
  NOT_REPRODUCIBLE        seg mismatch.
  FAIL                    fail-closed: anchor missing/invalid or cited
                          values not found in the X289 markdown.

Predeclared bands (frozen before the run; see prereg X339)
----------------------------------------------------------
REL_DIFF_BAND = (0.005, 0.02)          on (cited - recomputed)/cited
OVERHEAD_PER_SEG_BAND_S = (5.0, 15.0)   on (cited - recomputed)*3600/seg
seg: exact integer equality (no tolerance).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REL_DIFF_BAND = (0.005, 0.02)
OVERHEAD_PER_SEG_BAND_S = (5.0, 15.0)
SEGMENT_S = 900.0
EXPECTED_STEPS = 240000  # X119 frozen criterion: 10 flow-throughs at L=240
ANCHOR_ROW_INDEX = 2
CITED_TOTAL_H = 16.49
CITED_SEG = 66
CLAIMED_SOURCE_PATH = "tools/suboff_accuracy/x37_confirm_budget.py"

X119_JSON = "docs/suboff_accuracy/X119_confirm_budget.json"
X289_MD = "docs/suboff_accuracy/X289_confirm_budget_rerun.md"

CITED_PATTERN = re.compile(r"total_h=([0-9]+(?:\.[0-9]+)?)h\s+seg=([0-9]+)")

REQUIRED_VERDICT_KEYS = (
    "status",
    "row_status",
    "anchor",
    "recomputed",
    "cited",
    "field_verdicts",
    "sp1_citation",
    "reason",
)


def _finite_positive(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def validate_anchor(anchor: object) -> list[str]:
    """Fail-closed validation of the X119 anchor row. Returns problem list."""
    problems: list[str] = []
    if not isinstance(anchor, dict):
        return ["anchor row is not a dict"]
    s = anchor.get("budget", {})
    if not isinstance(s, dict):
        return ["anchor row has no budget dict"]
    if not _finite_positive(s.get("s_per_step")):
        problems.append("s_per_step missing/non-finite/non-positive")
    if s.get("steps") != EXPECTED_STEPS:
        problems.append(f"steps != {EXPECTED_STEPS} (X119 frozen criterion)")
    if not _finite_positive(s.get("wall_s")):
        problems.append("wall_s missing/non-finite/non-positive")
    if not _finite_positive(s.get("wall_h")):
        problems.append("wall_h missing/non-finite/non-positive")
    if anchor.get("L") != 240.0:
        problems.append("anchor row L != 240.0")
    return problems


def recompute(anchor: dict) -> dict:
    """Recompute wall_h and seg from the anchor row (pure arithmetic)."""
    s = anchor["budget"]
    wall_h = s["steps"] * s["s_per_step"] / 3600.0
    wall_s = s["steps"] * s["s_per_step"]
    seg = math.ceil(wall_s / SEGMENT_S)
    return {
        "wall_h": wall_h,
        "wall_s": wall_s,
        "seg": seg,
        "segment_s": SEGMENT_S,
        "steps": s["steps"],
        "s_per_step": s["s_per_step"],
    }


def parse_cited(md_text: str) -> tuple[float, int] | None:
    """Parse the verbatim X37 citation from the X289 markdown."""
    m = CITED_PATTERN.search(md_text)
    if not m:
        return None
    return float(m.group(1)), int(m.group(2))


def audit(anchor: object, md_text: str, repo_root: Path) -> dict:
    """Full audit. Fail-closed: any invalid input -> status=FAIL."""
    verdict: dict = {
        "lane": "X339",
        "kind": "audit",
        "target": "X289 x37_provenance block / X37 missing source script",
        "status": "FAIL",
        "row_status": None,
        "anchor": None,
        "recomputed": None,
        "cited": None,
        "field_verdicts": {},
        "sp1_citation": None,
        "reason": None,
    }

    problems = validate_anchor(anchor)
    cited = parse_cited(md_text)
    if cited is None:
        problems.append("cited 'total_h=...h seg=...' not found in X289 md")
    if problems:
        verdict["reason"] = "; ".join(problems)
        return verdict

    rec = recompute(anchor)
    cited_total_h, cited_seg = cited
    rel_diff = (cited_total_h - rec["wall_h"]) / cited_total_h
    overhead_s = (cited_total_h - rec["wall_h"]) * 3600.0
    per_seg_s = overhead_s / rec["seg"]

    seg_ok = rec["seg"] == cited_seg
    rel_in_band = REL_DIFF_BAND[0] <= rel_diff <= REL_DIFF_BAND[1]
    overhead_in_band = (
        OVERHEAD_PER_SEG_BAND_S[0] <= per_seg_s <= OVERHEAD_PER_SEG_BAND_S[1]
    )

    if seg_ok and rel_in_band and overhead_in_band:
        row_status = "PARTIALLY_REPRODUCIBLE"
    elif seg_ok:
        row_status = "SEG_ONLY_REPRODUCIBLE"
    else:
        row_status = "NOT_REPRODUCIBLE"

    source_exists = (repo_root / CLAIMED_SOURCE_PATH).exists()

    verdict.update(
        {
            "status": "PASS",
            "row_status": row_status,
            "anchor": {
                "source": X119_JSON,
                "row_index": ANCHOR_ROW_INDEX,
                "L": anchor.get("L"),
                "budget_grade": anchor.get("budget_grade"),
                "s_per_step": rec["s_per_step"],
                "steps": rec["steps"],
                "committed_wall_h": anchor["budget"]["wall_h"],
                "committed_wall_s": anchor["budget"]["wall_s"],
            },
            "recomputed": rec,
            "cited": {
                "source": X289_MD,
                "total_h": cited_total_h,
                "seg": cited_seg,
            },
            "field_verdicts": {
                "seg": {
                    "recomputed": rec["seg"],
                    "cited": cited_seg,
                    "exact_match": seg_ok,
                    "criterion": f"ceil(wall_s/{SEGMENT_S:.0f}) per sp1_build_budget.py",
                },
                "total_h": {
                    "recomputed": rec["wall_h"],
                    "cited": cited_total_h,
                    "rel_diff": rel_diff,
                    "rel_diff_band": list(REL_DIFF_BAND),
                    "rel_diff_in_band": rel_in_band,
                    "gap_s": overhead_s,
                    "per_segment_overhead_s": per_seg_s,
                    "per_segment_band_s": list(OVERHEAD_PER_SEG_BAND_S),
                    "per_segment_in_band": overhead_in_band,
                },
                "source_script": {
                    "claimed_path": CLAIMED_SOURCE_PATH,
                    "exists_in_repo": source_exists,
                    "consistent_with_x289": source_exists is False,
                },
            },
            "sp1_citation": {
                "cite": (
                    f"wall_h={rec['wall_h']!r} (X119 evidence_rows[{ANCHOR_ROW_INDEX}], "
                    "grade C, in-repo)"
                ),
                "do_not_cite": (
                    f"total_h={cited_total_h}h (X37; source script absent, "
                    "per-segment overhead undocumented)"
                ),
            },
            "reason": (
                "seg exact; total_h gap consistent with undocumented "
                "per-segment overhead"
                if row_status == "PARTIALLY_REPRODUCIBLE"
                else f"row_status={row_status}"
            ),
        }
    )
    return verdict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    repo_root = Path(args.repo_root or Path(__file__).resolve().parents[2])
    x119 = json.loads((repo_root / X119_JSON).read_text(encoding="utf-8"))
    rows = x119.get("evidence_rows", [])
    anchor = rows[ANCHOR_ROW_INDEX] if len(rows) > ANCHOR_ROW_INDEX else None
    md_text = (repo_root / X289_MD).read_text(encoding="utf-8")

    verdict = audit(anchor, md_text, repo_root)
    out_path = Path(args.out) if args.out else repo_root / "docs/suboff_accuracy/X339_x37_row_recompute.json"
    out_path.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": verdict["status"],
                "row_status": verdict["row_status"],
                "recomputed_wall_h": (verdict["recomputed"] or {}).get("wall_h"),
                "recomputed_seg": (verdict["recomputed"] or {}).get("seg"),
                "cited": verdict["cited"],
                "out": str(out_path),
            },
            ensure_ascii=False,
        )
    )
    return 0 if verdict["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
