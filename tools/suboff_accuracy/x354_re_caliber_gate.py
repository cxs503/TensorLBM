#!/usr/bin/env python3
"""X354 Re-caliber gate (Q6 fix proposal for the X21 archived Re caliber).

Background (X21, docs/suboff_accuracy/X21_implied_re_audit.md):
The four LBM-SUBOFF-BENCH solver_runs record a *declared* Reynolds number
(configuration.reynolds / benchmark_meta.re_anchor, ~1.16e7 / 2.33e7 /
3.15e7) while the collision operator actually resolves a *resolved*
Reynolds number (configuration.resolved_reynolds / benchmark_meta.
resolved_reynolds, all 1e5).  The ladder ratio resolved/declared is
~8.6e-3 / 4.3e-3 / 3.2e-3, i.e. two to five orders of magnitude, and no
field in the artifacts discloses that the two calibers differ.  Any C_T
diagnostic compared against the ITTC-1957 friction line at the declared
Re is therefore offset by 13-36x (X21 measured /line(declared) =
24.88 / 35.59 / 26.77 / 13.45).

This gate is fail-closed.  For every SUBOFF solver-run artifact it:
  1. extracts the declared Re and the resolved (collision) Re;
  2. computes ladder = resolved / declared;
  3. classifies the artifact:
       - not_applicable            : no declared Re anywhere (not a
                                      SUBOFF solver-run record);
       - defect_missing_resolved   : declared Re present but no resolved
                                      Re exposed (caliber unprovable);
       - defect_undisclosed_ladder : ladder < LADDER_GATE and no
                                      disclosure field present;
       - ok_disclosed              : ladder < LADDER_GATE but a
                                      disclosure field is present;
       - ok_no_ladder              : ladder >= LADDER_GATE (declared and
                                      resolved Re agree to within two
                                      orders of magnitude).

Disclosure fields (any one, at the top level or inside "configuration"):
  - "re_ladder_disclosed": true
  - "re_caliber_note": <non-empty string>
  - "re_ladder": <object>   (structured disclosure, see the fix patch)

LADDER_GATE = 1e-2 follows X21's pre-registered falsification condition
(b): Re_collision/Re_declared >= 1e-2 means "no ladder".

Usage:
  python3 tools/suboff_accuracy/x354_re_caliber_gate.py --check
      scan the default corpus (benchmarks/LBM-SUBOFF-BENCH/solver_runs/
      *.json under the repository root); exit 1 if any artifact is
      defective (defect present), 0 otherwise.
  python3 tools/suboff_accuracy/x354_re_caliber_gate.py --paths A.json B.json
      scan explicit artifact paths.
  add --json to emit a machine-readable verdict document.

No solver steps, no remote jobs: pure static audit of JSON artifacts.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

LADDER_GATE = 1e-2
DEFAULT_CORPUS_GLOB = os.path.join(
    "benchmarks", "LBM-SUBOFF-BENCH", "solver_runs", "*.json"
)

VERDICT_DEFECTS = (
    "defect_missing_resolved",
    "defect_undisclosed_ladder",
)
VERDICT_OK = ("ok_disclosed", "ok_no_ladder")
VERDICT_SKIP = "not_applicable"


def _as_positive_float(value):
    """Return value as a positive finite float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")) or f <= 0.0:
        return None
    return f


def extract_re(doc):
    """Extract (re_declared, re_resolved) from a solver-run artifact.

    Declared Re: configuration.reynolds, else benchmark_meta.re_anchor.
    Resolved Re: configuration.resolved_reynolds, else
    benchmark_meta.resolved_reynolds.
    Missing values come back as None.
    """
    if not isinstance(doc, dict):
        return None, None
    cfg = doc.get("configuration") if isinstance(doc.get("configuration"), dict) else {}
    meta = doc.get("benchmark_meta") if isinstance(doc.get("benchmark_meta"), dict) else {}
    declared = _as_positive_float(cfg.get("reynolds"))
    if declared is None:
        declared = _as_positive_float(meta.get("re_anchor"))
    resolved = _as_positive_float(cfg.get("resolved_reynolds"))
    if resolved is None:
        resolved = _as_positive_float(meta.get("resolved_reynolds"))
    return declared, resolved


def is_disclosed(doc):
    """True if the artifact carries an explicit Re-caliber disclosure."""
    if not isinstance(doc, dict):
        return False
    scopes = [doc]
    cfg = doc.get("configuration")
    if isinstance(cfg, dict):
        scopes.append(cfg)
    for scope in scopes:
        if scope.get("re_ladder_disclosed") is True:
            return True
        note = scope.get("re_caliber_note")
        if isinstance(note, str) and note.strip():
            return True
        if isinstance(scope.get("re_ladder"), dict):
            return True
    return False


def classify(doc):
    """Classify one artifact; returns a verdict dict."""
    declared, resolved = extract_re(doc)
    if declared is None:
        return {
            "verdict": VERDICT_SKIP,
            "re_declared": None,
            "re_resolved": None,
            "ladder": None,
            "disclosed": is_disclosed(doc),
            "reason": "no declared Reynolds number found; not a SUBOFF solver-run record",
        }
    if resolved is None:
        return {
            "verdict": "defect_missing_resolved",
            "re_declared": declared,
            "re_resolved": None,
            "ladder": None,
            "disclosed": is_disclosed(doc),
            "reason": "declared Re present but resolved (collision) Re not exposed; caliber unprovable",
        }
    ladder = resolved / declared
    disclosed = is_disclosed(doc)
    if ladder < LADDER_GATE:
        if disclosed:
            verdict, reason = "ok_disclosed", (
                "ladder < %.0e but the Re-caliber difference is explicitly disclosed" % LADDER_GATE
            )
        else:
            verdict, reason = "defect_undisclosed_ladder", (
                "resolved Re is %.3g x below declared Re (ladder < %.0e) and no "
                "disclosure field (re_ladder / re_ladder_disclosed / re_caliber_note) "
                "is present; C_T vs friction-line comparisons at the declared Re are "
                "misleading" % (declared / resolved, LADDER_GATE)
            )
    else:
        verdict, reason = "ok_no_ladder", "ladder >= %.0e; declared and resolved Re agree" % LADDER_GATE
    return {
        "verdict": verdict,
        "re_declared": declared,
        "re_resolved": resolved,
        "ladder": ladder,
        "disclosed": disclosed,
        "reason": reason,
    }


def scan(paths):
    """Classify every artifact in paths; returns (results, errors)."""
    results, errors = [], []
    for path in sorted(paths):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append({"path": path, "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        verdict = classify(doc)
        verdict["path"] = path
        results.append(verdict)
    return results, errors


def find_repo_root(start):
    """Walk up from start until benchmarks/LBM-SUBOFF-BENCH exists."""
    cur = os.path.abspath(start)
    for _ in range(8):
        if os.path.isdir(os.path.join(cur, "benchmarks", "LBM-SUBOFF-BENCH")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return None


def default_corpus(root):
    return sorted(glob.glob(os.path.join(root, DEFAULT_CORPUS_GLOB)))


def main(argv=None):
    ap = argparse.ArgumentParser(description="X354 fail-closed Re-caliber gate")
    ap.add_argument("--check", action="store_true",
                    help="scan the default corpus; rc=1 if any defect is present")
    ap.add_argument("--paths", nargs="*", default=None,
                    help="explicit artifact paths (overrides --check corpus)")
    ap.add_argument("--root", default=None,
                    help="repository root (default: walk up from cwd)")
    ap.add_argument("--json", action="store_true", help="emit JSON verdict document")
    args = ap.parse_args(argv)

    if args.paths:
        paths = args.paths
    else:
        root = args.root or find_repo_root(os.getcwd())
        if root is None:
            print("X354 gate: cannot locate repository root "
                  "(benchmarks/LBM-SUBOFF-BENCH not found)", file=sys.stderr)
            return 2
        paths = default_corpus(root)
        if not paths:
            print("X354 gate: no artifacts under %s" % DEFAULT_CORPUS_GLOB,
                  file=sys.stderr)
            return 2

    results, errors = scan(paths)
    defects = [r for r in results if r["verdict"] in VERDICT_DEFECTS]
    doc = {
        "gate": "x354_re_caliber",
        "ladder_gate": LADDER_GATE,
        "n_artifacts": len(results),
        "n_defects": len(defects),
        "n_errors": len(errors),
        "results": results,
        "errors": errors,
        "pass": not defects and not errors,
    }
    if args.json:
        print(json.dumps(doc, indent=2))
    else:
        for r in results:
            ladder = r["ladder"]
            ladder_s = ("%.3e" % ladder) if ladder is not None else "n/a"
            print("%-28s ladder=%-10s %s" % (r["verdict"], ladder_s, r["path"]))
        for e in errors:
            print("ERROR %-28s %s" % ("(unreadable)", e["path"]), file=sys.stderr)
        print("summary: %d artifacts, %d defects, %d errors -> %s"
              % (len(results), len(defects), len(errors),
                 "PASS" if doc["pass"] else "FAIL"))
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
