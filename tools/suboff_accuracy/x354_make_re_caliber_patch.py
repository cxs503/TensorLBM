#!/usr/bin/env python3
"""X354: generate the minimal Re-caliber fix patch (Q6/X21).

For each LBM-SUBOFF-BENCH solver-run artifact this adds ONE disclosure
object to the "configuration" section:

    "re_ladder": {
        "re_declared": <configuration.reynolds>,
        "re_resolved": <configuration.resolved_reynolds>,
        "resolved_over_declared": <ratio>,
        "note": "..."
    }

No existing value is changed; the artifact's physics, C_T and metadata are
untouched.  The output is a unified diff (applicable with `git apply` or
`patch -p1` from the repository root) written to
docs/suboff_accuracy/X354_re_caliber_fix.patch.

Re-running this script on an already-patched tree produces an empty diff
(idempotence check used by the test suite).
"""
from __future__ import annotations

import difflib
import glob
import json
import os
import sys

NOTE = (
    "Re-caliber disclosure (X21/X354): the collision operator resolves "
    "re_resolved, not re_declared; compare C_T against the ITTC-1957 "
    "friction line at re_resolved. ladder = re_resolved / re_declared."
)


def patch_doc(doc):
    """Return (new_doc, changed) with the re_ladder disclosure added."""
    cfg = doc.get("configuration")
    if not isinstance(cfg, dict):
        return doc, False
    if "re_ladder" in cfg:
        return doc, False
    declared = cfg.get("reynolds")
    resolved = cfg.get("resolved_reynolds")
    if not isinstance(declared, (int, float)) or not isinstance(resolved, (int, float)):
        return doc, False
    new_cfg = dict(cfg)
    new_cfg["re_ladder"] = {
        "re_declared": declared,
        "re_resolved": resolved,
        "resolved_over_declared": resolved / declared,
        "note": NOTE,
    }
    new_doc = dict(doc)
    new_doc["configuration"] = new_cfg
    return new_doc, True


def build_patch(root):
    """Build the unified diff text for all solver-run artifacts under root."""
    corpus = sorted(glob.glob(os.path.join(
        root, "benchmarks", "LBM-SUBOFF-BENCH", "solver_runs", "*.json")))
    if not corpus:
        raise SystemExit("no solver-run artifacts found under %s" % root)
    chunks = []
    n_changed = 0
    for path in corpus:
        rel = os.path.relpath(path, root)
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        doc = json.loads(raw)
        new_doc, changed = patch_doc(doc)
        if not changed:
            continue
        n_changed += 1
        new_raw = json.dumps(new_doc, indent=2)
        a = raw.splitlines(keepends=True)
        b = new_raw.splitlines(keepends=True)
        diff = difflib.unified_diff(
            a, b, fromfile="a/" + rel, tofile="b/" + rel, n=2)
        chunks.extend(diff)
    return "".join(chunks), n_changed, len(corpus)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else os.getcwd()
    out = argv[1] if len(argv) > 1 else os.path.join(
        root, "docs", "suboff_accuracy", "X354_re_caliber_fix.patch")
    patch_text, n_changed, n_total = build_patch(root)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(patch_text)
    print("patched %d/%d artifacts -> %s (%d bytes)"
          % (n_changed, n_total, out, len(patch_text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
