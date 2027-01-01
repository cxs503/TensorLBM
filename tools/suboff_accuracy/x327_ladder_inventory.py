"""X327 - SUBOFF capability ladder inventory for TensorFDM / TensorDG / TensorSPH.

Static, file-level capability inventory for the multi-solver SUBOFF program.
It answers, per sibling solver repo, which SUBOFF-relevant capabilities have
file-level evidence in the source tree, and maps the result onto a fixed list
of AFF-1 resistance requirements. No solver steps, no remote jobs, no
timestamps: the output JSON is deterministic for a given repo state.

Usage (all three roots required; they must be checkouts of the named repos):

    python3 tools/suboff_accuracy/x327_ladder_inventory.py \
        --fdm-root /path/to/TensorFDM \
        --dg-root  /path/to/TensorDG \
        --sph-root /path/to/TensorSPH \
        --out docs/suboff_accuracy/X327_suboff_ladder_inventory.json

Design notes
------------
* Scan scope per repo: the solver package directory (``tensorfdm/``,
  ``tensordg/``, ``src/tensorsph/``) plus the top-level ``tests/``,
  ``benchmarks/`` and ``examples/`` directories. Root-level helper scripts
  and nested checkouts of other repositories are out of scope by
  construction; any directory containing its own ``.git`` entry is treated
  as a different repository and skipped.
* Probes are a fixed list of (id, description, kind, pattern). ``file``
  probes match file names (recursive glob), ``content`` probes match line
  content (case-insensitive regex). Only ``.py`` files are scanned.
* Each probe records at most ``MAX_HITS`` hits: relative file path, line
  number (content probes) and a whitespace-normalised snippet of at most
  ``MAX_SNIPPET`` characters.
* Requirement verdicts: ``supported`` / ``partial`` / ``missing``. A
  requirement with mode ``all`` needs every mapped probe to have at least one
  hit; mode ``any`` needs at least one mapped probe to hit.
* The verdicts are statements about *evidence of capability presence in the
  source tree*, not engineering acceptance. They must not be read as
  "validated" or "engineering-ready".
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

TASK_KEY = "theme-suboff-0101-0242-25"
LANE = "X327"

MAX_HITS = 8
MAX_SNIPPET = 160

# Directories never scanned (relative names, matched at any depth).
EXCLUDED_DIR_NAMES = {
    ".git", "__pycache__", "build", "dist", "artifacts", "runs", "tmp",
    "out", "xval_output", "node_modules", ".venv", "venv", "papers",
    "audit", "case_euler_vortex", "limiter_comparison",
}

# Top-level directories (besides the package) that are in scan scope.
SCOPE_TOP_DIRS = ("tests", "benchmarks", "examples")

# ---------------------------------------------------------------------------
# Fixed probe list (generic; no site-specific content).
# ---------------------------------------------------------------------------
# File probes carry a scope tag: "package" globs under the solver package
# root; "validation" globs under the top-level tests/ and benchmarks/ roots.
PROBES = [
    ("core_ns", "incompressible Navier-Stokes solver", "file:package",
     ["**/navier_stokes*.py", "**/ns_*.py"]),
    ("core_ns_content", "NS step / projection operator", "content",
     r"ns_step|projection|incompressible"),
    ("core_compressible", "compressible / Euler solver", "file:package",
     ["**/euler*.py", "**/compressible*.py"]),
    ("dim3", "3D capability", "content",
     r"\b3d\b|threed|dim\s*==\s*3|ndim\s*==\s*3"),
    ("wall_noslip", "no-slip wall treatment", "content",
     r"no.slip|noslip|bounce.back|wall_model|wall_law|wall_function|wall_distance"),
    ("wall_model", "wall model / subgrid closure", "content",
     r"smagorinsky|wall.model|wall.law|nu_floor|subgrid|\bsgs\b"),
    ("force_observer", "force / drag / slamming observer", "content",
     r"\bforce|drag|momentum.exchange|slamming"),
    ("geometry_solid", "solid geometry handling (SDF/voxel/immersed/cavity)", "content",
     r"\bsdf\b|voxel|immersed|cavity|body.fitted|\bsolid\b"),
    ("amr", "adaptive mesh / particle refinement", "content",
     r"\bamr\b|adaptive\s+(mesh|refin|particle)|refine\w*\s+(mesh|grid)|mesh\s+refin"),
    ("parallel", "multi-process / distributed execution", "content",
     r"\bmpi\b|multiprocess|distributed|multi.node|\bnccl\b"),
    ("gpu", "GPU execution path", "content",
     r"\bcuda\b|\bgpu\b"),
    ("time_integrator", "time integrator (RK / multistep)", "content",
     r"\brk4\b|runge.kutta|integrator"),
    ("stationarity", "stationarity / convergence diagnostics", "content",
     r"stationar|residual|convergen"),
    ("tests_validation", "validation / benchmark test surface",
     "file:validation", ["**/*.py"]),
    # Strict (identifier-level) probes for the four requirements where
    # prose-level keyword matches produced false positives (e.g. "mesh
    # refinement" in docstrings, "wall modelling" in a question, "body-force"
    # formulations, "cavity" benchmarks). Verdicts for those requirements
    # are based on the strict probes only.
    ("amr_strict", "AMR implementation (code-context level)", "content",
     (r"import\s+amr|from\s+\w*amr|class\s+\w*AMR|def\s+\w*amr\w*\("
      r"|\bamr\w*\s*=|\.\bamr\b|adaptive\s+mesh\s+refinement")),
    ("wall_model_strict", "wall model implementation (code-context level)", "content",
     r"wall_model\s*=|wall_law|wall_function|wall_distance|smagorinsky|nu_floor|spalding"),
    ("force_strict", "fluid force observer (code-context level)", "content",
     r"force_from|force_density|momentum.exchange|slamming|force\s+observer|drag_coef"),
    ("geometry_strict", "solid geometry representation (identifier-level)", "content",
     r"\bsdf\b|voxel|immersed|body.fitted|level.set|cut.cell|embedded.boundary|boundary.particle"),
]

# ---------------------------------------------------------------------------
# Fixed requirement list (SUBOFF AFF-1 anchor needs, per the shared protocol).
# ---------------------------------------------------------------------------
REQUIREMENTS = [
    ("req_3d_geometry", "3D solid geometry handling (AFF-1 hull)", "all",
     ["dim3", "geometry_strict"]),
    ("req_wall_noslip", "no-slip wall treatment", "any", ["wall_noslip"]),
    ("req_wall_model", "high-Re wall model / subgrid closure", "any",
     ["wall_model_strict"]),
    ("req_force", "total force (drag) observation", "any", ["force_strict"]),
    ("req_ns", "incompressible NS solver", "any",
     ["core_ns", "core_ns_content"]),
    ("req_amr", "AMR / nested refinement", "any", ["amr_strict"]),
    ("req_parallel", "multi-node / GPU scaling", "any", ["parallel", "gpu"]),
    ("req_stationarity", "stationarity / convergence diagnostics", "any",
     ["stationarity"]),
    ("req_validation", "validation / benchmark evidence", "any",
     ["tests_validation"]),
]

# Curated evidence-quality caveats (factual statements about the probe hits
# at the inventoried commits). Keyed "<repo>.<requirement>".
QUALITY_NOTES = {
    "TensorDG.req_amr": ("keyword-level hits are prose about refinement "
                         "invariance and convergence ladders, not an AMR "
                         "implementation"),
    "TensorDG.req_wall_model": ("the only keyword hit is a docstring "
                                "question, not a wall model"),
    "TensorDG.req_force": ("the drag-observer evidence is a compressible "
                          "forward-facing-step benchmark "
                          "(step_drag_force/step_drag_coefficient), not an "
                          "incompressible hull force observer"),
    "TensorDG.req_3d_geometry": ("body-fitted evidence is a 2D cylinder "
                                 "O-grid; no 3D hull geometry "
                                 "representation found"),
    "TensorSPH.req_3d_geometry": ("level-set hit is a literature mention; "
                                  "the boundary-particle solid "
                                  "representation is the operative SPH "
                                  "mechanism"),
    "TensorFDM.req_3d_geometry": ("3D NS on a structured grid is present, "
                                  "but no SDF/voxel/immersed/body-fitted "
                                  "hull representation found"),
}

GAP_NOTES = {
    "req_3d_geometry": ("without a 3D solid-geometry representation "
                        "(SDF/voxel/immersed/body-fitted) the AFF-1 hull "
                        "cannot be represented; partial = 3D flow solver "
                        "present but no hull geometry representation"),
    "req_wall_noslip": "without a no-slip wall treatment a bare-hull resistance run is not representable",
    "req_wall_model": "without a wall model the anchor Re=1.1647e7 boundary layer is unresolvable on affordable grids",
    "req_force": "without a force observer no C_T can be extracted",
    "req_ns": "without an incompressible NS core the problem class is out of reach",
    "req_amr": "without AMR the resolution ladder needed for the anchor Re is cost-prohibitive",
    "req_parallel": "without multi-node/GPU scaling the confirmation run budget is not met",
    "req_stationarity": "without stationarity diagnostics no C_T can be certified stationary per protocol",
    "req_validation": "without a validation surface the solver cannot enter the multi-solver cross-check",
}


def _is_excluded_dir(path: str) -> bool:
    name = os.path.basename(path.rstrip("/"))
    if name in EXCLUDED_DIR_NAMES:
        return True
    # Nested git worktree = a different repository.
    if os.path.exists(os.path.join(path, ".git")):
        return True
    return False


def _scope_roots(root: str, package: str):
    """Return (package_roots, validation_roots) for the scan scope."""
    pkg_roots, val_roots = [], []
    pkg = os.path.join(root, package)
    if os.path.isdir(pkg):
        pkg_roots.append(pkg)
    for d in SCOPE_TOP_DIRS:
        p = os.path.join(root, d)
        if os.path.isdir(p):
            (val_roots if d in ("tests", "benchmarks") else pkg_roots).append(p)
    return pkg_roots, val_roots


def _iter_py_files(scope_roots):
    for sroot in scope_roots:
        for dirpath, dirnames, filenames in os.walk(sroot):
            keep = []
            for d in sorted(dirnames):
                full = os.path.join(dirpath, d)
                if _is_excluded_dir(full):
                    continue
                keep.append(d)
            dirnames[:] = keep
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    yield os.path.join(dirpath, fn)


def _snippet(line: str) -> str:
    s = re.sub(r"\s+", " ", line).strip()
    return s[:MAX_SNIPPET]


def _git_commit(root: str):
    try:
        out = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _run_file_probe(scope_roots, patterns, repo_root):
    hits = []
    seen = set()
    for sroot in scope_roots:
        for pat in patterns:
            for path in sorted(glob.glob(os.path.join(sroot, "**", pat),
                                         recursive=True)):
                if not os.path.isfile(path):
                    continue
                rel = os.path.relpath(path, repo_root)
                if rel in seen:
                    continue
                seen.add(rel)
                hits.append({"file": rel, "line": None, "snippet": None})
                if len(hits) >= MAX_HITS:
                    return hits
    return hits


def _run_content_probe(scope_roots, pattern, repo_root):
    rx = re.compile(pattern, re.IGNORECASE)
    hits = []
    for path in _iter_py_files(scope_roots):
        rel = os.path.relpath(path, repo_root)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    if rx.search(line):
                        hits.append({"file": rel, "line": lineno,
                                     "snippet": _snippet(line)})
                        if len(hits) >= MAX_HITS:
                            return hits
        except OSError:
            continue
    return hits


def inventory_repo(root: str, package_hint: str) -> dict:
    if not os.path.isdir(root):
        raise SystemExit(f"repo root not found: {root}")
    pkg_roots, val_roots = _scope_roots(root, package_hint)
    all_roots = pkg_roots + val_roots
    probes = {}
    for pid, desc, kind, pattern in PROBES:
        if kind.startswith("file"):
            scope = pkg_roots if kind == "file:package" else val_roots
            hits = _run_file_probe(scope, pattern, root)
        else:
            hits = _run_content_probe(all_roots, pattern, root)
        probes[pid] = {"description": desc, "hits": hits}
    return {
        "commit": _git_commit(root),
        "package": package_hint if os.path.isdir(os.path.join(root, package_hint)) else None,
        "probes": probes,
    }


def build_matrix(repos: dict) -> dict:
    out = {}
    for rid, desc, mode, pids in REQUIREMENTS:
        verdicts, evidence = {}, {}
        for rname, rdata in repos.items():
            hit_pids = [p for p in pids if rdata["probes"][p]["hits"]]
            if mode == "all":
                verdict = "supported" if len(hit_pids) == len(pids) else (
                    "partial" if hit_pids else "missing")
            else:
                verdict = "supported" if hit_pids else "missing"
            verdicts[rname] = verdict
            evidence[rname] = hit_pids
        out[rid] = {"description": desc, "mode": mode, "probes": pids,
                     "verdicts": verdicts, "evidence_probes": evidence}
    return out


def build_gaps(matrix: dict, repo_names) -> list:
    gaps = []
    for rid, rdata in matrix.items():
        for rname in repo_names:
            v = rdata["verdicts"][rname]
            if v in ("partial", "missing"):
                gaps.append({
                    "repo": rname, "requirement": rid, "verdict": v,
                    "note": GAP_NOTES[rid],
                })
    return gaps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fdm-root", required=True)
    ap.add_argument("--dg-root", required=True)
    ap.add_argument("--sph-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    repos = {
        "TensorFDM": inventory_repo(args.fdm_root, "tensorfdm"),
        "TensorDG": inventory_repo(args.dg_root, "tensordg"),
        "TensorSPH": inventory_repo(args.sph_root, "src/tensorsph"),
    }
    matrix = build_matrix(repos)
    doc = {
        "task_key": TASK_KEY,
        "lane": LANE,
        "scope": ("static file-level capability inventory; 0 solver steps, "
                  "0 remote jobs; verdicts are evidence-of-presence, not "
                  "engineering acceptance"),
        "repos": repos,
        "requirements": matrix,
        "gaps": build_gaps(matrix, list(repos)),
        "quality_notes": QUALITY_NOTES,
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    n_cap = {r: sum(1 for p in d["probes"].values() if p["hits"])
             for r, d in repos.items()}
    print(json.dumps({"out": args.out, "capability_items_per_repo": n_cap,
                      "gaps": len(doc["gaps"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
