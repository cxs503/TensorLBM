#!/usr/bin/env python3
"""Build a source-only inventory of SUBOFF assets.

The script does not execute solvers.  It records repository-relative paths,
short git identities, and explicitly present JSON fields.  Ambiguous or absent
values remain null; static mentions are retained only as line-number evidence.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LEDGER_KEYS = (
    "lane",
    "run_id",
    "source_path",
    "hull_cells_L",
    "cells_total",
    "levels",
    "Re",
    "Ma",
    "collision",
    "wall_treatment",
    "domain_Lf",
    "viscosity_floor",
    "steps",
    "flow_through",
    "C_T",
    "C_T_ref",
    "rel_err",
    "stationary",
    "ci95_pct",
    "batch",
    "hardware",
    "procs",
    "s_per_step",
    "wall_s",
    "job_id",
    "prereg_before_run",
    "date",
    "note",
)

ALIASES: dict[str, tuple[str, ...]] = {
    "run_id": ("run_id", "case_id", "run_name", "name"),
    "hull_cells_L": (
        "hull_cells_L",
        "hull_length_lu",
        "hull_length_cells",
        "coarse_hull_length_cells",
        "length_cells",
        "L_cells",
    ),
    "cells_total": ("cells_total", "total_cells", "n_cells", "cell_count"),
    "levels": ("levels", "n_levels", "refinement_levels", "level_count"),
    "Re": ("Re", "Re_L", "reynolds", "re_anchor", "Re_anchor", "Re_resolved", "resolved_reynolds"),
    "Ma": ("Ma", "mach", "lattice_mach", "mach_number"),
    "collision": ("collision", "collision_kernel", "collision_model", "collision_scheme"),
    "wall_treatment": (
        "wall_treatment",
        "wall_law",
        "wall_mode",
        "wall_method",
        "wall_model",
    ),
    "domain_Lf": ("domain_Lf", "domain_L", "domain_length_L", "domain_length_fraction", "domain_lengths_L"),
    "viscosity_floor": ("viscosity_floor", "nu_floor", "nu_floor_physical", "nu_floor_lu"),
    "steps": ("steps", "n_steps", "steps_completed", "total_steps"),
    "flow_through": ("flow_through", "flow_through_times", "flow_through_count", "n_flow_through", "flow_throughs"),
    "C_T": ("C_T", "Ct_sim_primary", "CT_sim", "Ct_sim_cv_post_warmup", "Ct_cv", "Cd_total", "Cd_tot", "Ct", "ct", "CT", "mean_ct", "ct_mean", "drag_coefficient", "cd"),
    "C_T_ref": ("C_T_ref", "CT_ref_S0", "C_T_exp", "CT_ref", "ct_reference", "reference_Ct", "reference_ct", "ref_Cd_inf", "ref_Cd_blocked"),
    "rel_err": ("rel_err", "relative_error", "relative_error_pct", "err_pct_M1", "err_pct", "reference_error_pct"),
    "stationary": ("stationary", "is_stationary", "stationarity_pass"),
    "ci95_pct": ("ci95_pct", "confidence95_half_width_pct", "ci95_half_width_pct"),
    "batch": ("batch", "batch_name", "queue_batch", "batch_class"),
    "hardware": ("hardware", "device", "accelerator"),
    "procs": ("procs", "processes", "nprocs", "world_size", "ranks", "process_count"),
    "s_per_step": ("s_per_step", "seconds_per_step", "step_seconds", "time_per_step"),
    "wall_s": ("wall_s", "wall_clock_s", "wall_time_s", "elapsed_s"),
    "job_id": ("job_id", "cluster_job_id", "job"),
    "date": ("started_utc", "finished_utc", "generated_utc", "timestamp", "date"),
}

EXCLUDED_POINTER_PARTS = {
    "time_series",
    "history",
    "series",
    "block_means",
    "samples",
    "raw",
    "chunks",
    "entries",
    "candidates",
    "per_level_results",
}

TEXT_KEY_RE = re.compile(
    r"\b(C_T|CT|Ct|ct|Re|Re_L|Ma|nu_floor|viscosity_floor|wall_law|wall_mode|"
    r"collision_kernel|collision_model|domain_Lf|steps|flow_through|s_per_step|"
    r"wall_clock_s|wetted_area|reference_area|hull_length_lu|hull_cells_L)\b"
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout.strip()


def _short_prs(text: str) -> list[int]:
    return sorted({int(x) for x in re.findall(r"#(\d+)", text)})


def _history(repo: Path, rel: str, limit: int = 8) -> list[dict[str, Any]]:
    fmt = "%H%x09%ad%x09%s"
    out = _git(repo, "log", f"-{limit}", f"--format={fmt}", "--date=short", "--", rel)
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        sha, date, subject = line.split("\t", 2)
        rows.append({"commit": sha[:12], "date": date, "prs": _short_prs(subject)})
    return rows


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _pointer(parent: str, key: str) -> str:
    return f"{parent}/{key}" if parent else f"/{key}"


def _scalar(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _hardware_class(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    low = value.lower()
    if any(token in low for token in ("cuda", "gpu", "sdaa", "rocm")):
        return "GPU"
    if any(token in low for token in ("cpu", "host", "x86", "arm", "loong")):
        return "CPU"
    return value


def _extract_json(data: Any) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    found: dict[str, list[dict[str, Any]]] = {key: [] for key in ALIASES}

    def walk(node: Any, pointer: str = "") -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                child = _pointer(pointer, str(key))
                normalized = _norm_key(str(key))
                for field, aliases in ALIASES.items():
                    if normalized in {_norm_key(alias) for alias in aliases}:
                        scalar = _scalar(value)
                        if scalar is not None:
                            found[field].append({"pointer": child, "value": scalar, "alias": str(key)})
                if isinstance(value, (dict, list)):
                    walk(value, child)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{pointer}/{index}")

    walk(data)
    selected: dict[str, Any] = {key: None for key in ALIASES}
    provenance: dict[str, list[dict[str, Any]]] = {}
    for field, hits in found.items():
        usable: list[dict[str, Any]] = []
        for hit in hits:
            pointer = hit["pointer"].lower()
            if any(part in pointer for part in EXCLUDED_POINTER_PARTS):
                continue
            value = hit["value"]
            if field == "hardware":
                value = _hardware_class(value)
            usable.append({"pointer": hit["pointer"], "value": value, "alias": hit["alias"]})
        # Preserve duplicates by pointer, but collapse identical pointer/value pairs.
        unique: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for hit in usable:
            marker = (hit["pointer"], json.dumps(hit["value"], sort_keys=True, ensure_ascii=False))
            if marker not in seen:
                seen.add(marker)
                unique.append(hit)
        provenance[field] = unique
        if unique:
            aliases = ALIASES[field]
            rank = {_norm_key(alias): index for index, alias in enumerate(aliases)}
            best_rank = min(rank.get(_norm_key(hit["alias"]), len(aliases)) for hit in unique)
            preferred = [hit for hit in unique if rank.get(_norm_key(hit["alias"]), len(aliases)) == best_rank]
            values = {json.dumps(hit["value"], sort_keys=True, ensure_ascii=False) for hit in preferred}
            if len(values) == 1:
                selected[field] = preferred[0]["value"]
    return selected, provenance


def _run_candidates(data: Any) -> list[dict[str, Any]]:
    """Extract explicitly named objects that contain a total-drag coefficient."""
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def walk(node: Any, pointer: str = "") -> None:
        if isinstance(node, dict):
            selected, provenance = _extract_json(node)
            if selected["run_id"] is not None and selected["C_T"] is not None:
                row = {key: None for key in LEDGER_KEYS}
                row.update(selected)
                row["source_path"] = None
                row["source_pointer"] = pointer or "/"
                row["field_provenance"] = provenance
                marker = json.dumps(
                    [row["run_id"], row["C_T"], row["Re"], row["steps"], row["wall_s"]],
                    sort_keys=True,
                    ensure_ascii=False,
                )
                if marker not in seen:
                    seen.add(marker)
                    candidates.append(row)
            for key, value in node.items():
                walk(value, _pointer(pointer, str(key)))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{pointer}/{index}")

    walk(data)
    return candidates


def _static_mentions(path: Path) -> list[dict[str, Any]]:
    mentions: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return mentions
    for number, line in enumerate(lines, 1):
        keys = sorted({match.group(0) for match in TEXT_KEY_RE.finditer(line)})
        if keys:
            mentions.append({"line": number, "keys": keys})
        if len(mentions) >= 40:
            break
    return mentions


def _python_constants(path: Path) -> dict[str, Any]:
    """Return only literal module-level assignments relevant to the ledger."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return {}
    wanted = {_norm_key(alias) for aliases in ALIASES.values() for alias in aliases}
    constants: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if value is None:
            continue
        try:
            literal = ast.literal_eval(value)
        except (ValueError, TypeError):
            continue
        for target in targets:
            if isinstance(target, ast.Name) and _norm_key(target.id) in wanted:
                constants[target.id] = literal
    return constants


def _asset_paths(repo: Path) -> list[str]:
    patterns = [
        "examples/suboff_*.py",
        "examples/dg_suboff_*.py",
        "examples/hull_fs_wallfn.py",
        "benchmarks/LBM-SUBOFF-BENCH/**/*",
        "benchmarks/suboff_*",
        "benchmarks/suboff_*/**/*",
        "benchmarks/two_level_static_refinement/**/*",
        "benchmarks/tournament_suboff/**/*",
        "benchmarks/wall_model_les/**/*",
        "scripts/run_suboff_*.sh",
        "scripts/_suboff_*",
        "scripts/s0_suboff_2d_axisymmetric.py",
        "docs/**/*suboff*",
    ]
    paths: set[str] = set()
    for pattern in patterns:
        for name in glob.glob(str(repo / pattern), recursive=True):
            path = Path(name)
            if path.is_file():
                paths.add(path.relative_to(repo).as_posix())
    # Documentation introduced by the three named pull requests.  The merge
    # commits are immutable identities; only docs/ paths are added.
    for merge in ("25e79e240", "0c1cc736c", "0c5d2e0b1"):
        try:
            names = _git(repo, "diff", f"{merge}^1", merge, "--name-only", "--", "docs/")
        except subprocess.CalledProcessError:
            continue
        for name in names.splitlines():
            if name and (repo / name).is_file():
                paths.add(name)
    return sorted(paths)


def _pr_doc_map(repo: Path) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for pr, merge in ((3906, "25e79e240"), (3973, "0c1cc736c"), (3978, "0c5d2e0b1")):
        try:
            names = _git(repo, "diff", f"{merge}^1", merge, "--name-only", "--", "docs/")
        except subprocess.CalledProcessError:
            continue
        for name in names.splitlines():
            if name and (repo / name).is_file():
                mapping.setdefault(name, []).append(pr)
    return mapping


def _category(rel: str) -> str:
    if rel.startswith("examples/"):
        return "example"
    if rel.startswith("benchmarks/LBM-SUBOFF-BENCH/"):
        return "registered_benchmark"
    if rel.startswith("benchmarks/"):
        return "benchmark_asset"
    if rel.startswith("scripts/"):
        return "script"
    return "documentation"


def build_inventory(repo: Path) -> dict[str, Any]:
    paths = _asset_paths(repo)
    pr_docs = _pr_doc_map(repo)
    records: list[dict[str, Any]] = []
    for rel in paths:
        path = repo / rel
        raw = path.read_bytes()
        record: dict[str, Any] = {key: None for key in LEDGER_KEYS}
        record.update(
            {
                "source_path": rel,
                "included_via_pull_requests": sorted(pr_docs.get(rel, [])),
                "asset_type": _category(rel),
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "git_history": _history(repo, rel),
            }
        )
        provenance: dict[str, list[dict[str, Any]]] = {}
        if path.suffix.lower() == ".json":
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                data = None
            if data is not None:
                selected, provenance = _extract_json(data)
                for key, value in selected.items():
                    record[key] = value
                candidates = _run_candidates(data)
                if candidates:
                    record["run_candidates"] = candidates
        elif path.suffix.lower() == ".py":
            constants = _python_constants(path)
            for field, aliases in ALIASES.items():
                hits = [
                    {"pointer": f"/{key}", "value": value}
                    for key, value in constants.items()
                    if _norm_key(key) in {_norm_key(alias) for alias in aliases}
                ]
                if hits:
                    provenance[field] = hits
                    values = {json.dumps(hit["value"], sort_keys=True, ensure_ascii=False) for hit in hits}
                    if len(values) == 1:
                        record[field] = hits[0]["value"]
        if record["date"] is None and record["git_history"]:
            record["date"] = record["git_history"][0]["date"]
        if record["hardware"] == "CPU":
            record["hardware"] = "CPU"
        elif record["hardware"] == "GPU":
            record["hardware"] = "GPU"
        notes: list[str] = []
        ambiguous = [field for field, hits in provenance.items() if len({json.dumps(h["value"], sort_keys=True) for h in hits}) > 1]
        if ambiguous:
            notes.append("ambiguous fields left null: " + ", ".join(sorted(ambiguous)))
        if path.suffix.lower() in {".py", ".sh", ".md", ".txt"}:
            mentions = _static_mentions(path)
            if mentions:
                record["static_mentions"] = mentions
        if provenance:
            record["field_provenance"] = provenance
        record["note"] = "; ".join(notes) if notes else None
        records.append(record)
    counts = Counter(record["asset_type"] for record in records)
    return {
        "schema": "suboff-accuracy-sp0-inventory/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository": "TensorLBM",
        "source_commit": _git(repo, "rev-parse", "HEAD")[:12],
        "scope": {
            "patterns": [
                "examples/suboff_*.py",
                "examples/dg_suboff_*.py",
                "examples/hull_fs_wallfn.py",
                "benchmarks/LBM-SUBOFF-BENCH/**/*",
                "benchmarks/suboff_*",
                "benchmarks/two_level_static_refinement/**/*",
                "benchmarks/tournament_suboff/**/*",
                "benchmarks/wall_model_les/**/*",
                "scripts/run_suboff_*.sh",
                "scripts/_suboff_*",
                "scripts/s0_suboff_2d_axisymmetric.py",
                "docs/**/*suboff*",
                "docs changed by PR #3906, #3973, #3978",
            ],
            "named_pull_requests": [3906, 3973, 3978],
            "file_count": len(records),
            "counts_by_type": dict(sorted(counts.items())),
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path("docs/suboff_accuracy/SP0_inventory.json"))
    args = parser.parse_args()
    inventory = build_inventory(args.repo.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "files": len(inventory["records"]), "counts": inventory["scope"]["counts_by_type"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
