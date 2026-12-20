#!/usr/bin/env python3
"""Query the benchmark registry from tracked assets and the tutorial catalogue."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path, PurePosixPath

from check_benchmark_manuals import ROOT, check

BUCKETS = {"verified", "pending", "archived", "case_pool"}
XVAL_CASE_ROOT = PurePosixPath("benchmarks/cross_validation")


ASSET_ROOTS = ("benchmarks", "docs", "development", "xval", "src/tensorlbm/verification/refdata")


def tracked_files(root: Path, *areas: str) -> set[PurePosixPath]:
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *areas],
        cwd=root,
    )
    return {PurePosixPath(path) for path in raw.decode().split("\0") if path}


def attach_validation_matrix(records: list[dict], root: Path) -> list[str]:
    """Associate validation definitions by exact archived artifact path."""
    directory = root / "benchmarks/validation_matrix"
    definitions = json.loads((directory / "matrix.json").read_text(encoding="utf-8"))
    references = json.loads((directory / "references.json").read_text(encoding="utf-8"))[
        "references"
    ]
    report = json.loads((directory / "BENCHMARK_REF_VS_GOT.json").read_text(encoding="utf-8"))
    historical_rows = {row["case"]: row for row in report["cases"]}
    by_result = defaultdict(list)
    for record in records:
        record["validation_matrix"] = []
        for variant in record["variants"]:
            for result in variant["results"]:
                by_result[result].append(record)
    errors = []
    seen = set()
    for case in definitions["cases"]:
        case_id = case["id"]
        if case_id in seen:
            errors.append(f"Duplicate validation matrix ID: {case_id}")
            continue
        seen.add(case_id)
        artifact = case.get("measure", {}).get("artifact")
        matches = by_result.get(artifact, [])
        if len(matches) > 1:
            errors.append(f"{case_id}: ambiguous registry owners of {artifact}")
            continue
        if matches:
            record = matches[0]
        else:
            record = {
                "id": f"matrix:{case_id}",
                "category": None,
                "tutorial": {},
                "variants": [],
                "current_acceptance": "not_evaluated",
                "validation_matrix": [],
            }
            records.append(record)
        missing = set(case["refs"]) - references.keys()
        if missing:
            errors.append(f"{case_id}: undefined reference IDs {sorted(missing)}")
            continue
        archived = historical_rows.get(case_id)
        record["validation_matrix"].append(
            {
                "id": case_id,
                "definition": case,
                "references": {key: references[key] for key in case["refs"]},
                "archived_comparison": None
                if archived is None
                else {
                    "path": "benchmarks/validation_matrix/BENCHMARK_REF_VS_GOT.json",
                    "status": archived["status"],
                    "artifact": archived["artifact"],
                    "artifact_sha256": archived["artifact_sha256"],
                },
            }
        )
    return errors


def historical_evidence_gap_errors(
    definition: dict, tracked: set[PurePosixPath], *, is_canonical_xval: bool
) -> list[str]:
    """An explicit archive-only exception; never substitute an audit for a result."""
    gap = definition.get("historical_evidence_gap")
    if not isinstance(gap, dict) or not is_canonical_xval:
        return ["historical_evidence_gap is only allowed for canonical cross-validation archives"]
    errors = []
    if definition.get("results") != []:
        errors.append("historical evidence gap requires an empty results list")
    if not definition.get("evidence"):
        errors.append("historical evidence gap requires tracked audit evidence")
    if not isinstance(gap.get("reason"), str) or not gap["reason"].strip():
        errors.append("historical evidence gap requires a reason")
    missing = gap.get("missing_original_results")
    if not isinstance(missing, list) or not missing:
        return errors + ["historical evidence gap requires missing original result paths"]
    for path in missing:
        if (
            not isinstance(path, str)
            or path in {"", "."}
            or PurePosixPath(path).is_absolute()
            or ".." in PurePosixPath(path).parts
            or str(PurePosixPath(path)) != path
        ):
            errors.append(f"invalid missing original result path: {path!r}")
        elif PurePosixPath(path) in tracked:
            errors.append(f"original result is now tracked; review evidence gap: {path}")
    return errors


def attach_declared_cases(records: list[dict], root: Path) -> list[str]:
    """Register standalone benchmark and cross-validation manifests from the Git index."""
    manifests = sorted(
        tracked_files(
            root,
            ":(glob)xval/*/benchmark_case.json",
            f":(glob){XVAL_CASE_ROOT}/*/benchmark_case.json",
            ":(glob)benchmarks/*/benchmark_case.json",
            *(f":(glob)benchmarks/{bucket}/*/benchmark_case.json" for bucket in BUCKETS),
        )
    )
    if not manifests:
        return []
    tracked = tracked_files(root)
    registered_directories = {variant["path"] for row in records for variant in row["variants"]}
    registered_ids = {row["id"] for row in records}
    inferred_cases = {row["id"]: row for row in records if row["id"].startswith("benchmarks/")}
    errors = []
    for manifest in manifests:
        directory = str(manifest.parent)
        inferred = inferred_cases.get(directory)
        if directory in registered_directories and inferred is None:
            errors.append(f"{manifest}: directory already has a registered case")
            continue
        definition = json.loads((root / manifest).read_text(encoding="utf-8"))
        is_xval = manifest.parent.parent in {PurePosixPath("xval"), XVAL_CASE_ROOT}
        namespace = "xval" if is_xval else "campaign"
        case_id = f"{namespace}:{manifest.parent.name}"
        category = "cross_validation" if is_xval else "standalone_campaign"
        if inferred is None and case_id in registered_ids:
            errors.append(f"{manifest}: case ID already registered: {case_id}")
            continue
        if not isinstance(definition, dict):
            errors.append(f"{manifest}: expected a JSON object")
            continue
        fields = ("source", "config", "documentation", "reference_files", "results")
        if "evidence" in definition:
            fields += ("evidence",)
        previous_errors = len(errors)
        if not isinstance(definition.get("scope"), str) or not definition["scope"].strip():
            errors.append(f"{manifest}: missing case scope")
        if not isinstance(definition.get("criteria"), dict) or not definition["criteria"]:
            errors.append(f"{manifest}: missing case criteria")
        for field in fields:
            paths = definition.get(field)
            if not isinstance(paths, list):
                errors.append(f"{manifest}: expected a list of paths for {field}")
                continue
            for path in paths:
                if (
                    not isinstance(path, str)
                    or PurePosixPath(path) not in tracked
                    or not (root / path).is_file()
                ):
                    errors.append(f"{manifest}: missing tracked {field} asset {path!r}")
        if "historical_evidence_gap" in definition:
            gap_errors = historical_evidence_gap_errors(
                definition,
                tracked,
                is_canonical_xval=manifest.parent.parent == XVAL_CASE_ROOT and inferred is None,
            )
            errors.extend(f"{manifest}: {error}" for error in gap_errors)
            if not definition.get("source"):
                errors.append(f"{manifest}: historical archive requires a source")
        elif not definition.get("source") or not definition.get("results"):
            errors.append(f"{manifest}: a case requires a source and a result")
        if len(errors) == previous_errors:
            declared = {field: definition[field] for field in fields}
            declared["references"] = definition.get("references", [])
            metadata = {
                "manifest": str(manifest),
                "scope": definition["scope"],
                "criteria": definition["criteria"],
            }
            if "historical_evidence_gap" in definition:
                metadata["evidence_state"] = "historical_incomplete"
                metadata["historical_evidence_gap"] = definition["historical_evidence_gap"]
            if inferred is not None:
                inferred["variants"][0].update(declared)
                inferred[category] = metadata
                continue
            records.append(
                {
                    "id": case_id,
                    "category": category,
                    "tutorial": {},
                    "current_acceptance": "not_evaluated",
                    "validation_matrix": [],
                    "variants": [
                        {
                            "path": directory,
                            "archive_bucket": "xval" if is_xval else None,
                            **declared,
                        }
                    ],
                    category: metadata,
                }
            )
            registered_ids.add(case_id)
    return errors


def build_registry(root: Path = ROOT) -> tuple[list[dict], list[str]]:
    catalogue = check(root)
    errors = list(catalogue["errors"])
    if errors:
        return [], errors
    files = tracked_files(root, "benchmarks", "docs/benchmarks/tutorials")
    by_dir = defaultdict(list)
    for path in sorted(files):
        by_dir[path.parent].append(path)

    def assets(directory: str) -> dict:
        path = PurePosixPath(directory)
        reproduction = by_dir[path / "reproduction"]
        members = sorted(by_dir[path] + reproduction)
        result_paths = [
            p
            for p in members
            if p.suffix in {".json", ".csv", ".npz"}
            and p.stem.startswith(("result", "summary", "validation_status", "benchmark"))
        ]
        reference_paths = [
            p
            for p in members
            if p.stem.lower().startswith(("refdata", "reference", "bibliography"))
            and p.suffix != ".py"
        ]
        reference_paths.extend(p for p in by_dir[path / "refs"] if p.suffix != ".py")
        references = []
        for p in result_paths:
            if p.suffix != ".json":
                continue
            try:
                data = json.loads((root / p).read_text(encoding="utf-8"))
            except (OSError, UnicodeError, ValueError):
                continue
            if isinstance(data, dict):
                for key in ("reference", "references", "citation", "doi"):
                    if key in data:
                        references.append({"source": str(p), "field": key, "value": data[key]})
        return {
            "path": directory,
            "archive_bucket": path.parts[1],
            "source": [str(p) for p in members if p.suffix == ".py"],
            "config": [
                str(p)
                for p in members
                if p.suffix in {".yaml", ".yml", ".toml"}
                or p.suffix == ".json"
                and p.stem.startswith(("config", "case"))
            ],
            "documentation": [
                str(p)
                for p in members
                if p.name.lower() in {"readme.md", "report.md", "results.md"}
            ],
            "reference_files": list(map(str, reference_paths)),
            "references": references,
            "results": list(map(str, result_paths)),
        }

    records = []
    covered = set()
    for row in catalogue["cases"]:
        paths = row["benchmark_paths"]
        covered.update(PurePosixPath(p) for p in paths)
        manuals = {}
        for field in ("manual", "word", "pdf"):
            if value := row[field]:
                if PurePosixPath(value) not in files:
                    errors.append(f"{row['id']}: untracked {field}: {value}")
                manuals[field] = {
                    "path": value,
                    "sha256": hashlib.sha256((root / value).read_bytes()).hexdigest(),
                }
        for path in paths:
            if not any(PurePosixPath(path) in file.parents for file in files):
                errors.append(f"{row['id']}: no tracked assets under {path}")
        records.append(
            {
                "id": row["id"],
                "category": row["category"],
                "tutorial": manuals,
                "variants": [assets(p) for p in paths],
                "current_acceptance": "not_evaluated",
            }
        )

    roots = {
        PurePosixPath(*path.parts[:3])
        for path in files
        if len(path.parts) >= 4 and path.parts[0] == "benchmarks" and path.parts[1] in BUCKETS
    }
    for path in sorted(roots - covered):
        records.append(
            {
                "id": str(path),
                "category": None,
                "tutorial": {},
                "variants": [assets(str(path))],
                "current_acceptance": "not_evaluated",
            }
        )
    errors.extend(attach_validation_matrix(records, root))
    errors.extend(attach_declared_cases(records, root))

    variants_by_dir = defaultdict(list)
    for record in records:
        for variant in record["variants"]:
            variant.setdefault("evidence", [])
            variants_by_dir[PurePosixPath(variant["path"])].append(variant)
    for path in sorted(files | tracked_files(root, "xval")):
        owner = next(
            (
                parent.parent
                for parent in path.parents
                if parent.name == "evidence" and parent.parent in variants_by_dir
            ),
            None,
        )
        if owner is not None:
            for variant in variants_by_dir[owner]:
                if str(path) not in variant["evidence"]:
                    variant["evidence"].append(str(path))
    return records, errors


CASE_ASSET_FIELDS = ("source", "config", "reference_files", "results", "documentation", "evidence")


def case_link_index(records: list[dict]) -> tuple[dict, dict]:
    """Keep exact declarations and directory membership separate.

    A shared reference can legitimately have multiple owners. Roles describe
    the registry association, not the validity of its scientific claims.
    """
    variants = defaultdict(set)
    links = defaultdict(lambda: defaultdict(set))

    def declare(path, case_id, role):
        if isinstance(path, str) and path:
            links[PurePosixPath(path)][case_id].add(role)

    for row in records:
        case_id = row["id"]
        for variant in row["variants"]:
            variants[PurePosixPath(variant["path"])].add(case_id)
            for field in CASE_ASSET_FIELDS:
                for path in variant.get(field, []):
                    declare(path, case_id, field)
        for kind, manual in row["tutorial"].items():
            declare(manual["path"], case_id, f"tutorial.{kind}")
        for kind in ("cross_validation", "standalone_campaign"):
            if kind in row:
                declare(row[kind].get("manifest"), case_id, "case_manifest")
        for entry in row["validation_matrix"]:
            declare(
                entry["definition"].get("measure", {}).get("artifact"),
                case_id,
                "matrix.measure_artifact",
            )
            comparison = entry.get("archived_comparison")
            if comparison:
                declare(comparison.get("artifact"), case_id, "matrix.archived_artifact")
                declare(comparison.get("path"), case_id, "matrix.comparison_report")
    return variants, links


def staged_assets(root: Path, *areas: str):
    """Read Git index object identities, not filesystem guesses."""
    raw = subprocess.check_output(["git", "ls-files", "--stage", "-z", "--", *areas], cwd=root)
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, oid, stage = metadata.decode("ascii").split()
        path = PurePosixPath(raw_path.decode("utf-8"))
        if stage != "0":
            raise ValueError(f"Unresolved merge for {path}")
        yield path, mode, oid


def explicit_links(links: dict, path: PurePosixPath) -> list[dict]:
    return [
        {"case_id": case_id, "roles": sorted(roles)}
        for case_id, roles in sorted(links.get(path, {}).items())
    ]


def asset_record(path: PurePosixPath, mode: str, oid: str, variants: dict, links: dict) -> dict:
    nearest = next((parent for parent in path.parents if parent in variants), None)
    return {
        "path": str(path),
        "git_oid": oid,
        "git_mode": mode,
        "declared_case_ids": sorted(links.get(path, ())),
        "directory_case_ids": sorted(variants[nearest]) if nearest else [],
    }


def unassigned_summary(assets: list[dict]) -> dict:
    unassigned = defaultdict(int)
    for asset in assets:
        if not asset["directory_case_ids"] and not asset["declared_case_ids"]:
            path = PurePosixPath(asset["path"])
            group = str(PurePosixPath(*path.parts[:2])) if len(path.parts) > 2 else path.parts[0]
            unassigned[group] += 1
    return {
        "tracked_count": len(assets),
        "unassigned_count": sum(unassigned.values()),
        "unassigned_by_directory": dict(sorted(unassigned.items())),
    }


def benchmark_asset_index(records: list[dict], root: Path) -> dict:
    """Keep the existing benchmark-only index shape, with complete case links."""
    variants, links = case_link_index(records)
    assets = [
        asset_record(path, mode, oid, variants, links)
        for path, mode, oid in staged_assets(root, "benchmarks")
    ]
    return {"assets": assets, **unassigned_summary(assets)}


def evidence_asset_index(records: list[dict], root: Path) -> dict:
    """Index search roots plus every explicitly associated tracked file.

    Out-of-scope paths are included only through an exact registry association.
    Unassigned files and untracked declarations are separate observations; they
    are not automatically missing benchmark evidence or acceptance failures.
    """
    variants, links = case_link_index(records)
    scoped = tuple(PurePosixPath(area) for area in ASSET_ROOTS)
    assets = []
    tracked = set()
    for path, mode, oid in staged_assets(root):
        tracked.add(path)
        if path in links or any(path == area or area in path.parents for area in scoped):
            asset = asset_record(path, mode, oid, variants, links)
            asset["case_links"] = explicit_links(links, path)
            assets.append(asset)
    missing = [
        {"path": str(path), "case_links": explicit_links(links, path)}
        for path in sorted(links.keys() - tracked)
    ]
    return {
        "schema_version": 1,
        "scope_roots": list(ASSET_ROOTS),
        "assets": assets,
        **unassigned_summary(assets),
        "untracked_declarations": missing,
    }


def exact_asset(records: list[dict], root: Path, value: str) -> dict | None:
    """Resolve one exact repository-relative tracked path; never guess by name."""
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        return None
    variants, links = case_link_index(records)
    for indexed_path, mode, oid in staged_assets(root, f":(literal){path}"):
        if indexed_path == path:
            return {
                **asset_record(path, mode, oid, variants, links),
                "case_links": explicit_links(links, path),
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", action="store_true", help="export the complete registry")
    group.add_argument(
        "--asset-index",
        action="store_true",
        help="index every tracked benchmark file, with explicit and directory-based case links",
    )
    group.add_argument(
        "--evidence-index",
        action="store_true",
        help="index tracked evidence/search roots and all exact registry associations",
    )
    group.add_argument(
        "--owner-of",
        metavar="PATH",
        help="look up case associations for an exact tracked repository-relative file",
    )
    group.add_argument(
        "--case", help="look up a case ID, registered case path or associated tracked file"
    )
    group.add_argument(
        "--find-asset",
        metavar="TEXT",
        help="search tracked paths across benchmarks, docs, development and xval",
    )
    args = parser.parse_args()
    if args.find_asset is not None:
        query = args.find_asset.strip().casefold()
        if not query:
            parser.error("asset search requires a nonempty path fragment")
        matches = sorted(
            str(p) for p in tracked_files(ROOT, *ASSET_ROOTS) if query in str(p).casefold()
        )
        print(
            json.dumps({"query": args.find_asset, "paths": matches}, ensure_ascii=False, indent=2)
        )
        return 0 if matches else 1
    try:
        records, errors = build_registry()
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cannot read benchmark registry inputs: {exc}\n")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    if args.asset_index or args.evidence_index or args.owner_of is not None:
        try:
            if args.owner_of is not None:
                inventory = exact_asset(records, ROOT, args.owner_of)
                if inventory is None:
                    parser.exit(1, f"Unknown tracked file: {args.owner_of}\n")
            elif args.evidence_index:
                inventory = evidence_asset_index(records, ROOT)
            else:
                inventory = benchmark_asset_index(records, ROOT)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"Cannot index evidence files: {exc}\n")
        print(json.dumps(inventory, ensure_ascii=False, indent=2))
        return 0
    if args.case:
        case_keys = {args.case}
        if args.case.startswith("xval/"):
            case_keys.add(args.case.replace("xval/", "xval:", 1))
        selected = [
            row
            for row in records
            if row["id"] in case_keys
            or any(v["path"] == args.case for v in row["variants"])
            or any(f"matrix:{entry['id']}" == args.case for entry in row["validation_matrix"])
        ]
        if not selected:
            try:
                asset = exact_asset(records, ROOT, args.case)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                parser.exit(1, f"Cannot look up evidence file: {exc}\n")
            if asset:
                owners = set(asset["declared_case_ids"]) | set(asset["directory_case_ids"])
                selected = [row for row in records if row["id"] in owners]
        if not selected:
            parser.exit(1, f"Unknown case: {args.case}\n")
        records = selected
    if args.json or args.case:
        print(json.dumps({"schema_version": 1, "cases": records}, ensure_ascii=False, indent=2))
    else:
        print(f"Benchmark registry OK: {len(records)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
