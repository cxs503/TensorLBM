"""Reproduce strict artifact-unpack integration evidence.

Run from the repository root:
    python3 benchmarks/theme-siteadapt-1229-1912-19_strict_contract_cases.py
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_CASES_PATH = _REPO / "benchmarks" / "theme-siteadapt-1229-1835-83_artifact_contract_cases.py"
_OUT_JSON = _REPO / "docs" / "theme-siteadapt-1229-1912-19_strict_contract_evidence.json"
_OUT_MD = _REPO / "docs" / "theme-siteadapt-1229-1912-19_strict_contract.md"
_TASK_KEY = "theme-siteadapt-1229-1912-19"
_VALID_CASES = ("empty", "nested", "unicode", "large_skip", "delta")
_MUTATIONS = (
    "missing_hash",
    "bad_counts",
    "bad_size",
    "duplicate_entry",
    "extra_member",
    "duplicate_member",
    "noncanonical_path",
    "bad_max_bytes",
    "bad_skipped",
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


cases = _load("strict_contract_evidence_cases", _CASES_PATH)
ap = cases.ap


def _markdown(evidence: dict) -> str:
    valid = evidence["valid_cases"]
    mutations = evidence["mutations"]
    summary = evidence["summary"]
    lines = [
        f"# {_TASK_KEY} — strict artifact unpack integration",
        "",
        "## Case introduction",
        "",
        "The schema-1 artifact format packages a work directory as a tar archive plus a "
        "self-hashing JSON manifest. The production unpack path previously enforced only "
        "member MD5 checks, while an independent auditor already defined the complete "
        "manifest/archive contract. This case adds an opt-in strict mode without changing "
        "the legacy default.",
        "",
        "## Method",
        "",
        "Five real pack outputs were exercised: empty, nested, Unicode, large-file skip, "
        "and delta. Nine predeclared semantic mutations were then applied to a real "
        "two-file archive. Each mutation was run through both the legacy default and the "
        "new strict mode. Strict validation happens before destination creation or writes.",
        "",
        "## Results",
        "",
        "| Valid case | Files | Bytes | Skipped by pack | Strict unpack |",
        "|---|---:|---:|---:|---|",
    ]
    for row in valid:
        lines.append(
            f"| {row['case']} | {row['file_count']} | {row['total_bytes']} | "
            f"{row['pack_skipped']} | {row['strict_unpack']} |"
        )
    lines.extend(
        [
            "",
            "| Mutation | Legacy default | Strict mode | Strict rejection code |",
            "|---|---|---|---|",
        ]
    )
    for row in mutations:
        lines.append(
            f"| {row['name']} | {row['legacy_unpack']} | {row['strict_unpack']} | "
            f"`{row['error_code']}` |"
        )
    lines.extend(
        [
            "",
            "## Result figure",
            "",
            "No figure is included: this case validates filesystem and archive structure, "
            "not a physical field.",
            "",
            "## Notes and limitations",
            "",
            "Strict mode intentionally reuses the independent auditor and then runs the "
            "existing validation/extraction passes, adding one full audit read. MD5 remains "
            "the schema-1 member digest for compatibility; the manifest body is authenticated "
            "by SHA-256. The legacy default remains permissive and is retained only for "
            "backward compatibility.",
            "",
            "## Error judgment",
            "",
            f"Valid cases: {summary['valid_passed']}/{summary['valid_total']} strict PASS. "
            f"Predeclared mutations accepted by legacy default: "
            f"{summary['legacy_accepted']}/{summary['mutation_total']}. "
            f"Mutations rejected by strict mode: "
            f"{summary['strict_rejected']}/{summary['mutation_total']}.",
            "",
            "No physical reference value exists for this filesystem-contract task, so a "
            "percentage-error comparison is not applicable. The decision is the exact "
            "5/5 valid acceptance and 9/9 mutation rejection counts above.",
            "",
            "## Reproduction",
            "",
            "```text",
            "python3 benchmarks/theme-siteadapt-1229-1912-19_strict_contract_cases.py",
            "python3 -m pytest -q tests/test_theme_siteadapt_1229_1912_19_strict_contract.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        valid = []
        for kind in _VALID_CASES:
            row = cases._valid_case(root, kind)
            archive = root / f"{kind}.tar"
            dest = root / f"strict-{kind}"
            try:
                summary = ap.unpack(str(archive), str(dest), strict=True)
            except Exception as exc:  # evidence records the observed outcome
                row["strict_unpack"] = f"REJECT:{type(exc).__name__}"
            else:
                row["strict_unpack"] = "PASS"
                row["strict_files"] = summary["files"]
                row["strict_bytes"] = summary["bytes"]
            valid.append(row)

        base_manifest, base_members = cases._base_case(root)
        mutations = []
        for name in _MUTATIONS:
            members, manifest = cases._mutate(name, base_manifest, base_members)
            archive = root / f"mutation-{name}.tar"
            external = root / f"mutation-{name}.json"
            cases._write_members(archive, members)
            external.write_bytes(cases._manifest_bytes(manifest))
            try:
                ap.unpack(
                    str(archive),
                    str(root / f"legacy-{name}"),
                    manifest_path=str(external),
                )
                legacy = "ACCEPT"
            except Exception as exc:  # evidence records the observed outcome
                legacy = f"REJECT:{type(exc).__name__}"
            try:
                ap.unpack(
                    str(archive),
                    str(root / f"strict-{name}"),
                    manifest_path=str(external),
                    strict=True,
                )
                strict = "ACCEPT"
                error_code = ""
            except ap.StrictContractError as exc:
                strict = "REJECT"
                error_code = exc.code
            except Exception as exc:  # evidence records the observed outcome
                strict = f"REJECT:{type(exc).__name__}"
                error_code = type(exc).__name__
            mutations.append(
                {
                    "name": name,
                    "legacy_unpack": legacy,
                    "strict_unpack": strict,
                    "error_code": error_code,
                }
            )

        summary = {
            "valid_total": len(valid),
            "valid_passed": sum(row["strict_unpack"] == "PASS" for row in valid),
            "mutation_total": len(mutations),
            "legacy_accepted": sum(row["legacy_unpack"] == "ACCEPT" for row in mutations),
            "strict_rejected": sum(row["strict_unpack"] == "REJECT" for row in mutations),
        }
        evidence = {
            "task_key": _TASK_KEY,
            "contract": "schema-1 artifact manifest/archive semantic consistency",
            "mode": "opt-in strict production integration",
            "valid_cases": valid,
            "mutations": mutations,
            "summary": summary,
            "commands": [
                "python3 benchmarks/theme-siteadapt-1229-1912-19_strict_contract_cases.py",
                "python3 -m pytest -q tests/test_theme_siteadapt_1229_1912_19_strict_contract.py",
            ],
        }

    _OUT_JSON.write_text(
        json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _OUT_MD.write_text(_markdown(evidence), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    expected = {
        "valid_total": 5,
        "valid_passed": 5,
        "mutation_total": 9,
        "legacy_accepted": 9,
        "strict_rejected": 9,
    }
    return 0 if summary == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
