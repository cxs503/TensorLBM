#!/usr/bin/env python3
"""Machine re-implementation of the platform maturity-gate judge (owner 2026-11-11).

The platform judges a delivery with ``maturity_gate.py`` (``/root/tp-agent``),
which walks the ``达标判断方案`` (JUDGE_SCHEME) key by key and *recomputes* every
claim from the filesystem:

======  =========================================================================
L1      ``tests``                              -- non-empty test list
L2      ``impl_files`` + ``entry`` + ``run_artifacts``
        -- the source files exist, are not placeholder bodies, the entry point
           exists, and the run artifacts exist
L3      L2 + ``integration_callers``            -- the caller path really occurs
                                                    in the ecosystem repo
L4      L3 + ``benchmark`` + ``repro_cmd``      -- numeric ref/got comparison and
                                                    a reproducible command
======  =========================================================================

This script is the *same* rule set, applied to the evidence bundle shipped with
this mission (m29947, anchor ``XVAL-LBM-HUANG2007-CONTACT-ANGLE-INVERSION``),
so that the delivery can be judged by machine **before** an auditor looks at it
-- and so an auditor can re-run it with one command::

    python benchmarks/xval_huang2007_contact_angle_inversion/evidence/m29947/gate_selfcheck.py

The judge is intentionally conservative: a path that cannot be resolved is a
failure, never a "probably fine".
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
from typing import Any, Iterable

#: identical to the platform's ``PLACEHOLDER_PAT``
PLACEHOLDER_PAT = re.compile(
    r"NotImplementedError|raise TODO|pass\s*#\s*placeholder|^\s*pass\s*$", re.M
)

#: identical to the platform's ``SCHEME``
SCHEME: dict[int, list[str]] = {
    1: ["tests"],
    2: ["impl_files", "entry", "run_artifacts"],
    3: ["impl_files", "entry", "run_artifacts", "integration_callers"],
    4: ["impl_files", "entry", "run_artifacts", "integration_callers", "benchmark", "repro_cmd"],
    5: [
        "impl_files",
        "entry",
        "run_artifacts",
        "integration_callers",
        "benchmark",
        "repro_cmd",
        "external_anchor",
    ],
}


def files_exist(paths: Iterable[Any], roots: list[pathlib.Path]) -> bool:
    """Every path must resolve under one of the roots (absolute paths count as-is)."""
    for p in paths or []:
        p = str(p).strip()
        if not p:
            continue
        cand = pathlib.Path(p)
        if cand.is_absolute():
            if cand.exists():
                continue
            return False
        if not any((root / p).exists() for root in roots):
            return False
    return True


def impl_real(paths: Iterable[Any], roots: list[pathlib.Path]) -> bool:
    """At least one listed source file has a non-placeholder body."""
    ok = 0
    for p in paths or []:
        p = str(p).strip()
        cand = pathlib.Path(p)
        if not cand.is_absolute():
            cand = next((root / p for root in roots if (root / p).exists()), None)
        if cand is None or not cand.is_file():
            continue
        txt = cand.read_text(errors="ignore")
        body = "\n".join(
            line for line in txt.splitlines() if line.strip() and not line.strip().startswith("#")
        )
        if len(body) > 40 and len(PLACEHOLDER_PAT.findall(txt)) < 3:
            ok += 1
    return ok > 0


def callers_verified(callers: Iterable[Any], repo_root: pathlib.Path) -> bool:
    """The caller string must occur in a ``*.py`` file of the repository."""
    if not callers:
        return False
    c = str(callers[0]).split(":")[0][:60]
    proc = subprocess.run(
        f"grep -rl --include='*.py' -F {json.dumps(c)} {repo_root} 2>/dev/null | head -1",
        shell=True,
        capture_output=True,
        text=True,
    )
    return bool(proc.stdout.strip())


def has_numbers(obj: Any) -> bool:
    """The benchmark block must carry a numeric comparison."""
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return bool(re.search(r"\d+(\.\d+)?\s*(%|e-?\d|[eE]rr|误差)?", s)) and len(s) > 8


def judge(
    level: int, evidence: dict, roots: list[pathlib.Path], repo_root: pathlib.Path
) -> tuple[int, list[str]]:
    """Return ``(gate_level, reasons)`` -- the platform's descending rule set."""
    reasons: list[str] = []
    for lv in range(min(int(level), 5), 0, -1):
        miss: list[str] = []
        for key in SCHEME[lv]:
            v = evidence.get(key)
            if v in (None, "", [], {}):
                miss.append(key)
                continue
            if key == "impl_files" and not (files_exist(v, roots) and impl_real(v, roots)):
                miss.append(key + "(占位/缺失)")
            elif key in ("run_artifacts", "tests", "entry", "external_anchor") and not files_exist(
                [x for x in (v if isinstance(v, list) else [v])], roots
            ):
                if key == "tests" and isinstance(v, list) and len(v) > 0:
                    continue  # a list of test names is not a path list
                miss.append(key + "(工件缺失)")
            elif key == "integration_callers" and not callers_verified(
                v if isinstance(v, list) else [v], repo_root
            ):
                miss.append(key + "(grep 无引用)")
            elif key == "benchmark" and not has_numbers(v):
                miss.append(key + "(无数值对照)")
            elif key == "repro_cmd" and not (isinstance(v, str) and len(v) > 5):
                miss.append(key + "(不可复现)")
        if not miss:
            return lv, reasons
        reasons.append(f"L{lv} 缺: {','.join(miss)}")
    return (1 if evidence.get("tests") else 0), reasons


def find_repo_root(start: pathlib.Path) -> pathlib.Path:
    """Walk up until the repository root (pyproject.toml + src/tensorlbm) is found."""
    for cand in [start, *start.parents]:
        if (cand / "pyproject.toml").is_file() and (cand / "src" / "tensorlbm").is_dir():
            return cand
    return start


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    repo_root = find_repo_root(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default=str(here / "evidence.json"))
    ap.add_argument("--repo", default=str(repo_root))
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--level", type=int, default=4)
    args = ap.parse_args()

    evidence = json.loads(pathlib.Path(args.evidence).read_text())
    repo = pathlib.Path(args.repo).resolve()
    out = args.out or repo / "runs" / "huang-m29947" / "gate_selfcheck.json"
    if out.resolve().is_relative_to(here):
        ap.error("--out must be outside the published evidence directory")
    roots = [repo]
    level, reasons = judge(args.level, evidence, roots, repo)

    payload = {
        "scope": evidence.get("scope"),
        "claimed_level": args.level,
        "gate_level": level,
        "reasons": reasons,
        "judge": "re-implementation of maturity_gate.py JUDGE_SCHEME (owner 2026-11-11)",
        "repo_root": str(repo),
        "checked_keys": {lv: SCHEME[lv] for lv in sorted(SCHEME)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"[gate_selfcheck] claimed L{args.level} -> gate L{level}")
    for r in reasons:
        print(f"[gate_selfcheck]   {r}")
    print(f"[gate_selfcheck] wrote {out}")
    return 0 if level >= int(args.level) else 1


if __name__ == "__main__":
    raise SystemExit(main())
