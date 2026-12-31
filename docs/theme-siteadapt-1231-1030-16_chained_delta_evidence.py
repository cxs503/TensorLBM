#!/usr/bin/env python3
"""Re-runnable evidence generator for the chained-delta verification (SITE_ADAPT T09).

Runs the 3-round chained-delta scenario (changes + additions, no deletions) against the
in-repo artifact pack tool and writes the quantified per-round byte savings plus the
cumulative round-trip md5 agreement to a JSON file.  Every number is computed here; none
is transcribed by hand.  No solver, no remote, no site information.

Usage::

    python docs/theme-siteadapt-1231-1030-16_chained_delta_evidence.py [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_chained_evidence", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _blob(seed: int, n: int = 4096) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(n))


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _tree(root: Path):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _manifest_map(manifest_path: str) -> dict:
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {e["path"]: e["md5"] for e in m["files"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).with_suffix(".json")))
    args = ap.parse_args(argv)

    tool = _load_tool()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        work = tmp / "work"
        _write(work / "a" / "keep1.bin", _blob(1))
        _write(work / "a" / "keep2.bin", _blob(2))
        _write(work / "b" / "mut1.bin", _blob(3))
        _write(work / "b" / "mut2.bin", _blob(4))
        _write(work / "c" / "keep3.bin", _blob(5))

        archives = []
        savings = []

        def full_repack(tag: str) -> int:
            full = tmp / f"full_{tag}.tar.gz"
            tool.pack(str(work), str(full))
            return full.stat().st_size

        r0 = tool.pack(str(work), str(tmp / "r0.tar.gz"))
        archives.append(tmp / "r0.tar.gz")
        savings.append({"round": 0, "delta_bytes": (tmp / "r0.tar.gz").stat().st_size,
                        "full_bytes": full_repack("0")})

        _write(work / "b" / "mut1.bin", _blob(31))
        _write(work / "b" / "mut2.bin", _blob(41))
        _write(work / "c" / "new1.bin", _blob(6))
        base1 = tool._read_baseline(r0["manifest"])
        r1 = tool.pack(str(work), str(tmp / "r1.tar.gz"), baseline=base1)
        archives.append(tmp / "r1.tar.gz")
        savings.append({"round": 1, "delta_bytes": (tmp / "r1.tar.gz").stat().st_size,
                        "full_bytes": full_repack("1")})

        _write(work / "c" / "new1.bin", _blob(62))
        _write(work / "c" / "new2.bin", _blob(7))
        base2 = tool._read_baseline(r1["manifest"])
        r2 = tool.pack(str(work), str(tmp / "r2.tar.gz"), baseline=base2)
        archives.append(tmp / "r2.tar.gz")
        savings.append({"round": 2, "delta_bytes": (tmp / "r2.tar.gz").stat().st_size,
                        "full_bytes": full_repack("2")})

        dest = tmp / "dest"
        for arch in archives:
            tool.unpack(str(arch), str(dest))
        restored = _tree(dest)
        final = _tree(work)

        for s in savings:
            s["savings_bytes"] = s["full_bytes"] - s["delta_bytes"]
            s["savings_pct"] = round(100.0 * s["savings_bytes"] / s["full_bytes"], 3)

        roundtrip_files = len(final)
        roundtrip_mismatches = [k for k in final if _md5(restored[k]) != _md5(final[k])]
        roundtrip_ok = restored == final and not roundtrip_mismatches

        # Deletion limitation probe (characterized): delete a file, replay, check resurrection.
        work2 = tmp / "work2"
        _write(work2 / "x.bin", _blob(10))
        _write(work2 / "y.bin", _blob(11))
        d0 = tool.pack(str(work2), str(tmp / "d0.tar.gz"))
        (work2 / "x.bin").unlink()
        _write(work2 / "y.bin", _blob(111))
        db1 = tool._read_baseline(d0["manifest"])
        tool.pack(str(work2), str(tmp / "d1.tar.gz"), baseline=db1)
        ddest = tmp / "ddest"
        tool.unpack(str(tmp / "d0.tar.gz"), str(ddest))
        tool.unpack(str(tmp / "d1.tar.gz"), str(ddest))
        drestored = _tree(ddest)
        deletion_resurrected = "x.bin" in drestored

    evidence = {
        "task_key": "theme-siteadapt-1231-1030-16",
        "scenario": "infra-for:suboff",
        "serves": "pending-card",
        "tool": "tools/theme-siteadapt-1229-1538-54_artifact_pack.py",
        "rounds": 3,
        "mutation_model": "changes + additions only (no deletions) for the round-trip arm",
        "savings": savings,
        "cumulative_roundtrip": {
            "final_tree_files": roundtrip_files,
            "md5_mismatches": roundtrip_mismatches,
            "restored_equals_final": roundtrip_ok,
        },
        "deletion_limitation": {
            "deletions_tracked_by_delta": False,
            "deleted_file_resurrected_on_cumulative_unpack": deletion_resurrected,
            "note": ("delta mechanism omits only md5-matching files; it never records "
                     "deletions, so a file deleted in an earlier round is resurrected by a "
                     "later cumulative unpack (characterized in the test suite)"),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
