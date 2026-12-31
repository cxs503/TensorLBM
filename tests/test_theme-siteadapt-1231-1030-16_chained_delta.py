"""Verification-debt test: chained (multi-round) delta path of the artifact pack tool.

The existing suite (``test_theme_siteadapt_1229_1538_54_artifact_pack.py``) covers the
single-round baseline delta.  The checkpoint-resume use case chains deltas: each round
packs only the files that changed since the *previous* round's manifest.  This module
verifies that chained path end to end and characterizes one real limitation found during
verification:

* ``test_chained_delta_changes_adds_roundtrip_and_savings`` — the supported contract:
  with only changes and additions (no deletions), each delta manifest lists exactly the
  work/ files absent from the rolling baseline or md5-changed, the cumulative unpack
  (round 0 then 1 then 2 into one destination) restores the exact final tree with 100%
  md5 agreement, and each delta archive is strictly smaller than a full re-pack of the
  same round's tree.
* ``test_chained_delta_deletion_limitation_characterized`` — KNOWN LIMITATION (documented,
  not a regression): the delta mechanism tracks only changed/new files, never deletions,
  so a file deleted in an earlier round is resurrected by a later cumulative unpack.
  This test pins the current behavior so a future fix that adds deletion tracking is
  signalled by a deliberate test update.

No solver, no remote, no site information: pure file operations on a synthetic tree.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_chained_tool", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load_tool()


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _blob(seed: int, n: int = 4096) -> bytes:
    """Deterministic, incompressible-ish content so gzip cannot collapse size gaps."""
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


def _expected_delta(work: Path, baseline: dict) -> dict:
    """Files that must appear in the next delta: absent from baseline or md5-changed."""
    out = {}
    for p in sorted(work.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(work).as_posix()
        cur = _md5(p.read_bytes())
        if rel not in baseline or baseline[rel] != cur:
            out[rel] = cur
    return out


def test_chained_delta_changes_adds_roundtrip_and_savings(tmp_path):
    """Supported contract: changes + additions only (no deletions) across 3 rounds."""
    work = tmp_path / "work"
    # Initial tree: 5 files across nested dirs, deterministic incompressible content.
    _write(work / "a" / "keep1.bin", _blob(1))
    _write(work / "a" / "keep2.bin", _blob(2))
    _write(work / "b" / "mut1.bin", _blob(3))
    _write(work / "b" / "mut2.bin", _blob(4))
    _write(work / "c" / "keep3.bin", _blob(5))

    archives = []
    savings = []

    def _full_repack(tag: str) -> int:
        """Full (no-baseline) re-pack of the *current* work/ tree; return its byte size."""
        full = tmp_path / f"full_{tag}.tar.gz"
        ap.pack(str(work), str(full))
        return full.stat().st_size

    # ---- Round 0: full pack of the initial tree. ----
    r0 = ap.pack(str(work), str(tmp_path / "r0.tar.gz"))
    m0 = _manifest_map(r0["manifest"])
    assert set(m0) == set(_tree(work)), "round-0 manifest must list the whole tree"
    archives.append(tmp_path / "r0.tar.gz")
    # Round 0 is itself a full pack: a same-state full re-pack must be byte-identical in
    # size (deterministic archive), confirming the baseline-less path is the reference.
    savings.append({"round": 0, "delta_bytes": (tmp_path / "r0.tar.gz").stat().st_size,
                   "full_bytes": _full_repack("0")})

    # ---- Round 1: change 2, add 1 (no deletion); delta vs round-0 baseline. ----
    _write(work / "b" / "mut1.bin", _blob(31))          # changed
    _write(work / "b" / "mut2.bin", _blob(41))          # changed
    _write(work / "c" / "new1.bin", _blob(6))           # added

    base1 = ap._read_baseline(r0["manifest"])
    r1 = ap.pack(str(work), str(tmp_path / "r1.tar.gz"), baseline=base1)
    m1 = _manifest_map(r1["manifest"])
    exp1 = _expected_delta(work, base1)
    assert m1 == exp1, f"round-1 delta set mismatch: {sorted(m1)} != {sorted(exp1)}"
    # The three untouched files must be omitted from the delta.
    for keep in ("a/keep1.bin", "a/keep2.bin", "c/keep3.bin"):
        assert keep not in m1, f"unchanged {keep} must be omitted from round-1 delta"
    archives.append(tmp_path / "r1.tar.gz")
    savings.append({"round": 1, "delta_bytes": (tmp_path / "r1.tar.gz").stat().st_size,
                   "full_bytes": _full_repack("1")})

    # ---- Round 2: change 1 of the round-1 files, add 1 (no deletion); delta vs round-1.
    _write(work / "c" / "new1.bin", _blob(62))          # changed again
    _write(work / "c" / "new2.bin", _blob(7))           # added

    base2 = ap._read_baseline(r1["manifest"])
    r2 = ap.pack(str(work), str(tmp_path / "r2.tar.gz"), baseline=base2)
    m2 = _manifest_map(r2["manifest"])
    exp2 = _expected_delta(work, base2)
    assert m2 == exp2, f"round-2 delta set mismatch: {sorted(m2)} != {sorted(exp2)}"
    archives.append(tmp_path / "r2.tar.gz")
    savings.append({"round": 2, "delta_bytes": (tmp_path / "r2.tar.gz").stat().st_size,
                   "full_bytes": _full_repack("2")})

    # ---- Cumulative round-trip: unpack r0, r1, r2 into ONE destination. ----
    dest = tmp_path / "dest"
    for arch in archives:
        ap.unpack(str(arch), str(dest))
    restored = _tree(dest)
    final = _tree(work)
    assert restored == final, (
        "cumulative round-trip lost or corrupted files: "
        f"missing={sorted(set(final) - set(restored))} "
        f"extra={sorted(set(restored) - set(final))} "
        f"diff={[k for k in final if k in restored and final[k] != restored[k]]}"
    )
    mismatches = [k for k in final if _md5(restored[k]) != _md5(final[k])]
    assert mismatches == [], f"md5 mismatches after cumulative unpack: {mismatches}"

    # ---- Quantified byte savings: round 0 is a full pack (sizes equal); each DELTA
    # round (1, 2) must be strictly smaller than a full re-pack of the same round's tree.
    assert savings[0]["delta_bytes"] == savings[0]["full_bytes"], (
        f"round 0 full-pack size mismatch: {savings[0]}"
    )
    for s in savings[1:]:
        assert s["delta_bytes"] < s["full_bytes"], (
            f"round {s['round']}: delta archive not smaller than full re-pack: {s}"
        )
        assert s["full_bytes"] - s["delta_bytes"] > 0, f"no byte savings in round {s['round']}"


def test_chained_delta_deletion_limitation_characterized(tmp_path):
    """KNOWN LIMITATION (characterized, not a regression): deletions are not tracked.

    The delta mechanism omits only files whose md5 matches the rolling baseline; it never
    records deletions.  Therefore a file deleted in an earlier round is resurrected when
    the cumulative unpack replays the earlier full/delta archives.  This test pins the
    current behavior so that a future fix adding deletion tracking is signalled by a
    deliberate update here (and in the tool), not by a silent behavior change.
    """
    work = tmp_path / "work"
    _write(work / "x.bin", _blob(10))
    _write(work / "y.bin", _blob(11))

    r0 = ap.pack(str(work), str(tmp_path / "r0.tar.gz"))
    (work / "x.bin").unlink()                            # deleted in round 1
    _write(work / "y.bin", _blob(111))                   # changed in round 1

    base1 = ap._read_baseline(r0["manifest"])
    r1 = ap.pack(str(work), str(tmp_path / "r1.tar.gz"), baseline=base1)
    m1 = _manifest_map(r1["manifest"])
    # The delta correctly omits the deleted file (it is not in work/ any more)...
    assert "x.bin" not in m1, "deleted file must not be re-listed in the delta"
    assert m1 == {"y.bin": _md5(_blob(111))}

    # ...but the cumulative unpack resurrects it from the round-0 archive.
    dest = tmp_path / "dest"
    ap.unpack(str(tmp_path / "r0.tar.gz"), str(dest))
    ap.unpack(str(tmp_path / "r1.tar.gz"), str(dest))
    restored = _tree(dest)
    final = _tree(work)
    # Characterized current behavior: the deleted file is present in the restored tree.
    assert set(restored) == {"x.bin", "y.bin"}, (
        "limitation changed: deleted file no longer resurrected "
        f"(restored={sorted(restored)}); update this characterization test and the tool."
    )
    assert restored["y.bin"] == _blob(111), "changed file must carry its new content"
    # And the restored tree therefore does NOT equal the final work/ tree.
    assert restored != final, "expected the resurrection gap while the limitation stands"
