#!/usr/bin/env python3
"""Independent zero-shared verification of the merged T09 artifact pack/unpack tool.

Target: tools/theme-siteadapt-0101-1025-32_artifact_hygiene.py (merged as m37860,
commit dbbcbf497, self-declared "pending independent verification").

This script is written from the tool's *public CLI contract* only (pack/unpack
subcommands, --work/--manifest/--out/--report/--pack/--dest, exit codes).  It
does not import or reuse any of the target's test code.  It exercises five
independent probes:

  P1 round-trip      pack a work/ with subdirs -> unpack -> every file md5-equal
  P2 incremental     modify 1 + delete 1 -> second pack tars only the changed file,
                     removed is accounted
  P3 skip-large      a file > --max-file-bytes is never packed/hashed, lands in
                     skipped, and its change is still recorded
  P4 path-escape     a hand-built tar with an absolute-path member and a '..'
                     member must be rejected by unpack (ValueError)
  P5 tamper-detect   corrupt one byte of a packed file -> unpack reports mismatch
                     and the CLI exits 3

Each probe prints a JSON line {"probe": ..., "pass": bool, "detail": ...}.
The process exits 0 only if all five pass.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

TOOL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools", "theme-siteadapt-0101-1025-32_artifact_hygiene.py")

RESULTS: list[dict] = []


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def run_tool(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, TOOL] + args,
        capture_output=True, text=True, timeout=120)


def record(probe: str, ok: bool, detail: str) -> None:
    RESULTS.append({"probe": probe, "pass": bool(ok), "detail": detail})
    print(json.dumps({"probe": probe, "pass": bool(ok), "detail": detail},
                     ensure_ascii=False), flush=True)


def build_work(root: str) -> None:
    os.makedirs(os.path.join(root, "a", "b"), exist_ok=True)
    os.makedirs(os.path.join(root, "c"), exist_ok=True)
    with open(os.path.join(root, "a", "f1.txt"), "w") as f:
        f.write("alpha-one\n")
    with open(os.path.join(root, "a", "b", "f2.txt"), "w") as f:
        f.write("beta-two\n" * 50)
    with open(os.path.join(root, "c", "f3.bin"), "wb") as f:
        f.write(os.urandom(2048))


def probe1_roundtrip(base: str) -> None:
    work = os.path.join(base, "p1", "work")
    os.makedirs(work)
    build_work(work)
    man = os.path.join(base, "p1", "manifest.json")
    tar = os.path.join(base, "p1", "pack.tar")
    rep = os.path.join(base, "p1", "report.json")
    dest = os.path.join(base, "p1", "dest")

    r = run_tool(["pack", "--work", work, "--manifest", man,
                  "--out", tar, "--report", rep])
    if r.returncode != 0:
        record("P1_roundtrip", False, f"pack rc={r.returncode} {r.stderr[-200:]}")
        return
    r2 = run_tool(["unpack", "--pack", tar, "--report", rep,
                   "--dest", dest, "--manifest", man + ".dst"])
    if r2.returncode != 0:
        record("P1_roundtrip", False, f"unpack rc={r2.returncode} {r2.stderr[-200:]}")
        return
    # every source file must exist at dest with identical md5
    bad = []
    for dirpath, _, names in os.walk(work):
        for n in names:
            src = os.path.join(dirpath, n)
            rel = os.path.relpath(src, work)
            dst = os.path.join(dest, rel)
            if not os.path.exists(dst) or md5(src) != md5(dst):
                bad.append(rel)
    record("P1_roundtrip", not bad and r2.returncode == 0,
           f"files_checked={sum(len(n) for _,_,n in os.walk(work))} bad={bad}")


def probe2_incremental(base: str) -> None:
    work = os.path.join(base, "p2", "work")
    os.makedirs(os.path.join(work, "a"), exist_ok=True)
    with open(os.path.join(work, "a", "keep.txt"), "w") as f:
        f.write("keep\n")
    with open(os.path.join(work, "a", "mod.txt"), "w") as f:
        f.write("v1\n")
    with open(os.path.join(work, "a", "del.txt"), "w") as f:
        f.write("delete-me\n")
    man = os.path.join(base, "p2", "manifest.json")
    tar1 = os.path.join(base, "p2", "pack1.tar")
    rep1 = os.path.join(base, "p2", "report1.json")
    r = run_tool(["pack", "--work", work, "--manifest", man,
                  "--out", tar1, "--report", rep1])
    if r.returncode != 0:
        record("P2_incremental", False, f"pack1 rc={r.returncode}")
        return
    # mutate: change mod.txt, delete del.txt
    with open(os.path.join(work, "a", "mod.txt"), "w") as f:
        f.write("v2-changed\n")
    os.remove(os.path.join(work, "a", "del.txt"))
    tar2 = os.path.join(base, "p2", "pack2.tar")
    rep2 = os.path.join(base, "p2", "report2.json")
    r2 = run_tool(["pack", "--work", work, "--manifest", man,
                   "--out", tar2, "--report", rep2])
    if r2.returncode != 0:
        record("P2_incremental", False, f"pack2 rc={r2.returncode}")
        return
    rep = json.load(open(rep2))
    tar_names = tarfile.open(tar2).getnames()
    ok = (tar_names == ["a/mod.txt"]
          and rep.get("removed") == ["a/del.txt"]
          and rep.get("unchanged_count") == 1)
    record("P2_incremental", ok,
           f"tar2={tar_names} removed={rep.get('removed')} unchanged={rep.get('unchanged_count')}")


def probe3_skip_large(base: str) -> None:
    work = os.path.join(base, "p3", "work")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "small.txt"), "w") as f:
        f.write("small\n")
    big = os.path.join(work, "big.bin")
    with open(big, "wb") as f:
        f.write(os.urandom(4096))
    man = os.path.join(base, "p3", "manifest.json")
    tar = os.path.join(base, "p3", "pack.tar")
    rep = os.path.join(base, "p3", "report.json")
    r = run_tool(["pack", "--work", work, "--manifest", man,
                  "--out", tar, "--report", rep, "--max-file-bytes", "1024"])
    if r.returncode != 0:
        record("P3_skip_large", False, f"pack rc={r.returncode}")
        return
    repj = json.load(open(rep))
    tar_names = tarfile.open(tar).getnames()
    ok = (tar_names == ["small.txt"]
          and repj.get("skipped_large") == ["big.bin"]
          and "big.bin" not in tar_names)
    # now change the big file: it must be recorded as skipped_changed
    with open(big, "ab") as f:
        f.write(b"X")
    tar2 = os.path.join(base, "p3", "pack2.tar")
    rep2 = os.path.join(base, "p3", "report2.json")
    r2 = run_tool(["pack", "--work", work, "--manifest", man,
                   "--out", tar2, "--report", rep2, "--max-file-bytes", "1024"])
    repj2 = json.load(open(rep2))
    ok = ok and r2.returncode == 0 and repj2.get("skipped_changed") == ["big.bin"]
    record("P3_skip_large", ok,
           f"tar={tar_names} skipped={repj.get('skipped_large')} "
           f"skipped_changed={repj2.get('skipped_changed')}")


def probe4_path_escape(base: str) -> None:
    # hand-build a malicious tar: one absolute-path member, one '..' member
    mal = os.path.join(base, "p4", "malicious.tar")
    os.makedirs(os.path.dirname(mal), exist_ok=True)
    with tarfile.open(mal, "w") as t:
        import io
        data = b"evil\n"
        ti = tarfile.TarInfo("/etc/pwned")
        ti.size = len(data)
        t.addfile(ti, io.BytesIO(data))
        ti2 = tarfile.TarInfo("a/../../pwned2")
        ti2.size = len(data)
        t.addfile(ti2, io.BytesIO(data))
    rep = os.path.join(base, "p4", "report.json")
    with open(rep, "w") as f:
        json.dump({"packed_md5": {}, "packed_size": {}, "removed": []}, f)
    dest = os.path.join(base, "p4", "dest")
    man = os.path.join(base, "p4", "manifest.json")
    r = run_tool(["unpack", "--pack", mal, "--report", rep,
                  "--dest", dest, "--manifest", man])
    rejected = (r.returncode != 0) and ("unsafe path" in (r.stderr + r.stdout))
    escaped = os.path.exists("/etc/pwned") or os.path.exists(
        os.path.join(base, "p4", "pwned2"))
    record("P4_path_escape", rejected and not escaped,
           f"rc={r.returncode} rejected={rejected} escaped={escaped} "
           f"err={(r.stderr + r.stdout)[-160:]}")


def probe5_tamper(base: str) -> None:
    work = os.path.join(base, "p5", "work")
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "data.txt"), "w") as f:
        f.write("original-payload\n")
    man = os.path.join(base, "p5", "manifest.json")
    tar = os.path.join(base, "p5", "pack.tar")
    rep = os.path.join(base, "p5", "report.json")
    r = run_tool(["pack", "--work", work, "--manifest", man,
                  "--out", tar, "--report", rep])
    if r.returncode != 0:
        record("P5_tamper", False, f"pack rc={r.returncode}")
        return
    # corrupt one byte inside the tar member
    with open(tar, "r+b") as f:
        content = f.read()
        idx = content.find(b"original-payload")
        if idx < 0:
            record("P5_tamper", False, "payload not found in tar")
            return
        f.seek(idx)
        f.write(b"ORIGINAL-PAYLOAD"[:1])  # flip first byte
    dest = os.path.join(base, "p5", "dest")
    r2 = run_tool(["unpack", "--pack", tar, "--report", rep,
                   "--dest", dest, "--manifest", man + ".dst"])
    out = json.loads(r2.stdout) if r2.stdout.strip() else {}
    ok = (r2.returncode == 3) and (out.get("mismatch") == ["data.txt"]) \
        and (out.get("ok") is False)
    record("P5_tamper", ok,
           f"rc={r2.returncode} mismatch={out.get('mismatch')} ok={out.get('ok')}")


def main() -> int:
    base = tempfile.mkdtemp(prefix="x343_verify_")
    try:
        probe1_roundtrip(base)
        probe2_incremental(base)
        probe3_skip_large(base)
        probe4_path_escape(base)
        probe5_tamper(base)
    finally:
        pass  # keep base for post-mortem; print path
    print("BASE_DIR=" + base, flush=True)
    allpass = all(r["pass"] for r in RESULTS)
    print(json.dumps({"all_pass": allpass,
                      "n_pass": sum(r["pass"] for r in RESULTS),
                      "n_total": len(RESULTS)}, ensure_ascii=False), flush=True)
    return 0 if allpass else 1


if __name__ == "__main__":
    raise SystemExit(main())
