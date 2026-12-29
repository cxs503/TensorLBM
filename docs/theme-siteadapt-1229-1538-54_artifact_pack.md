# Job artifact pack/unpack hygiene (theme SITE_ADAPT T09)

This note documents `tools/theme-siteadapt-1229-1538-54_artifact_pack.py`, a
small generic helper for bringing back only the incremental `work/` outputs of
a remote job, with a verifiable manifest and no stray large files.

## What it does

`pack <work_dir> <out.tar[.gz]>`

- Walks `work_dir`, sorts by POSIX relative path, records `path`, `size` and
  `md5` for each regular file.
- Skips files larger than `--max-bytes` (default 64 MiB) and all symlinks /
  special files; each skip is recorded in the manifest's `skipped` list with a
  reason (`too_large` carries `size` and `limit`, plus `symlink` /
  `special_file`).
- With `--baseline <manifest.json>` (a previous manifest), files whose md5 is
  unchanged are counted in `unchanged` and omitted from the archive — delta
  mode.
- Writes `manifest.json` both next to the archive and inside it. Members are
  written in sorted order with fixed mtime/uid/gid ownership, and gzip headers
  use mtime 0, so identical inputs yield byte-identical archives and
  identical `manifest_sha256` (canonical sha256 over the manifest body).

`unpack <archive> <dest>`

- Reads `manifest.json` (from `--manifest` or from the archive), verifies any
  embedded `manifest_sha256`, and validates every member path with
  `_safe_relpath` (rejects absolute paths, drive prefixes, backslashes and
  `..` components).
- Two-pass verification: pass 1 hashes every listed member against the
  manifest md5; pass 2 extracts only after all members pass, so a tampered or
  truncated archive leaves no partial `dest` tree. Missing members and md5
  mismatches raise `IntegrityError`; path escapes raise `PathTraversalError`;
  malformed manifests raise `ManifestError`.
- Before writing, every destination path is preflighted and any existing
  symlink is rejected, including a symlink used as the destination root. On
  POSIX, extraction uses directory file descriptors with `O_NOFOLLOW`; existing
  regular files are unlinked before an `O_EXCL` create so a pre-existing hard
  link cannot mutate another inode. Platforms without dir-fd/no-follow support
  use link checks plus realpath containment as a portable fallback.

Both subcommands accept `--json` and print a summary dict
(`files`, `bytes`, `skipped`, `unchanged`, `manifest_sha256`, ...). Exit code
is 0 on success and 2 on a hygiene error (message on stderr).

## Example

```bash
python3 tools/theme-siteadapt-1229-1538-54_artifact_pack.py pack work out.tar.gz --json
python3 tools/theme-siteadapt-1229-1538-54_artifact_pack.py unpack out.tar.gz dest --json
# delta: only files changed since a previous manifest
python3 tools/theme-siteadapt-1229-1538-54_artifact_pack.py pack work delta.tar.gz \
    --baseline out.tar.gz.manifest.json --json
```

## Verification

- Unit tests: `tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py`
  (10 tests, container CPU, < 1 s). Covers round-trip md5 roundtrip,
  deterministic manifest hash and archive bytes, large-file skip record,
  baseline delta, symlink skip, tampered content, missing member, path
  traversal, manifest hash tamper, CLI `--json` success and error paths.
- Demo evidence: `docs/theme-siteadapt-1229-1538-54_artifact_pack_evidence.json`
  (3 packed files / 73 bytes, 1 skipped `big.bin`, two runs share the same
  manifest hash, round-trip contents and manifest match, delta pack takes 2
  files with 1 unchanged).
- Destination-link regression tests:
  `tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py`
  (10 tests). They cover final-file, parent-directory, nested-directory,
  destination-root and inward-pointing symlinks, hard-link replacement,
  regular-file overwrite, normal nested round-trip, preflight atomicity and
  the CLI error path. Raw output is recorded in
  `docs/theme-siteadapt-1229-1640-93_artifact_unpack_symlink_pytest.txt`.
- Before/after probe:
  `benchmarks/theme_siteadapt_1229_1640_93_unpack_symlink_probe.py` and
  `docs/theme-siteadapt-1229-1640-93_artifact_unpack_symlink_evidence.json`.
  The baseline commit escapes through both symlink cases; the fixed code
  raises `PathTraversalError` in 2/2 cases with zero outside writes and keeps
  the normal 2-file / 256-byte round-trip equal.

## Scope and limitations

- Regular files only: directory entries, hard-link dedup and compression
  tuning are out of scope.
- The manifest does not record mtime, so a modified file with identical
  content counts as unchanged in delta mode (md5 semantics).
- Intended for job output directories of modest size; the two-pass unpack
  doubles read I/O on verification.
