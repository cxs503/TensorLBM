# Artifact unpack archive-snapshot consistency hardening

## 1. Case introduction

The artifact unpacker previously verified an archive, then reopened the same
pathname for extraction. A concurrent task could replace the path after the
verification pass, causing bytes that were never checked against the manifest
to be written. This task addresses that verify/extract TOCTOU gap in the T09
artifact-hygiene tool. The unit of analysis is a filesystem archive and its
destination tree; no physical field or geometry is involved.

The predeclared acceptance contract was four real path-replacement cases:
legacy mode, strict mode, strict mode with a symlink replacement, and strict
mode with a coordinated archive/external-manifest replacement. Every case had
to fail closed without changing a pre-existing destination sentinel. Six
ordinary tar/tar.gz round trips had to remain byte-exact.

## 2. Method

The production unpacker now:

1. opens one read-only archive file descriptor and retains its `fstat` identity;
2. lets the independent strict auditor consume the same seekable file object;
3. reads the embedded manifest from that snapshot in strict mode, so a later
   external-manifest replacement cannot alter the verification target;
4. performs the existing MD5 verification pass against the open snapshot;
5. rechecks pathname identity (device, inode, size, mtime, ctime) before any
   destination write; and
6. extracts from the same open snapshot rather than reopening the pathname.

The evidence script injects real `os.replace` operations into the production
call. It does not synthesize a successful result: the pre-fix run recorded the
unsafe extraction, and the fixed run recorded the production exception and
destination state.

## 3. Calculation results

### Race cases

| case | pre-fix | fixed | destination preserved |
|---|---|---|---:|
| legacy_swap_after_verify | UNSAFE_ACCEPT / evil=true | REJECTED / ArchiveChangedError | true |
| strict_swap_after_verify | UNSAFE_ACCEPT / evil=true | REJECTED / ArchiveChangedError | true |
| strict_symlink_swap_after_verify | UNSAFE_ACCEPT / evil=true | REJECTED / ArchiveChangedError | true |
| strict_coordinated_swap_after_audit | UNSAFE_ACCEPT / evil=true | REJECTED / ArchiveChangedError | true |

Pre-fix summary: **4/4 unsafe accepts**,
**4/4 unverified extractions**, and
**0/4 destinations preserved**.

Fixed summary: **4/4 rejected**,
**0/4 unverified extractions**, and
**4/4 destinations preserved**.

### Valid round trips

| archive | case | status | files | bytes |
|---|---|---|---:|---:|
| .tar | empty | PASS | 0 | 0 |
| .tar | single | PASS | 1 | 256 |
| .tar | nested_unicode | PASS | 2 | 11 |
| .tar.gz | empty | PASS | 0 | 0 |
| .tar.gz | single | PASS | 1 | 256 |
| .tar.gz | nested_unicode | PASS | 2 | 11 |

All **6/6** valid round trips passed with byte-identical trees.

### Regression tests

- New suite: **27 passed**, 0 failed, 0 skipped.
- Existing artifact suites: **87 passed**, 0 failed, 0 skipped.
- Total: **114 passed**, 0 failed, 0 skipped.

## 4. Result figure

No figure is included because this task validates archive structure and
filesystem state rather than a spatial field. The relevant evidence is the
race-case table, destination sentinel state, and byte-exact round-trip counts.

## 5. Notes and limitations

- The fix prevents pathname replacement from changing the object that is
  verified and extracted. It is not a cryptographic authenticity guarantee.
- An adversary able to modify the same inode after the final identity check can
  still race extraction; deploying archives from mutually untrusted writers
  requires a private immutable copy or signature verification in addition to
  this tool.
- The identity check includes ctime as a best-effort in-place-change signal, but
  filesystem timestamp granularity is not treated as a security boundary.
- Legacy default mode intentionally retains its historical permissive semantic
  contract; callers handling untrusted archives should use `strict=True`.
- The race tests are deterministic fault injection, not a long-running stress
  campaign.
- MD5 is retained for schema compatibility; the manifest body carries SHA-256.

## 6. Error judgment

There is no experimental or analytical reference value for this filesystem
contract task, so a percentage-error criterion and the question “is the error
below 3%” are **not applicable**. The exact judgment is instead:

- pre-fix: 4/4 path-replacement cases extracted unverified bytes;
- post-fix: 4/4 path-replacement cases raised `ArchiveChangedError` before
  destination writes;
- valid controls: 6/6 byte-exact round trips;
- regression: 114/114 tests passed.

The fixed implementation meets the predeclared contract exactly. Completion
status: measured locally; **pending independent review**.

## 7. Reproduction

```bash
python3 tools/theme-siteadapt-1229-2353-26_archive_snapshot_guard.py \
  --label fixed --out docs/theme-siteadapt-1229-2353-26/results.json
python3 tools/theme-siteadapt-1229-2353-26_archive_snapshot_guard.py \
  --check docs/theme-siteadapt-1229-2353-26/results.json
PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_2353_26_archive_snapshot.py
PYTHONPATH=$PWD/src python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py \
  tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py \
  tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py \
  tests/test_theme_siteadapt_1229_1912_19_strict_contract.py \
  tests/test_theme_siteadapt_1229_2219_59_pack_source_guard.py
```

All commands exited 0. The one-check command returned `status=PASS` with an
empty error list.

## 8. Resource usage

Container-only filesystem micro tests. No remote jobs, no accelerated jobs,
and no performance claim. The measured pytest wall time was
2.17 s.

## 9. Provenance

- `tools/theme-siteadapt-1229-1538-54_artifact_pack.py`: `c0970ce262f909408fa36da04f4f2e8bd86c3512c733d3cd0791be0052653548`
- `tools/theme-siteadapt-1229-1835-83_artifact_contract_audit.py`: `98ee4f07e3a9c5900925c2085e816de396b35ac2153bbee2142186b73787ea5d`
- `tools/theme-siteadapt-1229-2353-26_archive_snapshot_guard.py`: `15d3ad08bab50e4603c8f449a10a0ceff84fd9d74d32834e3114c4e99590e12a`
- `tests/test_theme_siteadapt_1229_2353_26_archive_snapshot.py`: `1f69b750443464f13f0129b807f04784de809341099711847b66f6b36abbedcf`
- `docs/theme-siteadapt-1229-2353-26/baseline.json`: `77dacfe00906f32523a5ebfc24aa4094ce50aad02ba03407f1f4d13c614b6d84`
- `docs/theme-siteadapt-1229-2353-26/results.json`: `c4d1472ade9cd0e0168c44fd848bfff8eb4616db161210db8eb1327d3efa06ff`
- `docs/theme-siteadapt-1229-2353-26/independent_check.json`: `346eb0672ec0d09c6d641d8d89b59ffadad906881936d09919f52934f53d7e30`
- `docs/theme-siteadapt-1229-2353-26/pytest.json`: `78657e50c699cf9a78013476dd13d4ab1c9c0a0d9be4d9d08859eb22f26722dd`
