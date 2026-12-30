# Same-inode archive tampering guard for artifact unpack

## 1. Case introduction

`tools/theme-siteadapt-1229-1538-54_artifact_pack.py` verifies manifest-listed
members before extracting a job artifact. The preceding path-replacement fix
kept one source file descriptor open, but the source inode remained writable
between the final identity check and extraction. An adversarial writer could
therefore change payload bytes without changing the pathname.

The reproducer uses a real uncompressed tar archive with one
2,097,152-byte deterministic payload. Two injection points are
predeclared: immediately after source verification, and immediately before
destination preparation. Both injections overwrite the source payload in
place; no solver result or filesystem outcome is synthesized.

## 2. Method

The production fix adds `_copy_verified_snapshot` after the existing source
verification pass. It copies the verified source into an unnamed private
temporary file, re-hashes every manifest-listed member in that exact copy,
checks the private file-descriptor identity, and extracts only from the private
copy. The temporary handle is closed on success and on every failure path.

The evidence script executes the real pack/unpack tool. It records the
production exception, extracted SHA-256, byte differences from the original
payload, and destination sentinel state. Six valid tar/tar.gz round trips are
positive controls.

## 3. Calculation results

### Race cases

| case | pre-fix | fixed | fixed unverified bytes | destination preserved |
|---|---|---|---:|---|
| after_verify | ACCEPTED / evil=true | REJECTED / IntegrityError | 0 | true |
| before_destination | ACCEPTED / evil=true | ACCEPTED / none | 0 | false |

Pre-fix summary: **2/2 unsafe accepts**,
**4,194,304 unverified bytes extracted**, and
**0/2 destinations preserved**.

Fixed summary: **1/2 rejected**,
**1/2 safe accept**,
**0 unverified bytes**, and
**6/6 valid round trips passed**.

The safe accept is intentional: tampering after the private copy cannot alter
the already verified snapshot, so extraction returns the original bytes. The
earlier tamper is copied into the private snapshot, fails the second MD5 pass,
and raises `IntegrityError` before destination writes.

### Valid controls

| archive | case | status | files | bytes |
|---|---|---|---:|---:|
| .tar | empty | PASS | 0 | 0 |
| .tar | single | PASS | 1 | 256 |
| .tar | nested_unicode | PASS | 2 | 11 |
| .tar.gz | empty | PASS | 0 | 0 |
| .tar.gz | single | PASS | 1 | 256 |
| .tar.gz | nested_unicode | PASS | 2 | 11 |

### Regression tests

- New same-inode suite: **27 passed**, 0 failed, 0 skipped.
- Existing artifact suites: **114 passed**, 0 failed, 0 skipped.
- Combined run: **141 passed**, **0 failed**,
  **0 skipped**, **1 warning**,
  exit code **0**, wall time **3.66 s**.

Additional tests cover the strict-audit-to-manifest-reload window, copy-time
tampering, unnamed snapshots, legacy mode, and temporary-handle closure.

## 4. Result figure

No spatial field figure is included because this task validates archive
structure, byte identity, and filesystem state rather than a flow field. The
race-case table and byte counts above are the relevant result visualization.

## 5. Notes and limitations

- The fix protects against pathname replacement and same-inode changes around
  verification/copy/extraction; it is not a cryptographic authenticity proof.
- MD5 remains the schema-compatible member digest. The manifest body continues
  to carry SHA-256.
- The private snapshot consumes temporary disk space proportional to archive
  size and adds one copy plus one verification pass.
- The tests use deterministic fault injection, not a long-running stress campaign.
- Legacy mode still trusts a caller-supplied external manifest as its contract;
  strict mode remains the recommended path for untrusted archives.

## 6. Error judgment

There is no experimental or analytical reference value for this filesystem
contract task, so a percentage-error gate and the question “is the error below
3%” are **not applicable**. The exact judgments are:

- pre-fix: 2/2 race cases extracted
  4,194,304 unverified bytes;
- post-fix: 0 unverified bytes across
  2/2 race cases;
- valid controls: 6/6 byte-exact round trips;
- regression: 141/141 tests passed.

The fixed implementation meets the predeclared contract. Completion status:
measured locally; **pending independent review**.

## 7. Reproduction

```bash
python3 tools/theme-siteadapt-1230-0055-49_same_inode_guard.py \
  --label fixed --out docs/theme-siteadapt-1230-0055-49/results.json
python3 tools/theme-siteadapt-1230-0055-49_same_inode_guard.py \
  --check docs/theme-siteadapt-1230-0055-49/results.json
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q \
  tests/test_theme_siteadapt_1230_0055_49_same_inode_guard.py \
  tests/test_theme_siteadapt_1229_2353_26_archive_snapshot.py \
  tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py \
  tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py \
  tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py \
  tests/test_theme_siteadapt_1229_1912_19_strict_contract.py \
  tests/test_theme_siteadapt_1229_2219_59_pack_source_guard.py
```

## 8. Resource usage

Container-only filesystem micro tests. No remote jobs and no performance
claim. The combined pytest wall time was 3.66 s.

## 9. Provenance

- production tool SHA-256: `82a8ce4c2c63f8106db0cf0fbeb48bf0e6ecdb1b4f2b595b076c37c60b90dfe0`
- evidence script SHA-256: `c609a27e1259aac368442accb814fc6bb6fc61a911cba384ead3f136202e11a4`
- pre-fix evidence: `pre_fix.json`
- fixed evidence: `results.json`
- test summary: `pytest.json`
