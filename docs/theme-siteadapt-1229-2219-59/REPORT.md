# Artifact pack source snapshot consistency hardening

## 1. Case and acceptance contract

The artifact packer collected a manifest by hashing files, then reopened the
same paths to build the archive. A source change between those two reads could
therefore produce a successful `pack` result whose archive failed its own
`unpack` integrity check. Replacing a collected file with a symlink could also
copy bytes from outside the source tree.

The acceptance contract was deterministic and byte-exact: three predeclared
fault injections must fail closed, preserve any pre-existing archive/manifest
pair, leave no temporary files, and never archive outside bytes.

## 2. Method

The production packer now:

1. opens every source component through directory descriptors with
   `O_NOFOLLOW`, and uses `O_NONBLOCK` before rejecting non-regular files;
2. hashes each file while collecting and checks the observed size against
   `fstat`;
3. reopens each source safely, streams the exact archived bytes through an
   MD5/size reader, and compares them with the collected manifest entry;
4. checks the source size again after the read;
5. builds archive and manifest under temporary names, backs up existing
   outputs, and rolls the archive back if the second publish fails.

The evidence script injects real filesystem mutations into the production
`pack` call. It does not synthesize archive payloads.

## 3. Results

### Pre-fix baseline

| case | pack error | archive/manifest consistent | old outputs preserved | outside bytes archived | temp leaks |
|---|---|---:|---:|---:|---:|
| mutate_after_collect | none | false | no | no | 0 |
| mutate_during_copy | none | false | no | no | 0 |
| symlink_swap_after_collect | none | false | no | yes | 0 |

Baseline summary: 0/3 fail closed,
0/3 old output pairs preserved,
and 1 outside-byte archive.

### Fixed behavior

| case | pack error | archive/manifest consistent | old outputs preserved | outside bytes archived | temp leaks |
|---|---|---:|---:|---:|---:|
| mutate_after_collect | SourceChangedError | n/a | yes | no | 0 |
| mutate_during_copy | SourceChangedError | n/a | yes | no | 0 |
| symlink_swap_after_collect | PathTraversalError | n/a | yes | no | 0 |

Fixed summary: 3/3 fail closed,
3/3 old output pairs preserved,
and 0 outside-byte archives.

## 4. Reproduction commands

```bash
python3 tools/theme-siteadapt-1229-2219-59_pack_source_guard.py \
  --out docs/theme-siteadapt-1229-2219-59/results.json
python3 tools/theme-siteadapt-1229-2219-59_pack_source_guard.py \
  --check docs/theme-siteadapt-1229-2219-59/results.json
PYTHONPATH=$PWD/src pytest -q \
  tests/test_theme_siteadapt_1229_2219_59_pack_source_guard.py \
  tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py \
  tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py \
  tests/test_theme_siteadapt_1229_1912_19_strict_contract.py \
  tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py
```

All commands exited 0. The pytest run reported **87 passed, 1 warning**.
The new regression file contributes 16 tests; the existing artifact contract,
symlink, and strict-mode suites contribute the remaining 71.

## 5. Error judgment

There is no physical reference value in this filesystem-tool task, so a
percentage error against an experimental baseline is not applicable. The
judgment is instead exact: archived size and MD5 must match the manifest,
outside bytes must never appear, and failed packs must preserve old outputs.
The fixed implementation meets all three predeclared cases exactly.

No field plot is included because the task has no spatial field output; the
relevant evidence is the filesystem state and archive/manifest byte identity.

## 6. Limitations

- The race tests are deterministic fault injection, not a long-running
  concurrent stress campaign.
- The portable fallback is best effort on platforms without directory-descriptor
  and no-follow open support; the strict path is exercised here.
- Publish rollback covers ordinary second-replace failure, not power loss or a
  filesystem that violates rename semantics.
- MD5 is retained for schema compatibility; it is an integrity checksum here,
  not an adversarial cryptographic signature.

## 7. Resource usage

Container-only filesystem micro tests; no remote jobs, no accelerated jobs,
and no performance claim. The final targeted pytest wall time was 1.71 s.

## 8. Provenance

- `tools/theme-siteadapt-1229-1538-54_artifact_pack.py`: `b28ee642299c02697f3cf9bb12d9a690edf66209067c1b986484a0162a4c5f9f`
- `tools/theme-siteadapt-1229-2219-59_pack_source_guard.py`: `1f5ce5c746bc754487eb38f4de301870d925b2472dc053b4e53a48b3533522e8`
- `tests/test_theme_siteadapt_1229_2219_59_pack_source_guard.py`: `4e698f8d538e6aa9fa371184983d8a316fafd4458e5e48f76195d5b8d798d27c`
- `docs/theme-siteadapt-1229-2219-59/baseline.json`: `407ce775acceaa7ea6246d2d79587e5e1dfa82664fd2e7b0ae0910f6c9ec7b35`
- `docs/theme-siteadapt-1229-2219-59/results.json`: `898c1de590d4526c61ee85bca5197e18c60c953665421e58604c6865ae52432b`

Completion status: measured locally; pending independent review.
