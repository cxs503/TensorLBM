# Artifact-pack output containment (SITE_ADAPT T09 residual)

Status: implementation complete, pending independent verification.

## Problem contract

`pack()` must not write its archive or manifest into the source tree. Otherwise a
previous archive/manifest can be packed again, and an output path that names a
source file can replace the original result. The archive and manifest must also
resolve to different paths. These are artifact-hygiene preconditions for
keeping SUBOFF force histories and derived C_T evidence intact and traceable.

## Method

The probe loads the pre-change tool from commit
`b827dec925cc23a922a25af88eb24608c01a4a82` and the current working-tree tool. It creates seven
isolated dangerous layouts, snapshots every source entry with SHA-256, calls
`pack()`, and records acceptance, typed failure, source mutation, source-file
overwrite, and tar readability. Six legitimate external-output controls cover
uncompressed/compressed archives, default/custom manifests, and nested output
directories; each is unpacked and compared with the source tree.

## Results

Baseline summary: 7/7 dangerous layouts were accepted;
6/7 changed the source tree and
2/7 overwrote the original source file.

| Baseline case | accepted | source changed | source overwritten | archive valid |
|---|---:|---:|---:|---:|
| archive_inside | True | True | False | True |
| manifest_inside | True | True | False | True |
| archive_equals_source | True | True | True | True |
| manifest_equals_source | True | True | True | True |
| archive_symlink_parent | True | True | False | True |
| manifest_symlink_parent | True | True | False | True |
| output_alias_collision | True | False | False | False |

Fixed summary: 7/7 dangerous layouts were rejected with
`OutputPathError`; source changes = 0, source overwrites =
0.

| Fixed case | accepted | error type | source changed | source overwritten |
|---|---:|---|---:|---:|
| archive_inside | False | OutputPathError | False | False |
| manifest_inside | False | OutputPathError | False | False |
| archive_equals_source | False | OutputPathError | False | False |
| manifest_equals_source | False | OutputPathError | False | False |
| archive_symlink_parent | False | OutputPathError | False | False |
| manifest_symlink_parent | False | OutputPathError | False | False |
| output_alias_collision | False | OutputPathError | False | False |

Legitimate controls: 6/6 round-tripped and
6/6 left the source tree unchanged.

| Control | files | bytes | round-trip | source unchanged |
|---|---:|---:|---:|---:|
| tar_default | 2 | 37 | True | True |
| gz_default | 2 | 37 | True | True |
| tar_custom | 2 | 37 | True | True |
| gz_custom | 2 | 37 | True | True |
| tar_nested | 2 | 37 | True | True |
| gz_nested_custom | 2 | 37 | True | True |

## Reproduction

```bash
python3 benchmarks/theme-siteadapt-1230-1903-80_output_containment_probe.py \
  --baseline-ref b827dec925cc23a922a25af88eb24608c01a4a82 \
  --output docs/theme-siteadapt-1230-1903-80_output_containment_evidence.json \
  --check
python3 -m pytest -q \
  tests/test_theme_siteadapt_1230_1903_80_output_containment.py \
  tests/test_theme_siteadapt_1229_1538_54_artifact_pack.py \
  tests/test_theme_siteadapt_1229_1640_93_artifact_unpack_symlink.py \
  tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py
```

The focused pytest run reported 59 passed and 1 third-party deprecation warning.
The machine-readable evidence is
`docs/theme-siteadapt-1230-1903-80_output_containment_evidence.json`.

## Error judgement and reference qualification

There is no physical reference value in this filesystem-contract task, so a
physical error percentage and the `<3%` criterion are not applicable. The
reference is the exact pre-change implementation at the commit above. The
observed behavioral delta is 7 accepted dangerous layouts before
versus 7 rejected after, with source overwrites reduced from
2 to 0. This is not an independent
engineering acceptance of SUBOFF accuracy.

## Limitations

- The containment check resolves the paths at call time. It is not a guarantee
  against a concurrent adversary replacing an output parent directory after the
  check; callers should use private output directories.
- No solver was run and no field plot is generated: the deliverable is a
  filesystem integrity contract, so source-tree hashes and tar validity are the
  relevant evidence.
- This work does not replace professional review or sign-off for ship safety.
