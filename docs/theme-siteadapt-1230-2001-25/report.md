# Bounded meminfo reads for node-class evidence

Status: implementation complete, pending independent verification.

## 1. Case introduction

The node-class tools label a compute batch from `MemTotal` so performance evidence from different memory classes is not pooled. The three strict file-reading entry points previously used unbounded text reads with replacement decoding. A 2 MiB snapshot was therefore accepted in full, and invalid UTF-8 could be silently replaced before parsing. The physical geometry and field parameters are not applicable to this input-contract task.

## 2. Method

A shared reader now opens the file descriptor, rejects regular files larger than 1 MiB from descriptor metadata, reads pseudo-files or growing files in chunks of at most 64 KiB, stops after 1 MiB + 1 bytes, and decodes strict UTF-8. The three strict entry points call this reader; legacy lenient entry points remain opt-in and unchanged. The audit loads the baseline commit `70b824df8` and the current worktree, injects identical files, counts bytes read, and compares labels and failures.

Command:

`python3 tools/theme-siteadapt-1230-2001-25_meminfo_bounded_audit.py --before-commit 70b824df8 --output docs/theme-siteadapt-1230-2001-25/results.json --markdown docs/theme-siteadapt-1230-2001-25/audit.md --check`

Exit code: 0.

## 3. Results

| metric | baseline | current | contract target |
|---|---:|---:|---:|
| 2 MiB valid snapshots accepted | 3/3 | 3/3 rejected | 3/3 rejected |
| bytes read for each 2 MiB regular file | 2097152 | 0 | 0 before rejection |
| invalid UTF-8 snapshots accepted | 3/3 | 3/3 rejected | 3/3 rejected |
| bytes read for each invalid UTF-8 file | n/a | 24 | exact file size |
| valid labels preserved | n/a | True | true |
| missing/directory inputs rejected | True | True | true |

Focused pytest: **unknown passed, unknown failed, unknown skipped**; exit code 0.

Command:

`python3 -m pytest -q tests/test_theme-siteadapt-1230-2001-25_meminfo_bounded.py tests/test_siteadapt_node_class.py tests/test_t05_node_batch_detect.py tests/test_theme_siteadapt_1229_1640_96_node_batch.py tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py tests/test_theme_siteadapt_1229_2204_50_node_class_strict.py tests/test_theme_siteadapt_1229_2316_99_node_class_type.py tests/test_theme_siteadapt_1229_2327_13_legacy_node_strict.py tests/test_theme-siteadapt-1230-1842-66_node_cli_units.py --disable-warnings`

Raw log: `docs/theme-siteadapt-1230-2001-25/pytest.txt`.

## 4. Figures

No field plot is produced because this task audits a text-file boundary, not a physical field. The numeric table and raw JSON are the complete graphical evidence.

## 5. Notes and limits

The 1 MiB cap is a defensive input bound, not an empirical performance threshold. The audit proves deterministic read/reject behavior and label preservation only; it does not validate the memory-class threshold or any SUBOFF drag coefficient. Legacy lenient readers still accept oversized files by design and must not be used for production evidence. Independent review remains pending.

## 6. Error judgment

There is no physical reference value, so a percentage-error criterion and the question “是否 <3%” are not applicable. The relevant contract mismatches are 0/3 for oversized-file rejection, 0/3 for invalid-UTF-8 rejection, and 0/9 for valid-label preservation. Reference qualification: synthetic meminfo documents with exact byte counts; no experimental reference is claimed. Engineering usability is not self-certified.

## Resource record

- Wall time since claim: approximately 154 s.
- Tool calls: approximately 30.
- Remote jobs: 0; remote node-hours: 0.
