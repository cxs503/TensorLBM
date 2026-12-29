# Git staging hygiene for heavy generated artifacts

## Goal and scope

This change extends the repository's Git-side ignore policy for regenerable
large arrays, archives, solver checkpoints, and field-state directories. It
complements the existing Docker build-context audit; it does not change
numerical kernels, solver APIs, or cross-repository contracts.

The policy is intentionally extension- and directory-based because Git ignore
rules cannot filter by file size. Already tracked files remain tracked. Source
snapshots under a generic `snapshot/` directory remain eligible for commit;
only regenerable solver-state directories are ignored.

## Method

The audit tool `tools/theme-siteadapt-1229-2301-90_gitignore_audit.py` uses Git
itself as the ignore-pattern oracle:

1. Build 24 synthetic heavy-file paths from 12 extensions at two nested bases.
2. Build 14 synthetic state paths from seven snapshot/restart directories.
3. Build 12 synthetic source, documentation, and evidence paths that must stay
   trackable.
4. Run `git check-ignore --no-index --stdin -z` so tracked paths are evaluated
   by the rules rather than by index membership.
5. Record the tracked-file count, a SHA-256 of Git's NUL-delimited inventory,
   and a sample of already tracked heavy files.

The tests also remove one extension rule, remove one snapshot-directory rule,
and add an overbroad `*.py` rule in temporary repositories. Each mutation must
make the audit fail. A separate test adds a heavy file before installing its
ignore rule and verifies that the file stays tracked while the rule still
matches it.

## Results

| Check | Result |
|---|---:|
| Heavy extensions covered | 12 |
| Heavy synthetic paths ignored | 24/24 |
| Snapshot/restart directories covered | 7 |
| Snapshot synthetic paths ignored | 14/14 |
| Safe source/evidence paths ignored | 0/12 |
| Tracked files before rule change | 23286 |
| Tracked files after rule change, before commit | 23286 |
| Tracked inventory SHA-256 before and after rule change | `27f74353a4d2f2be4fdb73a224a6666d25f1aedefbb5986e0cd6ea7a6bc9e5de` |
| Tracked files in the final commit | 23290 |
| Final tracked inventory SHA-256 | `d06a8924363f098be54660e13bb4176a730ef4f10dd4ef50be166c343a072c64` |
| Pre-existing paths deleted or renamed | 0 |
| New regression tests | 6 passed |
| New plus existing Docker-context tests | 52 passed |

The machine-readable result is
`docs/theme-siteadapt-1229-2301-90_evidence.json`.

## Reproduction

From the repository root:

```sh
python3 tools/theme-siteadapt-1229-2301-90_gitignore_audit.py \
  --root . --output docs/theme-siteadapt-1229-2301-90_evidence.json
PYTHONPATH=src python3 -m pytest -q \
  tests/test_theme_siteadapt_1229_2301_90_gitignore_audit.py \
  tests/test_theme_siteadapt_1229_2127_14_docker_context_audit.py
git diff --check
```

Expected audit counts are `24/24` heavy paths, `14/14` snapshot paths, and
`0/12` safe paths ignored. The combined test run reported `52 passed` with one
third-party pytest deprecation warning.

## Limitations

- The audit proves ignore-policy coverage, not that every large file in the
  repository is ignored; already tracked files are deliberately untouched.
- Extension-based rules can also match small files with the same suffix. Such
  files can be force-added only when they are intentional evidence.
- No remote computation or performance claim is involved.
- Independent review is pending.
