# T15 index-bound tracked-artifact ratchet

**Status:** implementation complete, pending independent verification.

## 1. Case and contract

The T15 ratchet is intended to bind the repository content that Git will commit to a frozen heavy-artifact allowlist. The pre-fix implementation listed paths with `git ls-files` but read sizes and SHA-256 values from worktree files. A staged mutation could therefore be hidden by restoring or deleting the worktree copy. This is an infrastructure defect for the SUBOFF production path: an oversized field or snapshot could enter the index and CI context while the local gate reported no findings.

The corrected contract is: audit stage-zero index entries and their blob bytes; ignore worktree-only edits; fail closed on unmerged entries; preserve the existing report schema and frozen policy.

## 2. Method

- Pre-fix implementation: `6c226317097e8d0ca1ab058dbb590ab3474c1b70`.
- Post-fix implementation SHA-256: `88856212a59aa736b9c2c31e474b6d325b8f18d91d748ae3cc5ae1afbef5b553`.
- Four predeclared adversarial probes use real temporary Git repositories: staged heavy drift with restored worktree, staged new heavy file with missing worktree, staged symlink replacement, and staged oversize non-heavy file with restored worktree.
- Four controls verify that worktree-only heavy edits/deletions, a normal staged source file, and a clean index remain accepted.
- Index sizes are read with one `git cat-file --batch-check` batch; allowlisted blob hashes are read with one `git cat-file --batch` batch. No worktree file is opened by the corrected audit.

## 3. Results

| Probe | Pre-fix gate | Post-fix finding |
|---|---:|---|
| `staged_drift_restored_worktree` | ACCEPT (false accept) | `allowlist_drift` |
| `staged_new_heavy_missing_worktree` | ACCEPT (false accept) | `new_heavy_tracked` |
| `staged_symlink_replacement` | ACCEPT (false accept) | `allowlist_drift` |
| `staged_oversize_nonheavy_restored` | ACCEPT (false accept) | `oversize_tracked` |

Pre-fix false accepts: **4/4**. Post-fix expected rejections: **4/4**. Legal controls accepted: **4/4**.

| Control | Post-fix gate |
|---|---:|
| `worktree_only_heavy_edit` | ACCEPT |
| `worktree_only_heavy_delete` | ACCEPT |
| `staged_new_source` | ACCEPT |
| `clean_index` | ACCEPT |

Live repository audit:

| Metric | Value |
|---|---:|
| `tracked_entries` | 24805 |
| `heavy_tracked` | 556 |
| `allowlist_entries` | 556 |
| `new_heavy_tracked` | 0 |
| `allowlist_drift` | 0 |
| `allowlist_stale` | 0 |
| `oversize_tracked` | 0 |
| `total_findings` | 0 |

## 4. Reproduction

```bash
python3 tools/theme-siteadapt-1230-1309-86_index_ratchet_audit.py --output docs/theme-siteadapt-1230-1309-86_index_ratchet_evidence.json
python3 tools/theme-siteadapt-1230-1309-86_index_ratchet_audit.py --check docs/theme-siteadapt-1230-1309-86_index_ratchet_evidence.json
python3 tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py --policy tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json --report docs/theme-siteadapt-1230-1309-86_index_ratchet_live.json
pytest -q tests/test_theme-siteadapt-1230-1309-86_index_ratchet.py tests/test_theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py
```

All commands above exited 0 in the final run. The new regression file contains 13 passing tests; the pre-existing ratchet regression file contains 16 passing tests.

## 5. Limitations and notes

- The evidence is synthetic Git-index semantics evidence, not a physical SUBOFF calculation and not an engineering acceptance result.
- No remote compute was required; wall-clock cost was limited to container-scale synthetic repositories and the read-only live inventory audit.
- The policy format and finding schema are unchanged. Existing allowlisted artifacts remain frozen at 556 entries.
- Independent review is still required; this development record does not mark an engineering capability as validated.

## 6. Error judgment

There is no experimental or analytical physical reference for this infrastructure fix. The relevant reference is the Git index contract: the pre-fix gate accepted 4/4 staged-content bypasses, while the corrected gate rejected 4/4 with the predeclared finding kinds and accepted 4/4 legal controls. The live repository has 0 findings. Whether this improvement satisfies any broader engineering acceptance card remains **not evaluated** and is reserved for independent verification.
