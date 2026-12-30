# Source-provenance adversarial audit

- mutations: 12
- mutation accepts: 0
- mutation rejects: 12
- legal-control accepts: 4/4

| mutation | accepts | failures | git mode | symlink components | first failure |
|---|---:|---:|---:|---|---|
| source_symlink_escape | False | 2 | 120000 | ['src/tensorlbm/suboff_ad.py'] | source_files.src/tensorlbm/suboff_ad.py: current source path traverses symbolic link src/tensorlbm/suboff_ad.py |
| source_symlink_internal | False | 2 | 120000 | ['src/tensorlbm/suboff_ad.py'] | source_files.src/tensorlbm/suboff_ad.py: current source path traverses symbolic link src/tensorlbm/suboff_ad.py |
| source_symlink_chain | False | 2 | 120000 | ['src/tensorlbm/suboff_ad.py'] | source_files.src/tensorlbm/suboff_ad.py: current source path traverses symbolic link src/tensorlbm/suboff_ad.py |
| regular_commit_worktree_symlink_escape | False | 1 | 100644 | ['src/tensorlbm/suboff_ad.py'] | source_files.src/tensorlbm/suboff_ad.py: current source path traverses symbolic link src/tensorlbm/suboff_ad.py |
| regular_commit_worktree_symlink_internal | False | 1 | 100644 | ['src/tensorlbm/suboff_ad.py'] | source_files.src/tensorlbm/suboff_ad.py: current source path traverses symbolic link src/tensorlbm/suboff_ad.py |
| source_commit_unbound | False | 4 | 100644 | [] | source_files.src/tensorlbm/suboff_ad.py: commit/blob unavailable for 0000000000000000000000000000000000000000 |
| source_hash_mismatch | False | 2 | 100644 | [] | source_files.src/tensorlbm/suboff_ad.py: hash differs from current source |
| source_missing_worktree | False | 1 | 100644 | [] | source_files.src/tensorlbm/suboff_ad.py: current file is missing |
| archive_symlink_escape | False | 1 | 100644 | [] | archive.path: resolved target escapes the repository root |
| archive_duplicate_keys | False | 1 | 100644 | [] | archive JSON: invalid or ambiguous (duplicate JSON key: ad_grads) |
| archive_numeric_string | False | 1 | 100644 | [] | archive.ad_grads.r_over_l: expected a finite float without coercion |
| archive_path_traversal | False | 2 | 100644 | [] | archive.path: expected a repository-relative path |

| legal control | accepts | failures |
|---|---:|---:|
| canonical_regular | True | 0 |
| executable_source | True | 0 |
| archive_internal_symlink | True | 0 |
| source_hardlink_internal | True | 0 |

The five source-symlink mutations are the predeclared vulnerability class. The remaining mutations are rejection controls for adjacent provenance failures.

This audit protects evidence provenance only. It does not rerun the solver, detect coherent fabrication of every raw value, or establish engineering accuracy.
