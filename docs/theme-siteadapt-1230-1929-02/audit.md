# T14 snapshot filesystem audit

- Current commit: `07b0a7d2a615d1d502ee123aa0d01a16961d8ad1`
- Baseline false passes: 12/12
- Current rejected: 12/12
- Current crashes: 0
- Canonical controls: 6/6
- Provenance pin: `True`
- Audit ok: `True`

## Severity-ranked findings

| severity | mutation | baseline | current | expected code present |
|---|---|---|---|---|
| HIGH | final_symlink | accepted | rejected | True |
| HIGH | final_symlink_pinned | accepted | rejected | True |
| HIGH | hardlink | accepted | rejected | True |
| HIGH | hardlink_pinned | accepted | rejected | True |
| HIGH | parent_symlink | accepted | rejected | True |
| HIGH | parent_symlink_pinned | accepted | rejected | True |
| HIGH | toctou_replace_hardlink | accepted | rejected | True |
| HIGH | toctou_replace_loadavg | accepted | rejected | True |
| HIGH | toctou_replace_parent_directory | accepted | rejected | True |
| HIGH | toctou_replace_symlink | accepted | rejected | True |
| HIGH | toctou_replace_valid | accepted | rejected | True |
| MEDIUM | toctou_append_whitespace | accepted | rejected | True |

## Disposition

The baseline file entry point requires changes. The snapshot gate rejects every predeclared case in this audit; independent review remains pending.
