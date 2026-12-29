# Artifact source snapshot consistency evidence

| case | pack error | old outputs preserved | outside bytes archived | temp leaks |
|---|---|---:|---:|---:|
| mutate_after_collect | none | no | no | 0 |
| mutate_during_copy | none | no | no | 0 |
| symlink_swap_after_collect | none | no | yes | 0 |

Fail-closed cases: 0/3.
Old archive/manifest pairs preserved: 0/3.
The baseline file records the pre-fix behavior; the results file records the fixed behavior.
