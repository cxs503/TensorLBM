# m34305 KBC3 campaign intake

This directory preserves the exact runner, two source modules, and submitted
test introduced by PR #3695.  They are retained byte-for-byte for review, but
they are not maintained commands, package modules, or repository tests:

- it imports through the legacy `src.tensorlbm` namespace;
- it writes to a generic working-directory `results/` path;
- the source loader resolves the DNS table beneath `src/data/`, while the PR
  placed it at the repository-root `data/` path;
- its DNS comparison depends on that unresolved path and on the
  unverified reference table preserved under `development/evidence/m34305/`;
- no current campaign output accompanied the merge.

The bundle is development work, not a formal Benchmark or current scientific
acceptance.  Moving it out of `src/` and `tests/` avoids treating an
unexecutable evidence chain as maintained functionality.  A later functional
batch may promote corrected modules and a command only after reference
provenance, canonical imports, output ownership, and real replay evidence are
independently checked.
