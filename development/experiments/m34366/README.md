# m34366 IBM-sphere intake

This directory preserves byte-for-byte the source module and test introduced
by PR #3696.  The submitted module contained a runtime undefined name
(`Re_t`) and entered `main` before its exact-head CI completed.  It is therefore
development intake, not a maintained `src/tensorlbm` capability or current
scientific verification.

No algorithm, assertion, threshold, or reference value was edited.  Promotion
requires a separately reviewed functional fix and a real current replay; this
quarantine is only a repository-gate recovery.
