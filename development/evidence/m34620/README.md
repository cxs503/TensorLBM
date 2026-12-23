# m34620 phase-change delivery quarantine

This directory preserves the three objects merged by PR #3715 without treating
them as maintained source, executable tests, or accepted scientific evidence.
The two Python objects use the non-importable `.py.txt` suffix deliberately.

The delivery cannot enter the formal verification surface in its current form:

- latent-heat conservation assumes a constant transfer rate and constructs both
  sides of the asserted equality from that same value;
- Rayleigh–Taylor “measurement” is generated directly from the theoretical
  growth rate;
- mass conservation assigns the final mass to the initial mass;
- the third figure is explicitly a placeholder sinusoidal vector field;
- the report claims A1–A8 PASS while its figure list is empty and its cited
  cluster job is only queued.

The original Git blobs, byte-level SHA-256 values, merge state, and unresolved
requirements are recorded in
`docs/architecture/migrations/m34620-phase-change-quarantine-2026-12-23.json`.
Restoration to `src/`, `tests/`, or `docs/` requires real independent
solver outputs, current-run artifacts, applicable CI, and a new reviewed
migration batch.
