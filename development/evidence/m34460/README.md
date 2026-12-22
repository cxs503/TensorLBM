# m34460 DiffLBM cavity intake

This directory preserves the report merged by PR #3701 as development evidence.
It is not a current benchmark verdict.

The intake is quarantined because:

- PR #3701 had no pull-request workflow runs before merge, and the resulting
  `main` repository-governance workflow failed;
- the report records `N_steps=20000`, while the submitted executable uses
  `N_STEPS = 50000`;
- the referenced `scan_plot.png` and raw `results.json` are absent, and the
  embedded figure payload is empty;
- the report records an honest failure (roughly 88--90% maximum-point error),
  not scientific acceptance.

The report is preserved byte-identically as `report.unverified.json`. A
scientific rerun with pinned inputs and complete artifacts is required before
promotion into the formal benchmark evidence hierarchy.
