# Allen–Cahn phase-field verification, m6394

The [published Phasefield R1 report](../../../docs/allen_cahn_phasefield_r1_20261108.md) records the original numerical
results. [PR #907](https://github.com/cxs503/TensorLBM/pull/907) delivered the
report, the two tools, the solver update and its tests.

Run the archived CPU toolchain from the repository root. The verifier imports
the current checkout's `src/tensorlbm`. The H1 comparison separately reads the
historical source from commit `3c0ab6c1d74ec527986c7ef54aeee846106a2728`. If a shallow checkout
does not contain it, fetch that commit before running the verifier.

```bash
git fetch --depth=1 origin 3c0ab6c1d74ec527986c7ef54aeee846106a2728
PYTHONPATH=src python3 development/audit/m6394/allen_cahn_verify_20261108.py
python3 development/audit/m6394/allen_cahn_report_20261108.py
```

The verifier writes `artifacts/allen_cahn_r1_20261108/results.json`. The renderer requires that file and
writes `artifacts/allen_cahn_r1_20261108/fig1_anchors.png` and `/tmp/report.json`. Neither original artifact
under `artifacts/allen_cahn_r1_20261108/` is tracked in the inspected main tree or in the
original PR. The published report records 0.067% thickness error for A1/A2,
7.36% travelling-wave error for A3 against the report's 3% target, and
divergence in the four hydrodynamic runs at steps 4, 5, 5 and 12. The
coupled hydrodynamic path remains withheld in the historical record.

See the [migration ledger](../../../docs/architecture/migrations/m6394-allen-cahn-r1-toolchain-2026-12-13.json) for original checksums.
