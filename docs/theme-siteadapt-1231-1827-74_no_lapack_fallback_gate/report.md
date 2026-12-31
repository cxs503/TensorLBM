# Strong no-LAPACK import gate for `tensorlbm.solver3d`

Evidence for the new gate
`tests/test_theme-siteadapt-1231-1827-74_no_lapack_fallback_gate.py` and its arm driver
`tools/theme-siteadapt-1231-1827-74_no_lapack_arm.py`. Every number below is rendered from the JSON files in this
directory by `tools/theme-siteadapt-1231-1827-74_no_lapack_gate_matrix.py --mode report`.

## 1. What the gate covers

| arm | numpy LAPACK | torch.linalg | extra stub | expectation |
| --- | --- | --- | --- | --- |
| A0 | open | open | - | control: import succeeds, contract holds |
| A1 | blocked | open | - | import succeeds, contract holds |
| A2 | open | blocked | - | import succeeds, pure-torch rank path used |
| A3 | blocked | blocked | - | import succeeds, both pure-torch fallbacks used |
| A4 | open | open | rank helper -> 18 | import must fail (rank contract) |
| A5 | blocked | blocked | pure-torch inverse raises | import must fail |

## 2. Arm measurements on the unmutated tree

| arm | import | rank (pivoted) | min pivot ratio | residual right | residual left | blocked entry points | pure-torch fallback calls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | ok | 19 | 5.000e-02 | 3.553e-15 | 3.192e-16 | 0 | 0 |
| A1 | ok | 19 | 5.000e-02 | 3.553e-15 | 3.192e-16 | 1 | 0 |
| A2 | ok | 19 | 5.000e-02 | 8.882e-16 | 4.580e-16 | 2 | 3 |
| A3 | ok | 19 | 5.000e-02 | 2.132e-14 | 9.714e-16 | 3 | 4 |
| A4 | failed: AssertionError | - | - | - | - | 0 | 0 |
| A5 | failed: RuntimeError | - | - | - | - | 3 | 4 |

Fallback call detail (witness counters):

| arm | counters |
| --- | --- |
| A0 | `{"attempts": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}}` |
| A1 | `{"attempts": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "blocked": {"np.linalg.inv": 1}}` |
| A2 | `{"attempts": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "blocked": {"torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "fallback": {"fallback.rank_column_norms": 2, "fallback.rank_svd": 1}}` |
| A3 | `{"attempts": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "blocked": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "fallback": {"fallback.inverse": 1, "fallback.rank_column_norms": 2, "fallback.rank_svd": 1}}` |
| A4 | `{"stub": {"rank_stub->18": 1}}` |
| A5 | `{"attempts": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "blocked": {"np.linalg.inv": 1, "torch.linalg.inv": 1, "torch.linalg.svdvals": 1}, "fallback": {"fallback.inverse": 1, "fallback.rank_column_norms": 2, "fallback.rank_svd": 1}}` |

## 3. Failability matrix (pre-registered mutants)

Mutants are imported from the audit tool, not re-typed:
`tools/theme-siteadapt-1231-1633-33_no_lapack_gate_audit.py`. `strong` is the new gate; `merged` and `preexisting` are the
two gates that already existed in the repository.

| mutant | description | strong | merged | preexisting |
| --- | --- | --- | --- | --- |
| M0 | unmutated control | pass (8p/0f) | pass (5p/0f) | pass (5p/0f) |
| M1 | import chain calls np.linalg.inv directly | caught (3p/5f) | caught (0p/5f) | pass (5p/0f) |
| M2 | import chain calls torch.linalg.inv directly | caught (3p/5f) | pass (5p/0f) | caught (4p/1f) |
| M3 | rank check calls torch.linalg.matrix_rank directly | caught (3p/5f) | pass (5p/0f) | caught (4p/1f) |
| M4 | import-time rank contract weakened to a vacuous bound | caught (7p/1f) | pass (5p/0f) | pass (5p/0f) |
| M5 | linalg_safe gains a module-level torch.linalg call | caught (4p/4f) | pass (5p/0f) | caught (4p/1f) |
| M6 | production MRT inverse silently scaled by (1 + 1e-7) | caught (4p/4f) | caught (4p/1f) | pass (5p/0f) |

Killed by the new gate: M1, M2, M3, M4, M5, M6.
Survivors (control only): M0.

## 4. Session isolation

| session (file order) | result | counts | failing tests |
| --- | --- | --- | --- |
| merged_then_registry | caught | 14p/1f/0e | FAILED tests/test_capability_registry.py::test_import_mode_matches_static_mode |
| registry_then_merged | pass | 15p/0f/0e | - |
| registry_then_strong | pass | 18p/0f/0e | - |
| strong_then_registry | pass | 18p/0f/0e | - |

## 5. Scope and limitations

* The audited gate `tests/test_theme_siteadapt_1231_1430_01_solver3d_no_lapack.py`
  is **not modified** by this work; its own findings stay open for that file.
  What changed is that the repository now contains a gate that does exercise the
  pure-torch fallbacks, pins the rank contract and leaves no session trace.
* Arms A1/A2/A3 assert that the masked entry points are actually attempted. A future
  refactor that removes a candidate backend would need the arm updated; that
  coupling is deliberate, because a mask that intercepts nothing is exactly the
  defect this gate was written to close.
* Only the module-import contract is covered: the 19x19 MRT matrices and the rank
  assertion. Runtime collision behaviour is out of scope.
* All measurements were taken on a CPU-only container; no remote queue job was used.
* No experimental reference is involved: the acceptance quantities are the module's
  own numerical contract (rank 19, two-sided identity residual <= 1e-10).
* Engineering acceptance is **not** claimed here; this is an implementation result
  pending independent verification.
