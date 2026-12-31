# X273 — soft-wall force-observer (1−w) correction (defect fix)

task_key: `theme-siteadapt-1231-1118-40` · theme: SITE_ADAPT · scenario: suboff ·
serves: pending-card (SUBOFF main-anchor C_T vs experiment; wall treatment is a
first-order C_T error source)

## 1 Defect

The merged T11 soft-vs-hard wall example
(`examples/theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py`) recorded the
drag with the **pre-operator** momentum exchange

    F_pre = Σ_cells Σ_k c_{k,i} (f_k − f_opp(k))

measured on the incoming (pre-bounce-back) populations.  For the soft arm the
wall operator is `f_post = w·f + (1−w)·f_opp`, so the momentum **actually
delivered to the wall** is

    F_wall = Σ c_{k,i} (f_k − f_post_k) = (1−w) · F_pre.

At the published weight `w = 0.5` the pre-operator observer therefore
overstates the soft-arm wall impulse by exactly a factor of `1/(1−w) = 2`.
The direction (soft > hard) survives; the magnitude does not.  The X270
adversarial audit (merged on the audit branch as
`docs/suboff_accuracy/X270_wall_force_factor_audit.{md,json}`) quantified this:
the published soft/hard ratio **2.393015** is 2× the corrected **1.196507**.

## 2 Fix (minimal, local)

One line in the example's `step()`: the soft-arm force is multiplied by
`(1 − soft_w)` before being recorded.  The hard arm (`w = 0`) is **bitwise
unchanged** because `(1 − 0) = 1`.  No other code path is touched.

```python
if hard:
    f = bounce_back_cells_3d(f, obstacle)
else:
    # wall impulse = (1-w) * pre-operator exchange
    F = (1.0 - soft_w) * F
    f = _soft_bounce_back(f, obstacle, soft_w, opp)
return F
```

## 3 Corrected results (container micro-scale, CPU; zero hand-copy)

Injected from `docs/theme-siteadapt-1231-1118-40_x273_fixed_result.json`
(re-run at the published configuration: nx=40, ny=28, nz=28, R=4, u_in=0.05,
Re=100, warm=100, steps=200, seed=20261231, D3Q19 BGK).

| arm | pre-fix C_D | corrected C_D | fx_mean (corrected) |
|---|---:|---:|---:|
| hard no-slip (w=0) | 1.0401326741491652 | 1.0401326741491652 (bitwise) | 0.06535346335731447 (bitwise) |
| soft bounce-back (w=0.5) | 2.489052674087204 | 1.244526337043602 | 0.0781958959531039 |

**corrected ratio C_D_soft / C_D_hard = 1.1965072994766095**
(pre-fix ratio 2.393014598953219; overstatement factor exactly 2.0).

Corrected ratio vs the full-scale reference 1.94 (L=60, Re=1000): relative
difference −38.3%.  The micro-scale grid does not resolve the full-scale
physics; the reference comparison is directional only (see the X270 audit for
the stationarity three-piece, which judges both arms **not stationary** at this
scale — the window sits on a decaying transient).

## 4 Verification (all container-runnable)

New regression test
`tests/test_theme_siteadapt_1231_1118_40_x273_wall_force_fix.py` (4 tests, all
pass):

1. **operator identity** — for a random pre-bounce-back state and
   `w ∈ {0, 0.25, 0.5, 0.75}`, the wall impulse `Σ c_k (f − f_post)` equals
   `(1−w)·F_pre` to rel ≤ 1e-12.  Because the identity is linear in `f`, it
   holds per-sample for every time step of the simulation.
2. **hard arm unchanged** — at `w = 0` the wall impulse is bitwise the
   pre-operator exchange.
3. **w=0 soft ≡ hard observer** — bitwise.
4. **full-grid corrected ratio** — re-run at the published configuration gives
   ratio 1.1965072994766095 (rel ≤ 1e-9 vs the X270-audited value), hard
   `fx_mean` bitwise the published 0.06535346335731447, and
   `soft fx_mean == (1−w)·pre-fix soft fx_mean`.

Existing T11 test suite
(`tests/test_theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py`, 5 tests)
still passes unchanged — the fix is backward-compatible (the small-grid
corrected ratio ≈ 1.55 remains > the 1.2 gate; the `w=0` bitwise-identity test
holds because `(1−0)=1`).

## 5 Notes / limits

- The corrected micro-scale ratio (1.1965) is **not** an engineering
  validation of the full-scale 1.94 reference; it is a defect correction to a
  container-scale comparison.  Full-scale reproduction requires the production
  wall-model runner at L=60 (left to the coordination lane).
- Per the maturation protocol, this is an implementation/defect-fix
  deliverable: **pending independent verification** (异模型验证单).  The
  standard was not relaxed to pass.
