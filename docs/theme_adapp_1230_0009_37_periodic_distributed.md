# Periodic z-sharded AD probe

**Headline: DONE — 2-rank periodic D3Q19 AD matches the unsharded reference to 2.022e-16; 10 tests pass.**

## 1. Case introduction

This probe addresses the pure-periodic counterpart of the existing SUBOFF z-slab AD path.  The
physical case is a three-dimensional D3Q19 periodic lattice with shape `[6, 5, 7]`, `3`
BGK steps, FP64 state, `tau = 0.9`, and a deterministic nonuniform initial population.  Two CPU
processes own contiguous z slabs.  The observable is a weighted scalar loss of the final population;
the differentiated quantities are the full initial population and `tau`.

The registered title used the wording “二维周期边界”; the acceptance row and the actual implementation
are three-dimensional D3Q19.  The registration row is immutable, so this note records the correction
without rewriting it.

## 2. Experimental plan (predeclared)

- **Decision:** can a fully periodic z decomposition support exact forward AD and gradients, or does
  the rank seam require a wrap-around halo?
- **Alternatives:** (A) independent local `torch.roll` on each slab; (B) an autograd-aware periodic
  halo that exchanges first/last planes, including the last-to-first wrap.
- **Hypothesis:** alternative B matches the unsharded reference at `<=1e-12` for the final field,
  initial-field gradient, `tau` gradient and loss; alternative A differs by at least `1e-3`.
- **Metrics:** max relative field error, max relative initial-field-gradient error, relative
  `tau`-gradient error, relative loss error, cross-rank loss spread, and centred-difference relative
  error in one field direction and in `tau`.
- **Baseline/control:** unsharded `collide_gemm` + periodic `stream_`; the naive local-roll path is the
  negative control.
- **Thresholds and stopping rule:** the thresholds in the table below were registered before execution.
  Any failed gate exits nonzero; no tolerance was relaxed after seeing results.
- **Variables/confounders:** rank count, shape, step count, dtype, seed, backend and thread count are
  fixed.  No timing or performance claim is made, so scheduler and shared-runner effects do not enter
  the decision.
- **Repetition rationale:** this is deterministic numerical correctness, not a statistical benchmark.
  The full probe is executed once for the committed evidence and once more through the pytest fixture.
- **Environment:** PyTorch `2.7.1`, `gloo` available, FP64, one thread per rank.
- **Analysis:** direct tensor comparison plus centred differences with `h = 1e-05`.
- **Safety/resource limits:** two local processes on a `[6, 5, 7]` grid for `3` steps; no
  remote job and no accelerator.
- **Interpretation limits:** the result establishes small-grid numerical feasibility only.  It does not
  establish multi-node scaling, large-grid memory behaviour, long-rollout stability or speedup.

## 3. Method

1. Build deterministic nonuniform FP64 populations, loss weights and a finite-difference direction.
2. Run the unsharded reference and retain AD gradients with respect to the initial field and `tau`.
3. Run the same collision on each z slab.  `PeriodicHaloPad` gathers the first and last plane from
   every rank, inserts the lower neighbour's last plane and the upper neighbour's first plane, runs
   the existing periodic streaming on the padded slab, and crops the owned planes.
4. Backpropagate through the halo.  Its adjoint gathers ghost-plane gradients and adds them to the
   owning edge planes; this is the step that a plain distributed tensor operation does not provide.
5. Sum the scalar loss over ranks with an autograd-aware all-reduce and compare all gradients to the
   unsharded reference.
6. Run the naive local-roll negative control and centred differences in `tau` and one field direction.

The implementation is `src/tensorlbm/theme_adapp_1230_0009_37_periodic_distributed.py`; the regression
suite is `tests/test_theme_adapp_1230_0009_37_periodic_distributed.py`.

## 4. Computation results

All values below are injected from `docs/evidence/theme_adapp_1230_0009_37/periodic_ad_probe.json`.

| quantity | measured | gate | result |
|---|---:|---:|---|
| distributed final field | 2.073207e-17 | 1e-12 | PASS |
| distributed initial-field gradient | 2.021789e-16 | 1e-12 | PASS |
| distributed tau gradient | 4.840591e-14 | 1e-12 | PASS |
| distributed loss | 2.189284e-16 | 1e-12 | PASS |
| cross-rank loss spread | 0.000000e+00 | 1e-12 | PASS |
| AD vs FD, field direction | 1.170875e-08 | 1e-6 | PASS |
| AD vs FD, tau | 7.694707e-10 | 1e-6 | PASS |
| naive local-roll negative control | 4.091778e-03 | >=1e-3 | PASS |

Raw AD/FD values:

| quantity | AD | centred difference |
|---|---:|---:|
| field direction | -0.10127404872709922 | -0.10127404991289167 |
| tau | -0.087155623230034784 | -0.087155623162971083 |

The committed pytest log reports `10 passed, 0 failed, 0 skipped`; see
`docs/evidence/theme_adapp_1230_0009_37/pytest.txt`.

## 5. Result figure

The progress report embeds a matplotlib figure with a density-slice comparison and a per-cell
relative-error curve against the `1e-12` gate.  The PNG is generated from the same probe inputs and is
not committed because repository evidence is restricted to JSON, text and Markdown.  The numerical
source of truth remains the committed JSON and the one-command reproducer.

## 6. Notes, limitations and adversarial review

- **Confirmed gap (high impact):** independent local rolls are not a valid periodic decomposition;
  the negative control differs by `4.091778e-03`, above the predeclared `1e-3`
  detection floor.
- **No blocking defect found in the new path within scope:** forward, both gradients, loss and halo
  call counts pass their gates; invalid rank/world-size contracts are covered by tests.
- **Medium limitation:** only two ranks, a `[6, 5, 7]` grid and `3` steps were run.
  Multi-node behaviour, larger rank counts and long rollouts are `not_run`, not passed.
- **Low limitation:** the launcher uses spawned processes and therefore requires an importable module
  entry point; the documented CLI satisfies that requirement.
- **Checks not run:** multi-node gloo, non-CPU backends, large-grid memory measurement, performance
  scaling, checkpointing and nonperiodic boundary closures.
- **Overstated claims:** none.  This is a correctness probe, not a speed or production-scale claim.
- **Independence limitation:** the executor performed the implementation and the checks; no separate
  reviewer or cross-model reproduction was available.  Disposition: **pending independent review**.

## 7. Error judgement

Every accuracy claim against the unsharded reference is far below 3%:

| key quantity | baseline | deviation | < 3%? |
|---|---|---:|---|
| final field | unsharded periodic rollout | 2.073207e-17 | yes |
| initial-field gradient | unsharded AD | 2.021789e-16 | yes |
| tau gradient | unsharded AD | 4.840591e-14 | yes |
| loss | unsharded rollout | 2.189284e-16 | yes |
| field-direction derivative | centred difference | 1.170875e-08 | yes |
| tau derivative | centred difference | 7.694707e-10 | yes |

**Explicit answer: yes, all accuracy claims are `<3%`.**  The naive local-roll value is a negative
control judged against the predeclared `1e-3` detection threshold, not against the 3% accuracy
standard.

## 8. Reproduction

```bash
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m tensorlbm.theme_adapp_1230_0009_37_periodic_distributed --check \
  --output docs/evidence/theme_adapp_1230_0009_37/periodic_ad_probe.json \
  --work-dir /tmp/periodic-ad-probe-work
PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m pytest -q tests/test_theme_adapp_1230_0009_37_periodic_distributed.py
```

Code/test HEAD at evidence generation: `85d64002aeea9623aacbc57d26d32fe10cda858e`.  File hashes and site-gate results are recorded in
`docs/evidence/theme_adapp_1230_0009_37/checks.json`.
