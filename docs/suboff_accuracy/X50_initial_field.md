# X50 — uniform vs rest initial-field transient audit

Generated UTC: 2026-12-29T16:54:22.469584+00:00

## Scope and method

Four production D3Q19 BGK fast-path micro-runs use identical geometry and flow settings; only the initial field changes. All force metrics are recomputed from the raw `fx` text embedded in the JSON evidence. The 80-step runs are shorter than one flow-through and have zero warm-up, so every case is **未定常** and no `C_T` is reported.

## Results

| L | flow-through | uniform startup L1 | rest startup L1 | rest/uniform | uniform period-2 projection | rest period-2 projection | rest/uniform | uniform first ±5% | rest first ±5% | supported |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 12 | 0.400000 | 0.6130730745 | 0.552463938 | 0.901138805436 | 0.079270252 | 0.060599906 | 0.764472225975 | 69 | 68 | False |
| 20 | 0.240000 | 1.18674919844 | 1.01445596069 | 0.854819166529 | 0.32997476975 | 0.172265994 | 0.522058077745 | 60 | 60 | False |

## Preregistered decision

- Maximum startup-L1 ratio: **0.901138805436** (required <= 0.50).
- Maximum period-2 projection ratio: **0.764472225975** (required <= 0.20).
- Maximum detrended period-2 ratio: **0.603497511342** (secondary check, required <= 0.20).
- Cases supporting the transient-removal claim: **0/2**.
- Independent pure-Python recompute maximum relative difference: **7.39213327355e-16** (required <= 1e-12).

The production claim that `rest` removes the uniform-initialization transient is not supported at the preregistered magnitude in these micro-runs. `rest` lowers the first force and the alternating component, but the reduction is smaller than predicted and does not establish convergence to steady state.

## Limitations

- No remote job, no long-time run, no grid-convergence claim, and no comparison to the experimental drag anchor.
- The common late-window mean is a transient diagnostic reference, not a certified stationary force.
- Results apply to the tested L=12/20, Re=1000, u_in=0.06, eps=0.5 configuration only.
