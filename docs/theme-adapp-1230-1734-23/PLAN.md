# T10 residual provenance gate plan

## Decision and alternatives

Decide whether the archived 20/40-step T10 BF16 gradient artifact is safe to pass downstream as provenance-complete evidence. Alternatives: (A) keep the arithmetic-only strict gate, or (B) add a cumulative gate that binds the exact payload and numerical source hashes and fails closed when FD raw losses are absent. The predeclared choice is B for evidence integrity; neither alternative establishes engineering acceptance.

## Hypothesis and metrics

H1: the arithmetic-only strict gate accepts internally consistent but externally unbound mutations. Primary metric: old-gate false-accept count over 8 predeclared semantic mutations. Secondary metric: cumulative-gate rejection count over 12 mutations, legal-control acceptance count, maximum absolute difference between independently recomputed and archived relative-L2 values, and engineering-eligibility flag.

## Baseline and control

Baseline: `theme-adapp-1230-0732-17` strict payload verifier. Canonical control: the archived `theme-adapp-1230-0019-40/results.json` object wrapped with pinned provenance. Legal controls: compact JSON, sorted keys, reordered gradient dictionaries, and reordered provenance maps; all preserve the canonical payload object hash.

## Predeclared thresholds and stopping rule

- Old strict gate must accept 8/8 semantic mutations.
- Cumulative gate must reject 12/12 mutations and accept canonical plus 4/4 legal controls.
- Independent relative-L2 recomputation maximum absolute difference must be <= 1e-12.
- Canonical `engineering_eligible` must be false because the 16 FD perturbed losses are not archived and no independent engineering verification exists.
- Stop after one audit run; do not tune thresholds after observing results.

## Variables and confounders

Controlled: archived payload, source tree, thresholds, parameter order, and rollout identities. Changed: one mutation at a time. Confounders: JSON serialization order is not semantics; source hashes bind code identity but not the original unrecorded software environment; arithmetic consistency is not authenticity.

## Repetitions and environment

One deterministic audit pass over the fixed archived artifact; pytest repeats each mutation and control independently. The audit uses the recorded CPU/float64 environment in `environment.json`. No solver rollout or remote job is run.

## Analysis and interpretation limits

Compare old and cumulative acceptance per mutation, recompute all metrics from raw gradients, and report deviations with reference qualification. The FP64 AD gradient is the numerical reference; final FD gradients are a discrete derivative check whose raw perturbed losses are withheld. No towing-tank C_T comparison, mesh-convergence study, or independent-model engineering verification is performed.
