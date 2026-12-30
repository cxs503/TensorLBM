# Adversarial review: cancellation-aware BF16 long-horizon gate

## Reviewed identity and independence limits

- Reviewed code state: bound by the source SHA-256 values below.
- Evidence: `docs/theme_adapp_1230_0055_50/results.json`, schema `tensorlbm.bf16-cancellation-audit/v1`.
- The evidence binds six source files by SHA-256; the audit tool hash is `7053bc25c6dc4b15fa980bb7d21f109c5e3595111398c868aaafd2e0f261ca58`.
- Independence limitation: the reviewer and implementer are the same execution seat. The audit reimplements rollout aggregation but shares the production differentiable step and the archived BF16 backend primitives. No external reviewer or accelerator execution was available.

## Scope and checks performed

1. Read the archived contract, implementation, tests, and 18-row evidence bundle.
2. Reconstructed the five-backend rollout and reproduced all 18 archived rows with maximum relative difference `0.0`.
3. Ran 24 held-out seeds at four checkpoints (96 cases); all states and gradients were finite.
4. Constructed three real 320-step counterexamples in the archived moving/noisy initial-state family and quadratic-loss form. Raw exact and approximate gradients are stored in the evidence JSON.
5. Recomputed every cancellation metric from raw gradients and ran 12 predeclared evidence mutations through the strict verifier.
6. Ran the existing long-horizon and scale-safe BF16 regression suites.

## Severity-ranked findings

### High if the relative-only gate is generalized — confirmed

The legacy gate `relative_l2 <= 2e-5 + 5e-6 * steps` rejects all three cancellation cases. Their relative errors range from `5.591765861972349e+05` to `3.078373916448283e+07`, while their absolute errors are only `1.3176675564326195e-08` to `1.0564210996926589e-07`. The exact gradient norms are `2.356442649706808e-14` to `3.1777441605995464e-15`, so division by the reference norm is ill-conditioned.

Reproduction:

```bash
PYTHONPATH=src:. python3 tools/theme_adapp_1230_0055_50_cancellation_audit.py --check docs/theme_adapp_1230_0055_50/results.json
```

Remediation: use the delivered joint gate, which requires `absolute_l2 <= 1e-2` and skips the relative test when `reference_l2 <= 1e-8`.

### Medium — empirical envelope is not a theorem

The held-out sweep has `0/96` legacy-envelope violations, with maximum relative L2 `1.1109606534177707e-03` and maximum absolute L2 `4.227660229563624e-03`. This supports the envelope for the tested family only. It does not establish a bound for other boundary conditions, relaxation times, losses, or longer horizons.

Remediation: retain the empirical label and predeclare any extension of the workload before using the envelope as an acceptance criterion.

### Low — runtime provenance is incomplete

The evidence binds source files but not the numerical runtime, library versions, or instruction-set-specific kernel selection. The approximate backward is a portable reference emulation, not an accelerator kernel.

Remediation: record runtime versions and actual backend identity in any future performance or hardware claim.

## Checks not run

- Accelerator and GPU execution: not run.
- Full repository test suite: not run.
- External independent review: not run.
- Boundary conditions other than the periodic D3Q19 chain: not run.

## Overstated claims to avoid

- The 18-row reproduction does not prove universal accuracy.
- Zero held-out violations does not prove a mathematical error bound.
- The cancellation counterexamples falsify use of the relative-only rule as a general gate; they do not contradict the archived report's explicit statement that its envelope is empirical and workload-specific.

## Disposition

**Request changes for any general use of the relative-only gate.** The delivered joint gate is approved with notes for the tested scope, pending independent review.
