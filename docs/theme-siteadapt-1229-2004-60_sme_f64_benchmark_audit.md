# SME FP64 benchmark evidence audit

## Contract and method

The audit treats raw `samples_s` and worker records as the source of truth. It independently recomputes medians, extrema, GFLOPS, minimum memory traffic, worker means, slab partitions, call accounting, and off/on speedup. A report passes only when every derived field agrees and every predeclared mutation is rejected without a crash.

## Results

| source | status | micro rows | app arms | mutations rejected | key result |
|---|---|---:|---:|---:|---|
| docs/evidence/gemm_sme/microbenchmark.json | PASS | 72 | 0 | 32/32 | max relative error 3.904e-15 |
| docs/evidence/gemm_sme/application.json | PASS | 0 | 2 | 25/25 | off/on speedup 0.691832x |

Source identities:

- `docs/evidence/gemm_sme/microbenchmark.json`: `af7e2eeb2cdeff6dc6caec1f850cd429d7e1e9efba3cc0f4c042014d0a80c50f`
- `docs/evidence/gemm_sme/application.json`: `6da6921ec59cf531125d7ec66c4a7cb45b0aa474048fa0922107a6d3cdfbe031`

## Fresh portable smoke

Rows: 12; available: 9; unavailable: 3; max relative error: 2.303e-17.

## Mutation and error judgment

- Mutations rejected: 57/57.
- False accepts: 0; crashes: 0; harness errors: 0.
- Maximum GEMM relative error: 3.904e-15; limit: 1.0e-12; `<3%`: yes.
- Historical application off/on speedup: 0.691832x; required: at least 1.5x; target met: no.
- Physical force/drag accuracy: not applicable; this benchmark measures a periodic fast-step, not production drag.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py \
  --input docs/evidence/gemm_sme/microbenchmark.json \
  --input docs/evidence/gemm_sme/application.json --fresh-smoke \
  --out docs/evidence/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.json \
  --md-out docs/theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.md
PYTHONPATH=src python3 -m pytest \
  tests/test_theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit.py -q
```

## Limitations and disposition

The audit validates archived evidence and a portable container micro smoke. It does not reproduce remote SME hardware performance and does not establish physical SUBOFF accuracy. The historical application arm remains a performance failure against its declared target even though its evidence is internally consistent. Disposition: the validator is suitable for fail-closed benchmark evidence checks; independent review is still required.
