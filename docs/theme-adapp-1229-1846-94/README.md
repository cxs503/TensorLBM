# Differentiable GEMM precision contract

This supplement closes a gap left by the earlier minimal AD guide: the GEMM
fast path now supports BGK, MRT and cumulant collisions, but
`backward_precision` was silently ignored by the MRT and cumulant branches.
An invalid string such as `"magic"` was accepted, and a request for
`"float32"` or `"bfloat16"` backward silently ran the float64 backward.

## Contract after this change

| collision | supported `backward_precision` | behaviour outside the contract |
|---|---|---|
| `bgk` | `float64`, `float32`, `bfloat16` | unknown values raise `ValueError`; mixed modes require float64 populations and the existing backend/hardware checks still apply |
| `mrt` | `float64` | every other value raises `ValueError` instead of being ignored |
| `cumulant` | `float64` | every other value raises `ValueError` instead of being ignored |

`form="packed"` remains a BGK-only option. This change does not add mixed
precision to MRT or cumulant; it makes the unsupported request fail closed.

## Reproduce the audit

Run from the repository root:

```bash
PYTHONPATH=src python examples/theme-adapp-1229-1846-94_precision_contract.py \
  --output docs/theme-adapp-1229-1846-94/results.json \
  --markdown docs/theme-adapp-1229-1846-94/RESULTS.md
```

The command exits zero only when all six invalid non-BGK precision requests
are rejected as contract errors and all four legal precision paths pass the
AD/finite-difference gate. `baseline.json` and `BASELINE.md` retain the
pre-fix observation: the same six invalid requests were accepted and the
audit exited one.

Run the regression tests with:

```bash
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1846_94_precision_contract.py
```

## Method

The audit uses a deterministic periodic D3Q19 equilibrium field of shape
`(6, 6, 6)`, two solver steps, float64 forward populations, `tau=0.85`, and a
fixed unit direction in population space. For each legal collision/precision
pair it compares the autograd directional derivative with a central
difference of the same discrete objective at `h=1e-6`. The predeclared
relative-error gate is `1e-6`.

The invalid probes call the public API with MRT/cumulant and
`float32`/`bfloat16`/`magic`. A valid rejection must be a `ValueError` whose
message names `backward_precision`; an arbitrary crash does not count as a
contract pass.

## Evidence map

- `baseline.json`, `BASELINE.md`: pre-fix silent acceptance, retained as a
  regression witness.
- `results.json`, `RESULTS.md`: post-fix raw observations and generated table.
- `pytest.txt`, `pytest_rc.txt`: new contract suite.
- `related_pytest.txt`, `related_pytest_rc.txt`: existing GEMM, MRT/cumulant,
  mixed-AD and shared-VJP regression suites.
- `combined_pytest.txt`, `combined_pytest_rc.txt`: the new and related suites
  run together.
- `ruff.txt`: new-file lint result and the pre-existing source import-order
  finding, reproduced unchanged on `HEAD`.
- `site_gate.json`: strict site-information scan for every changed file.

## Error judgement and limitations

The legal-path error is measured against a central difference of the same
discrete objective. The aggregate record passes only when every relative
error is at most `1e-6`; therefore every checked gradient is also below the
required `3%` bound. This is a software-contract and discrete-gradient check,
not a continuum accuracy or experimental-validation claim.

The audit runs on the CPU with a small periodic field. It does not measure
throughput, memory, accelerator performance, boundary conditions, soft
solids, distributed execution, or long-rollout stability. BF16 backward is
not executed because the existing backend requires supported accelerator
hardware; the non-BGK BF16 request is nevertheless rejected before any
hardware-dependent path.
