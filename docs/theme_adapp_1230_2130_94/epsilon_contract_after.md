# theme-adapp-1230-2130-94 — public SUBOFF AD epsilon contract

## Invalid-input observations

| entrypoint | total | accepted | ValueError | other error |
|---|---:|---:|---:|---:|
| geometry | 16 | 0 | 16 | 0 |
| function | 16 | 0 | 16 | 0 |

## Tensor epsilon gradients

| entrypoint | AD | central difference | relative error | tolerance | passed |
|---|---:|---:|---:|---:|---|
| geometry | -7.9746258845777165 | -7.974625883644392 | 1.170368e-10 | 1.0e-06 | true |
| function | -7.9746258845777165 | -7.974625883644392 | 1.170368e-10 | 1.0e-06 | true |

## Valid-control baseline comparison

- bitwise equal: 10/10
- SHA-256 equal: 10/10
- passed: `true`

## Contract

- passed: `true`
