# Node-class CLI and unit probe

- Schema: `theme-siteadapt-1230-1842-66-node-cli-units-v1`
- Malformed inputs failing cleanly: 12/12
- Tracebacks: 0
- Class-only controls: 2/2
- Unit controls: 2/2

## Malformed inputs

| Case | rc | stdout bytes | stderr lines | traceback | clean fail |
|---|---:|---:|---:|---:|---|
| duplicate | 2 | 0 | 1 | no | yes |
| zero | 2 | 0 | 1 | no | yes |
| negative | 2 | 0 | 1 | no | yes |
| float | 2 | 0 | 1 | no | yes |
| wrong_unit | 2 | 0 | 1 | no | yes |
| extra_token | 2 | 0 | 1 | no | yes |
| leading_whitespace | 2 | 0 | 1 | no | yes |
| missing_value | 2 | 0 | 1 | no | yes |
| missing_key | 2 | 0 | 1 | no | yes |
| non_numeric | 2 | 0 | 1 | no | yes |
| nul_suffix | 2 | 0 | 1 | no | yes |
| empty | 2 | 0 | 1 | no | yes |

## Unit controls

| MemTotal kB | bytes | GiB | GB | max relative error | passed |
|---:|---:|---:|---:|---:|---|
| 525000000 | 537600000000 | 500.679016113281 | 537.600000000000 | 0.0 | yes |
| 592000000 | 606208000000 | 564.575195312500 | 606.208000000000 | 0.0 | yes |
