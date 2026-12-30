# Node-class CLI and unit probe

- Schema: `theme-siteadapt-1230-1842-66-node-cli-units-v1`
- Malformed inputs failing cleanly: 0/12
- Tracebacks: 12
- Class-only controls: 0/2
- Unit controls: 0/2

## Malformed inputs

| Case | rc | stdout bytes | stderr lines | traceback | clean fail |
|---|---:|---:|---:|---:|---|
| duplicate | 1 | 0 | 16 | yes | no |
| zero | 1 | 0 | 16 | yes | no |
| negative | 1 | 0 | 16 | yes | no |
| float | 1 | 0 | 16 | yes | no |
| wrong_unit | 1 | 0 | 16 | yes | no |
| extra_token | 1 | 0 | 16 | yes | no |
| leading_whitespace | 1 | 0 | 16 | yes | no |
| missing_value | 1 | 0 | 16 | yes | no |
| missing_key | 1 | 0 | 16 | yes | no |
| non_numeric | 1 | 0 | 16 | yes | no |
| nul_suffix | 1 | 0 | 16 | yes | no |
| empty | 1 | 0 | 16 | yes | no |

## Unit controls

| MemTotal kB | bytes | GiB | GB | max relative error | passed |
|---:|---:|---:|---:|---:|---|
| 525000000 | 537600000000 | 500.679016113281 | 537.600000000000 | n/a | no |
| 592000000 | 606208000000 | 564.575195312500 | 606.208000000000 | n/a | no |
