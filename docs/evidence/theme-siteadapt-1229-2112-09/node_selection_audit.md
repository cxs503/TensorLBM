# T14 node-selection spelling audit

- Baseline ref: `96b42b4a91aa17816f74a4679eca1ceb405c1629`
- Baseline commit: `96b42b4a91aa17816f74a4679eca1ceb405c1629`
- Current commit: `84078d15e4a15eb1eb567f906e6c6a78055b77d2`
- Baseline tool sha256: `557e424cae9306374ae4370bd93fd411b0e77a27a8a760fb280160692094d592`
- Current tool sha256: `67e91e625dae1c9e93210cc117c289793bf5ab34a991525ff3b7b928e17315cb`
- Baseline launched: 11/11
- Baseline receipts accepted: 11/11
- Current rejected before launch: 11/11
- Current forged receipts rejected: 11/11
- Positive controls passed: 8/8
- Historical metrics passed: 4/4
- Fixed contract: True

## Node-selection variants

| variant | baseline launched | baseline receipt | current launched | current forged receipt |
|---|---:|---:|---:|---:|
| `--node=x` | True | True | False | False |
| `--nodes=x` | True | True | False | False |
| `--nodelist=x` | True | True | False | False |
| `--host=x` | True | True | False | False |
| `--hostname=x` | True | True | False | False |
| `--partition=x` | True | True | False | False |
| `--exclude=x` | True | True | False | False |
| `-Nx` | True | True | False | False |
| `-N=x` | True | True | False | False |
| `--nn=x` | True | True | False | False |
| `--rpn=x` | True | True | False | False |

## Positive controls

| control | launched | receipt passed |
|---|---:|---:|
| `node_count_prefix` | True | True |
| `nodes_per_domain_prefix` | True | True |
| `hostile_prefix` | True | True |
| `partition_size_prefix` | True | True |
| `exclude_ratio_prefix` | True | True |
| `double_dash_ordinary` | True | True |
| `lowercase_short_n` | True | True |
| `underscore_node_count` | True | True |

## Historical metrics

| source | passed | counted rounds |
|---|---:|---:|
| `docs/evidence/hyb_scale_fastbatch/full_metrics.json` | True | 2 |
| `docs/evidence/hyb_scale_fastbatch/medium_metrics.json` | True | 2 |
| `docs/evidence/hyb_scale_fastbatch/over_metrics.json` | True | 1 |
| `docs/evidence/hyb_scale_fastbatch/small_metrics.json` | True | 2 |

A rejection before launch is a pass for the fixed contract.  A crash is never counted as a pass.  The audit uses harmless commands and does not submit or pin work.

Disposition: pending independent review.
