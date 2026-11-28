# Scalar harmonic interval heat records

Recorded thermal analytical/regression experiments on distinct original source commits. This registry groups the repository-owned files by their original test entry; the separate JSONs keep their original commands, references and recorded results. No scientific rerun, current acceptance not evaluated. Historical location under verified/ is not a current validation claim.

## Original recorded rounds

| Historical file | Recorded source commit | Recorded test count |
| --- | --- | ---: |
| [harmonic_interval_heat_continuum.json](evidence/harmonic_interval_heat_continuum.json) | `d7b04734c71002869d1874043df6003aaf138f99` | 29 |
| [harmonic_interval_transfer.json](evidence/harmonic_interval_transfer.json) | `1bd3941b2fc9f463a198c434a2e197a773aff4f0` | 28 |
| [traveling_temperature_interval_heat.json](evidence/traveling_temperature_interval_heat.json) | `b13998fcabb4d0c943f255def313bba23b49038f` | 31 |

Each record preserves its original reference, command and output unchanged. The source paths below are the current canonical package/test navigation, not a claim that these files were rerun on this checkout.

- [src/tensorlbm/scalar_harmonic.py](../../../src/tensorlbm/scalar_harmonic.py)
- [src/tensorlbm/scalar.py](../../../src/tensorlbm/scalar.py)
- [tests/test_scalar_harmonic.py](../../../tests/test_scalar_harmonic.py)

[Migration and original blob fingerprints](../../../docs/architecture/migrations/thermal-evidence-loose-file-retirement-2026-11-29.json).

## Additional recorded rounds

| Historical file | Recorded revision | Recorded test count |
| --- | --- | ---: |
| [d2q5_anisotropic_traveling_wall_flux.json](evidence/d2q5_anisotropic_traveling_wall_flux.json) | `4d46e4608ac7d1beff4604908a008ee86e2475a9` | 30 |
| [d2q5_insulated_low_frequency.json](evidence/d2q5_insulated_low_frequency.json) | `34b057f4a47e47b8fa7d5679a805c395989a090f` | 23 |
| [d2q5_insulated_steady_mean.json](evidence/d2q5_insulated_steady_mean.json) | `a47b507d7bb1bcae7f31cb9744382c7bc08d5bf9` | 19 |
| [d2q5_prescribed_wall_transfer.json](evidence/d2q5_prescribed_wall_transfer.json) | `28406f7efc5623096ba9f0a486822dab1061749f` | 29 |
| [d2q5_rotated_traveling_wall_flux.json](evidence/d2q5_rotated_traveling_wall_flux.json) | `a3eb097b7bac5cb3e04fc3c3be66d5ef70c0122d` | 32 |

Current source/test navigation (not a current replay):

- [tests/test_scalar_slab.py](../../../tests/test_scalar_slab.py)
- [src/tensorlbm/scalar_transport.py](../../../src/tensorlbm/scalar_transport.py)

[Extension migration ledger](../../../docs/architecture/migrations/thermal-root-evidence-extension-2026-11-29.json).
