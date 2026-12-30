#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python tests/test_repository_layout.py -v
python tests/test_repository_report_migration.py -v
python tests/test_m33497_cavity_papers_root_retirement.py -v
python tests/test_allen_cahn_csf_xval_placement.py -v
python tests/test_iso8_wall_normal_xval_placement.py -v
python tests/test_adjoint_ootc_bundle_placement.py -v
python tests/test_in99_n03_plot_generator_placement.py -v
python tests/test_p254w1_n04_turbulence_runner_placement.py -v
python tests/test_m33627_root_solver_recovery.py -v
python tests/test_m33635_papers_root_m33589_backup_recovery.py -v
python tests/test_m33636_concurrent_root_recovery.py -v
python tools/check_repository_layout.py
python tests/test_source_authority.py -v
python tests/test_canonical_source_consumers.py -v
python tools/check_source_authority.py
python tests/test_benchmark_manuals.py -v
python tools/check_benchmark_manuals.py
python tests/test_benchmark_registry.py -v
python tools/benchmark_registry.py
python benchmarks/status_ledger.py --check --check-artifacts
python3 tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py \
  --policy tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json
python3 tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py \
  --policy tools/theme-siteadapt-1230-1632-81_snapshot_policy.json
