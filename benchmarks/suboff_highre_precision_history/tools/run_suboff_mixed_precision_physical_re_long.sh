#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
exec "$root/benchmarks/suboff_highre_precision_history/tools/run_suboff_mixed_precision_long.sh" REPHYSICAL "$@"
