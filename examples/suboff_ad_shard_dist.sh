#!/usr/bin/env bash
# Per-rank scheduler wrapper.  The launcher starts one copy per rank and exports
# the four standard PyTorch distributed variables; all site-specific mapping
# stays outside the repository.
set -euo pipefail
for name in RANK WORLD_SIZE MASTER_ADDR MASTER_PORT; do
    if [ -z "${!name:-}" ]; then
        echo "missing required environment variable ${name}" >&2
        exit 2
    fi
done
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "${script_dir}/suboff_ad_shard_dist.py" "$@"
