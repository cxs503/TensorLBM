#!/usr/bin/env bash
# Historical publishing entry for mission m31935.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
payload="$repo_root/docs/report_31935.json"
base_url=${TENSOR_REPORT_BASE_URL:-http://127.0.0.1:8010}

if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: TENSOR_REPORT_TOKEN=... bash development/audit/m31935/tools/submit_report.sh'
    printf '%s\n' 'TENSOR_REPORT_BASE_URL defaults to http://127.0.0.1:8010.'
    exit 0
fi
if (( $# != 0 )); then
    printf '%s\n' 'Unexpected arguments. Use --help for usage.' >&2
    exit 2
fi
if [[ ! ${TENSOR_REPORT_TOKEN:-} =~ ^[A-Za-z0-9._~+/-]+=*$ ]]; then
    printf '%s\n' 'Set TENSOR_REPORT_TOKEN to a valid bearer token before publishing.' >&2
    exit 2
fi

printf 'Authorization: Bearer %s\n' "$TENSOR_REPORT_TOKEN" |
    curl --silent --show-error --fail-with-body --header @- \
        --header 'Content-Type: application/json' \
        --data-binary "@$payload" "${base_url%/}/api/v1/tensor/reports"
