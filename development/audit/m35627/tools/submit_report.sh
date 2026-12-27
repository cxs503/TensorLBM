#!/usr/bin/env bash
# Historical publishing entry for mission m35627.
set -euo pipefail

base_url=${TENSOR_REPORT_BASE_URL:-http://127.0.0.1:8010}

if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: TENSOR_REPORT_TOKEN=... bash development/audit/m35627/tools/submit_report.sh REPORT.json'
    printf '%s\n' 'TENSOR_REPORT_BASE_URL defaults to http://127.0.0.1:8010.'
    exit 0
fi
if (( $# != 1 )) || [[ ! -f $1 || ! -r $1 ]]; then
    printf '%s\n' 'Provide one readable report file. Use --help for usage.' >&2
    exit 2
fi
if [[ ! ${TENSOR_REPORT_TOKEN:-} =~ ^[A-Za-z0-9._~+/-]+=*$ ]]; then
    printf '%s\n' 'Set TENSOR_REPORT_TOKEN to a valid bearer token before publishing.' >&2
    exit 2
fi

printf 'Authorization: Bearer %s\n' "$TENSOR_REPORT_TOKEN" |
    curl --silent --show-error --fail-with-body --header @- \
        --header 'Content-Type: application/json' \
        --data-binary "@$1" "${base_url%/}/api/v1/tensor/reports"
