#!/bin/bash
# Post mission-32057 report to the tensor API (login + POST).
set -e
TOKEN=$(curl -s -X POST "$TENSOR_API_BASE/auth/login" \
  -H "Content-Type: application/json" \
  -d "{\"username\": \"$TENSOR_AGENT_USER\", \"password\": \"$TENSOR_AGENT_PASS\"}" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
curl -s -X POST "$TENSOR_API_BASE/tensor/reports" \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d @/tmp/report_32057.json | head -c 800
echo
