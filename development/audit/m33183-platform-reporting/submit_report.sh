#!/bin/bash
# Submit report to TensorPlatform
set -e

# Login and get token
TOKEN=$(curl -s -X POST http://127.0.0.1:8010/api/v1/login -H "Content-Type: application/json" -d '{"user": "eco_admin", "pass": "eco_admin"}' | python3 -c "import sys, json; print(json.load(sys.stdin)['token'])")

# Submit report
curl -s -X POST http://127.0.0.1:8010/api/v1/tensor/reports -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d @/root/tp-agent/work/m33183/docs/m33183/report.json

echo "Report submitted successfully"
