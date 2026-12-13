#!/bin/bash
# Submit report for mission 31935

# Login and get token
TOKEN=$(curl -s -X POST http://127.0.0.1:8010/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "eco_admin", "password": "EcoTest!2026pass"}' | \
  python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

echo "Token: ${TOKEN:0:50}..."

# Submit report
curl -s -X POST http://127.0.0.1:8010/api/v1/tensor/reports \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d @/root/tp-agent/work/m31935/docs/report_31935.json
