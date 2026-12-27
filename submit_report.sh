#!/bin/bash
TOKEN=$(curl -s -X POST http://127.0.0.1:8010/api/v1/auth/login -H "Content-Type: application/json" -d '{"username": "eco_admin", "password": "EcoTest!2026pass"}' | python -c "import sys, json; print(json.load(sys.stdin)['token'])")
curl -s -X POST http://127.0.0.1:8010/api/v1/tensor/reports -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d @/tmp/report.json
