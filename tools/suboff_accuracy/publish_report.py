#!/usr/bin/env python3
"""Publish X190 progress report."""
import json
import requests
import os
import sys

# Login
user = os.environ.get('TENSOR_AGENT_USER', 'eco_admin')
passw = os.environ.get('TENSOR_AGENT_PASS', 'EcoTest!2026')
api_base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')

print(f'Logging in as {user}...')
resp = requests.post(f'{api_base}/login', json={'user': user, 'pass': passw})
print(f'Login response: {resp.status_code}')
if resp.status_code != 200:
    print(f'Error: {resp.text}')
    sys.exit(1)

token = resp.json().get('token', '')
print(f'Token obtained: {token[:20]}...')

# Load report
with open('/tmp/report.json') as f:
    report = json.load(f)

# Publish report
headers = {
    'Authorization': f'Bearer {token}',
    'Content-Type': 'application/json',
}
resp = requests.post(f'{api_base}/reports', json=report, headers=headers)
print(f'Report publish response: {resp.status_code}')
if resp.status_code == 200:
    print(f'Report published successfully: {resp.json()}')
else:
    print(f'Error: {resp.text}')
    sys.exit(1)
