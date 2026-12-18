#!/usr/bin/env python3
import os
import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Try different login paths
for path in ["/tensor/login", "/tensor/auth/login", "/login", "/auth/login"]:
    try:
        resp = requests.post(f"{api_base}{path}", json={"username": user, "password": passwd})
        print(f"Path: {path}, Status: {resp.status_code}, Body: {resp.text[:200]}")
    except Exception as e:
        print(f"Path: {path}, Error: {e}")
