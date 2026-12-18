import json
import os
import urllib.request

API_BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
pwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

url = f"{API_BASE}/tensor/login"
data = json.dumps({"username": user, "password": pwd}).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        print(f"Token: {res.get('token', 'N/A')}")
except Exception as e:
    print(f"Login failed: {e}")
