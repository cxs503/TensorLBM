#!/usr/bin/env python3
"""Post the LBM-2D-CYL-RE20 R2 report to the tensor platform API."""

import json
import sys
import urllib.request

API = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"
REPORT = "/tmp/report_m33295.json"

# 1. Login
req = urllib.request.Request(
    f"{API}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        login = json.loads(resp.read().decode())
except Exception as e:
    print(f"LOGIN FAIL: {e}")
    sys.exit(1)
token = login.get("access_token") or login.get("token")
if not token:
    print(f"LOGIN: no token in response: {list(login.keys())}")
    sys.exit(1)
print(f"LOGIN OK (token {token[:20]}...)")

# 2. Post report
report = json.loads(open(REPORT).read())
# pydantic limits check (KNOWN_TRAPS 2026-12-03)
assert len(report["summary"]) <= 500, f"summary {len(report['summary'])} > 500"
assert len(report["title"]) <= 200, f"title {len(report['title'])} > 200"
assert len(report["markdown"]) <= 2e5, f"markdown {len(report['markdown'])} > 2e5"
assert len(report["tags"]) <= 10, f"tags {len(report['tags'])} > 10"
for f in report["figures"]:
    assert len(f["caption"]) <= 300, f"caption {len(f['caption'])} > 300"

req = urllib.request.Request(
    f"{API}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode()
        print(f"POST OK (status {resp.status}): {body[:200]}")
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"POST HTTP {e.code}: {body[:300]}")
    sys.exit(1)
except Exception as e:
    print(f"POST FAIL: {e}")
    sys.exit(1)
