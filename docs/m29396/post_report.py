#!/usr/bin/env python3
"""POST the m29396 audit report to the tensor API (token from /tmp/login2.json)."""
import json, urllib.request, os

tok = json.load(open("/tmp/login2.json"))["access_token"]
payload = open("/root/tp-agent/work/m29396/docs/m29396/report_payload.json", "rb").read()
req = urllib.request.Request(
    os.environ["TENSOR_API_BASE"] + "/tensor/reports",
    data=payload,
    headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=90) as r:
        body = r.read().decode()
        print("HTTP", r.status)
        d = json.loads(body)
        print("resp id:", d.get("id"), "| mission_id:", d.get("mission_id"), "| title:", str(d.get("title"))[:70])
except urllib.error.HTTPError as e:
    print("HTTPError", e.code, e.read().decode()[:500])
