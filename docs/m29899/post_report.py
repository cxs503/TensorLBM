"""Login + POST the m29899 report (env-based credentials, no secrets in argv)."""
import json
import os
import urllib.error
import urllib.request

base = os.environ["TENSOR_API_BASE"]
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    token = json.loads(r.read())["access_token"]

body = open("/tmp/report_m29899.json", "rb").read()
print("payload bytes:", len(body))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=body,
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + token},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        out = r.read().decode()
        print("HTTP", r.status)
        print(out[:500])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:500])
