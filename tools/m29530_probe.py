#!/usr/bin/env python3
import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"]

def req(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Content-Type", "application/json")
    if token:
        r.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode() or "{}")
        except Exception:
            return e.code, {}

# probe login variants
for path in ["/tensor/auth/login", "/auth/login", "/tensor/login"]:
    st, d = req("POST", path, {"username": "probe", "password": "probe"})
    print(path, st, str(d)[:200])

# probe openapi
st, d = req("GET", "/openapi.json")
print("openapi", st)
if st == 200:
    paths = [p for p in d.get("paths", {}) if "auth" in p or "login" in p or "mission" in p or "report" in p or "benchmark" in p]
    print(json.dumps(paths, indent=1))
