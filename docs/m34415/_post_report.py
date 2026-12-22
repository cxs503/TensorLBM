import json, os, pathlib, urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010")
user = os.environ.get("TENSOR_AGENT_USER", "")
pw = os.environ.get("TENSOR_AGENT_PASS", "")
payload = json.loads(pathlib.Path("/tmp/report.json").read_text())

def post(path, body, tok=None):
    h = {"Content-Type": "application/json"}
    if tok:
        h["Authorization"] = "Bearer " + tok
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=h)
    return urllib.request.urlopen(req)

try:
    r = post("/agent/login", {"username": user, "password": pw})
    data = json.loads(r.read())
    tok = data.get("token") or data.get("access_token") or (data.get("data") or {}).get("token")
    print("login ok, keys:", list(data.keys()))
except Exception as e:
    print("login failed:", e)
    raise SystemExit(1)

try:
    r = post("/tensor/reports", payload, tok)
    print("report POST status:", r.status, r.read()[:300])
except Exception as e:
    print("report POST failed:", e)
    raise SystemExit(1)
