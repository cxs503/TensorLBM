import json, os, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    url = BASE + path
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:
        return -1, str(e)


token = ""
payloads = [{"username": USER, "password": PASS}, {"user": USER, "pass": PASS}]
for p in ["/tensor/auth/login", "/auth/login", "/login", "/tensor/login"]:
    for pl in payloads:
        st, body = post(p, pl)
        if st == 200:
            try:
                token = json.loads(body).get("token", "")
            except Exception:
                token = ""
            print("login OK at", p, "token_len", len(token))
            break
    if token:
        break
if not token:
    print("LOGIN FAILED on all endpoints; report NOT submitted (auth unavailable)")
    raise SystemExit(0)

with open("/tmp/report_r3.json") as f:
    report = json.load(f)
st, body = post("/tensor/reports", report, token=token)
print("report status:", st)
print("report body:", body[:300])
