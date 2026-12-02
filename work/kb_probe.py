import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
user = os.environ["TENSOR_AGENT_USER"]
pw = os.environ["TENSOR_AGENT_PASS"]

def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as r:
        return json.load(r)

def get(path, tok):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + tok})
    with urllib.request.urlopen(req) as r:
        return json.load(r)

tok = post("/auth/login", {"username": user, "password": pw}).get("access_token", "")
print("TOKEN_LEN", len(tok))
open("/tmp/tok.txt", "w").write(tok)

for path in ["/knowledge_base?domain=TensorLBM", "/knowledge_base?ktype=capability&domain=TensorLBM"]:
    try:
        d = get(path, tok)
        print("PATH", path, "->", json.dumps(d, ensure_ascii=False)[:1500])
    except Exception as e:
        print("PATH", path, "ERR", e)
