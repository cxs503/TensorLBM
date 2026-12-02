import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
tok = open("/tmp/tok.txt").read().strip()

def get(path):
    req = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + tok})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except Exception as e:
        return None, str(e)

for path in ["/knowledge", "/kb", "/knowledge_base", "/tensor/knowledge_base",
             "/knowledge_base/TensorLBM", "/kb/capability?domain=TensorLBM",
             "/negative_knowledge_ledger", "/tensor/negative_knowledge_ledger",
             "/openapi.json"]:
    st, d = get(path)
    s = json.dumps(d, ensure_ascii=False) if st else d
    print(path, "->", st, str(s)[:300])
