#!/usr/bin/env python3
"""Push files to GitHub through the Git Data API, without needing local history.

Usage:  GH_TOKEN=... python3 tools/gh_push.py <repo_root> "<commit msg>" <file...>

Environment:
  GH_REPO    owner/name   (default cxs503/tensorlbm)
  GH_BRANCH  branch       (default main)

The local checkout in this workspace has a single unrelated commit, so pushing
goes straight through blobs -> tree(base_tree) -> commit -> PATCH ref and the
remote history is the only history.
"""
import base64
import json
import os
import sys
import urllib.error
import urllib.request

REPO = os.environ.get("GH_REPO", "cxs503/tensorlbm")
BRANCH = os.environ.get("GH_BRANCH", "main")
TOKEN = os.environ["GH_TOKEN"]
API = "https://api.github.com"


def call(method, path, payload=None):
    url = path if path.startswith("http") else API + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer " + TOKEN)
    req.add_header("Accept", "application/vnd.github+json")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {url} -> {e.code}\n{e.read().decode()}")


def main():
    root, msg, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    if not files:
        raise SystemExit("no files given")

    head = call("GET", f"/repos/{REPO}/git/ref/heads/{BRANCH}")["object"]["sha"]
    base_tree = call("GET", f"/repos/{REPO}/git/commits/{head}")["tree"]["sha"]
    print("head", head)

    entries = []
    for f in files:
        path = os.path.relpath(os.path.abspath(f), os.path.abspath(root)).replace(os.sep, "/")
        content = open(f, "rb").read()
        blob = call("POST", f"/repos/{REPO}/git/blobs", {
            "content": base64.b64encode(content).decode(), "encoding": "base64"})
        print("blob", path, blob["sha"][:8], len(content))
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})

    tree = call("POST", f"/repos/{REPO}/git/trees",
                {"base_tree": base_tree, "tree": entries})
    new = call("POST", f"/repos/{REPO}/git/commits",
               {"message": msg, "tree": tree["sha"], "parents": [head]})
    call("PATCH", f"/repos/{REPO}/git/refs/heads/{BRANCH}", {"sha": new["sha"]})
    print("COMMIT", new["sha"])
    print(f"URL https://github.com/{REPO}/commit/{new['sha']}")


if __name__ == "__main__":
    main()
