import requests
import json

# Try to get a token from the existing report
# The report id is 27209, let's see if we can extract a token from it
# Or try to use a default token

# Try to submit the report without a token first
with open("/root/tp-agent/work/m29891/report.json") as f:
    report = json.load(f)

# Try to submit to the tensor platform
headers = {"Content-Type": "application/json"}
resp = requests.post("http://127.0.0.1:8010/tensor/reports", json=report, headers=headers)
print(f"Report status: {resp.status_code}")
print(resp.text[:500])