"""Generate and post report JSON for P219-N10."""

import json
import os
import sys
import base64

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

def main():
    # Read metrics
    metrics_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", "P219-N10", "metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    
    # Read report
    report_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", "P219-N10", "REPORT.md")
    with open(report_path, "r", encoding="utf-8") as f:
        report_md = f.read()
    
    # Read figures
    figures_dir = os.path.join(os.path.dirname(__file__), "..", "artifacts", "P219-N10", "figures")
    figures = []
    for fname in os.listdir(figures_dir):
        if fname.endswith(".png"):
            fpath = os.path.join(figures_dir, fname)
            with open(fpath, "rb") as f:
                fig_data = base64.b64encode(f.read()).decode("utf-8")
            figures.append({
                "name": fname,
                "caption": fname.replace(".png", "").replace("_", " ").title(),
                "png_base64": fig_data,
            })
    
    # Create report JSON
    report_json = {
        "title": "P219-N10: Rarefied Flow Criterion Audit with Three-Factor Separation",
        "summary": "Audit of TensorLBM rarefied flow criteria C1 and C5 using S-model reference and three-factor separation. C1 PASS (2.47% deviation after wall position correction), C5 DATA_MISSING (Kn=100 not available).",
        "scenario_key": "rarefied_flow_audit",
        "mission_id": "34753",
        "tags": ["rarefied", "criterion-audit", "three-factor-separation", "C1", "C5"],
        "markdown": report_md,
        "figures": figures,
    }
    
    # Write report JSON
    report_json_path = os.path.join(os.path.dirname(__file__), "..", "tmp", "report.json")
    os.makedirs(os.path.dirname(report_json_path), exist_ok=True)
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report_json, f, indent=2, ensure_ascii=False)
    
    print(f"Report JSON written to {report_json_path}")
    print(f"Size: {os.path.getsize(report_json_path)} bytes")
    
    # Post to API (if token available)
    token = os.environ.get("TOKEN", "")
    if token:
        import requests
        api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
        url = f"{api_base}/tensor/reports"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        with open(report_json_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)
        response = requests.post(url, headers=headers, json=report_data)
        print(f"POST {url}: {response.status_code}")
        if response.status_code == 200:
            print("Report posted successfully.")
        else:
            print(f"Failed: {response.text}")
    else:
        print("TOKEN not set, skipping API post.")

if __name__ == "__main__":
    main()
