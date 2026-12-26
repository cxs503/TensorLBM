#!/bin/bash
set -u
R=/data/adnum_cuda/repos/TensorLBM
W=/data/adnum_cuda/work/rti3d
V=/data/adnum_cuda/venv/bin/python
B=benchmarks/pending/rti3d_yin2026
cd $R
export PYTHONPATH=src
echo "== G0 start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "== commit"; git rev-parse HEAD; git status --porcelain | head -5; echo "(status end)"
echo "== env"
$V -c "import sys, torch; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version()); print('device', torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); free,total=torch.cuda.mem_get_info(); print('mem free/total GiB', round(free/2**30,2), round(total/2**30,2))"
nvidia-smi 2>&1 | head -12; echo "nvidia-smi rc=${PIPESTATUS[0]}"
echo "== pytest"
timeout 1500 $V -m pytest -q -p no:cacheprovider tests/test_rti3d_dsm.py tests/test_rti3d_cac.py 2>&1 | tail -15
echo "pytest rc=${PIPESTATUS[0]}"
echo "== preflight fp64"
timeout 3000 $V $B/gpu_preflight.py --device cuda:0 --dtype fp64 --out $W/g0-fp64 2>&1 | tail -20
echo "preflight rc=${PIPESTATUS[0]}"
$V - <<'PY'
import json
r = json.load(open("/data/adnum_cuda/work/rti3d/g0-fp64/preflight.json"))
print("preflight_pass", r["preflight_pass"], "scientific_verified", r["scientific_verified"])
for k, v in r["runs"].items():
    res = v["result"] or {}
    print(k, "issues=", v["issues"], "steps=", res.get("actual_steps"), "max_ma=", res.get("max_ma"), "health=", res.get("health_pass"))
PY
echo "== G0 end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo G0_DONE
