"""Record the execution environment of the RTI3D GPU ladder (no host names, no addresses)."""

import json
import platform
import subprocess
import sys


def sh(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=40)
        return {
            "rc": p.returncode,
            "out": p.stdout.strip()[:700],
            "err": p.stderr.strip()[:400],
        }
    except Exception as e:  # report, never hide
        return {"rc": None, "err": type(e).__name__}


def main():
    import matplotlib
    import numpy
    import scipy
    import torch
    import triton

    env = {
        "repo": "cxs503/TensorLBM",
        "commit": "7b3d8631c5f1814f288dcb0e7987308c9ab0836a",
        "source_tarball_sha256": "a537724afbb52cad28b81d15b53b7c4b53940d8c98ad1f36047c622f73523247",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "triton": triton.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "os": sh("grep PRETTY_NAME /etc/os_release")["out"],
        "kernel": platform.release(),
        "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Socket'"),
        "ram": sh("grep MemTotal /proc/meminfo")["out"],
        "data_volume": sh("df -h /data | tail -1")["out"],
        "gpu": {
            "visible_devices": torch.cuda.device_count(),
            "name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3),
            "cudnn_available": torch.backends.cudnn.is_available(),
            "matmul_tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
        },
        "nvidia_smi": sh(
            "timeout 30 nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv"
        ),
    }
    with open(sys.argv[1], "w") as f:
        json.dump(env, f, indent=2)
    print(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()
