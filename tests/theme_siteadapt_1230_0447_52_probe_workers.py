from __future__ import annotations

import signal
import time


def report_then_hang(rank, cfg, barrier, q, names, threads, enabled):
    if rank == 0:
        q.put({"rank": rank, "error": "probe-report"})
    time.sleep(60.0)


def hang(rank, cfg, barrier, q, names, threads, enabled):
    time.sleep(60.0)


def ignore_term(rank, cfg, barrier, q, names, threads, enabled):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(60.0)


def escape_descendant(rank, cfg, barrier, q, names, threads, enabled):
    import os
    import pathlib
    import subprocess
    import sys

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
    child = subprocess.Popen([sys.executable, "-c", code])
    path = os.environ.get("PROBE_DESCENDANT_FILE")
    if path:
        pathlib.Path(path).write_text(str(child.pid), encoding="utf-8")
    time.sleep(60.0)
