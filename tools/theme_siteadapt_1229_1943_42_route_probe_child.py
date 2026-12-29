#!/usr/bin/env python3
"""Child-side execution probe for the production common-GEMM route audit.

The production fast path starts its workers with the ``spawn`` method, so a
fresh interpreter runs per rank and the driver itself never imports torch.  This
wrapper is launched instead of ``python -m tensorlbm.suboff_fast_cpu`` and is
re-imported by every spawned worker as the main module, which is what lets it
observe the *executed* kernel without touching production code:

* a post-import hook wraps ``tensorlbm.kernels.small_k_gemm.small_k_mm_out`` and
  counts, per collision product shape, how often the dispatcher asked for the
  kernel and how often the kernel actually ran (returned ``True``);
* a 20 ms sampler records the peak OS thread count of the process, so the
  thread contract of ``--threads`` can be checked for the kernel arm;
* every process writes ``probe_<pid>.json`` into ``ROUTE_AUDIT_PROBE_DIR``
  (rewritten after each kernel call, so a killed run still leaves evidence).

Nothing here changes the numerics: the wrapper only counts calls and reads
``/proc/self/status``.  Probe runs are therefore never used for timing.
"""

from __future__ import annotations

import atexit
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time

_PROBE_DIR = os.environ.get("ROUTE_AUDIT_PROBE_DIR", "")
_TARGET = "tensorlbm.kernels.small_k_gemm"

_state: dict = {
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "kernel": {},
    "threads_max": 0,
    "threads_first": None,
}


def _threads() -> int:
    """Current OS thread count of this process, or -1 when unavailable."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return -1
    return -1


def _dump() -> None:
    if not _PROBE_DIR:
        return
    path = os.path.join(_PROBE_DIR, "probe_%d.json" % os.getpid())
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(_state, handle, sort_keys=True)
        os.replace(tmp, path)
    except OSError:
        pass


def _patch(module) -> None:
    original = module.small_k_mm_out

    def counted(a, x, out):
        try:
            key = "%dx%d@%dx%d" % (int(a.shape[0]), int(a.shape[1]), int(x.shape[0]), int(x.shape[1]))
        except (AttributeError, IndexError, TypeError):
            key = "unknown"
        record = _state["kernel"].setdefault(key, {"calls": 0, "used": 0, "fallback": 0})
        record["calls"] += 1
        if _state["threads_first"] is None:
            _state["threads_first"] = _threads()
        used = bool(original(a, x, out))
        record["used" if used else "fallback"] += 1
        observed = _threads()
        if observed > _state["threads_max"]:
            _state["threads_max"] = observed
        _dump()
        return used

    module.small_k_mm_out = counted


class _PostImportHook(importlib.abc.MetaPathFinder):
    """Patch the kernel module right after it is imported, without importing torch early."""

    def find_spec(self, fullname, path=None, target=None):  # noqa: D102 - import protocol
        if fullname != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname, path)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        original_exec = loader.exec_module

        def exec_module(module):
            original_exec(module)
            _patch(module)

        try:
            loader.exec_module = exec_module
        except AttributeError:  # pragma: no cover - loader refuses attribute assignment
            return None
        return spec


def _sampler() -> None:
    tick = 0
    while True:
        observed = _threads()
        if observed > _state["threads_max"]:
            _state["threads_max"] = observed
        tick += 1
        if tick % 5 == 0:  # ~0.1 s: evidence survives even when atexit never runs
            _dump()
        time.sleep(0.02)


def _install() -> None:
    sys.meta_path.insert(0, _PostImportHook())
    threading.Thread(target=_sampler, name="route-audit-sampler", daemon=True).start()
    atexit.register(_dump)


_install()

if __name__ == "__main__":
    from tensorlbm.suboff_fast_cpu import main

    sys.exit(main())
