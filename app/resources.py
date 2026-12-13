"""Decide how many worker processes the machine can afford right now."""
from __future__ import annotations
import os

PER_WORKER_GB = 0.4      # numpy + rhino3dm + OpenCascade + one file's geometry
RESERVE_GB = 0.2         # leave this much for the OS and the main process


def worker_count(max_workers: int = 6) -> int:
    """0 means 'run serially'."""
    cpus = max(1, (os.cpu_count() or 2) - 1)
    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / 2**30
    except Exception:
        avail_gb = 2.0
    by_mem = int((avail_gb - RESERVE_GB) // PER_WORKER_GB)
    n = min(max_workers, cpus, by_mem)
    return n if n >= 2 else 0
