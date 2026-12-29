"""Run exact-geometry jobs in worker processes that may hang or crash (see solids._Steps)."""
from __future__ import annotations
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time

import numpy as np

from .logging_setup import get_logger

log = get_logger()


class _Clock:
    """Time limits count work, not seconds: processor time of this process, corrected for how fast the processor runs
    just now. So a laptop on battery, a slow server or other busy programs make a ring take longer, but not worse."""
    NORMAL = 0.0024                                           # seconds the small loop below takes on a normal computer

    def __init__(self):
        self.done, self.cpu, self.slow, self.t = 0.0, time.process_time(), 1.0, None

    def slowness(self) -> float:
        """How many times slower than normal the processor is (1 to 6), measured again every few seconds."""
        if self.t is None or time.perf_counter() - self.t > 8.0:
            best = 1e9
            for _ in range(3):
                t, x = time.perf_counter(), 0
                for i in range(40000):
                    x = (x * 31 + i) & 0xffff
                best = min(best, time.perf_counter() - t)
            self.slow, self.t = min(max(best / self.NORMAL, 1.0), 6.0), time.perf_counter()
        return self.slow

    def __call__(self) -> float:
        """Seconds of work this process has done."""
        cpu = time.process_time()
        self.done += (cpu - self.cpu) / self.slowness()
        self.cpu = cpu
        return self.done


work_time = _Clock()


def write_shape(shape, path: str) -> None:
    from OCP.BRepTools import BRepTools
    BRepTools.Clean_s(shape)                                  # without its display mesh: smaller and quicker to read
    tmp = f"{path}.{os.getpid()}.tmp"
    BRepTools.Write_s(shape, tmp)
    os.replace(tmp, path)


def read_shape(path: str):
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    s = TopoDS_Shape()
    if not BRepTools.Read_s(s, path, BRep_Builder()):
        raise IOError(f"cannot read {path}")
    return s


class Best:
    """What a worker leaves behind: its best shape so far, and notes about it."""

    def __init__(self, folder: str):
        self.folder = folder

    def __call__(self, shape, notes: dict, points=None, final: bool = False) -> None:
        for n in ("best.npy",):                               # never leave points that belong to another shape
            if os.path.exists(os.path.join(self.folder, n)):
                os.remove(os.path.join(self.folder, n))
        write_shape(shape, os.path.join(self.folder, "best.brep"))
        with open(os.path.join(self.folder, "best.json"), "w") as fh:
            json.dump(notes, fh, default=float)
        if points is not None:
            np.save(os.path.join(self.folder, "best.npy"), points)
        if final:
            open(os.path.join(self.folder, "done"), "w").close()

    def used(self) -> float:
        """Seconds of work that went into this job before it was started again."""
        p = os.path.join(self.folder, "used")
        if not os.path.exists(p):
            return 0.0
        with open(p) as fh:
            return float(fh.read())

    def last(self, points: bool = True):
        """(shape, notes, points) an earlier run of this job left, or None. points: only when it left points too."""
        p = [os.path.join(self.folder, "best." + x) for x in ("brep", "json", "npy")]
        if not all(os.path.exists(x) for x in p[:3 if points else 2]):
            return None
        with open(p[1]) as fh:
            return read_shape(p[0]), json.load(fh), np.load(p[2]) if os.path.exists(p[2]) else None


def _serve(conn):
    """A worker: takes one job after the other (loading OpenCascade once), says "end" after each."""
    from . import solids
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        fn, args, folder = msg
        solids.steps.start(folder)
        try:
            fn(*args, best=Best(folder))
        except Exception as e:
            log.warning("exact job failed: %s: %s", type(e).__name__, e)
            with open(os.path.join(folder, "error"), "w", encoding="utf-8") as fh:
                fh.write(f"{type(e).__name__}: {e}")
        conn.send("end")


class _Worker:
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child,), daemon=True)
        self.proc.start()
        child.close()
        self.job, self.count = None, 0

    def give(self, job):
        self.job, self.count = job, self.count + 1
        try:
            self.conn.send((job.fn, job.args, job.folder))
        except (OSError, ValueError):                         # died in between: poll() sees it
            pass

    def ended(self) -> bool:
        try:
            return self.conn.poll() and self.conn.recv() == "end"
        except (EOFError, OSError):
            return False

    def stop(self, now: bool = False):
        try:
            if not now:
                self.conn.send(None)
                self.proc.join(1)
        except (OSError, ValueError):
            pass
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(5)
        self.conn.close()


class _Job:
    def __init__(self, key, fn, args, step_s, total_s):
        self.key, self.fn, self.args, self.step_s, self.total_s = key, fn, args, step_s, total_s
        self.folder = tempfile.mkdtemp(prefix="exact_")
        self.t0, self.restarts = None, 0
        self.used, self.step, self.mark, self.seen = 0.0, 0.0, None, None      # work so far, work in this step

    def file(self, n):
        return os.path.join(self.folder, n)

    def look(self, proc) -> None:
        """Note how much work the worker has done since the last look. For one that does nothing at all, seconds count."""
        import psutil
        t = time.time()
        if self.seen and self.seen[0] == proc.pid and t - self.seen[1] < 0.2:
            return
        try:
            c = psutil.Process(proc.pid).cpu_times()
        except psutil.Error:
            return
        cpu = c.user + c.system
        try:
            mark = os.path.getmtime(self.file("now"))
        except OSError:
            mark = None
        if self.seen and self.seen[0] == proc.pid:
            wall, busy = min(t - self.seen[1], 1.0), cpu - self.seen[2]            # at most 1: the computer may have been asleep
            d = busy / work_time.slowness() if busy > 0.05 * wall else wall
            self.used += d
            self.step = self.step + d if mark is not None and mark == self.mark else 0.0
        else:
            self.step = 0.0
        self.seen, self.mark = (proc.pid, t, cpu), mark

    def stuck(self) -> bool:
        return self.step > self.step_s

    def over(self) -> bool:
        return self.used > self.total_s

    def again(self) -> bool:
        """After a hang or crash: put the step it was in on the list to skip. False when there is no such step."""
        if self.restarts >= 12 or not os.path.exists(self.file("now")):
            return False
        with open(self.file("now")) as fh:
            k = fh.read().strip()
        with open(self.file("skip"), "a") as fh:
            fh.write(k + "\n")
        os.remove(self.file("now"))
        with open(self.file("used"), "w") as fh:
            fh.write(str(self.used))
        self.restarts += 1
        log.info("[exact] %s: one step hung or crashed, going on without it (%d)", self.key, self.restarts)
        return True

    def result(self) -> dict:
        r = {"path": None, "notes": {}, "restarts": self.restarts, "finished": os.path.exists(self.file("done")),
             "seconds": round(time.time() - self.t0, 1)}
        if os.path.exists(self.file("best.brep")) and os.path.exists(self.file("best.json")):
            r["path"] = self.file("best.brep")
            with open(self.file("best.json")) as fh:
                r["notes"] = json.load(fh)
        if os.path.exists(self.file("error")):
            with open(self.file("error"), encoding="utf-8") as fh:
                r["error"] = fh.read()
        return r


def default_workers() -> int:
    import psutil
    free = psutil.virtual_memory().available / 1e9
    return max(1, min((os.cpu_count() or 4) - 2, 10, int(free / 0.6)))


def run(tasks: list, workers: int | None = None, step_s=15.0, total_s: float = 150.0, progress=None,
        store: str | None = None, load: bool = True) -> dict:
    """tasks: [(key, function, args[, keys that must be finished first])]; the function gets `best=` and calls
    best(shape, notes, final=True) when done. step_s: most work for one step in seconds (see _Clock; a number, or function(key) -> number).
    total_s: the same for a whole job. store: folder that receives every result as <key>.brep, for later jobs.
    Returns {key: {"shape", "notes", "finished", "restarts", "seconds"[, "error"]}}."""
    workers = workers or default_workers()
    todo, pool, out = [(*t, ()) if len(t) == 3 else tuple(t) for t in tasks], [], {}
    names = {t[0] for t in todo}
    try:
        while todo or any(w.job for w in pool):
            for w in list(pool):
                j = w.job
                if j is None:
                    continue
                ended, alive = w.ended(), w.proc.is_alive()
                j.look(w.proc)
                if not ended and alive and not j.stuck() and not j.over():
                    continue
                if not ended:                                  # hung, crashed or out of time
                    w.stop(now=True)
                    pool.remove(w)
                    if not j.over() and not os.path.exists(j.file("done")) and j.again():
                        w = _Worker()
                        pool.append(w)
                        w.give(j)
                        continue
                r = j.result()
                if r["path"] and store:
                    shutil.copyfile(r["path"], os.path.join(store, f"{j.key}.brep"))
                r["shape"] = read_shape(r["path"]) if r["path"] and load else None
                r["ok"] = bool(r.pop("path"))
                out[j.key] = r
                shutil.rmtree(j.folder, ignore_errors=True)
                w.job = None
                if w in pool and w.count >= 15:                # OpenCascade never gives all its memory back
                    w.stop()
                    pool.remove(w)
                if progress:
                    progress(len(out), len(tasks), j.key, r)
            while todo:
                k = next((i for i, t in enumerate(todo) if all(a in out or a not in names for a in t[3])), None)
                if k is None:
                    break
                w = next((w for w in pool if w.job is None), None)
                if w is None:
                    if len(pool) >= workers:
                        break
                    w = _Worker()
                    pool.append(w)
                key, fn, args, _ = todo.pop(k)
                j = _Job(key, fn, args, step_s(key) if callable(step_s) else step_s, total_s)
                j.t0 = time.time()
                w.give(j)
            if todo and not any(w.job for w in pool):
                raise ValueError(f"jobs wait for each other: {[t[0] for t in todo]}")
            time.sleep(0.02)
    finally:
        for w in pool:
            w.stop(now=w.job is not None)
    return out
