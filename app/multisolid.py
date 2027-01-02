"""Multi-solid route: every metal part of the ring stays its own closed polysurface, finished on its own surfaces.

Nothing goes through a mesh. Each part is read exactly (app/brepread.py) and gets only what it needs:
  prong   lowered to the wanted height with a ball tip; the end that pokes into the hole under the stone is cut off
  holder  the cup of one stone: rims rounded
  row     a bar that holds several small stones: its little prongs are rounded, slice by slice
  band    rails, liners, bridges: only the stretches of edge that show are rounded
  strut   small connectors: like band
  (all)   where a part reaches into a stone, the seat of that stone is cut out of it, exactly to the stone's outline
  keep    left exactly as it is (size tags, lettering, anything the user wants untouched)
Everything else in the file (stones, curves, layers, untouched parts) stays the original object.

The plan (which part has which role, radius and height) is worked out here, and can be corrected by a person or by the
optional AI helper (app/planner.py) before the work starts."""
from __future__ import annotations
import json
import os
import shutil
import tempfile
import time

import numpy as np
import rhino3dm
import trimesh

from . import geometry_engine as ge
from .logging_setup import get_logger

log = get_logger()

ROLES = ("prong", "holder", "row", "band", "strut", "keep")
EDGE_MM = 0.12               # default radius of a softened edge
PILLOW_MM = 0.15             # small prongs cut from a bar: how far their domed tops fall off towards the old outline
ROW_SIDE_MM = 0.07           # ... the radius along their corners
RISE_MM = 0.12               # ... and how much metal may be put on top of them to reach the wanted height
SEAT_GAP_MM = 0.02           # play between a stone and the seat cut for it
SEAT_DEEP_MM = 0.03          # metal that reaches less than this into a stone: the seat is modelled already
PLUG_MM = 0.02               # a prong end is cut back this far behind the wall of the hole under the stone
TOTAL_S = 300.0                 # most work for one part, in seconds of a normal computer (see jobs._Clock)


# ------------------------------------------------------------------ what each part is
def _basis(n):
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(n, a)


def _coverage(field, box, fr) -> float:
    """Share of the way round a stone's girdle where this part stands right beside (or under) it."""
    if np.linalg.norm(np.maximum(np.maximum(box[0] - fr.center, fr.center - box[1]), 0)) > fr.reach + 0.5:
        return 0.0
    a, b = _basis(fr.normal)
    w = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.cos(w)[:, None] * a + np.sin(w)[:, None] * b
    best = 0.0
    for h in (-0.25, -0.1, 0.0, 0.1):
        for r in (0.92, 1.0, 1.1, 1.2):
            q = fr.center + fr.normal * (fr.girdle_h + h) + fr.radius * r * ring
            best = max(best, float((field(q) < 0).mean()))
    return best


def _flat_sided(brep) -> bool:
    """Lettering, plates, tags: most faces are flat."""
    n = len(brep.Faces)
    if not n:
        return False
    flat = sum(1 for k in range(n) if brep.Faces[k].UnderlyingSurface().IsPlanar(1e-3))
    return flat >= 2 and flat >= 0.3 * n


def _brep(geom):
    if isinstance(geom, rhino3dm.Extrusion):
        return geom.ToBrep(True)
    return geom if isinstance(geom, rhino3dm.Brep) else None


def stone_frames(parts):
    gems, frames = [], []
    for p in parts:
        if p.kind == "GEM" and p.mesh is not None:
            try:
                frames.append(ge.analyze_gem(p.mesh))
                gems.append(p)
            except Exception:
                pass
    return gems, frames


def suggest_plan(model, parts, heights: dict | None = None) -> dict:
    """What to do with every metal part, with the reason in plain words. heights: {stone layer: mm above girdle}."""
    from . import analysis, solids
    gems, frames = stone_frames(parts)
    ana = analysis.analyze(parts)
    rec = {k: float(v) for k, v in {**(ana.get("rec_layer_heights") or {}), **(heights or {})}.items()}
    base = float(ana.get("rec_height") or 0.35)
    stones = {}
    for p, f in zip(gems, frames):
        s = stones.setdefault(p.layer or "", {"count": 0, "diameter": [], "height": round(rec.get(p.layer or "", base), 2)})
        s["count"] += 1
        s["diameter"].append(2 * f.radius)
    for s in stones.values():
        s["diameter"] = round(float(np.median(s["diameter"])), 2)
    out = []
    for p in parts:
        if p.kind not in ("PRONG", "STATIC") or p.mesh is None or not len(p.mesh.faces):
            continue
        brep = _brep(model.Objects[p.index].Geometry)
        d = {"i": p.index, "name": p.name, "layer": p.layer, "edge_mm": EDGE_MM, "stones": [], "role": "band", "why": ""}
        out.append(d)
        if brep is None:
            d.update(role="keep", why="a mesh or block: has no editable surfaces to work on")
            continue
        if not brep.IsSolid:
            d.update(role="keep", why="not a closed solid")
            continue
        field, box = solids.Field(p.mesh), p.mesh.bounds
        cov = [(k, c) for k, c in ((k, _coverage(field, box, f)) for k, f in enumerate(frames)) if c > 0]
        held = [k for k, c in cov if c > 0.55]
        size, vol = float(p.mesh.extents.max()), abs(float(p.mesh.volume))
        if len(held) >= 2:
            d.update(role="row", stones=held, why=f"holds {len(held)} stones")
            continue
        if len(held) == 1 and size < 5.0 * frames[held[0]].radius:
            d.update(role="holder", stones=held, why="closed ring around one stone")
            continue
        near = ge.associate(p.mesh, frames, n_samples=1000) if frames and p.kind == "PRONG" else []
        if near:
            h = [rec.get(gems[k].layer or "", base) for k in range(len(gems))]
            og, n = ge.choose_plane(frames, near, h, "above_girdle")
            top = float(((np.asarray(p.mesh.vertices) - og) @ n).max())
            st = None
            try:
                st = solids.stem(p.mesh, og, n) if top > -0.6 else None
            except Exception:
                pass
            if st is not None and any(c > 0 for _, c in cov):
                d.update(role="prong", stones=[int(k) for k in near],
                         why=f"stands {'%.2f mm too tall' % top if top > 0.005 else 'at the right height'} at {len(near)} stone{'s' if len(near) > 1 else ''}")
                continue
        gap = min((float(np.linalg.norm(np.asarray(p.mesh.vertices) - f.center, axis=1).min()) - f.radius for f in frames), default=9.0)
        if vol < 1.0 and gap > 2.0 and _flat_sided(brep):
            d.update(role="keep", why="small flat-sided piece away from the stones: tag or lettering")
        elif vol < 1.0:
            d.update(role="strut", why="small connector")
        else:
            d["why"] = "body of the ring"
    return {"parts": out, "stones": stones, "edge_mm": EDGE_MM}


def clean_plan(plan: dict, base: dict) -> dict:
    """The suggested plan `base` with the valid parts of a user's (or the AI helper's) `plan` applied on top."""
    out = json.loads(json.dumps(base))
    num = lambda v, lo, hi: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= float(v) <= hi else None
    if num(plan.get("edge_mm"), 0.0, 0.4) is not None:
        out["edge_mm"] = float(plan["edge_mm"])
        for p in out["parts"]:
            p["edge_mm"] = out["edge_mm"]
    for k, v in (plan.get("stones") or {}).items():
        h = num((v or {}).get("height"), -0.5, 3.0)
        if k in out["stones"] and h is not None:
            out["stones"][k]["height"] = h
    byi = {p["i"]: p for p in out["parts"]}
    for q in plan.get("parts") or []:
        p = byi.get(q.get("i"))
        if p is None:
            continue
        r = q.get("role")
        # only a part that really has a stem can be cut as a prong, only a real bar of stones is sliced
        if r in ROLES and r != p["role"] and not (p["role"] == "keep" and "solid" in p["why"]) and "surfaces" not in p["why"]:
            if r in ("prong", "row", "holder") and not p["stones"]:
                r = "band"
            p["role"], p["why"] = r, str(q.get("why") or "changed by hand")[:200]
        if num(q.get("edge_mm"), 0.0, 0.4) is not None:
            p["edge_mm"] = float(q["edge_mm"])
        if num(q.get("height_mm"), -0.5, 3.0) is not None:
            p["height_mm"] = float(q["height_mm"])
    return out


# ------------------------------------------------------------------ jobs (each runs in a worker process)
class _Work:
    """The folder the jobs of one run share: meshes of all original parts and stones, exact solids as they come."""

    def __init__(self, folder: str):
        self.folder = folder
        with open(os.path.join(folder, "info.json")) as fh:
            self.info = json.load(fh)

    def path(self, n):
        return os.path.join(self.folder, n)

    def mesh(self, i) -> trimesh.Trimesh:
        with np.load(self.path(f"m{i}.npz")) as z:
            return trimesh.Trimesh(z["v"].astype(float), z["f"], process=False)

    def solid(self, i):
        """The part as the file holds it, in mm (read once, then kept in the folder)."""
        from . import brepread, jobs, solids
        p = self.path(f"x{i}.brep")
        if os.path.exists(p):
            return jobs.read_shape(p)
        geom = _brep(rhino3dm.File3dm.Read(self.info["path"]).Objects[int(i)].Geometry)
        if self.info["scale"] != 1.0:
            geom = geom.Duplicate()
            geom.Transform(rhino3dm.Transform.Scale(rhino3dm.Point3d(0, 0, 0), self.info["scale"]))
        s, ok = brepread.to_solid(geom)
        if not ok or not solids.is_good(s):
            raise ValueError("this part cannot be read as a closed solid")
        jobs.write_shape(s, p)
        return jobs.read_shape(p)

    def fields(self, box, but=(), kind: str = "metal", pad: float = 0.1) -> list:
        from . import solids
        lo, hi = np.asarray(box[0]) - pad, np.asarray(box[1]) + pad
        out = []
        for i, b in self.info[kind].items():
            if int(i) not in but and (np.asarray(b[1]) > lo).all() and (np.asarray(b[0]) < hi).all():
                out.append(solids.Field(self.mesh(i)))
        return out

    def near_stone(self, box):
        fs = self.fields(box, kind="stones", pad=0.3)
        return (lambda p: np.min([np.abs(f(p)) for f in fs], axis=0)) if fs else None

    def stones(self, sides=None) -> list:
        """[(mesh, centre, normal)] of all stones; sides: {stone number: side of it the part lies on}, then only those."""
        fs = self.info["frames"]
        return [(self.mesh(g), fs[k]["c"], fs[k]["n"], *([sides[k]] if sides else [])) for k, g in enumerate(self.info["stones"]) if sides is None or k in sides]

    def show(self, name: str, shape):
        """Mesh with true surface normals, for the page's 3D view."""
        from . import solids
        v, f, n = solids.shaded_mesh(shape, 0.005, 0.12)
        np.savez(self.path(f"{name}.tmp.npz"), v=v.astype(np.float32), f=f.astype(np.uint32), n=n.astype(np.float32))
        os.replace(self.path(f"{name}.tmp.npz"), self.path(f"{name}.npz"))


def _part_job(folder: str, d: dict, best):
    """Finish one part. d: its line of the plan, plus "plane" (origin, normal) for a prong."""
    from . import jobs, solids
    w = _Work(folder)
    i, note = d["i"], {}
    ready = w.path(f"f{i}")                                    # finished but for the stone seats, should this job be resumed there
    if os.path.exists(ready + ".json"):
        with open(ready + ".json") as fh:
            return _end(w, i, jobs.read_shape(ready + ".brep"), json.load(fh), best)
    s = raw = w.solid(i)
    w.show(f"o{i}", raw)
    mesh = w.mesh(i)
    last = best.last()
    if last is None and d["role"] == "prong" and d.get("plane"):
        try:
            if d.get("claw"):
                s, note["tip"] = _bend_claw(w, s, *d["claw"])
            if s is raw:
                s, note["tip"] = solids.shorten(s, solids.closed_mesh(s, 0.01, 0.2), *d["plane"])
        except Exception as e:
            note["tip"] = "kept"
            log.warning("[multisolid] prong %s not lowered: %s", i, e)
        best(s, note)
    if last is None and d["role"] in ("prong", "strut"):
        s, note["plugs"] = _clear_holes(w, i, s, mesh.bounds)
        best(s, note)
    if last is not None:
        s, note = last[0], {k: v for k, v in last[1].items() if k in ("tip", "plugs")}
    if d["edge_mm"] > 0:
        r = float(d["edge_mm"])
        save = lambda q, rep, pts: best(q, {**note, **rep}, pts)
        begin = w.path(f"b{i}.brep")                           # what soften() starts from, should this job be resumed
        if last is None:
            jobs.write_shape(s, begin)
        start = s if last is None else jobs.read_shape(begin)
        left = 0.8 * TOTAL_S - best.used()                     # the rest is for the seats
        s, rep = solids.soften(start, w.fields(mesh.bounds, but=(i,)), r, near_stone=w.near_stone(mesh.bounds), save=save,
                               resume=last, partly=d["role"] != "prong", budget_s=min(180.0, max(left, 10.0)))
        note.update(rep)
    note["same"] = s is raw                                    # nothing was done to it so far
    best(s, note)
    jobs.write_shape(s, ready + ".brep")
    with open(ready + ".json", "w") as fh:
        json.dump(note, fh, default=float)
    _end(w, i, s, note, best)


def _end(w: _Work, i: int, s, note: dict, best):
    """Last step of a part: the seats of the stones it reaches into. After the rounding, which would wear away the thin
    metal that reaches over a stone and holds it."""
    from . import solids
    if w.info.get("cut_seats"):
        s, note["seats"], note["seats_left"] = solids.cut_seats(s, w.stones(), SEAT_GAP_MM, SEAT_DEEP_MM)
    note["same"] = note["same"] and not note.get("seats")
    w.show(f"n{i}", s)
    best(s, note, final=True)


def _bend_claw(w: _Work, s, k: int, height: float):
    """A long pointed claw is not cut: it is shortened and bent in over stone k with its own point (trimmer.claw_law).
    Returns (shape, "bent"), or (s, "kept") when that does not work: then it is cut like any other prong."""
    from . import solids, trimmer
    f = w.info["frames"][k]
    frame = ge.GemFrame(np.asarray(f["c"]), np.asarray(f["n"]), f["table_h"], f["girdle_h"], f["r"])
    try:
        law, _ = trimmer.claw_law(solids.closed_mesh(s, 0.004, 0.1), frame, w.mesh(w.info["stones_in_order"][k]), height)
        if law is not None:
            return solids.bend(s, law)[0], "bent"
    except Exception as e:
        log.info("[multisolid] claw not bent: %s", e)
    return s, "kept"


def _hole(w: _Work, k: int, holder: int):
    """(stone centre, axis, radius, bottom, top, size of its rounded lower rim) of the plain round hole through a stone
    holder, heights along the axis. None when it has none."""
    fr = w.info["frames"][k]
    c, n = np.asarray(fr["c"]), np.asarray(fr["n"])
    m = w.mesh(holder)
    h = (m.vertices - c) @ n
    lo, hi = float(h.min()), float(min(h.max(), fr["girdle_h"]))
    r = []
    for z in np.linspace(lo + 0.1 * (hi - lo), hi - 0.03, 12):
        sec = m.section(plane_origin=c + n * z, plane_normal=n)
        if sec is None or len(sec.discrete) < 2:
            return None
        q = min((np.linalg.norm((l - c) - np.outer((l - c) @ n, n), axis=1) for l in sec.discrete), key=lambda x: x.min())
        if np.ptp(q) > 0.08 * q.max():
            return None
        r.append((float(z), float(np.median(q))))
    r0 = min(x for _, x in r)
    top = max((z for z, x in r if x < r0 + 0.02), default=None)
    rim = next((float(p["edge_mm"]) for p in w.info["plan"] if p["i"] == holder), 0.0)
    return None if top is None or top - lo < 0.2 else (c, n, r0, lo, top, rim)


def _clear_holes(w: _Work, i: int, s, box):
    """Cut off what a prong or strut has inside the hole of a stone holder. The new surface lies a little inside the
    holder's wall, so nothing of it shows. Returns (shape, number of holes cleared)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from . import solids
    done = 0
    lo, hi = np.asarray(box[0]) - 0.05, np.asarray(box[1]) + 0.05
    for h, k in w.info["holders"]:
        b = np.asarray(w.info["metal"][str(h)])
        if h == i or not ((b[1] > lo).all() and (b[0] < hi).all()):
            continue
        hole = _hole(w, k, h)
        if hole is None:
            continue
        c, n, r, z0, z1, rim = hole
        r += PLUG_MM
        tools = [(solids._slab(c + n * (z0 - 0.6), n, r, z1 - z0 + 0.6), lambda q, z: (q < r - 0.003) & (z > z0 - 0.5) & (z < z1 - 0.003))]
        if rim > 0:                                             # the holder's lower rim is rounded: stay inside that too
            a = gp_Ax2(gp_Pnt(*map(float, c + n * (z0 - rim))), gp_Dir(*map(float, n)))
            tools.append((BRepPrimAPI_MakeCone(a, r + 2 * rim, r, 2 * rim).Shape(),
                          lambda q, z: (q < r + rim - (z - z0) - 0.004) & (z > z0 - rim + 0.003) & (z < z0 + rim - 0.003)))
        for tool, within in tools:
            try:
                m = solids.closed_mesh(s, 0.004, 0.15)
                pts = np.vstack([m.vertices, m.triangles_center])
                z = (pts - c) @ n
                q = np.linalg.norm((pts - c) - np.outer(z, n), axis=1)
                if not within(q, z).any():
                    continue
                t = solids.cut(s, tool)
                if not solids.is_good(t):
                    continue
                m2 = solids.closed_mesh(t, 0.004, 0.15)
                pts = np.vstack([m2.vertices, m2.triangles_center])
                z = (pts - c) @ n
                q = np.linalg.norm((pts - c) - np.outer(z, n), axis=1)
                if not within(q, z).any() and 0.75 * abs(m.volume) < abs(m2.volume) < 1.002 * abs(m.volume):
                    s, done = t, done + 1
            except Exception as e:
                log.info("[multisolid] part %s: hole of %s not cleared (%s)", i, h, e)
    return s, done


# ------------------------------------------------------------------ a bar with a row of small stones
def _row_order(frames: list) -> list | None:
    """Stones in the order they stand along the bar; None when they do not form one simple row."""
    c = np.array([f["c"] for f in frames])
    n = len(c)
    if n < 3:
        return None
    d = np.linalg.norm(c[:, None] - c[None], axis=2) + np.eye(n) * 1e9
    gap = float(np.median(d.min(1)))
    ends = [k for k in range(n) if (d[k] < 1.5 * gap).sum() == 1]
    if len(ends) != 2 or any((d[k] < 1.5 * gap).sum() > 2 for k in range(n)):
        return None
    path = [ends[0]]
    while len(path) < n:
        k = path[-1]
        nx = [j for j in np.argsort(d[k]) if j not in path and d[k, j] < 1.5 * gap]
        if not nx:
            return None
        path.append(int(nx[0]))
    return path


def _row_cuts(frames: list, order: list) -> list:
    """Where the bar is cut: at the middle of every stone, square to the row, where the bar is thinnest."""
    c = np.array([frames[k]["c"] for k in order])
    n = np.array([frames[k]["n"] for k in order])
    t = np.vstack([c[1] - c[0], c[2:] - c[:-2], c[-1] - c[-2]])
    out = []
    for k in range(len(c)):
        q = t[k] - n[k] * float(t[k] @ n[k])
        q /= np.linalg.norm(q)
        near = c[k + 1] - c[k] if k + 1 < len(c) else c[k] - c[k - 1]
        ang = float(np.arccos(np.clip(n[k] @ n[k + 1 if k + 1 < len(c) else k - 1], -1, 1)))
        out.append({"c": c[k].tolist(), "t": q.tolist(), "n": n[k].tolist(), "down": min(8.0, 0.6 * float(np.linalg.norm(near)) / max(ang, 1e-6))})
    return out


def _row_split_job(folder: str, d: dict, best):
    """Cut the bar into slices, one per gap between two stones plus its two ends."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.collections import List_TopoDS_Shape
    from OCP.gp import gp_Pnt
    from . import jobs, solids
    w, i = _Work(folder), d["i"]
    raw = w.solid(i)
    w.show(f"o{i}", raw)
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(raw)
    for q in d["cuts"]:
        c, n, side = np.asarray(q["c"]), np.asarray(q["n"]), np.cross(q["t"], q["n"])
        p = BRepBuilderAPI_MakePolygon()
        for x, y in ((-8, -q["down"]), (8, -q["down"]), (8, 4), (-8, 4)):
            p.Add(gp_Pnt(*map(float, c + side * x + n * y)))
        p.Close()
        t.Append(BRepBuilderAPI_MakeFace(p.Wire()).Face())
    op = BRepAlgoAPI_Splitter()
    op.SetArguments(a)
    op.SetTools(t)
    op.SetNonDestructive(True)
    op.SetRunParallel(True)
    op.Build()
    parts = solids.solids_of(op.Shape())
    if len(parts) < 2 or not all(solids.is_good(x) for x in parts) or abs(sum(solids.volume(x) for x in parts) - solids.volume(raw)) > 0.01 * solids.volume(raw):
        raise ValueError("the bar could not be cut into slices")
    for x in parts:                                             # numbered along the row: the job for slice k finds it by its number
        m = solids.closed_mesh(x, 0.01, 0.3)
        at = [k for k, q in enumerate(d["cuts"]) if (np.abs((m.vertices - np.asarray(q["c"])) @ np.asarray(q["t"])) < 1e-4).sum() > 3
              and np.linalg.norm(m.vertices - np.asarray(q["c"]), axis=1).min() < 3 * w.info["frames"][d["stones"][0]]["r"]]
        k = (at[0] + 1 if len(at) > 1 else 0 if at == [0] else len(d["cuts"])) if at else len(d["cuts"]) + 1
        while os.path.exists(w.path(f"s{i}_{k}.brep")):
            k += 1
        jobs.write_shape(x, w.path(f"s{i}_{k}.brep"))
    best(raw, {"slices": len(parts)}, final=True)


def _slice_job(folder: str, d: dict, k: int, best):
    """One slice of the bar: the flat tops of its small prongs become domes, then the corners are softened one by one."""
    from . import jobs, solids
    w, i = _Work(folder), d["i"]
    src = w.path(f"s{i}_{k}.brep")
    if not os.path.exists(src):
        return
    s = jobs.read_shape(src)
    last = best.last(points=False)
    if last is None:
        best(s, {})
    cuts = [d["cuts"][j] for j in (k - 1, k) if 0 <= j < len(d["cuts"])]
    fr = [w.info["frames"][d["order"][j]] for j in (k - 1, k) if 0 <= j < len(d["cuts"])]
    want = [(d.get("heights") or {}).get(str(d["order"][j])) for j in (k - 1, k) if 0 <= j < len(d["cuts"])]
    n = np.sum([f["n"] for f in fr], axis=0)
    n /= np.linalg.norm(n)
    height = lambda p: np.min([(p - np.asarray(f["c"])) @ np.asarray(f["n"]) - f["girdle_h"] for f in fr], axis=0)
    off = lambda p: np.array([np.abs((p - np.asarray(q["c"])) @ np.asarray(q["t"])) for q in cuts])
    m = solids.closed_mesh(s, 0.01, 0.3)
    others = w.fields(m.bounds, but=(i,))
    face = [solids.plane_area(s, q["c"], q["t"]) for q in cuts]
    same = lambda x: all(abs(solids.plane_area(x, q["c"], q["t"]) - a) < 1e-4 for q, a in zip(cuts, face)) and solids.writable(x)   # else it no longer fits its neighbour
    z = float(d["edge_mm"]) / EDGE_MM

    def sharp(x, least, short):
        """Edges that show, and the length of those that run across a cut into the next slice."""
        out, across = [], 0.0
        for e in solids.edges(x):
            if e.angle < least or e.length < short or (off(e.pts).max(1) < 0.01).any() or height(e.pts).max() < -0.35:
                continue
            st = solids.around(e, others, reach=0.7 * z * EDGE_MM)
            if not (st == solids.FREE).any() or (st == solids.FLUSH).mean() > 0.15:      # inside other metal, or level with a neighbour
                continue
            if off(solids._dense(e)).min() < 0.01:
                across += e.length
            else:
                out.append(e)
        return out, across

    asked, skipped = sharp(s, 25, 0.03)
    asked = sum(e.length for e in asked)
    note = {"sharp_mm": round(asked, 2), "at_cut_mm": round(skipped, 2)}

    def report(x, final=False):                                 # measured: how much sharp edge is left now
        note["rounded_mm"] = round(max(asked - sum(e.length for e in sharp(x, 25, 0.03)[0]), 0.0), 2)
        best(x, note, final=final)

    # first the flat tops become pillows, then every edge that is left is softened as far as it goes
    if d["edge_mm"] <= 0:                                       # to stay sharp: only the seats
        note.update(tops=0, flat=0)
        report(s)
        return _slice_seats(w, d, k, s, note, best)
    if last is None or "tops" not in last[1]:
        along = d["cuts"][min(k, len(d["cuts"]) - 1)]["t"]
        tops = solids.flat_tops(s, n, lambda p: height(p) + 0.06)
        rise = []
        for c, *_ in tops:                                      # wanted height above the girdle of the stone it holds
            j = min(range(len(fr)), key=lambda j: np.linalg.norm(c - np.asarray(fr[j]["c"])))
            h = float((c - np.asarray(fr[j]["c"])) @ np.asarray(fr[j]["n"]) - fr[j]["girdle_h"])
            rise.append(float(np.clip(want[j] - h, -0.3, RISE_MM)) if want[j] is not None else 0.0)
        note["raised_mm"] = round(float(np.median(rise)), 3) if rise else 0.0
        s, pillows = solids.pillow(s, tops, along, rise, fall=PILLOW_MM * min(max(z, 0.5), 1.3), guard=same)
        note.update(tops=len(pillows), flat=len(tops) - len(pillows))
        jobs.write_shape(s, w.path(f"p{i}_{k}.brep"))
        report(s)
    else:                                                       # this job was cut short after that step
        note.update({q: last[1][q] for q in ("tops", "flat", "raised_mm")})
        s = jobs.read_shape(w.path(f"p{i}_{k}.brep"))
    rest = sorted(sharp(s, 15, 0.05)[0], key=lambda e: -float(height(e.pts).max()))
    top = [e for e in rest if not note["tops"] and height(e.pts).max() > -0.05 and max(np.median(e.n1 @ n), np.median(e.n2 @ n)) > 0.75]   # the ends of the bar
    out, _ = solids.round_crown(s, top, [e for e in rest if not any(e is q for q in top)], z * EDGE_MM, z * ROW_SIDE_MM, budget_s=20.0,
                                save=lambda q, got: report(q), guard=same)
    report(out)
    _slice_seats(w, d, k, out, note, best)


def _slice_seats(w: _Work, d: dict, k: int, s, note: dict, best):
    """The seats of the (one or two) stones at the ends of a slice, written down as
    v<part>_<slice>_<1: first stone, 2: second, 3: both>, because a seat only counts when the slices on both sides have it."""
    from . import jobs, solids
    if w.info.get("cut_seats"):
        ends = {}
        for bit, j, way in ((1, k - 1, 1.0), (2, k, -1.0)):
            if 0 <= j < len(d["cuts"]):
                ends[bit] = w.stones({d["order"][j]: way * np.asarray(d["cuts"][j]["t"])})
        got = {0: s}
        for bit, base in ((1, 0), (2, 1), (2, 0)):
            if bit not in ends or base not in got or 3 in got:
                continue
            x, done, left = solids.cut_seats(got[base], ends[bit], SEAT_GAP_MM, SEAT_DEEP_MM)
            if not left:
                got[base + bit] = x
                if done:
                    open(w.path(f"u{d['i']}_{k}_{bit}"), "w").close()      # this stone really needed a seat
                jobs.write_shape(x, w.path(f"v{d['i']}_{k}_{base + bit}.brep"))
    best(s, note, final=True)


def _row_join_job(folder: str, d: dict, best):
    """Put the finished slices of a bar back together."""
    from . import jobs, solids
    w, i = _Work(folder), d["i"]
    raw = w.solid(i)
    pieces, whole, seated, n = [], 0, [], len(d["cuts"])
    have = lambda k, mask: mask == 0 or os.path.exists(w.path(f"v{i}_{k}_{mask}.brep"))
    needed = [os.path.exists(w.path(f"u{i}_{j}_2")) or os.path.exists(w.path(f"u{i}_{j + 1}_1")) for j in range(n)]
    seat = [(have(j, 2) or have(j, 3)) and (have(j + 1, 1) or have(j + 1, 3)) for j in range(n)] if w.info.get("cut_seats") else [False] * n      # stone j lies between slices j and j + 1
    mask = lambda k: (k > 0 and k <= n and seat[k - 1]) * 1 + (k < n and seat[k]) * 2
    while bad := [k for k in range(n + 1) if not have(k, mask(k))]:      # this slice was never cut with just these seats: leave one out
        seat[bad[0] if bad[0] < n and seat[bad[0]] else bad[0] - 1] = False
    for k in range(n + 8):
        p, q = w.path(f"{i}_{k}.brep"), w.path(f"s{i}_{k}.brep")
        if os.path.exists(q):
            pieces.append(jobs.read_shape(p if os.path.exists(p) else q))
            whole += os.path.exists(p)
            seated.append(jobs.read_shape(w.path(f"v{i}_{k}_{mask(k)}.brep")) if mask(k) else pieces[-1])
    planes = [(q["c"], q["t"]) for q in d["cuts"]]
    note = {"slices": whole, "pieces": len(pieces), "seats": sum(a and b for a, b in zip(seat, needed)), "seats_left": n - sum(seat) if w.info.get("cut_seats") else 0}
    s = solids.stitch(seated, planes) if any(seat) else None
    if s is None:
        note.update(seats=0, seats_left=sum(b or not a for a, b in zip(seat, needed)) if w.info.get("cut_seats") else 0)
        s = solids.stitch(pieces, planes)
    if s is None:                                               # find the slices that do not fit any more: those stay as they were
        n = len(pieces)
        src = [w.path(f"s{i}_{k}.brep") for k in range(len(d["cuts"]) + 8) if os.path.exists(w.path(f"s{i}_{k}.brep"))]
        old = [jobs.read_shape(p) for p in src]
        good = [solids.stitch([pieces[k] if j == k else old[j] for j in range(n)], planes, quick=True) is not None for k in range(n)]
        s = solids.stitch([pieces[k] if good[k] else old[k] for k in range(n)], planes)
        note["slices"] = sum(good)
    if s is None:
        raise ValueError("the slices of the stone row could not be joined again")
    best(s, note)
    w.show(f"n{i}", s)
    best(s, note, final=True)


# ------------------------------------------------------------------ the whole ring
def _prepare(path, parts, scale, plan, folder, cut_seats: bool = True) -> dict:
    gems, frames = stone_frames(parts)
    metal = {p.index: p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)}
    for i, p in {**metal, **{g.index: g for g in gems}}.items():
        np.savez(os.path.join(folder, f"m{i}.npz"), v=np.asarray(p.mesh.vertices), f=np.asarray(p.mesh.faces, np.int64))
    info = {"path": os.path.abspath(path), "scale": scale, "cut_seats": bool(cut_seats),
            "metal": {str(i): p.mesh.bounds.tolist() for i, p in metal.items()},
            "stones": {str(g.index): g.mesh.bounds.tolist() for g in gems}, "stones_in_order": [g.index for g in gems],
            "frames": [{"c": f.center.tolist(), "n": f.normal.tolist(), "girdle_h": f.girdle_h, "table_h": f.table_h, "r": f.radius} for f in frames],
            "plan": [{"i": p["i"], "edge_mm": p["edge_mm"]} for p in plan["parts"]],
            "holders": [[p["i"], p["stones"][0]] for p in plan["parts"] if p["role"] == "holder"]}
    with open(os.path.join(folder, "info.json"), "w") as fh:
        json.dump(info, fh)
    return info


def _tasks(folder, plan, parts, info) -> list:
    gems, frames = stone_frames(parts)
    heights = [float(plan["stones"].get(g.layer or "", {}).get("height", 0.35)) for g in gems]
    holders = tuple(p["i"] for p in plan["parts"] if p["role"] == "holder")
    claws = {p.index for p in parts if p.claw}
    out = []
    for p in plan["parts"]:
        d = dict(p)
        if p["role"] == "keep" or (p["edge_mm"] <= 0 and p["role"] not in ("prong", "strut") and not info["cut_seats"]):
            continue
        if p["role"] == "prong":
            hs = [p["height_mm"]] * len(gems) if p.get("height_mm") is not None else heights
            o, n = ge.choose_plane(frames, p["stones"], hs, "above_girdle")
            d["plane"] = [np.asarray(o).tolist(), np.asarray(n).tolist()]
            if p["i"] in claws and p["stones"]:
                k = max(p["stones"], key=lambda j: frames[j].radius)
                d["claw"] = [int(k), float(hs[k])]
        if p["role"] == "row":
            order = _row_order([info["frames"][k] for k in p["stones"]])
            if order is not None:
                d["cuts"] = _row_cuts([info["frames"][k] for k in p["stones"]], order)
                d["order"] = [p["stones"][k] for k in order]
                d["heights"] = {str(k): p["height_mm"] if p.get("height_mm") is not None else heights[k] for k in p["stones"]}
                split = f"{p['i']}_split"
                out.append((split, _row_split_job, (folder, d)))
                keys = [f"{p['i']}_{k}" for k in range(len(order) + 1)]
                out += [(key, _slice_job, (folder, d, k), (split,)) for k, key in enumerate(keys)]
                out.append((str(p["i"]), _row_join_job, (folder, d), tuple(keys)))
                continue
        out.append((str(p["i"]), _part_job, (folder, d), tuple(str(h) for h in holders) if p["role"] in ("prong", "strut") else ()))
    # the ones that take long go first, so that the last minute is not spent waiting for one part
    weight = {"row": 0, "band": 1, "holder": 2, "strut": 3, "prong": 4}
    role = {str(p["i"]): p["role"] for p in plan["parts"]}
    return sorted(out, key=lambda t: weight.get(role.get(t[0].split("_")[0]), 9))


NAMES = {"prong": "Prong", "holder": "Stone holder", "row": "Stone row", "band": "Band", "strut": "Connector"}
FILE_NAMES = {**NAMES, "holder": "Collet", "row": "Row"}         # for parts without a name: no word that other programs (or this one) read as a stone


def write(src: str, dst: str, shapes: dict, scale: float, names: dict | None = None, lay_flat: bool = False, drop=(), points=None, turn=None) -> dict:
    """The original file with the finished parts in place of the old ones: shapes {object index: solid in mm}. turn: a matrix
    that is already known for laying the ring flat (the one of the smooth mesh, so that both files lie the same way)."""
    from . import brep3dm, extend
    from .exporter import _rh_xform
    model = rhino3dm.File3dm.Read(src)
    new, bad, failed = [], [], []
    for i, s in shapes.items():
        at = model.Objects[i].Attributes
        try:
            bs = brep3dm.shape_to_breps(s)
            if len(bs) != 1 or not bs[0].IsValid or not bs[0].IsSolid:
                raise ValueError("not one valid closed polysurface")
        except Exception as e:
            log.warning("[multisolid] part %s cannot be written (%s): the original stays", i, e)
            failed.append(i)
            continue
        if scale != 1.0:
            bs[0].Transform(rhino3dm.Transform.Scale(rhino3dm.Point3d(0, 0, 0), 1.0 / scale))
        if not at.Name and names and names.get(i):
            at.Name = names[i]
        new.append((bs[0], at, at.Id))
    gone = [x[2] for x in new] + [model.Objects[i].Attributes.Id for i in drop]
    n0 = len(model.Objects)
    for g in gone:
        model.Objects.Delete(g)
    if len(model.Objects) != n0 - len(gone):
        raise IOError("could not replace the original objects")
    for b, at, _ in new:
        at.WireDensity = -1                                    # no isocurve wires in Rhino: only real edges are drawn
        model.Objects.AddBrep(b, at)
    T = None if turn is None else np.asarray(turn, float)
    if T is None and lay_flat and points is not None:
        T = extend.lay_flat_matrix(points)
    if T is not None:
        t = _rh_xform(T, scale)
        for k in range(len(model.Objects)):
            ob = model.Objects[k]
            if not ob.Attributes.IsInstanceDefinitionObject and not ob.Geometry.Transform(t):
                raise IOError("could not turn the model")
    for k in range(len(model.Objects)):                        # the untouched parts too, so the whole file looks alike
        try:
            model.Objects[k].Attributes.WireDensity = -1
        except Exception:
            pass
    if not model.Write(dst + ".part", 7):
        raise IOError("failed to write .3dm")
    os.replace(dst + ".part", dst)
    return {"written": len(new), "failed": failed, "faces": sum(len(b.Faces) for b, _, _ in new), "bad": bad,
            "xform": None if T is None else T.tolist()}


def make(path: str, dst: str, plan: dict | None = None, lay_flat: bool = False, drop_curves: bool = False, cut_seats: bool = True, workers: int | None = None,
         progress=None, keep_folder: str | None = None, version: int = 5, remove=(), turn=None) -> dict:
    """The whole job: read, finish every part, write `dst`. Returns a report; the meshes for the 3D view are in
    report["view"] ({part index: (before, after)}), the finished solids in report["shapes"]. remove: objects to leave out of
    the file. turn: see write()."""
    from . import jobs, parser, solids
    from .rhino_version import resave
    t0 = time.time()
    if progress:
        progress(0.01, "reading every part exactly")
    model, parts, scale = parser.load(path)
    base = suggest_plan(model, parts)
    plan = clean_plan(plan, base) if plan else base
    gone = {int(i) for i in remove}
    plan["parts"] = [p for p in plan["parts"] if p["i"] not in gone]
    folder = keep_folder or tempfile.mkdtemp(prefix="multisolid_")
    try:
        info = _prepare(path, parts, scale, plan, folder, cut_seats)
        tasks = _tasks(folder, plan, parts, info)
        role = {p["i"]: p["role"] for p in plan["parts"]}

        def tell(n, total, key, r):
            if progress:
                progress(0.03 + n / max(total, 1) * 0.89, f"{NAMES.get(role.get(int(key.split('_')[0])), 'Part')} {key.split('_')[0]} finished")

        if progress:
            progress(0.03, f"working on {len(tasks)} pieces, the big band parts take longest")
        slow = lambda key: 25.0 if role.get(int(key.split("_")[0])) in ("band", "row") else 14.0     # one step of a big part can take that long
        res = jobs.run(tasks, workers=workers, step_s=slow, total_s=TOTAL_S, progress=tell, store=folder, load=False)
        work = _Work(folder)
        shapes, lines = {}, []
        for p in plan["parts"]:
            r = res.get(str(p["i"]))
            q = {"i": p["i"], "role": p["role"], "why": p["why"], "state": "untouched"}
            if r is not None and r["ok"] and r["notes"].get("same"):       # the original object stays in the file
                q.update({k: v for k, v in r["notes"].items() if k in ("sharp_mm", "rounded_mm")})
                r = None
            if r is not None:
                q.update({k: v for k, v in r["notes"].items() if k not in ("tiny_mm", "same")}, seconds=r["seconds"], state="done" if r["finished"] else "partly")
                if r["ok"]:
                    shapes[p["i"]] = jobs.read_shape(work.path(f"{p['i']}.brep"))
                    if not os.path.exists(work.path(f"n{p['i']}.npz")):   # the job was cut short before it got there
                        work.show(f"n{p['i']}", shapes[p["i"]])
                else:
                    q.update(state="kept", problem=r.get("error", "took too long"))
            if p["role"] == "row" and r is not None:
                sl = [x for k, x in res.items() if k.startswith(f"{p['i']}_")]
                q["rounded_mm"] = round(sum(x["notes"].get("rounded_mm", 0) for x in sl), 1)
                q["sharp_mm"] = round(sum(x["notes"].get("sharp_mm", 0) for x in sl), 1)
            lines.append({k: round(v, 2) if isinstance(v, float) else v for k, v in q.items()})
        if progress:
            progress(0.94, "writing the file")
        count, names = {}, {}
        for p in plan["parts"]:
            count[p["role"]] = count.get(p["role"], 0) + 1
            names[p["i"]] = f"{FILE_NAMES.get(p['role'], 'Part')} {count[p['role']]}"
        metal = [p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None]
        curves = [k for k in range(len(model.Objects)) if isinstance(model.Objects[k].Geometry, rhino3dm.Curve)
                  and not model.Objects[k].Attributes.IsInstanceDefinitionObject] if drop_curves else []
        w = write(path, dst, shapes, scale, names, lay_flat, curves + sorted(gone - set(curves)), np.vstack([p.mesh.vertices for p in metal]) if metal else None, turn)
        problems = resave(dst, version) if version != 7 else []
        view = {}
        for p in plan["parts"]:
            q = []
            for a in ("o", "n"):
                f = os.path.join(folder, f"{a}{p['i']}.npz")
                if os.path.exists(f):
                    with np.load(f) as z:
                        q.append((z["v"], z["f"], z["n"]))
                else:
                    q.append(None)
            view[p["i"]] = tuple(q)
        for i in w["failed"]:
            shapes.pop(i, None)
            next(q for q in lines if q["i"] == i).update(state="kept", problem="could not be written")
        done = [q for q in lines if q["i"] in shapes]
        rep = {"plan": plan, "parts": lines, "solids": len(lines), "finished": len(done), "kept": [q["i"] for q in lines if q["state"] == "kept"],
               "prongs_lowered": sum(q.get("tip") in ("ball", "rounded", "flat", "bent") for q in lines),
               "seats": sum(q.get("seats", 0) for q in done), "seats_left": sum(q.get("seats_left", 0) for q in done),
               "rounded_mm": round(sum(q.get("rounded_mm", 0) for q in done), 1), "sharp_mm": round(sum(q.get("sharp_mm", 0) for q in lines), 1),
               "faces": w["faces"], "xform": w["xform"], "rhino": {"version": version, "problems": problems},
               "seconds": round(time.time() - t0, 1), "view": view, "shapes": shapes}
        log.info("[multisolid] %d of %d parts finished, %.1f of %.1f mm of sharp edge rounded, %d prongs lowered in %.0fs", len(done), len(lines),
                 rep["rounded_mm"], rep["sharp_mm"], rep["prongs_lowered"], rep["seconds"])
        return rep
    finally:
        if keep_folder is None:
            shutil.rmtree(folder, ignore_errors=True)


def for_main_page(src: str, dst: str, height: float, layer_heights: dict | None = None, cut_seats: bool = True, drop_curves: bool = False, remove=(), turn=None) -> dict:
    """The file behind the tick box "Multi-solid" of the main page: the work of the page /multi with the suggested plan and the
    prong heights typed on the main page. Returns what that page shows about it (report["nurbs"])."""
    from . import parser
    from .preview import quick_check
    _, parts, _ = parser.load(src)
    stones = {g.layer or "": {"height": float((layer_heights or {}).get(g.layer, height))} for g in parts if g.kind == "GEM"}
    r = make(src, dst, {"stones": stones}, drop_curves=drop_curves, cut_seats=cut_seats, version=7, remove=remove, turn=turn)
    c = quick_check(dst)
    return {"engine": "multisolid", "separate": True, "step": False, "solids": c["metal_solids"], "open": c["open"], "domed": r["prongs_lowered"], "flat": 0,
            "extended": 0, "beads": 0, "rim_edges": 0, "joined": None, "failed": r["kept"], "invalid": [], "mesh_only": [],
            "finished": r["finished"], "rounded_mm": r["rounded_mm"], "sharp_mm": r["sharp_mm"], "seats": sum(1 for q in r["parts"] if q.get("seats")),
            "seconds": r["seconds"], "brep3dm": {"objects": c["metal_solids"] + c["metal_other"], "faces": r["faces"], "solid": c["metal_solids"], "open": [],
                                                  "invalid": [], "failed": []}}
