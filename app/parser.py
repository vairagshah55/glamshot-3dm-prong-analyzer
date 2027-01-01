"""Read a .3dm, extract meshes (in mm) and classify objects into GEMS / PRONGS / STATIC."""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib
import os
import re
import threading
import time
import numpy as np
import rhino3dm
import trimesh
from . import shading
from .logging_setup import get_logger

log = get_logger()

GEM_KW = ("gem", "diamond", "stone", "round", "princess", "oval", "emerald", "pear",
          "marquise", "baguette", "brilliant", "cut")
PRONG_KW = ("prong", "claw", "bead", "setting", "head", "tab")
NOT_GEM_KW = ("metal", "shank", "band", "ring", "bezel", "prong", "claw", "gold", "silver", "platinum")
NOT_PRONG_KW = ("bezel", "shank", "band", "gem", "diamond", "stone")
HOLDS_STONES = (r"stone (holder|row)", r"\bcollet", r"\brow\b")      # metal that carries stones, as named in the multi-solid file: no stone, no prong

_MM_PER_UNIT = {
    "Millimeters": 1.0, "Centimeters": 10.0, "Decimeters": 100.0, "Meters": 1000.0,
    "Inches": 25.4, "Feet": 304.8, "Yards": 914.4, "Microns": 0.001, "Mils": 0.0254,
}


def mm_per_unit(model: rhino3dm.File3dm) -> float:
    name = model.Settings.ModelUnitSystem.name
    if name in _MM_PER_UNIT:
        return _MM_PER_UNIT[name]
    if name == "None":
        log.warning("[parser] file has no unit system set; assuming Millimeters")
        return 1.0
    raise ValueError(f"Unsupported .3dm unit system: {name!r}. Convert the file to Millimeters, Centimeters, Meters, Inches, or Feet.")


_CACHE: dict = {}            # file sha1 -> {object id str: (mesh|None, native)}; avoids re-tessellating
_CACHE_MAX = 1
TESS_DEFLECTION_MM = 0.01    # chord error for tessellated NURBS
FINE_DEFLECTION_MM = 0.002   # the same for metal about to be smoothed (see fine_meshes),
FINE_ANGLE = 0.08            # and the most one facet may turn against the next, in radians


@dataclass
class Part:
    index: int                      # position in model.Objects
    obj_id: object
    name: str
    layer: str
    mesh: trimesh.Trimesh | None    # in mm, or None if no mesh could be obtained
    kind: str = "STATIC"            # GEM | PRONG | STATIC
    is_mesh_native: bool = False
    color: int | None = None        # display colour from the file (0xRRGGBB)
    claw: bool = False              # a PRONG found as a long curved claw (see _is_claw)


def _rh_mesh_to_trimesh(m, scale, surface: bool = False) -> trimesh.Trimesh | None:
    nv, nf = len(m.Vertices), m.Faces.Count
    if nv == 0 or nf == 0:
        return None
    v = np.array([[p.X, p.Y, p.Z] for p in (m.Vertices[i] for i in range(nv))], float) * scale
    tris = []
    for i in range(nf):
        f = m.Faces[i]
        a, b, c, d = f
        tris.append((a, b, c))
        if d != c:
            tris.append((a, c, d))
    out = trimesh.Trimesh(v, np.array(tris), process=False)
    if surface and len(m.Normals) == nv:                    # Rhino's own directions of the surface at every point
        n = np.array([[q.X, q.Y, q.Z] for q in (m.Normals[i] for i in range(nv))], float)
        shading.attach(out, shading.corners(v, out.faces, n))
    return out


def _extract_cached_brep_mesh(geom, scale) -> tuple[trimesh.Trimesh | None, int, int]:
    """Return (concatenated mesh or None, faces_with_mesh, total_faces). Only accepts complete face coverage."""
    n_faces = len(geom.Faces)
    parts = []
    for i in range(n_faces):
        for mt in (rhino3dm.MeshType.Render, rhino3dm.MeshType.Any):
            try:
                fm = geom.Faces[i].GetMesh(mt)
            except Exception:
                fm = None
            if fm is not None and len(fm.Vertices):
                t = _rh_mesh_to_trimesh(fm, scale, surface=True)
                if t is not None:
                    parts.append(t)
                break
    if n_faces > 0 and len(parts) == n_faces:
        dirs = [t.metadata.get(shading.KEY) for t in parts]
        m = trimesh.util.concatenate(parts)
        m.metadata.pop(shading.KEY, None)
        m.merge_vertices(merge_tex=True, merge_norm=True)
        if all(d is not None for d in dirs) and sum(map(len, dirs)) == len(m.faces):
            m.metadata[shading.KEY] = np.concatenate(dirs)
        return m, len(parts), n_faces
    return None, len(parts), n_faces


def _subd_mesh(geom, scale) -> trimesh.Trimesh | None:
    """A SubD stores only its control cage; one subdivision step brings the cage to within microns of the smooth shape
    on a dense model, more steps are used on a coarse one."""
    sd = geom.Duplicate()
    steps = 1 if sd.FaceCount > 20000 else 2 if sd.FaceCount > 4000 else 3
    if not sd.Subdivide(steps):
        log.warning("[parser] SubD could not be subdivided; showing its control cage")
        sd = geom
    cage = rhino3dm.Mesh.CreateFromSubDControlNet(sd, False)
    return _rh_mesh_to_trimesh(cage, scale) if cage is not None else None


def _fitted(brep) -> bool:
    """Is this metal that was already finished here: many free-form faces with dense control points? Its large faces hold
    rounded edges and plain areas at once and need more triangles to be shown as they are. CAD parts are meshed as ever."""
    if len(brep.Faces) < 20:
        return False
    n = 0
    for i in range(len(brep.Faces)):
        s = brep.Faces[i].UnderlyingSurface().ToNurbsSurface()      # from a file it comes as a plain Surface, whatever it is
        if s is None or s.IsRational or s.OrderU != 4 or s.OrderV != 4:
            return False
        n += s.Points.CountU * s.Points.CountV
    return n > 1000 * len(brep.Faces)


def geometry_to_mesh(geom, scale) -> tuple[trimesh.Trimesh | None, bool]:
    """Return (mesh in mm, native_mesh_flag). Uses cached render meshes for Breps/Extrusions."""
    if isinstance(geom, rhino3dm.Mesh):
        return _rh_mesh_to_trimesh(geom, scale), True
    if isinstance(geom, rhino3dm.SubD):
        return _subd_mesh(geom, scale), True
    if isinstance(geom, rhino3dm.Extrusion):
        geom = geom.ToBrep(True)
    if isinstance(geom, rhino3dm.Brep):
        m, got, n_faces = _extract_cached_brep_mesh(geom, scale)
        if m is not None:
            return m, False
        if got:
            log.warning("[parser] Brep has partial cached render meshes (%d/%d faces); retessellating full Brep", got, n_faces)
        # No (or incomplete) cached render meshes ("Save Small" file): tessellate the whole NURBS Brep with OpenCascade.
        try:
            from . import tessellate
            t = tessellate.tessellate(geom, TESS_DEFLECTION_MM / scale, fine_light=_fitted(geom))
            if t is not None:
                t.vertices *= scale
                return t, False
        except Exception as e:
            log.warning("[parser] OpenCascade tessellation failed: %s", e)
    return None, False


def _layer_name(model, attrs) -> str:
    try:
        return model.Layers[attrs.LayerIndex].Name or ""
    except Exception:
        return ""


def _color(model, a) -> int | None:
    """Colour Rhino would show: object colour, layer colour or render-material diffuse, per the object's sources."""
    try:
        layer = model.Layers[a.LayerIndex]
        src = int(a.ColorSource)
        rgb = tuple(layer.Color)
        if src == 1:
            rgb = tuple(a.ObjectColor)
        elif src == 2 and a.MaterialIndex >= 0:
            d = tuple(model.Materials[a.MaterialIndex].DiffuseColor)
            if d[:3] != (255, 255, 255):
                rgb = d
        return (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
    except Exception:
        return None


def _has(text: str, kws) -> bool:
    t = text.lower()
    return any(re.search(k, t) for k in kws)


def _looks_like_gem(mesh: trimesh.Trimesh) -> bool:
    """Heuristic: closed, small, compact, with a dominant flat facet (table)."""
    if mesh is None or not mesh.is_watertight:
        return False
    ext = mesh.extents
    if ext.max() > 25 or ext.min() < 0.3:
        return False
    c = mesh.centroid
    _, _, vt = np.linalg.svd(mesh.vertices - c, full_matrices=False)
    axis = vt[2]
    cos = np.abs(mesh.face_normals @ axis)
    flat = cos > 0.995
    return mesh.area_faces[flat].sum() / mesh.area > 0.08 and mesh.extents.max() / mesh.extents.min() < 3.5


def _xform_matrix(xf, scale) -> np.ndarray:
    M = np.array(xf.ToFloatArray(True), float).reshape(4, 4)
    M[:3, 3] *= scale                      # meshes are in mm, translation is in model units
    return M


def _instance_mesh(model, ref, scale, cache, depth=0):
    """Mesh of a block instance: its definition's objects, placed with the instance transform."""
    idef = model.InstanceDefinitions.FindId(ref.ParentIdefId)
    if idef is None or depth > 4:
        return None
    ms = []
    for oid in idef.GetObjectIds():
        ob = model.Objects.FindId(oid)
        if ob is None:
            continue
        g = ob.Geometry
        if isinstance(g, rhino3dm.InstanceReference):
            m = _instance_mesh(model, g, scale, cache, depth + 1)
        else:
            key = str(ob.Attributes.Id)
            if key not in cache:
                cache[key] = geometry_to_mesh(g, scale)
            m = cache[key][0]
            m = m.copy() if m is not None else None
        if m is not None:
            ms.append(m)
    if not ms:
        return None
    dirs = [shading.of(m) for m in ms]
    m = trimesh.util.concatenate(ms)
    m.metadata.pop(shading.KEY, None)
    if all(d is not None and d.ndim == 3 for d in dirs):
        m.metadata[shading.KEY] = np.concatenate(dirs)
    return shading.moved(m, _xform_matrix(ref.Xform, scale))


def _f32(mesh):
    """Coordinates at single precision, exactly as the disk cache stores them, so a file gives the same mesh whether
    it was just tessellated or read back from the cache (results used to differ between the two)."""
    if mesh is None:
        return None
    out = trimesh.Trimesh(np.asarray(mesh.vertices, np.float32).astype(np.float64), np.asarray(mesh.faces), process=False)
    if shading.of(mesh) is not None:
        out.metadata[shading.KEY] = shading.of(mesh)
    return out


def _worker(args):
    """Process-pool worker: re-read the file and mesh a slice of its objects."""
    path, idxs = args
    model = rhino3dm.File3dm.Read(path)
    scale = mm_per_unit(model)
    out = []
    for i in idxs:
        ob = model.Objects[i]
        try:
            m, native = geometry_to_mesh(ob.Geometry, scale)
        except Exception:
            m, native = None, False
        out.append((str(ob.Attributes.Id), None if m is None else (m.vertices, m.faces, m.metadata.get(shading.KEY)), native))
    return out


def _prewarm(path, model, cache, min_items=24):
    """Tessellate every plain-geometry object in parallel processes (the slow step for 'Save Small' files)."""
    todo = []
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        if str(ob.Attributes.Id) in cache or isinstance(ob.Geometry, rhino3dm.InstanceReference):
            continue
        todo.append(i)
    if len(todo) < min_items:
        return
    from concurrent.futures import ProcessPoolExecutor
    from .resources import worker_count
    n = worker_count()
    if n == 0:                                # low memory / few cores: the serial path below is safer
        return
    chunks = [todo[k::n * 4] for k in range(n * 4)]
    try:
        with ProcessPoolExecutor(max_workers=n) as ex:
            for res in ex.map(_worker, [(path, c) for c in chunks if c]):
                for key, vf, native in res:
                    cache[key] = (None if vf is None else _f32(trimesh.Trimesh(vf[0], vf[1], process=False, metadata={shading.KEY: vf[2]})), native)
    except Exception:
        pass                                  # serial path below fills whatever is missing


def _fine_worker(args):
    """Process-pool worker: mesh the exact surfaces of some objects finely (mm)."""
    path, idxs, scale = args
    from . import tessellate
    model = rhino3dm.File3dm.Read(path)
    out = []
    for i in idxs:
        g = model.Objects[i].Geometry
        try:
            if isinstance(g, rhino3dm.Extrusion):
                g = g.ToBrep(True)
            for f in (1.0, 1.5, 2.0):                          # a slightly coarser mesh sometimes closes where a fine one does not
                m = tessellate.tessellate(g, f * FINE_DEFLECTION_MM / scale, min(f, 1.5) * FINE_ANGLE)
                if m is not None and m.is_watertight:
                    break
            out.append((i, None if m is None else (np.asarray(m.vertices) * scale, np.asarray(m.faces))))
        except Exception as e:
            log.warning("[parser] object %d could not be meshed finely: %s", i, e)
            out.append((i, None))
    return out


def fine_meshes(path: str, model, parts: list, scale: float) -> dict:
    """{part index: fine mesh in mm} for the metal parts with exact surfaces. The ordinary mesh has flat facets up to
    0.3 mm wide, which stay visible as waves when the metal is smoothed. A part whose fine mesh is not at least as sound
    as its ordinary one is left out."""
    todo = [p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)
            and isinstance(model.Objects[p.index].Geometry, (rhino3dm.Brep, rhino3dm.Extrusion))]
    if not todo:
        return {}
    from .resources import worker_count
    ids = [p.index for p in sorted(todo, key=lambda p: -len(p.mesh.faces))]
    n = worker_count() if len(ids) >= 8 else 0
    got: list = []
    if n >= 2:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=n) as ex:
                for res in ex.map(_fine_worker, [(path, ids[k::n * 3], scale) for k in range(n * 3) if ids[k::n * 3]]):
                    got += res
        except Exception as e:
            log.warning("[parser] fine meshing in worker processes failed (%s); doing it here", e)
            got = []
    if not got:
        got = _fine_worker((path, ids, scale))
    out = {}
    from . import extend as ext
    old = {p.index: p.mesh for p in todo}
    for i, vf in got:
        if vf is None:
            continue
        m, o = trimesh.Trimesh(vf[0], vf[1], process=False), old[i]
        try:
            if np.abs(m.bounds - o.bounds).max() > 0.05 or abs(m.volume - o.volume) > 0.02 * abs(o.volume) + 1e-3:
                raise ValueError("size differs")
            if not m.is_watertight:
                ext._solid(m)
        except Exception as e:
            log.info("[parser] object %d keeps its ordinary mesh (%s)", i, e)
            continue
        out[i] = m
    return out


CACHE_VERSION = 4            # bump when tessellation/classification-relevant meshing changes
CACHE_DIR = os.environ.get("PRONG_CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache"))


def _disk_path(sha: str) -> str:
    return os.path.join(CACHE_DIR, f"{sha}.v{CACHE_VERSION}.npz")


def _disk_load(sha: str, cache: dict) -> None:
    p = _disk_path(sha)
    if not os.path.exists(p):
        return
    try:
        with np.load(p, allow_pickle=False) as z:
            keys, native, empty = z["keys"], z["native"], set(z["empty"].tolist())
            for k, nat in zip(keys.tolist(), native.tolist()):
                if k in empty:
                    cache[k] = (None, False)
                else:
                    m = trimesh.Trimesh(z["v_" + k], z["f_" + k], process=False)
                    if "n_" + k in z.files:
                        m.metadata[shading.KEY] = z["n_" + k]
                    cache[k] = (m, bool(nat))
    except Exception:
        cache.clear()                          # corrupt/old cache: just rebuild


def _disk_save(sha: str, cache: dict) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        arrays, keys, native, empty = {}, [], [], []
        for k, (m, nat) in cache.items():
            keys.append(k)
            native.append(nat)
            if m is None:
                empty.append(k)
            else:
                arrays["v_" + k] = np.asarray(m.vertices, np.float32)
                arrays["f_" + k] = np.asarray(m.faces, np.uint32)
                if m.metadata.get(shading.KEY) is not None:
                    arrays["n_" + k] = m.metadata[shading.KEY]
        tmp = f"{_disk_path(sha)}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(tmp, keys=np.array(keys), native=np.array(native), empty=np.array(empty, dtype=str), **arrays)
        os.replace(tmp, _disk_path(sha))
        # keep the folder small: newest 5 files
        files = sorted((os.path.join(CACHE_DIR, f) for f in os.listdir(CACHE_DIR) if f.endswith(".npz")),
                       key=os.path.getmtime, reverse=True)
        for f in files[5:]:
            os.remove(f)
    except Exception:
        pass                                   # a cache failure must never break processing


def load(path: str):
    t0 = time.time()
    with open(path, "rb") as fh:
        sha = hashlib.sha1(fh.read()).hexdigest()
    model = rhino3dm.File3dm.Read(path)
    if model is None:
        raise ValueError("Could not read .3dm file")
    scale = mm_per_unit(model)
    mem_hit = sha in _CACHE
    if not mem_hit:
        while len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[sha] = {}
    cache = _CACHE[sha]
    disk_hit = False
    if not cache:
        _disk_load(sha, cache)
        disk_hit = bool(cache)
    n_before = len(cache)
    log.info("[parser] load %s | objs=%d scale=%.4g cache=%s (%d cached)",
             os.path.basename(path), len(model.Objects), scale,
             "mem" if mem_hit else ("disk" if disk_hit else "miss"), n_before)
    _prewarm(path, model, cache)
    parts: list[Part] = []
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        a = ob.Attributes
        if a.IsInstanceDefinitionObject:             # block definition geometry; only its instances are drawn
            parts.append(Part(i, a.Id, a.Name or "", _layer_name(model, a), None, "HIDDEN"))
            continue
        g = ob.Geometry
        key = str(a.Id)
        if key not in cache:
            if isinstance(g, rhino3dm.InstanceReference):
                cache[key] = (_f32(_instance_mesh(model, g, scale, cache)), False)
            else:
                m_new, nat_new = geometry_to_mesh(g, scale)
                cache[key] = (_f32(m_new), nat_new)
        mesh, native = cache[key]
        parts.append(Part(i, a.Id, a.Name or "", _layer_name(model, a), mesh, "STATIC", native, _color(model, a)))
    if len(cache) != n_before:
        _disk_save(sha, cache)
    classify(parts)
    counts = {k: sum(1 for p in parts if p.kind == k) for k in ("GEM", "PRONG", "STATIC", "HIDDEN")}
    log.info("[parser] done in %.2fs | %s", time.time() - t0, counts)
    return model, parts, scale


def _pca_extents(mesh) -> np.ndarray:
    """Size along the mesh's own principal axes, so a tilted prong still reads as long and thin."""
    v = np.asarray(mesh.vertices, float)
    c = v - v.mean(0)
    _, vec = np.linalg.eigh(np.cov(c.T))
    q = c @ vec
    return q.max(0) - q.min(0)


CLAW_MAX_THICK_MM = 2.0      # a claw is a thin bar, however far it sweeps
CLAW_MAX_LENGTH_MM = 15.0


def _is_claw(mesh, ext, gems, frames: dict) -> bool:
    """A long curved claw: it sweeps up from under a stone and ends as one small free tip over that stone's girdle.
    Its bounding box is too fat for the straight-prong rule, so it is told apart by that tip: what stands above the
    girdle is a single small piece beside the stone (a bezel, rail or gallery is wide there, or never gets that high).
    frames: cache {gem position: GemFrame or None}."""
    if ext[0] > CLAW_MAX_THICK_MM or ext[2] > CLAW_MAX_LENGTH_MM:
        return False
    from . import geometry_engine as ge
    v = np.asarray(mesh.vertices, float)
    lo, hi = mesh.bounds
    for k, g in enumerate(gems):
        gb = g.mesh.bounds
        if not (np.all(lo <= gb[1] + 1.5) and np.all(hi >= gb[0] - 1.5)):
            continue
        if k not in frames:
            try:
                frames[k] = ge.analyze_gem(g.mesh)
            except Exception:
                frames[k] = None
        f = frames[k]
        if f is None:
            continue
        rel = v - f.center
        h = rel @ f.normal
        up = h > f.girdle_h + 0.15
        if not up.any() or h.max() < f.girdle_h + 0.3 or h.min() > f.girdle_h - 0.5:
            continue                                              # no tip over the girdle, or nothing below it
        q = rel[up] - np.outer(h[up], f.normal)
        rad = np.linalg.norm(q, axis=1)
        if rad.min() > f.radius + 0.8 or rad.max() < 0.6 * f.radius:
            continue                                              # not at the stone's edge
        if np.linalg.norm(q.max(0) - q.min(0)) <= max(1.2, 0.6 * f.radius):
            return True
    return False


def classify(parts: list[Part]) -> None:
    for p in parts:
        label = f"{p.layer} {p.name}"
        if p.mesh is None or p.kind == "HIDDEN":
            continue
        if _has(label, GEM_KW) and not _has(label, PRONG_KW) and not _has(p.name or "", HOLDS_STONES):
            p.kind = "GEM"
        elif _has(label, PRONG_KW):
            p.kind = "PRONG"
    # geometric gem fallback only when no gem is identified by name (avoids clasp/hardware false positives)
    named_gems = any(p.kind == "GEM" for p in parts)
    for p in parts:
        if not named_gems and p.kind == "STATIC" and p.mesh is not None and _looks_like_gem(p.mesh) and not _has(f"{p.layer} {p.name}", NOT_GEM_KW):
            p.kind = "GEM"
    gems = [p for p in parts if p.kind == "GEM"]
    frames: dict = {}
    for p in parts:
        if p.kind != "STATIC" or p.mesh is None or not gems or _has(f"{p.layer} {p.name}", NOT_PRONG_KW) or _has(p.name or "", HOLDS_STONES):
            continue
        ext = np.sort(_pca_extents(p.mesh))
        if ext[2] / max(ext[0], 1e-6) < 2.0:                      # not elongated
            continue
        if ext[1] > 2.5:                                          # too fat for a straight prong: a curved claw?
            if _is_claw(p.mesh, ext, gems, frames):
                p.kind, p.claw = "PRONG", True
            continue
        for g in gems:
            gb = g.mesh.bounds
            pb = p.mesh.bounds
            pad = 1.5
            if np.all(pb[0] <= gb[1] + pad) and np.all(pb[1] >= gb[0] - pad):
                p.kind = "PRONG"
                break
