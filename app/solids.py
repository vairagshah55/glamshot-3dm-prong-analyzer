"""Exact work on one CAD solid at a time, on the file's own surfaces (no mesh in between).

Used by the multi-solid route (app/multisolid.py): every metal part of the ring stays its own closed polysurface; only
its sharp edges get a true rolling-ball fillet and only its prong tip is lowered. All faces that need no work keep the
designer's surfaces exactly."""
from __future__ import annotations
import dataclasses
import numpy as np
import trimesh

from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_REVERSED, TopAbs_FORWARD
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _EdgeFaces

from .jobs import work_time
from .logging_setup import get_logger

log = get_logger()

SEAT_MM = 0.04                         # an edge a stone rests on only loses its sharpness
LOOSE_MM = 0.012                       # surfaces may miss each other by this much at a corner, not more
FREE, BURIED, FLUSH = 0, 1, 2          # what lies around an edge sample: air, another part, another part level with it


def volume(shape) -> float:
    from .brepread import volume as v
    return v(shape)


def solids_of(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        out.append(TopoDS.Solid(ex.Current()))
        ex.Next()
    return out


def one_solid(shape):
    s = solids_of(shape)
    return s[0] if len(s) == 1 else None


def solid_count(shape) -> int:
    from .nurbs import _solid_count
    return _solid_count(shape)


def loosest(shape) -> float:
    """Largest gap (mm) OpenCascade allows itself at a corner or an edge. A shape can count as valid while its surfaces
    miss each other by that much, and in Rhino such a corner spoils the next step."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_VERTEX
    worst = 0.0
    for kind, cast in ((TopAbs_EDGE, TopoDS.Edge), (TopAbs_VERTEX, TopoDS.Vertex)):
        ex = TopExp_Explorer(shape, kind)
        while ex.More():
            worst = max(worst, BRep_Tool.Tolerance_s(cast(ex.Current())))
            ex.Next()
    return worst


def is_good(shape) -> bool:
    # validity first: meshing a wrecked shape (for its volume) can take forever
    return solid_count(shape) == 1 and BRepCheck_Analyzer(shape).IsValid() and volume(shape) > 0


def too_loose(shape, before=None) -> bool:
    """Whether a corner is looser than allowed, or than it was `before` the work (some files come like that)."""
    now = loosest(shape)
    return now > LOOSE_MM and (before is None or now > 1.2 * loosest(before))


def writable(shape, before=None) -> bool:
    """Whether the .3dm writer turns this shape into one valid closed Rhino polysurface, without new loose corners."""
    from . import brep3dm
    try:
        if too_loose(shape, before):
            return False
        b = brep3dm.shape_to_breps(shape)
        return len(b) == 1 and b[0].IsValid and b[0].IsSolid
    except Exception:
        return False


# ------------------------------------------------------------------ mesh with true surface normals
def shaded_mesh(shape, deflection: float = 0.004, angle: float = 0.12, clean: bool = True):
    """(vertices, faces, normals) of a shape. The normals come from the surfaces themselves, not from the triangles, so
    a viewer shades the part the way Rhino does. Vertices are not shared between faces: creases stay crisp."""
    if clean:
        BRepTools.Clean_s(shape)
    BRepMesh_IncrementalMesh(shape, deflection, False, angle, True)
    V, F, N, base = [], [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face(ex.Current())
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or not tri.NbTriangles():
            continue
        rev = face.Orientation() == TopAbs_REVERSED
        tr = loc.Transformation()
        nn = tri.NbNodes()
        v = np.empty((nn, 3))
        for k in range(nn):
            p = tri.Node(k + 1).Transformed(tr)
            v[k] = p.X(), p.Y(), p.Z()
        f = np.array([tri.Triangle(k + 1).Get() for k in range(tri.NbTriangles())], int).reshape(-1, 3) - 1
        if rev:
            f = f[:, ::-1]
        n = np.zeros((nn, 3))
        if tri.HasUVNodes():
            sl = BRepLProp_SLProps(BRepAdaptor_Surface(face, False), 1, 1e-9)
            for k in range(nn):
                uv = tri.UVNode(k + 1)
                sl.SetParameters(uv.X(), uv.Y())
                if sl.IsNormalDefined():
                    d = sl.Normal()
                    n[k] = d.X(), d.Y(), d.Z()
            if rev:
                n = -n
        # a pole (or a folded spot) has no usable surface normal there: fall back to the triangles around it
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        acc = np.zeros((nn, 3))
        for c in range(3):
            np.add.at(acc, f[:, c], fn)
        ln = np.linalg.norm(acc, axis=1, keepdims=True)
        acc = acc / np.maximum(ln, 1e-12)
        bad = (np.linalg.norm(n, axis=1) < 0.5) | ((n * acc).sum(1) < 0.3)
        n[bad] = acc[bad]
        V.append(v); N.append(n); F.append(f + base)
        base += nn
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3))
    return np.vstack(V), np.vstack(F), np.vstack(N)


def closed_mesh(shape, deflection: float = 0.004, angle: float = 0.15) -> trimesh.Trimesh:
    v, f, _ = shaded_mesh(shape, deflection, angle)
    if len(v) and not np.isfinite(v).all():                   # a wrecked face: drop it, the mesh is then not closed
        f = f[np.isfinite(v).all(1)[f].all(1)]
        v = np.nan_to_num(v)
    m = trimesh.Trimesh(v, f, process=False)
    m.merge_vertices(digits_vertex=6)
    m.update_faces(m.nondegenerate_faces())
    return m


class Field:
    """Signed distance to one closed part (negative inside), from a fine mesh of it."""

    def __init__(self, mesh: trimesh.Trimesh):
        # only the modules needed: `import vtk` also loads its display side, which is slow and not there on every server
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
        self.lo, self.hi = np.asarray(mesh.bounds[0]), np.asarray(mesh.bounds[1])
        pd, pts, ca = vtkPolyData(), vtkPoints(), vtkCellArray()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(mesh.vertices, float), deep=1))
        f = np.asarray(mesh.faces, np.int64)
        ca.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64), deep=1),
                   numpy_to_vtkIdTypeArray(np.ascontiguousarray(f).ravel(), deep=1))
        pd.SetPoints(pts)
        pd.SetPolys(ca)
        self._fn = vtkImplicitPolyDataDistance()
        self._fn.SetInput(pd)
        self._pd = pd

    def __call__(self, pts, far: float = 1.0) -> np.ndarray:
        """Exact near the part; points further than `far` from its box just get their distance to the box."""
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        from vtkmodules.vtkCommonCore import vtkDoubleArray
        p = np.atleast_2d(np.asarray(pts, float))
        out = np.linalg.norm(np.maximum(np.maximum(self.lo - p, p - self.hi), 0.0), axis=1)
        near = out < far
        if near.any():
            res = vtkDoubleArray()
            self._fn.FunctionValue(numpy_to_vtk(np.ascontiguousarray(p[near]), deep=1), res)
            out[near] = vtk_to_numpy(res)
        return out


# ------------------------------------------------------------------ edges
@dataclasses.dataclass
class EdgeInfo:
    edge: object
    length: float
    angle: float                       # degrees between the outward normals; > 0 convex (ridge), < 0 concave (valley)
    pts: np.ndarray                    # samples along the edge
    n1: np.ndarray
    n2: np.ndarray
    faces: tuple = ()


def _normal(face, edge, t, sl):
    pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
    if pc is None:
        return None
    uv = pc.Value(t)
    sl.SetParameters(uv.X(), uv.Y())
    if not sl.IsNormalDefined():
        return None
    n = sl.Normal()
    v = np.array([n.X(), n.Y(), n.Z()])
    return -v if face.Orientation() == TopAbs_REVERSED else v


def edges(shape, samples: int = 9) -> list[EdgeInfo]:
    """Every real edge between two different faces, with its signed angle measured along the whole edge."""
    m = _EdgeFaces()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    for k in range(1, m.Extent() + 1):
        e = TopoDS.Edge(m.FindKey(k))
        fs = []
        for x in m.FindFromIndex(k):
            if not any(x.IsSame(y) for y in fs):
                fs.append(TopoDS.Face(x))
        if BRep_Tool.Degenerated_s(e) or len(fs) != 2:
            continue
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        sgn = 1.0
        ex = TopExp_Explorer(fs[0].Oriented(TopAbs_FORWARD), TopAbs_EDGE)
        while ex.More():
            if ex.Current().IsSame(e):
                sgn = -1.0 if ex.Current().Orientation() == TopAbs_REVERSED else 1.0
                break
            ex.Next()
        if fs[0].Orientation() == TopAbs_REVERSED:
            sgn = -sgn
        sl = [BRepLProp_SLProps(BRepAdaptor_Surface(f, False), 1, 1e-9) for f in fs]
        P, N1, N2, A = [], [], [], []
        for q in np.linspace(0.04, 0.96, samples):
            t = a + q * (b - a)
            p, v = gp_Pnt(), gp_Vec()
            c.D1(t, p, v)
            if v.Magnitude() < 1e-12:
                continue
            n = [_normal(f, e, t, s) for f, s in zip(fs, sl)]
            if n[0] is None or n[1] is None:
                continue
            T = np.array([v.X(), v.Y(), v.Z()]) * (sgn / v.Magnitude())
            x = np.cross(n[0], n[1])
            ang = np.degrees(np.arctan2(np.linalg.norm(x), n[0] @ n[1]))
            A.append(ang if x @ T >= 0 else -ang)
            P.append((p.X(), p.Y(), p.Z())); N1.append(n[0]); N2.append(n[1])
        if P:
            out.append(EdgeInfo(e, float(GCPnts_AbscissaPoint.Length_s(c)), float(np.median(A)),
                                np.array(P), np.array(N1), np.array(N2), tuple(fs)))
    return out


def around(e: EdgeInfo, others: list, step: float = 0.03, reach: float = 0.0) -> np.ndarray:
    """FREE / BURIED / FLUSH for every sample of a convex edge, given the fields of the neighbouring parts. reach: how
    far down its faces a rounding would go. Where a neighbour begins before that, the edge is only a small step, and
    rounding it would dig a groove along the neighbour: that counts as FLUSH too."""
    b = e.n1 + e.n2
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    st = np.full(len(e.pts), FREE)
    if not others:
        return st
    d = lambda q: np.min([f(q) for f in others], axis=0)
    # the neighbour continues one of the two faces: metal right beside the edge, level with it or a little lower
    for a, c in ((e.n1, e.n2), (e.n2, e.n1)):
        down = np.einsum("ij,ij->i", a, c)[:, None] * c - a
        down = down / np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-9)
        for x in np.arange(0.6 * step, max(reach, 0.6 * step) + 1e-9, 0.02):
            st[d(e.pts + step * c + x * down) < 0] = FLUSH
    st[(d(e.pts + step * b) < 0) | (d(e.pts - 0.3 * step * b) < -0.6 * step)] = BURIED
    return st


# ------------------------------------------------------------------ meshes used only to check exact results
def manifold(shape_or_mesh, deflection: float = 0.004):
    """Closed manifold3d body of a shape, for volume checks of exact booleans. Pinholes the mesher leaves at
    needle-thin corners (a few microns) are welded shut. None when that is not possible."""
    import manifold3d as m3d
    m = shape_or_mesh if isinstance(shape_or_mesh, trimesh.Trimesh) else closed_mesh(shape_or_mesh, deflection)

    def build(t):
        t.update_faces(t.nondegenerate_faces())
        t.update_faces(t.unique_faces())
        t.remove_unreferenced_vertices()
        try:
            g = m3d.Manifold(m3d.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
            return g if g.volume() > 0 else None
        except Exception:
            return None

    for tol in (0.0, 1e-4, 1e-3, 5e-3, 2e-2):
        t = m.copy()
        if tol:                                                # weld only along the open border
            e = np.sort(t.edges, axis=1)
            u, cnt = np.unique(e, axis=0, return_counts=True)
            rim = np.unique(u[cnt != 2])
            if len(rim):
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                pr = _tree(t.vertices[rim]).query_pairs(tol, output_type="ndarray")
                if len(pr):
                    k, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (len(rim),) * 2), False)
                    first = np.full(k, -1)
                    for i, l in enumerate(lab):
                        if first[l] < 0:
                            first[l] = rim[i]
                    to = np.arange(len(t.vertices))
                    to[rim] = first[lab]
                    t.faces = to[t.faces]
        g = build(t)
        if g is not None:
            return g
        t.fill_holes()
        g = build(t)
        if g is not None:
            return g
    return None


def _tree(p):
    from scipy.spatial import cKDTree
    return cKDTree(p)


# ------------------------------------------------------------------ steps that may never come back
class Hung(Exception):
    """This step hung or crashed OpenCascade in an earlier run of the same job."""


class _Steps:
    """OpenCascade sometimes loops forever, or crashes, in one boolean or fillet. A worker process notes every step
    before it takes it (`now`); the parent ends a worker that is stuck on one step and starts it again with that step on
    the list to skip. Steps that merely failed are remembered too, so the second run is quick."""

    def __init__(self):
        self.dir, self.skip, self.failed = None, set(), set()

    def start(self, folder: str):
        import os
        self.dir = folder
        read = lambda n: set(open(os.path.join(folder, n)).read().split()) if os.path.exists(os.path.join(folder, n)) else set()
        self.skip, self.failed = read("skip"), read("failed")

    def __call__(self, key, fn):
        """Run fn() as one step; None when it is known not to work."""
        import hashlib
        import os
        if self.dir is None:
            return fn()
        k = hashlib.sha1(repr(key).encode()).hexdigest()[:20]
        if k in self.skip or k in self.failed:
            return None
        now = os.path.join(self.dir, "now")
        with open(now, "w") as fh:
            fh.write(k)
        try:
            r = fn()
        finally:
            try:
                os.remove(now)
            except OSError:
                pass
        if r is None:
            self.failed.add(k)
            with open(os.path.join(self.dir, "failed"), "a") as fh:
                fh.write(k + "\n")
        return r


steps = _Steps()


def _sig(shape) -> tuple:
    """Rough fingerprint of a shape, the same in every process."""
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.TopAbs import TopAbs_VERTEX
    n, ex = [], None
    for t in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX):
        ex, k = TopExp_Explorer(shape, t), 0
        while ex.More():
            k += 1
            ex.Next()
        n.append(k)
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    lo, hi = b.CornerMin(), b.CornerMax()
    return (*n, *(round(float(x), 3) for p in (lo, hi) for x in (p.X(), p.Y(), p.Z())))


def _dense(e: EdgeInfo, step: float = 0.04) -> np.ndarray:
    c = BRepAdaptor_Curve(e.edge)
    n = int(np.clip(e.length / step, 12, 1500))
    return np.array([(lambda p: (p.X(), p.Y(), p.Z()))(c.Value(float(t)))
                     for t in np.linspace(c.FirstParameter(), c.LastParameter(), n)])


def only_near(old: trimesh.Trimesh, new: trimesh.Trimesh, line: np.ndarray, reach: float, tol: float = 0.012) -> bool:
    """True when `new` differs from `old` nowhere further than `reach` from the points `line`, and nowhere by more than
    `reach`. OpenCascade reports some wrecked solids as valid; this is what catches them."""
    from scipy.spatial import cKDTree
    if not len(new.faces) or not np.isfinite(new.vertices).all() or np.abs(new.vertices).max() > 1e4:
        return False
    if old.is_watertight and not new.is_watertight and manifold(new) is None:
        return False
    tree = cKDTree(line)
    for a, b in ((old, new), (new, old)):
        p = np.vstack([a.vertices, a.triangles_center])
        far = tree.query(p)[0] > reach
        p, far = p[np.isfinite(p).all(1)], far[np.isfinite(p).all(1)]
        d = np.abs(Field(b)(p))
        if (far.any() and d[far].max() > tol) or d.max() > reach + tol:
            return False
    return True


def _law(n_in: float, n_out: float, length: float, radius: float):
    """Radius along an edge that fades to almost nothing at its first (n_in) / last (n_out) end, over that many mm."""
    from OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d
    x = np.unique(np.r_[0, np.linspace(0, 1, 13), np.linspace(0, n_in / length, 5) if n_in else 0,
                        1 - (np.linspace(0, n_out / length, 5) if n_out else 0)])
    w = np.ones(len(x))
    for d, at in ((n_in, x * length), (n_out, (1 - x) * length)):
        if d:
            q = np.clip(at / d, 0, 1)
            w = np.minimum(w, 3 * q ** 2 - 2 * q ** 3)
    arr = Array1_gp_Pnt2d(1, len(x))
    for i, (t, r) in enumerate(zip(x, np.maximum(radius * w, 0.1 * radius))):
        arr.SetValue(i + 1, gp_Pnt2d(float(t), float(r)))
    return arr


def _trial(shape, assign: list, sig, old=None, line=None, fade: dict | None = None, guard=None):
    """The part with rolling-ball fillets assign = [(edge, radius)], all in one go. None when OpenCascade cannot do it,
    or when the result is not one good solid that is unchanged away from those edges (old: mesh of the part), or when
    guard(result) says no."""
    fade = fade or {}
    key = ("fillet", sig, sorted((*np.round(e.pts[len(e.pts) // 2], 3).tolist(), round(e.length, 3), round(float(r), 4), fade.get(id(e)) is not None)
                                 for e, r in assign))
    def run():
        s = _try_fillets(shape, assign, old, line or {}, fade)
        return s if s is not None and (guard is None or guard(s)) else None
    return steps(key, run)


def _try_fillets(shape, assign, old, line, fade):
    ends = lambda e: max(1.0, float(np.tan(np.radians(min(abs(e.angle), 150.0)) / 2)))
    try:
        base, same = _copy(shape)
        mk = BRepFilletAPI_MakeFillet(base)
        for e, r in assign:
            c = same(e.edge)
            if mk.Contour(c) == 0:                            # not already taken by a tangent neighbour
                f = fade.get(id(e))
                mk.Add(_law(f[0], f[1], e.length, r), c) if f and (f[0] or f[1]) else mk.Add(float(r), c)
        if mk.NbContours() == 0:
            return None
        mk.Build()
        if not mk.IsDone():
            return None
        s = mk.Shape()
        if not is_good(s):                                    # loose corners are judged later: some lie where the metal is put back
            return None
        if old is not None:                                   # edges OpenCascade took along count as asked for
            pts = [line[id(e)] for e, _ in assign]
            for c in range(1, mk.NbContours() + 1):
                for j in range(1, mk.NbEdges(c) + 1):
                    ce = BRepAdaptor_Curve(mk.Edge(c, j))
                    q = np.linspace(ce.FirstParameter(), ce.LastParameter(), int(np.clip(GCPnts_AbscissaPoint.Length_s(ce) / 0.05, 12, 1500)))
                    pts.append(np.array([(lambda p: (p.X(), p.Y(), p.Z()))(ce.Value(float(t))) for t in q]))
            reach = max(2.0 * r * ends(e) for e, r in assign) + 0.06
            if not only_near(old, closed_mesh(s, 0.01, 0.3), np.vstack(pts), reach, tol=0.03):
                return None
        return s
    except Exception:
        return None


def _copy(shape):
    """(a copy, function: edge of the shape -> the same edge of the copy). A fillet that fails can leave the shape it was
    tried on slightly damaged (tolerances of shared corners grow), and later ones then fail for no visible reason."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    c = BRepBuilderAPI_Copy(shape, False, False)
    return c.Shape(), lambda e: TopoDS.Edge(c.ModifiedShape(e))


def _light(shape, assign: list, sig) -> bool:
    """Quick look whether OpenCascade can do these fillets at all, without the thorough checks of _trial."""
    def run():
        try:
            base, same = _copy(shape)
            mk = BRepFilletAPI_MakeFillet(base)
            for e, r in assign:
                if mk.Contour(same(e.edge)) == 0:
                    mk.Add(float(r), same(e.edge))
            mk.Build()
            return True if mk.IsDone() and solid_count(mk.Shape()) == 1 and BRepCheck_Analyzer(mk.Shape()).IsValid() else None
        except Exception:
            return None
    return bool(steps(("light", sig, sorted((*np.round(e.pts[len(e.pts) // 2], 3).tolist(), round(e.length, 3), round(float(r), 4)) for e, r in assign)), run))


def round_crown(shape, top: list, rest: list, r_top: float, r_side: float, budget_s: float = 50.0, save=None, guard=None):
    """Small prongs cut from a bar: all edges around their tops together (as large as they take), then the upright
    corners and what else shows, one after the other, always in one common fillet so that corners close properly.
    Returns (shape, [(edge, radius or 0)])."""
    t0, sig = work_time(), _sig(shape)
    old = closed_mesh(shape, 0.01, 0.3)
    line = {id(e): _dense(e) for e in top + rest}
    best, done = shape, []
    for k in (1.0, 0.85, 0.7, 0.55, 0.4):
        if not top:
            break
        s = _trial(shape, [(e, k * r_top) for e in top], sig, old, line, guard=guard)
        if s is not None:
            best, done = s, [(e, k * r_top) for e in top]
            break
    if top and not done:                                      # one of them spoils it for the others
        best, res = round_edges(shape, top, 0.7 * r_top, budget_s=0.5 * budget_s, ladder=(1.0, 0.6), guard=guard)
        done = [(e, r) for e, r in res if r > 0]
    if done and save:
        save(best, round(sum(e.length for e, _ in done), 2))
    left = lambda: budget_s - (work_time() - t0)
    sound = list(done)                                         # what `best` holds; `done` may run ahead of it

    def settle():
        """Full check of everything added since the last time; on failure only what passes on its own is kept."""
        nonlocal best, done, sound
        if len(done) == len(sound):
            return
        s = _trial(shape, done, sig, old, line, guard=guard)
        if s is not None:
            best, sound = s, list(done)
            if save:
                save(best, round(sum(x.length for x, _ in sound), 2))
            return
        extra, done = done[len(sound):], list(sound)
        if len(extra) > 1 and left() > 0:
            for half in (extra[:len(extra) // 2], extra[len(extra) // 2:]):
                done = sound + half
                settle()

    def add(group):                                            # as many of them as go together with the rest; halves on failure
        if not group or left() < 0.25 * budget_s:
            return
        if _light(shape, done + group, sig):
            done.extend(group)
        elif len(group) > 1:
            add(group[:len(group) // 2])
            add(group[len(group) // 2:])

    for k in (1.0, 0.6):                                       # an edge that cannot be rounded even alone is not asked again
        todo = [e for e in rest if not any(e is x for x, _ in done)]
        add([(e, k * r_side) for e in todo if _light(shape, [(e, k * r_side)], sig)])
        settle()
    done = sound
    got = {id(e): r for e, r in done}
    return best, [(e, got.get(id(e), 0.0)) for e in top + rest]


def flat_tops(shape, up, low) -> list:
    """[(centre, normal, outline points, face)] of the flat faces that look along `up` and lie above low(points) > 0."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current())
        ex.Next()
        pts, nn, e2 = [], [], TopExp_Explorer(f, TopAbs_EDGE)
        sl = BRepLProp_SLProps(BRepAdaptor_Surface(f, False), 1, 1e-9)
        while e2.More():
            e = TopoDS.Edge(e2.Current())
            e2.Next()
            if BRep_Tool.Degenerated_s(e):
                continue
            c = BRepAdaptor_Curve(e)
            for t in np.linspace(c.FirstParameter(), c.LastParameter(), 12):
                q, n = c.Value(float(t)), _normal(f, e, float(t), sl)
                pts.append((q.X(), q.Y(), q.Z()))
                if n is not None:
                    nn.append(n)
        if not nn:
            continue
        pts, n = np.array(pts), np.mean(nn, axis=0)
        n /= np.linalg.norm(n)
        if n @ up < 0.93 or np.min(np.array(nn) @ n) < 0.985 or np.ptp(pts @ n) > 0.03 or np.median(low(pts)) < 0:
            continue
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        if g.Mass() > 0.02:
            c = g.CentreOfMass()
            out.append((np.array([c.X(), c.Y(), c.Z()]), n, pts, f))
    return out


class HeightMap:
    """Heights of a part seen along a direction (for walls and floors next to a small prong)."""

    def __init__(self, mesh: trimesh.Trimesh):
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkCommonCore import vtkPoints, reference
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        self.pd, pts, cells = vtkPolyData(), vtkPoints(), vtkCellArray()
        pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(mesh.vertices, np.float64), deep=1))
        f = np.ascontiguousarray(mesh.faces, np.int64)
        cells.SetData(ns.numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64), deep=1), ns.numpy_to_vtkIdTypeArray(f.ravel(), deep=1))
        self.pd.SetPoints(pts)
        self.pd.SetPolys(cells)
        self.at = vtkStaticCellLocator()
        self.at.SetDataSet(self.pd)
        self.at.BuildLocator()
        self.ref = reference

    def __call__(self, points, n, up: float = 0.3, down: float = 2.0) -> np.ndarray:
        """Height of the metal above/below each point along n; -down where there is none."""
        t, sub, x, pc, out = self.ref(0.0), self.ref(0), [0.0] * 3, [0.0] * 3, []
        for q in np.asarray(points):
            hit = self.at.IntersectWithLine(q + n * up, q - n * down, 1e-9, t, x, pc, sub)
            out.append(up - (up + down) * float(t) if hit else -down)
        return np.array(out)


def pillow(shape, tops: list, along, rise=0.0, reach: float = 0.17, fall: float = 0.15, guard=None):
    """Turn every flat small prong top into one smooth, pillow-shaped surface: full height in the middle, falling off
    towards all sides and more at the corners, so that it runs into the walls at a shallow angle. One surface per prong
    and no chain of tiny fillets, which OpenCascade can rarely close at this size.
    tops: from flat_tops(); along: direction of the row (the gap between twin prongs is square to it); rise: how much
    higher (+) or lower (-) than the flat top the middle should be, one number or one per top; fall: how far the pillow
    has dropped at the old outline.
    Returns (shape, [function(points) -> distance above that pillow])."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.collections import Array2_gp_Pnt
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from scipy.spatial import ConvexHull, cKDTree
    walls, done = HeightMap(closed_mesh(shape, 0.004, 0.15)), []
    rise = np.broadcast_to(np.asarray(rise, float), (len(tops),)).copy()
    for k, (c, n, pts, face) in enumerate(tops):                 # a higher middle needs some metal on top first
        if rise[k] > 0.005:
            t = fuse([shape, BRepPrimAPI_MakePrism(face, gp_Vec(*map(float, n * rise[k]))).Shape()])[0]
            if t is not None and is_good(t):
                shape = t
                continue
        rise[k] = min(rise[k], 0.0)
    for k, (c, n, pts, _) in enumerate(tops):
        a = np.asarray(along, float) - n * float(np.dot(along, n))
        a /= np.linalg.norm(a)
        b = np.cross(n, a)
        flat = lambda p: np.c_[(p - c) @ a, (p - c) @ b]
        q = flat(pts)
        mid = 0.5 * (q.max(0) + q.min(0))
        hull = ConvexHull(q)
        # one line per side of the outline; sides that are nearly one count as one
        sides = []
        for nx, ny, d in sorted({tuple(np.round(e, 6)) for e in hull.equations}, key=lambda e: e[2]):
            u = np.array([nx, ny])
            dist = -d - u @ mid
            if all(u @ v < 0.94 for v, _ in sides):
                sides.append((u, dist))
        U = np.array([u for u, _ in sides])
        d = np.array([x for _, x in sides])
        side = d.copy()
        for i, u in enumerate(U):                               # a side that is hollow (towards the stone) counts from its hollow
            t = np.array([-u[1], u[0]])
            w = (q - mid) @ t
            on = np.abs((q - mid) @ u - d[i]) < 0.02
            if on.sum() and np.ptp(w[on]) > 0.15:
                near = (w > w[on].min() + 0.03) & (w < w[on].max() - 0.03) & ((q - mid) @ u > 0)
                gap = d[i] - max(((q - mid) @ u)[near & (np.abs(w - np.median(w[on])) < 0.05)], default=d[i])
                d[i] -= 0.45 * max(gap, 0.0)
                side[i] -= max(gap, 0.0)
        if (d < 0.05).any():
            continue
        up = max(float(rise[k]), 0.0)
        power = 2.8 - 5.0 * up                                   # a raised one is rounder, not steeper
        for i, u in enumerate(U):                               # a wall that leans out further needs a gentler shoulder, or the two never meet
            t = np.array([-u[1], u[0]])
            lean = 0.5
            for x in (0.03, 0.05, 0.08):
                foot = np.array([mid + u * (side[i] + x) + t * w for w in (-0.05, 0.0, 0.05)])
                lean = max(lean, -float(np.median(walls(c + foot[:, :1] * a + foot[:, 1:] * b, n))) / x)
            best = 1.0
            for out in np.arange(1.0, 1.5, 0.025):              # pillow and wall should meet within 0.07 mm of the old outline
                deep = (fall + up) * out ** -power
                if deep - up < 0.04:                            # it must still pass below the old top there
                    break
                best = out
                if lean - power * deep / d[i] > (deep - up) / 0.07:
                    break
            d[i] *= best

        def height(p, floor, fall, mid=mid, U=U, d=d, top=float(rise[k]), up=up, power=power):
            t = ((np.maximum((p - mid) @ U.T, 0) / d) ** 5).sum(1) ** 0.2
            fall, floor = fall + up, floor + up
            z = np.where(t <= 1, fall * np.maximum(t, 1e-9) ** power, fall + power * fall * (t - 1))
            return top - (np.maximum(z, 1e-9) ** -6 + floor ** -6) ** (-1 / 6)

        lo, hi = q.min(0) - reach, q.max(0) + reach
        for j, (_, _, o, _) in enumerate(tops):                  # towards its twin only up to the middle of the gap
            if j != k:
                o = flat(o)
                e, at = cKDTree(q).query(o)
                i = int(np.argmin(e))
                if e[i] < 2.0 * reach:
                    m = 0.5 * (o[i] + q[at[i]])
                    ax = int(np.argmax(np.abs(o[i] - q[at[i]])))
                    if o[i][ax] > q[at[i]][ax]:
                        hi[ax] = min(hi[ax], m[ax])
                    else:
                        lo[ax] = max(lo[ax], m[ax])
        N = 25
        gu, gv = np.linspace(lo[0], hi[0], N), np.linspace(lo[1], hi[1], N)
        uv = np.array([(x, y) for x in gu for y in gv])
        at = c + uv[:, :1] * a + uv[:, 1:] * b
        rim = (uv[:, 0] < lo[0] + 1e-9) | (uv[:, 0] > hi[0] - 1e-9) | (uv[:, 1] < lo[1] + 1e-9) | (uv[:, 1] > hi[1] - 1e-9)
        metal = walls(at[rim], n)
        new = None
        for f in (fall, 0.8 * fall, 0.62 * fall):
            for floor in (0.32, 0.28, 0.24, 0.21, 0.18, 0.15):   # the cut must not end inside metal: that would leave a ledge
                z = height(uv, floor, f)
                if (z[rim] > metal + 0.01).all():
                    break
            else:
                continue
            P3 = at + z[:, None] * n
            arr = Array2_gp_Pnt(1, N, 1, N)
            for i in range(N):
                for j in range(N):
                    arr.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P3[i * N + j])))
            try:
                srf = GeomAPI_PointsToBSplineSurface(arr, 3, 5, GeomAbs_Shape.GeomAbs_C2, 0.002).Surface()
                new = cut(shape, BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(srf, 1e-6).Face(), gp_Vec(*map(float, n * 0.6))).Shape())
            except Exception:
                new = None
            if new is not None and is_good(new) and (guard is None or guard(new)):
                break
            new = None
        if new is None:
            log.info("[solids] small prong %d kept flat: no pillow fits it", k)
            if rise[k] > 0:                                      # then without the metal added on top of it
                t = cut(shape, BRepPrimAPI_MakePrism(tops[k][3], gp_Vec(*map(float, n * (rise[k] + 0.2)))).Shape())
                shape = t if is_good(t) else shape
            continue
        shape = new

        def above(p, c=c, a=a, b=b, n=n, lo=lo, hi=hi, height=height, floor=floor, f=f):
            q = np.c_[(p - c) @ a, (p - c) @ b]
            return np.where(((q > lo - 0.01) & (q < hi + 0.01)).all(1), (p - c) @ n - height(q, floor, f), 9.0)
        done.append(above)
    return shape, done


def round_edges(shape, picked: list, radius: float, budget_s: float = 40.0, ladder=(1.0, 0.7, 0.45), fade: dict | None = None, check: bool = True, guard=None):
    """Rolling-ball fillets on `picked` edges, as large as each one takes: all together first, then chain by chain so
    that one difficult corner does not cost the others. fade: {id(edge): (mm at its start, mm at its end)} over which
    the radius runs out to nothing. Returns (shape, [(edge, radius or 0)])."""
    if not picked:
        return shape, []
    t0, fade = work_time(), fade or {}
    old = closed_mesh(shape, 0.01, 0.3) if check else None      # trials: a coarser mesh is enough to spot a wreck
    line = {id(e): _dense(e) for e in picked} if check else {}
    sig = _sig(shape)
    attempt = lambda assign: _trial(shape, assign, sig, old, line, fade, guard)

    full = attempt([(e, radius * ladder[0]) for e in picked])
    if full is not None:
        return full, [(e, radius * ladder[0]) for e in picked]
    # tangent chains: edges that OpenCascade would round together anyway
    mk = BRepFilletAPI_MakeFillet(shape)
    chains = []
    for e in picked:
        c = mk.Contour(e.edge)
        if c == 0:
            try:
                mk.Add(float(radius), e.edge)
            except Exception:
                continue
            c = mk.Contour(e.edge)
            if c == 0:
                continue
            chains.append([])
        chains[c - 1].append(e)
    if len(chains) == 1 and len(ladder) == 1:
        return shape, [(e, 0.0) for e in picked]
    best, done = shape, []

    def grow(group, r):                                       # as many chains of `group` as go together; halves on failure
        nonlocal best
        if not group or work_time() - t0 > budget_s:
            return
        s = attempt([(c[0], q) for c, q in done] + [(c[0], r) for c in group])
        if s is not None:
            best = s
            done.extend((c, r) for c in group)
        elif len(group) > 1:
            h = len(group) // 2
            grow(group[:h], r)
            grow(group[h:], r)

    for k in ladder:
        grow([c for c in chains if not any(c is d for d, _ in done)], k * radius)
    got = {id(e): r for ch, r in done for e in ch}
    return best, [(e, got.get(id(e), 0.0)) for e in picked]


# ------------------------------------------------------------------ only the stretch of an edge that shows
def _runs(state: np.ndarray, step: float, shortest: float = 0.25):
    """[(first, last)] sample ranges that are not FLUSH, short interruptions and crumbs ignored."""
    ok = state != FLUSH
    k = max(1, int(round(0.12 / step)))
    i, n = 0, len(ok)
    while i < n:                                              # a flush speck shorter than ~0.12 mm is noise
        j = i
        while j < n and ok[j] == ok[i]:
            j += 1
        if not ok[i] and j - i <= k and i > 0 and j < n:
            ok[i:j] = True
        i = j
    out, i = [], 0
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            if (j - i) * step >= shortest and (state[i:j] == FREE).any():
                out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def soften(shape, others: list, radius: float, min_angle: float = 25.0, near_stone=None, budget_s: float = 60.0,
           partly: bool = True, shortest: float = 0.3, save=None, resume=None):
    """Round every sharp edge of a part that shows, on the part's own surfaces. Where an edge runs on level with a
    neighbouring part (flush) the metal is put back afterwards: a rounded edge there would leave a groove between the
    two. Edges inside other metal are left.
    partly: False leaves edges alone that are only partly free (the simple, always quick way).
    near_stone: function(points) -> distance to the nearest stone; an edge a stone rests on only gets a hairline radius.
    save: called with (shape, report, points) after every success, so that a job cut short still has its best result;
    resume: the last (shape, report, points) saved by an earlier run of the same job.
    Returns (shape, report)."""
    t0 = work_time()
    left = lambda: budget_s - (work_time() - t0)
    rep = {"sharp_mm": 0.0, "rounded_mm": 0.0, "flush_mm": 0.0, "tiny_mm": 0.0, "edges": 0, "smallest": None}
    items, small, level, asked = [], [], [], []                # items: (edge, points, free stretches); level: flush stretches
    for e in edges(shape):
        if e.angle < min_angle or e.length < 0.01 or (e.length < 0.06 and e.angle > 150):
            continue
        fine = _resample(e, int(np.clip(e.length / 0.05, 9, 400))) or e
        st = around(fine, others, reach=0.7 * radius)
        step = e.length / max(len(st), 1)
        if (st == FLUSH).sum() * step < min(0.6, 0.2 * e.length):   # touches a neighbour at one spot only
            st = np.where(st == FLUSH, FREE, st)
        cuts = np.r_[0, np.flatnonzero(np.diff(st)) + 1, len(st)]
        for i, j in zip(cuts[:-1], cuts[1:]):                  # a neighbour that crosses the edge is not level with it
            if st[i] == FLUSH and (j - i) * step < 0.35 and ((i > 0 and st[i - 1] == BURIED) or (j < len(st) and st[j] == BURIED)):
                st[i:j] = FREE
        rep["flush_mm"] += float((st == FLUSH).sum()) * step
        runs = _runs(st, step, shortest if (st == FLUSH).any() else 0.0) if (st == FREE).any() else []
        if (st == FLUSH).any():
            stops = [0] + [x for i, j in runs for x in (i, j + 1)] + [len(st)]
            level += [fine.pts[max(i - 1, 0):j + 1] for i, j in zip(stops[::2], stops[1::2]) if j > i and (st[i:j] == FLUSH).any()]
        if not runs:
            continue
        rep["edges"] += 1
        rep["sharp_mm"] += float((st == FREE).sum()) * step
        asked.append((fine.pts[st == FREE], step))
        whole = len(runs) == 1 and runs[0] == (0, len(st) - 1)
        if near_stone is not None and float(np.median(near_stone(fine.pts))) < 0.04:
            if whole:
                small.append(e)
            continue
        if whole or partly:
            items.append((e, fine.pts, [(fine.pts[max(i, 1):max(j, 2)], i > 0, j < len(st) - 1) for i, j in runs]))
    # crumbs: a short edge that no longer one continues is left as it is
    long_ = [p for e, p, _ in items if e.length >= shortest]
    ends = np.array([q for p in long_ for q in (p[0], p[-1])]) if long_ else np.full((1, 3), 1e9)
    ok = lambda e, p: e.length >= shortest or min(np.linalg.norm(ends - p[0], axis=1).min(), np.linalg.norm(ends - p[-1], axis=1).min()) < 0.03
    rep["tiny_mm"] = float(sum(t[0].length for t in items if not ok(*t[:2])))
    items = sorted([t for t in items if ok(*t[:2])], key=lambda t: -t[0].length)

    mesh, out, done, radii = closed_mesh(shape), shape, [], []   # done: points along every stretch that got rounded

    def rounded(new):
        """How much of the old sharp edge has no sharp edge in its place any more: measured, not added up."""
        now = [_dense(e, 0.02) for e in edges(new) if e.angle >= 0.8 * min_angle]
        t = _tree(np.vstack(now)) if now else None
        return float(sum(((t.query(p)[0] > 0.015).sum() if t is not None else len(p)) * step for p, step in asked if len(p)))

    if resume is not None:
        out, old, pts = resume
        done.append(pts)
        rep.update(rounded_mm=old["rounded_mm"], smallest=old["smallest"])
        radii.append(old["smallest"])
        seen = _tree(pts)
        new = lambda p: np.median(seen.query(p)[0]) > 0.05
        items = [t for t in items if new(np.vstack([f[0] for f in t[2]]))]
        small = [e for e in small if new(e.pts)]

    def take(new, pts, r):
        nonlocal out
        if new is None or not pts:
            return False
        m = closed_mesh(new)
        if not only_near(mesh, m, np.vstack(done + pts), 3.2 * radius + 0.1) or not writable(new, shape):
            return False
        out = new
        done.extend(pts)
        radii.append(r)
        rep["rounded_mm"] = rounded(new)
        rep["smallest"] = round(min(radii), 3)
        if save:
            save(out, {**rep, "seconds": round(work_time() - t0, 1)}, np.vstack(done))
        return True

    def same(group):                                           # the edges of `group` on the solid as it is by now
        now = [x for x in edges(out) if x.angle >= min_angle]
        found = []
        for e, *_ in group:
            t = _tree(_dense(e, 0.02))
            found.append([x for x in now if x.length < 1.05 * e.length + 0.01 and t.query(x.pts)[0].max() < 0.012])
        return found

    def go(group, r, budget):
        """Round these edges over their whole length, then put the flush stretches back."""
        found = same(group)
        ask = list({id(x): x for f in found for x in f}.values())
        s, res = round_edges(out, ask, r, budget_s=budget, ladder=(1.0, 0.7))
        got = {id(x): q for x, q in res if q > 0}
        hit = [t for t, f in zip(group, found) if f and any(id(x) in got for x in f)]
        if not hit:
            return []
        f = Field(closed_mesh(s, 0.01, 0.3))                   # OpenCascade also rounds the edges that continue these smoothly
        lines = [_dense(x) for x in edges(out) if x.angle > 5]
        lines = [p for p in lines if np.percentile(np.abs(f(p)), 90) > 0.08 * min(got.values())]
        if level:
            back = [run for run in level if np.percentile(f(run), 80) > 0.12 * min(got.values())]
            if back:                                           # straight pieces are quicker, one smooth pipe for each stretch works more often
                new = _restore(out, s, [q for run in back for q in _along(run, max(3.5 * r, 0.4), 1.5 * r)])
                if new is None:
                    tubes = [_tube(run, max(2.2 * r, 0.16)) for run in back]
                    new = _restore(out, s, tubes) if all(q is not None for q in tubes) else None
                s = new
        if not take(s, lines, min(got.values())):
            return []
        f = Field(closed_mesh(out, 0.01, 0.3))                # including the ones that came along
        return [t for t in open_ if any(t is h for h in hit) or np.median(np.abs(f(np.vstack([q[0] for q in t[2]])))) > 0.01]

    def work(group, r):
        if not group or left() < 3.0:
            return
        hit = go(group, r, max(5.0, 0.3 * left()))
        rest = [t for t in group if not any(t is h for h in hit)]
        if hit:
            open_[:] = [t for t in open_ if not any(t is h for h in hit)]
        if len(rest) > 1 and (hit or len(group) > 1):
            h = max(1, len(rest) // 2)
            work(rest[:h], r)
            work(rest[h:], r)

    open_ = list(items)
    work(list(items), radius)
    for k in (0.6, 0.35):                                      # what is left takes a smaller radius, or only a stretch of it
        for t in list(open_):
            if left() > 4.0:
                hit = go([t], k * radius, 6.0)
                open_[:] = [x for x in open_ if not any(x is h for h in hit)]
    for t in list(open_):
        for v in t[2] if partly else []:
            v = _short_of_corners(v)
            if v is None or left() < 4.0:
                continue
            s, res = _stretches(out, [v], radius, min_angle, 8.0)
            got = [(e, q) for e, q in res if q > 0]
            take(s, [_dense(e) for e, _ in got], min((q for _, q in got), default=0))
    if small:
        ring = [x for f in same([(e,) for e in small]) for x in f]
        s, res = round_edges(out, ring, min(SEAT_MM, radius), budget_s=10.0)
        got = [(e, q) for e, q in res if q > 0]
        take(s, [_dense(e) for e, _ in got], min((q for _, q in got), default=0))
    rep["seconds"] = round(work_time() - t0, 1)
    return out, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in rep.items()}


def _short_of_corners(t, d: float = 0.3):
    """The same stretch (points, stop at its start, stop at its end), ending short of its end corners too."""
    p, fa, fb = t
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if at[-1] < 4 * d:
        return None
    i, j = 0 if fa else int(np.searchsorted(at, d)), len(p) - 1 if fb else int(np.searchsorted(at, at[-1] - d))
    return (p[i:j + 1], True, True) if j - i >= 3 else None


def _along(pts: np.ndarray, radius: float, clear: float, longest: float = 5.0) -> list:
    """Overlapping cylinders that cover a line, with at least `clear` of room around it."""
    out, i = [], 0
    while i < len(pts) - 1:
        j = i + 1
        while j < len(pts) - 1:
            a, d = pts[i], pts[j + 1] - pts[i]
            n = np.linalg.norm(d)
            q = pts[i:j + 2] - a
            if n > longest or np.linalg.norm(q - np.outer(q @ d, d) / n ** 2, axis=1).max() > radius - clear:
                break
            j += 1
        d = pts[j] - pts[i]
        n = np.linalg.norm(d)
        if n > 1e-6:
            out.append(_slab(pts[i], d / n, radius, n + (0.02 if j < len(pts) - 1 else 0.05)))
        i = j
    return out


def _tube(pts, radius: float):
    """One pipe that follows a line, a little longer than it at both ends. None when OpenCascade cannot sweep it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipe
    from OCP.collections import Array1_gp_Pnt
    from OCP.GeomAbs import GeomAbs_Shape
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir
    p = [np.asarray(pts[0], float)]
    for q in pts[1:]:
        if np.linalg.norm(q - p[-1]) > 0.02:
            p.append(np.asarray(q, float))
    if len(p) < 2:
        return None
    a, b = p[1] - p[0], p[-1] - p[-2]
    p = [p[0] - 0.05 * a / np.linalg.norm(a)] + p + [p[-1] + 0.05 * b / np.linalg.norm(b)]
    if len(p) > 60:
        p = [p[k] for k in np.unique(np.linspace(0, len(p) - 1, 60).round().astype(int))]
    arr = Array1_gp_Pnt(1, len(p))
    for k, q in enumerate(p):
        arr.SetValue(k + 1, gp_Pnt(*map(float, q)))
    try:
        c = GeomAPI_PointsToBSpline(arr, 3, 5, GeomAbs_Shape.GeomAbs_C2, 0.003).Curve()
        at, d = gp_Pnt(), gp_Vec()
        c.D1(c.FirstParameter(), at, d)
        disc = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(at, gp_Dir(d)), float(radius))).Edge()).Wire()).Face()
        s = solids_of(BRepOffsetAPI_MakePipe(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(c).Edge()).Wire(), disc).Shape())
        return s[0] if len(s) == 1 and is_good(s[0]) else None
    except Exception:
        return None


def _stretches(shape, runs, radius, min_angle, budget_s):
    """Round only stretches of edges. At every stop a thin slice is taken out of the part, so that the edge really ends
    there, and put back afterwards. Returns (shape or None, [(edge, radius or 0)])."""
    base, keep = shape, []
    for pts, stop_a, stop_b in runs:
        if len(pts) < 3:
            continue
        for on, p, t in ((stop_a, pts[0], pts[0] - pts[1]), (stop_b, pts[-1], pts[-1] - pts[-2])):
            if not on:
                continue
            tool = _slab(p, t / max(np.linalg.norm(t), 1e-12), max(4 * radius, 0.4), 0.12)
            try:
                m = cut(base, tool)
            except Exception:
                return None, []
            if not is_good(m):
                return None, []
            base = m
            keep.append(tool)
    want, fade = [], {}
    cur = [x for x in edges(base) if x.angle >= min_angle]
    for pts, fa, fb in runs:
        if len(pts) < 3:
            continue
        fine = np.vstack([np.linspace(pts[i], pts[i + 1], 6)[:-1] for i in range(len(pts) - 1)] + [pts[-1:]])
        tree = _tree(fine)
        for x in cur:
            if any(x is y for y in want) or np.median(tree.query(x.pts)[0]) > 0.02 or x.length > 1.3 * len(pts) * np.linalg.norm(pts[1] - pts[0]) + 0.3:
                continue
            cx = BRepAdaptor_Curve(x.edge)
            ab = [np.array((lambda p: (p.X(), p.Y(), p.Z()))(cx.Value(t))) for t in (cx.FirstParameter(), cx.LastParameter())]
            stops = [q for q, on in ((pts[0], fa), (pts[-1], fb)) if on]
            d = min(0.5, 0.4 * x.length)
            fade[id(x)] = tuple(d if stops and min(np.linalg.norm(q - z) for q in stops) < 0.1 else 0.0 for z in ab)
            want.append(x)
    if not want:
        return None, []
    out, res = round_edges(base, want, radius, budget_s=budget_s, fade=fade, ladder=(1.0, 0.6))
    if all(r == 0 for _, r in res):                           # a fading radius is harder: plain ends
        out, res = round_edges(base, want, radius, budget_s=budget_s, ladder=(1.0, 0.6))
    if all(r == 0 for _, r in res):
        return None, []
    return (_restore(shape, out, keep) if keep else out), res


def _resample(e: EdgeInfo, n: int):
    """The same edge with n samples (positions and both normals)."""
    c = BRepAdaptor_Curve(e.edge)
    a, b = c.FirstParameter(), c.LastParameter()
    sl = [BRepLProp_SLProps(BRepAdaptor_Surface(f, False), 1, 1e-9) for f in e.faces]
    P, N = [], ([], [])
    for q in np.linspace(0.002, 0.998, n):
        t = a + q * (b - a)
        nn = [_normal(f, e.edge, t, s) for f, s in zip(e.faces, sl)]
        if nn[0] is None or nn[1] is None:
            continue
        p = c.Value(t)
        P.append((p.X(), p.Y(), p.Z()))
        N[0].append(nn[0])
        N[1].append(nn[1])
    return dataclasses.replace(e, pts=np.array(P), n1=np.array(N[0]), n2=np.array(N[1])) if len(P) > 2 else None


def _restore(original, worked, tools):
    """`worked` with everything inside `tools` as it was in `original`. Both are cut along the tools first and then
    glued along those cuts: joining them directly would mean intersecting surfaces with themselves, which takes
    OpenCascade ten times as long and sometimes never ends."""
    from OCP.BOPAlgo import BOPAlgo_GlueEnum
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.collections import List_TopoDS_Shape
    from .nurbs_polish import unify

    def op(cls, a, b, glue=None):
        x, y = List_TopoDS_Shape(), List_TopoDS_Shape()
        for q in a:
            x.Append(q)
        for q in b:
            y.Append(q)
        o = cls()
        o.SetArguments(x)
        o.SetTools(y)
        o.SetNonDestructive(True)
        o.SetFuzzyValue(1e-5)
        o.SetRunParallel(True)
        if glue is not None:
            o.SetGlue(glue)
        o.Build()
        return solids_of(o.Shape())

    def run():
        try:
            k, m = op(BRepAlgoAPI_Cut, [worked], tools), op(BRepAlgoAPI_Common, [original], tools)
            if not k or not m:
                return None
            r = op(BRepAlgoAPI_Fuse, k, m, BOPAlgo_GlueEnum.BOPAlgo_GlueShift)
            if len(r) != 1:
                return None
            u = unify(r[0])
            return u if is_good(u) else r[0] if is_good(r[0]) else None
        except Exception:
            return None
    return steps(("restore", _sig(original), _sig(worked), [_sig(t) for t in tools]), run)


def fuse(shapes: list, fuzzy: float = 1e-5, tidy: bool = True):
    """(one solid or None, edges along the new joins)."""
    r = steps(("fuse", fuzzy, [_sig(x) for x in shapes]), lambda: (lambda q: q if q[0] is not None else None)(_fuse(shapes, fuzzy, tidy)))
    return r or (None, [])


def _fuse(shapes: list, fuzzy: float, tidy: bool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.collections import List_TopoDS_Shape
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(shapes[0])
    for x in shapes[1:]:
        t.Append(x)
    op = BRepAlgoAPI_Fuse()
    op.SetArguments(a)
    op.SetTools(t)
    op.SetNonDestructive(True)
    op.SetFuzzyValue(fuzzy)
    op.SetRunParallel(True)
    op.Build()
    if not op.IsDone():
        return None, []
    s, seam = op.Shape(), [TopoDS.Edge(e) for e in op.SectionEdges()]
    if solid_count(s) != 1:
        return None, []
    ex = TopExp_Explorer(s, TopAbs_SOLID)
    s = TopoDS.Solid(ex.Current())
    if tidy:
        from .nurbs_polish import unify
        try:
            u = unify(s)
            if is_good(u):
                s = u
        except Exception:
            pass
    return s, seam


def plane_area(shape, point, normal) -> float:
    """Area of the faces of a shape that lie in a plane."""
    v, f, _ = shaded_mesh(shape, 0.003, 0.15)
    f = f[(np.abs((v - np.asarray(point)) @ np.asarray(normal)) < 1e-5)[f].all(1)]
    return float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2)


def stitch(pieces: list, planes: list, tol: float = 2e-4, quick: bool = False):
    """Join pieces that were cut apart by planes [(point, normal)]: their cut faces are left out and the rest is sewn
    along the cut lines. Quicker and safer than a boolean, because nothing has to be intersected again. None when the
    result is not one closed solid (a cut face was changed on one side only). quick: only find out whether it closes."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    P = [(np.asarray(c, float), np.asarray(n, float) / np.linalg.norm(n)) for c, n in planes]
    sew = BRepBuilderAPI_Sewing(tol)
    for s in pieces:
        ex = TopExp_Explorer(s, TopAbs_FACE)
        while ex.More():
            f = TopoDS.Face(ex.Current())
            ex.Next()
            pts, e2 = [], TopExp_Explorer(f, TopAbs_EDGE)
            while e2.More():
                e = TopoDS.Edge(e2.Current())
                e2.Next()
                if not BRep_Tool.Degenerated_s(e):
                    c = BRepAdaptor_Curve(e)
                    pts += [(lambda p: (p.X(), p.Y(), p.Z()))(c.Value(float(t))) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 5)]
            pts = np.array(pts)
            if len(pts) and any(np.abs((pts - c) @ n).max() < 1e-4 for c, n in P):
                continue
            sew.Add(f)
    sew.Perform()
    r = sew.SewedShape()
    ex, shells = TopExp_Explorer(r, TopAbs_SHELL), []
    while ex.More():
        shells.append(TopoDS.Shell(ex.Current()))
        ex.Next()
    if len(shells) != 1 or not BRep_Tool.IsClosed_s(shells[0]):
        return None
    if quick:
        return r
    s = BRepBuilderAPI_MakeSolid(shells[0]).Solid()
    if volume(s) < 0:
        s = TopoDS.Solid(s.Reversed())
    from .nurbs_polish import unify
    for t in (lambda: unify(s), lambda: s):
        try:
            u = t()
            if is_good(u) and writable(u):
                return one_solid(u) or u
        except Exception:
            pass
    return None


# ------------------------------------------------------------------ prong tips
def _section(mesh, origin, axis, near):
    """(centre, mean radius, smallest radius) of the loop of `mesh` cut by a plane that lies nearest to `near`."""
    sec = mesh.section(plane_origin=origin, plane_normal=axis)
    if sec is None:
        return None
    best = None
    for P in (np.asarray(l) for l in sec.discrete):
        if len(P) < 8 or np.linalg.norm(P[0] - P[-1]) > 1e-6:
            continue
        P = P[:-1]
        e = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        w = 0.5 * (e + np.roll(e, 1))
        c = (P * w[:, None]).sum(0) / w.sum()
        r = np.linalg.norm(P - c, axis=1)
        d = np.linalg.norm(c - near)
        if best is None or d < best[0]:
            best = (d, c, float((r * w).sum() / w.sum()), float(r.min()))
    return best[1:] if best else None


def stem(mesh, origin, normal):
    """Centre line of a prong at a plane: (point where it meets the plane, unit direction towards the tip, mean radius,
    smallest radius). None when the part has no single stem there."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    v = np.asarray(mesh.vertices)
    h = (v - o) @ n
    top = v[h > h.max() - 0.15].mean(0)
    near, cs = top, []
    for d in np.arange(max(h.max() - 0.45, 0.0), -0.65, -0.1):
        s = _section(mesh, o + n * d, n, near)
        if s is None or np.linalg.norm(s[0] - near) > 0.6:
            break
        cs.append(s[0])
        near = s[0]
    low = [c for c in cs if (c - o) @ n < 0.75] or cs
    if len(low) < 3:
        return None
    a = low[0] - low[-1]
    a = a / np.linalg.norm(a)
    if a @ n < 0.6:
        return None
    c = low[len(low) // 2]
    c = c + a * (((o - c) @ n) / (a @ n))
    s = _section(mesh, c - a * 0.3, a, c - a * 0.3)          # square to the stem, where the finished tip begins
    if s is None or s[1] > 1.5:
        return None
    return s[0] + a * (((o - s[0]) @ n) / (a @ n)), a, s[1], s[2]


def _slab(point, axis, radius: float, height: float):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, point)), gp_Dir(*map(float, axis))), float(radius), float(height)).Shape()


# Every boolean step below is non-destructive: otherwise OpenCascade widens tolerances in the shapes it is given, and one
# failed try spoils the part for all later ones.
def cut(shape, tool, fuzzy: float = 0.0):
    r = steps(("cut", _sig(shape), [_sig(x) for x in (tool if isinstance(tool, (list, tuple)) else [tool])]), lambda: _cut(shape, tool, fuzzy))
    if r is None:
        raise Hung("cut")
    return r


def _cut(shape, tool, fuzzy: float = 0.0):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.collections import List_TopoDS_Shape
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(shape)
    for x in (tool if isinstance(tool, (list, tuple)) else [tool]):
        t.Append(x)
    op = BRepAlgoAPI_Cut()
    op.SetArguments(a)
    op.SetTools(t)
    op.SetNonDestructive(True)
    if fuzzy:
        op.SetFuzzyValue(fuzzy)
    op.Build()
    if not op.IsDone():
        raise ValueError("cut failed")
    s = op.Shape()
    ex = TopExp_Explorer(s, TopAbs_SOLID)
    if ex.More() and solid_count(s) == 1:
        return TopoDS.Solid(ex.Current())
    return s


def stone_profile(mesh, center, normal):
    """Outline of a round stone from its tip to its table: [(distance from the axis, height along the axis)].
    None when the stone is not round: a turned seat would not fit it."""
    from scipy.spatial import ConvexHull
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    v = np.asarray(mesh.vertices, float) - np.asarray(center, float)
    h = v @ n
    flat = v - np.outer(h, n)
    r = np.linalg.norm(flat, axis=1)
    a = flat[int(np.argmax(r))] / r.max()
    outline = ConvexHull(np.c_[flat @ a, flat @ np.cross(n, a)])
    if -outline.equations[:, 2].max() < 0.96 * r.max():
        return None
    q = np.c_[r, h]
    q = q[ConvexHull(np.r_[q, q * [-1, 1]]).vertices % len(q)]
    q = q[np.lexsort((q[:, 0], q[:, 1]))]
    keep = [q[0]]
    for p in q[1:]:
        if np.linalg.norm(p - keep[-1]) > 0.004:
            keep.append(p)
    k = 1
    while k < len(keep) - 1:                                  # points that lie on the line between their neighbours
        a, b = keep[k + 1] - keep[k - 1], keep[k] - keep[k - 1]
        k = k + 1 if abs(a[0] * b[1] - a[1] * b[0]) / np.linalg.norm(a) > 0.002 else (keep.pop(k), k)[1]
    return np.array(keep)


def seat_tool(profile, center, normal, gap: float, start, turn: float = 360.0):
    """The stone as a turned solid, `gap` larger all round. start: direction in which it begins, which is where its seam
    line is; turn: how far round it goes (degrees)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    c = np.asarray(center, float)
    a = np.asarray(start, float) - n * float(np.dot(start, n))
    a /= np.linalg.norm(a)
    p = [np.asarray(x, float) for x in profile]
    p = ([np.array([0.0, p[0][1]])] if p[0][0] > 1e-6 else []) + p + ([np.array([0.0, p[-1][1]])] if p[-1][0] > 1e-6 else [])
    line = []                                                 # every side of the outline, moved out by the gap: (normal, offset)
    for x, y in zip(p[:-1], p[1:]):
        d = (y - x) / np.linalg.norm(y - x)
        u = np.array([d[1], -d[0]])
        line.append((u, float(u @ x) + gap))
    ends = [(np.array([1.0, 0.0]), 0.0)]
    q = [np.linalg.solve(np.array([s[0], t[0]]), [s[1], t[1]]) for s, t in zip(ends + line, line + ends)]
    w = BRepBuilderAPI_MakePolygon()
    for r, h in q:
        w.Add(gp_Pnt(*map(float, c + a * r + n * h)))
    w.Close()
    return BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(w.Wire()).Face(), gp_Ax1(gp_Pnt(*map(float, c)), gp_Dir(*map(float, n))), *([] if turn >= 360 else [float(np.radians(turn))])).Shape()


def _metal_side(f, profile, c, n):
    """(direction in which a seat tool begins, how far round it has to go) so that it covers all the metal the stone
    reaches into, with its seam line outside the metal where that is possible."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    w = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    out = np.cos(w)[:, None] * a + np.sin(w)[:, None] * np.cross(n, a)
    h = np.linspace(profile[0, 1], profile[-1, 1], 14)
    r = np.interp(h, profile[:, 1], profile[:, 0]) + 0.03
    near = np.min([f(c + n * z + x * q * out) for z, x in zip(h, r) for q in (0.05, 0.3, 0.6, 0.85, 1.0)], axis=0)      # by angle
    free = near > 0.02
    if free.any() and not free.all():                          # the longest stretch without metal
        two, best = np.r_[free, free], (0, 0)
        k = 0
        while k < 72:
            j = k
            while j < k + 72 and two[j]:
                j += 1
            best = max(best, (j - k, k))
            k = j + 1
        size, at = best
        if size >= 8:                                          # 5 degrees each
            return out[(at + size - 3) % 72], 5.0 * (72 - size + 5)
    return out[int(np.argmax(np.min([np.roll(near, k) for k in (-2, -1, 0, 1, 2)], axis=0)))], 360.0


def cut_seats(shape, stones: list, gap: float = 0.02, deep: float = 0.03):
    """Take the shape of every stone out of a part that reaches into it, so that the stone sits in its own seat.
    stones: [(mesh, centre, normal[, side])]; side: the part lies on that side of the stone's middle only, then the tool
    is a little more than half a stone. That keeps its seam line, which slows the cut down a lot, out of the part.
    A part that reaches in by less than `deep` already has its seat and is left alone.
    Returns (shape, seats cut, seats that could not be cut)."""
    done, left = 0, 0
    m = closed_mesh(shape, 0.004, 0.15)
    for mesh, c, n, *side in stones:
        lo, hi = mesh.bounds
        if (m.bounds[0] > hi).any() or (m.bounds[1] < lo).any():
            continue
        f, c = Field(m), np.asarray(c, float)
        skin = np.vstack([mesh.vertices, mesh.triangles_center])
        pts = np.vstack([c + (skin - c) * s for s in (0.995, 0.9, 0.8, 0.65, 0.5, 0.3)])
        if f(pts).min() > -deep:
            continue
        prof = stone_profile(mesh, c, n)
        t = None
        if prof is not None:
            try:
                if side:
                    u = np.asarray(side[0], float)
                    tool = seat_tool(prof, c, n, gap, np.cos(np.radians(110)) * u - np.sin(np.radians(110)) * np.cross(n, u), 220)
                else:
                    tool = seat_tool(prof, c, n, gap, *_metal_side(f, prof, c, n))
                t = cut(shape, tool)
                bits = sorted(solids_of(t), key=lambda x: -abs(volume(x)))
                if len(bits) > 1 and sum(abs(volume(x)) for x in bits[1:]) < 0.05:                       # loose chips
                    t = bits[0]
                if not is_good(t) or not writable(t, shape):
                    t = None
            except (Hung, ValueError):
                t = None
        if t is not None:
            m2 = closed_mesh(t, 0.004, 0.15)
            if Field(m2)(pts).min() > -0.006 and 0.6 * abs(m.volume) < abs(m2.volume) < 1.001 * abs(m.volume):
                shape, m, done = t, m2, done + 1
                continue
        left += 1
    return shape, done, left


def shorten(solid, mesh, origin, normal):
    """Cut a prong square to its stem and finish it with a ball tip whose highest point touches the plane.
    Returns (shape, note): note is "ball", "rounded" (less than a full ball) or "low" (already below the plane)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    if float(((np.asarray(mesh.vertices) - o) @ n).max()) <= 1e-3:
        return solid, "low"
    st = stem(mesh, o, n)
    if st is None:
        raise ValueError("no clear prong stem at the cut height")
    c, a, r, r_min = st
    centre = c - a * (r / float(a @ n))                        # ball centre: its top just reaches the plane
    top = centre + a * r
    v0 = volume(solid)
    flat = cut(solid, _slab(top, a, 2.2 * r, float(((np.asarray(mesh.vertices) - top) @ a).max()) + 1.0))
    if not is_good(flat) or not 0 < volume(flat) < v0:
        raise ValueError("cut failed")
    ring = []
    for e in edges(flat):
        q = (e.pts - top) @ a
        if np.abs(q).max() < 2e-3 and e.angle > 20:
            ring.append(e)
    if not ring:
        raise ValueError("no rim at the cut")
    for k in (0.97, 0.9, 0.8, 0.65, 0.5, 0.35):
        s, res = round_edges(flat, ring, k * r_min, ladder=(1.0,), check=False)
        if s is not flat and 0.4 * volume(flat) < volume(s) < volume(flat):
            return s, "ball" if k >= 0.9 else "rounded"
    return flat, "flat"


# ------------------------------------------------------------------ long claws: bent, not cut
BEND_TOL_MM = 0.008                     # a bent surface follows the wanted shape this closely


def _poles(surf) -> np.ndarray:
    return np.array([[(lambda p: (p.X(), p.Y(), p.Z()))(surf.Pole(i + 1, j + 1)) for j in range(surf.NbVPoles())] for i in range(surf.NbUPoles())])


def _bend_surface(surf, law):
    """(the B-spline surface with its control points moved so that it takes the shape law(points), largest distance from that
    shape). Where it does not follow closely enough with the control points it has, more are put in first, which alone
    changes nothing about a surface."""
    start = surf.Copy()
    knots = lambda f, n: [f(i + 1) for i in range(n)]
    grid = [np.unique(np.concatenate([np.linspace(k[0], k[-1], 65)] + [np.linspace(a, b, 5) for a, b in zip(k[:-1], k[1:])]))
            for k in (knots(start.UKnot, start.NbUKnots()), knots(start.VKnot, start.NbVKnots()))]
    at = lambda s: np.array([[(lambda p: (p.X(), p.Y(), p.Z()))(s.Value(float(a), float(b))) for b in grid[1]] for a in grid[0]])
    was = at(start)
    want = law(was.reshape(-1, 3)).reshape(was.shape)
    along = np.linalg.norm(np.ptp(want - was, axis=0), axis=1).max() >= np.linalg.norm(np.ptp(want - was, axis=1), axis=1).max()
    g = grid[0 if along else 1]                                      # the direction in which the movement changes: along the claw
    start.IncreaseDegree(max(start.UDegree(), 3) if along else start.UDegree(), start.VDegree() if along else max(start.VDegree(), 3))
    for _ in range(8):
        now, p = start.Copy(), _poles(start)
        q = law(p.reshape(-1, 3)).reshape(p.shape)
        for i, j in np.argwhere(np.linalg.norm(q - p, axis=2) > 0):
            now.SetPole(int(i) + 1, int(j) + 1, gp_Pnt(*map(float, q[i, j])))
        off = np.linalg.norm(at(now) - want, axis=2)
        bad = off.max(1 if along else 0) > BEND_TOL_MM
        if not bad.any():
            break
        k = knots(start.UKnot, start.NbUKnots()) if along else knots(start.VKnot, start.NbVKnots())
        for a, b in zip(k[:-1], k[1:]):
            if bad[(g >= a) & (g <= b)].any():
                (start.InsertUKnot if along else start.InsertVKnot)(0.5 * (a + b), 1, 1e-9)
    return now, float(off.max())


def bend(shape, law):
    """The same solid in the shape law(points): law.level(points) > 0 tells which points move. Only the control points of the
    surfaces are moved, so a claw made of one surface stays one surface, as easy to edit as before. An edge between two
    surfaces may not lie where it bends: the two would part there."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TopAbs import TopAbs_VERTEX
    from .brepread import _rescale
    new, bb, off = BRepBuilderAPI_Copy(shape, True, False).Shape(), BRep_Builder(), 0.0
    xyz = lambda p: np.array([p.X(), p.Y(), p.Z()])
    done = set()
    ex = TopExp_Explorer(new, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face(ex.Current().Oriented(TopAbs_FORWARD))      # so that the two sides of a seam keep their places below
        ex.Next()
        if law.level(shaded_mesh(face, 0.01, 0.2)[0]).max() <= 0:      # the face itself: its surface may reach far beyond it
            continue
        surf = BRep_Tool.Surface_s(face)
        if not isinstance(surf, Geom_BSplineSurface):
            raise ValueError("a surface without control points lies in the bend")
        bent, miss = _bend_surface(surf, law)
        off = max(off, miss)
        surf.IncreaseDegree(bent.UDegree(), bent.VDegree())
        for n, knot, put, have in ((bent.NbUKnots(), bent.UKnot, surf.InsertUKnot, {surf.UKnot(i + 1) for i in range(surf.NbUKnots())}),
                                   (bent.NbVKnots(), bent.VKnot, surf.InsertVKnot, {surf.VKnot(i + 1) for i in range(surf.NbVKnots())})):
            for k in [knot(i + 1) for i in range(n)]:
                if min(abs(k - x) for x in have) > 1e-9:
                    put(k, 1, 1e-9)
        for i, row in enumerate(_poles(bent)):                         # the face keeps its surface object: its borders hang on that
            for j, q in enumerate(row):
                surf.SetPole(i + 1, j + 1, gp_Pnt(*map(float, q)))
        ee = TopExp_Explorer(face, TopAbs_EDGE)
        while ee.More():
            e = TopoDS.Edge(ee.Current())
            ee.Next()
            if BRep_Tool.Degenerated_s(e) or any(e.IsSame(x) for x in done):
                continue
            c = BRepAdaptor_Curve(e)
            t0, t1 = c.FirstParameter(), c.LastParameter()
            if law.level(np.array([xyz(c.Value(float(t))) for t in np.linspace(t0, t1, 17)])).max() <= 1e-6:
                continue
            if not BRep_Tool.IsClosed_s(e, face):
                raise ValueError("an edge between two surfaces lies in the bend")
            g = [BRep_Tool.CurveOnSurface_s(TopoDS.Edge(e.Oriented(o)), face, 0.0, 0.0) for o in (TopAbs_FORWARD, TopAbs_REVERSED)]
            q = np.array([[(lambda p: (p.X(), p.Y()))(h.Value(float(t))) for t in (t0, t1)] for h in g])      # the two sides of a closed surface
            k = int(np.argmin(np.ptp(q[0], axis=0)))                                                            # the direction that stays the same: 0 = u
            if np.ptp(q[:, :, k], axis=1).max() > 1e-6 or np.abs(q[0, :, 1 - k] - q[1, :, 1 - k]).max() > 1e-6:
                raise ValueError("the seam of a surface runs askew")
            a, b = q[0, :, 1 - k]
            iso = bent.UIso(float(q[0, 0, 0])) if k == 0 else bent.VIso(float(q[0, 0, 1]))
            iso.Segment(float(min(a, b)), float(max(a, b)))
            if a > b:
                iso.Reverse()
            _rescale(iso, t0, t1)
            bb.UpdateEdge(e, iso, 1e-6)
            flat = [_line2(side, t0, t1) for side in q]
            bb.UpdateEdge(e, flat[0], flat[1], face, 1e-6)
            bb.Range(e, t0, t1)
            done.add(e)
    vx = TopExp_Explorer(new, TopAbs_VERTEX)
    seen = []
    while vx.More():
        v = TopoDS.Vertex(vx.Current())
        vx.Next()
        if any(v.IsSame(x) for x in seen):
            continue
        seen.append(v)
        p = xyz(BRep_Tool.Pnt_s(v))[None]
        if law.level(p)[0] > 0:
            bb.UpdateVertex(v, gp_Pnt(*map(float, law(p)[0])), max(BRep_Tool.Tolerance_s(v), 2e-6))
    BRepTools.Clean_s(new)
    if not is_good(new) or too_loose(new, shape):
        raise ValueError("the bent solid is not clean")
    return one_solid(new), off


def _line2(ends, t0: float, t1: float):
    """A straight line in the plane of a surface's parameters, running from t0 to t1."""
    from OCP.Geom2d import Geom2d_BSplineCurve
    from . import tessellate as ts
    p, w = ts.TColgp_Array1OfPnt2d(1, 2), ts.TColStd_Array1OfReal(1, 2)
    for i, q in enumerate(ends):
        p.SetValue(i + 1, ts.gp_Pnt2d(float(q[0]), float(q[1])))
        w.SetValue(i + 1, 1.0)
    return Geom2d_BSplineCurve(p, w, ts._real1([float(t0), float(t1)]), ts._int1([2, 2]), 1)
