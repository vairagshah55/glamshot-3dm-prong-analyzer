"""Rhino polysurface -> OpenCascade solid with the file's own trimming curves and shared edges.

rhino3dm does not expose the 2-D trims of a Brep, so tessellate.brep_to_shape finds every border again by closest-point
search and sews the faces together. That is good enough to draw, but not for exact work: borders land up to a few
hundredths of a millimetre off and some solids come out open. The trims are in the object's own binary form
(Brep.Encode), so they are read from there: nothing is guessed and nothing needs sewing."""
from __future__ import annotations
import base64
import struct
import numpy as np
import rhino3dm
from scipy.interpolate import BSpline

from OCP.BRep import BRep_Builder
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import Geom_BSplineCurve
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.Geom2dAPI import Geom2dAPI_Interpolate
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shell, TopoDS_Solid, TopoDS_Vertex, TopoDS_Wire
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP import collections as _C

from . import tessellate as ts
from .logging_setup import get_logger
from .brep3dm import _ENVELOPE, _TC_ANON, _TC_CLASS, _TC_DATA, _TC_UUID

log = get_logger()


class _Reader:
    def __init__(self, b: bytes, at: int = 0, end: int | None = None):
        self.b, self.at, self.end = b, at, len(b) if end is None else end

    def take(self, fmt: str):
        v = struct.unpack_from("<" + fmt, self.b, self.at)
        self.at += struct.calcsize("<" + fmt)
        return v

    def int(self) -> int:
        return self.take("i")[0]

    def ints(self) -> list[int]:
        return list(self.take("%di" % self.int()))

    def chunk(self, tc: int) -> "_Reader":
        """The body of the next chunk; the reader moves on past it."""
        code, size = self.take("Iq")
        if code != tc:
            raise ValueError(f"expected chunk {tc:#x}, found {code:#x}")
        body = _Reader(self.b, self.at, self.at + size)
        self.at += size
        return body


def _objects(r: _Reader) -> list:
    """An array of curves / surfaces: each one decoded by rhino3dm."""
    r.take("B")
    out = []
    for _ in range(r.int()):
        if r.int() == 0:
            out.append(None)
            continue
        a = r.at
        code, size = r.take("Iq")
        if code != _TC_CLASS:
            raise ValueError("expected an object")
        r.at += size
        out.append(rhino3dm.CommonObject.Decode(
            {**_ENVELOPE, "data": base64.b64encode(r.b[a:r.at]).decode("ascii")}))
    return out


def topology(brep: rhino3dm.Brep) -> dict:
    """The tables of an openNURBS Brep: 2-D curves, 3-D curves, surfaces, vertices, edges, trims, loops, faces."""
    raw = base64.b64decode(brep.Encode()["data"])
    r = _Reader(raw).chunk(_TC_CLASS)
    r.chunk(_TC_UUID)
    r = r.chunk(_TC_DATA)
    if r.take("B")[0] >> 4 != 3:
        raise ValueError("unknown Brep version")
    t = {k: _objects(r.chunk(_TC_ANON)) for k in ("c2", "c3", "s")}
    q = r.chunk(_TC_ANON); q.take("B")
    t["v"] = []
    for _ in range(q.int()):
        q.int()
        p = q.take("3d")
        t["v"].append((p, q.ints(), q.take("d")[0]))
    q = r.chunk(_TC_ANON); q.take("B")
    t["e"] = []
    for _ in range(q.int()):
        _, c3, rev = q.take("3i")
        dom = q.take("2d")
        vi = q.take("2i")
        t["e"].append({"c3": c3, "rev": rev, "dom": dom, "vi": vi, "ti": q.ints(), "tol": q.take("d")[0]})
        q.take("2d")
    q = r.chunk(_TC_ANON); q.take("B")
    t["t"] = []
    for _ in range(q.int()):
        _, c2 = q.take("2i")
        dom = q.take("2d")
        ei, v0, v1, rev3, typ, iso, li = q.take("7i")
        q.take("4d")
        flipped = q.take("B")[0]
        q.take("47B")
        t["t"].append({"c2": c2, "dom": dom, "ei": ei, "vi": (v0, v1), "rev3": rev3, "type": typ, "iso": iso, "flip": flipped})
    q = r.chunk(_TC_ANON); q.take("B")
    t["l"] = []
    for _ in range(q.int()):
        q.int()
        ti = q.ints()
        typ, fi = q.take("2i")
        t["l"].append({"ti": ti, "type": typ})
    q = r.chunk(_TC_ANON); q.take("B")
    t["f"] = []
    for _ in range(q.int()):
        q.int()
        li = q.ints()
        si, rev, _ = q.take("3i")
        t["f"].append({"li": li, "s": si, "rev": rev})
    return t


# ------------------------------------------------------------------ curves
def _full(nc):
    """(knots with the outer ones, poles (n, 3), weights) of a rhino3dm NurbsCurve."""
    pts = [ts._pt(nc.Points[i]) for i in range(len(nc.Points))]
    return np.array([p[:3] for p in pts]), np.array([p[3] for p in pts]), list(nc.Knots)


def _curve3(curve, dom, rev) -> Geom_BSplineCurve:
    g = ts._make_curve(curve.ToNurbsCurve())
    _trim(g, dom)
    if rev:
        g.Reverse()
    return g


def _curve2(curve, dom, rev) -> Geom2d_BSplineCurve:
    nc = curve.ToNurbsCurve()
    P, W, kn = _full(nc)
    k, m = ts._knots(kn, nc.Order, len(P))
    poles, wts = ts.TColgp_Array1OfPnt2d(1, len(P)), ts.TColStd_Array1OfReal(1, len(P))
    for i in range(len(P)):
        poles.SetValue(i + 1, gp_Pnt2d(float(P[i, 0]), float(P[i, 1])))
        wts.SetValue(i + 1, float(W[i]))
    g = Geom2d_BSplineCurve(poles, wts, ts._real1(k), ts._int1(m), nc.Order - 1)
    _trim(g, dom)
    if rev:
        g.Reverse()
    return g


def _trim(g, dom):
    a, b = max(dom[0], g.FirstParameter()), min(dom[1], g.LastParameter())
    if b - a > 1e-12 and (a > g.FirstParameter() + 1e-12 or b < g.LastParameter() - 1e-12):
        g.Segment(float(a), float(b))


def _rescale(g, a, b):
    """Same curve, parameter running from a to b."""
    k = np.array([g.Knot(i + 1) for i in range(g.NbKnots())])
    k = a + (k - k[0]) * ((b - a) / (k[-1] - k[0]))
    k[-1] = b
    g.SetKnots(ts._real1(k))


class _Curve:
    """Fast evaluation of a B-spline curve at many parameters."""

    def __init__(self, g, dim):
        n = g.NbPoles()
        P = np.array([(lambda p: (p.X(), p.Y(), p.Z()) if dim == 3 else (p.X(), p.Y()))(g.Pole(i + 1)) for i in range(n)])
        w = np.array([g.Weight(i + 1) for i in range(n)])
        t = np.concatenate([[g.Knot(i + 1)] * g.Multiplicity(i + 1) for i in range(g.NbKnots())])
        self.a, self.b = g.FirstParameter(), g.LastParameter()
        self.s = BSpline(t, np.c_[P * w[:, None], w], g.Degree())

    def __call__(self, t):
        h = self.s(np.clip(t, self.a, self.b))
        return h[:, :-1] / h[:, -1:]


class _Surface:
    def __init__(self, ns):
        self.nu, self.nv = ns.Points.CountU, ns.Points.CountV
        q = np.array([[ts._pt(ns.Points[i, j]) for j in range(self.nv)] for i in range(self.nu)])
        self.H = np.concatenate([q[..., :3] * q[..., 3:], q[..., 3:]], axis=2).reshape(self.nu, -1)
        self.k = ns.OrderU - 1, ns.OrderV - 1
        full = lambda kn: np.r_[kn[0], np.asarray(kn), kn[-1]]
        self.t = full(list(ns.KnotsU)), full(list(ns.KnotsV))

    def __call__(self, uv):
        uv = np.asarray(uv, float)
        B = [BSpline.design_matrix(np.clip(uv[:, i], self.t[i][self.k[i]], self.t[i][-self.k[i] - 1]), self.t[i], self.k[i])
             for i in (0, 1)]
        h = np.einsum("nv,nvc->nc", B[1].toarray(), (B[0] @ self.H).reshape(len(uv), self.nv, 4))
        return h[:, :3] / h[:, 3:]


def _in_step(surf: _Surface, g2, g3):
    """The flat curve re-timed so that surf(g2(t)) runs along with g3(t). Returns (curve, largest distance)."""
    a, b = g3.FirstParameter(), g3.LastParameter()
    _rescale(g2, a, b)
    flat, space = _Curve(g2, 2), _Curve(g3, 3)
    on = lambda t: surf(flat(t))
    n = int(np.clip(24 * g3.NbKnots(), 160, 1200))
    test = np.linspace(a, b, 2 * n + 1)
    P3 = space(test)
    gap = float(np.linalg.norm(on(test) - P3, axis=1).max())
    if gap < 1e-4:
        return g2, gap
    # both run along the same line at a different pace: match by position along the line
    s = np.linspace(a, b, n)
    Q3 = space(s)
    fine = np.linspace(a, b, 4 * n)
    L2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(on(fine), axis=0), axis=1))]
    L3 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q3, axis=0), axis=1))]
    if L3[-1] < 1e-9 or L2[-1] < 1e-9:
        return g2, gap
    tt = np.interp(L3 / L3[-1] * L2[-1], L2, fine)
    h, far = (b - a) * 1e-5, 3 * (b - a) / n
    for _ in range(5):                                        # closest point along the flat curve, Newton steps
        lo, hi = np.clip(tt - h, a, b), np.clip(tt + h, a, b)
        d = (on(hi) - on(lo)) / (hi - lo)[:, None]
        tt = np.clip(tt + np.clip(((Q3 - on(tt)) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), -far, far), a, b)
    tt[0], tt[-1] = a, b
    c = _through(flat(np.maximum.accumulate(tt)), s)
    if c is None:
        return g2, gap
    new = float(np.linalg.norm(surf(_Curve(c, 2)(test)) - P3, axis=1).max())
    return (c, new) if new < gap else (g2, gap)


def _through(uv, par):
    """Smooth flat curve through points at given parameters (points on top of each other are left out)."""
    uv, par = np.asarray(uv, float), np.asarray(par, float)
    keep = [0]
    for i in range(1, len(uv)):
        if np.linalg.norm(uv[i] - uv[keep[-1]]) > 1e-7 and par[i] - par[keep[-1]] > 1e-9:
            keep.append(i)
    if keep[-1] != len(uv) - 1 and len(keep) > 2:
        keep[-1] = len(uv) - 1
    if len(keep) < 3:
        return None
    pts, pr = _C.HArray1_gp_Pnt2d(1, len(keep)), _C.HArray1_double(1, len(keep))
    for k, i in enumerate(keep):
        pts.SetValue(k + 1, gp_Pnt2d(float(uv[i, 0]), float(uv[i, 1])))
        pr.SetValue(k + 1, float(par[i]))
    try:
        it = Geom2dAPI_Interpolate(pts, pr, False, 1e-10)
        it.Perform()
        return it.Curve() if it.IsDone() else None
    except Exception:
        return None


def _native_params(srf, g2):
    """Trims live in the surface's own parameters; a surface of revolution runs at another pace as NURBS."""
    if isinstance(srf, (rhino3dm.NurbsSurface, rhino3dm.PlaneSurface)):
        return g2
    a, b = g2.FirstParameter(), g2.LastParameter()
    s = np.linspace(a, b, int(np.clip(24 * g2.NbKnots(), 48, 600)))
    same, uv = True, []
    for x in s:
        q = g2.Value(float(x))
        r = srf.GetNurbsFormParameterFromSurfaceParameter(q.X(), q.Y())
        u, v = (r[1], r[2]) if len(r) == 3 else r
        same &= abs(u - q.X()) < 1e-9 and abs(v - q.Y()) < 1e-9
        uv.append((u, v))
    if same:
        return g2
    return _through(uv, s) or g2


# ------------------------------------------------------------------ the solid
def exact_shape(brep: rhino3dm.Brep):
    """(shape, info). shape: a TopoDS_Solid when every edge has two faces, else a TopoDS_Shell.
    info: closed, worst distance between a border and its edge (mm)."""
    t = topology(brep)
    bb = BRep_Builder()
    V = []
    for p, _, tol in t["v"]:
        v = TopoDS_Vertex()
        bb.MakeVertex(v, gp_Pnt(*p), 1e-7)
        V.append(v)
    E, C3, vtol = [], [], np.full(len(V), 1e-7)
    for e in t["e"]:
        g = _curve3(t["c3"][e["c3"]], e["dom"], e["rev"])
        ed = TopoDS_Edge()
        bb.MakeEdge(ed, g, 1e-7)
        a, b = g.FirstParameter(), g.LastParameter()
        for vi, x, o in ((e["vi"][0], a, TopAbs_FORWARD), (e["vi"][1], b, TopAbs_REVERSED)):
            p = g.Value(x)
            vtol[vi] = max(vtol[vi], np.linalg.norm(np.array([p.X(), p.Y(), p.Z()]) - t["v"][vi][0]))
            bb.Add(ed, V[vi].Oriented(o))
        bb.Range(ed, a, b)
        E.append(ed)
        C3.append(g)
    etol = np.full(len(E), 1e-7)
    shell = TopoDS_Shell()
    bb.MakeShell(shell)
    here = TopLoc_Location()
    worst = 0.0
    used = np.zeros(len(E), int)
    for f in t["f"]:
        srf = t["s"][f["s"]]
        ns = srf.ToNurbsSurface() if not isinstance(srf, rhino3dm.NurbsSurface) else srf
        gs, fast = ts._make_surface(ns), _Surface(ns)
        face = TopoDS_Face()
        bb.MakeFace(face, gs, here, 1e-6)
        seams = {}
        for li in f["li"]:
            wire = TopoDS_Wire()
            bb.MakeWire(wire)
            for ti in t["l"][li]["ti"]:
                tr = t["t"][ti]
                g2 = _native_params(srf, _curve2(t["c2"][tr["c2"]], tr["dom"], tr["flip"]))
                if tr["ei"] < 0:                               # a pole: an edge without length
                    ed = TopoDS_Edge()
                    bb.MakeEdge(ed)
                    bb.UpdateEdge(ed, g2, face, 1e-7)
                    bb.Add(ed, V[tr["vi"][0]].Oriented(TopAbs_FORWARD))
                    bb.Add(ed, V[tr["vi"][1]].Oriented(TopAbs_REVERSED))
                    bb.Range(ed, g2.FirstParameter(), g2.LastParameter())
                    bb.Degenerated(ed, True)
                    bb.Add(wire, ed.Oriented(TopAbs_FORWARD))
                    continue
                ei = tr["ei"]
                if tr["rev3"]:
                    g2.Reverse()
                g2, gap = _in_step(fast, g2, C3[ei])
                worst = max(worst, gap)
                etol[ei] = max(etol[ei], 1.02 * gap)
                used[ei] += 1
                seams.setdefault(ei, {})[bool(tr["rev3"])] = g2
                both = seams[ei]
                if len(both) == 2:
                    bb.UpdateEdge(E[ei], both[False], both[True], face, float(etol[ei]))
                else:
                    bb.UpdateEdge(E[ei], g2, face, float(etol[ei]))
                bb.Add(wire, E[ei].Oriented(TopAbs_REVERSED if tr["rev3"] else TopAbs_FORWARD))
            wire.Closed(True)
            bb.Add(face, wire)
        bb.Add(shell, face.Oriented(TopAbs_REVERSED if f["rev"] else TopAbs_FORWARD))
    for i, e in enumerate(t["e"]):
        bb.UpdateEdge(E[i], float(etol[i]))
        for vi in e["vi"]:
            vtol[vi] = max(vtol[vi], etol[i])
    for v, x in zip(V, vtol):
        bb.UpdateVertex(v, float(1.02 * x))
    closed = bool((used == 2).all())
    shell.Closed(closed)
    if not closed:
        return shell, {"closed": False, "gap": worst}
    solid = TopoDS_Solid()
    bb.MakeSolid(solid)
    bb.Add(solid, shell)
    if volume(solid) < 0:
        solid = TopoDS.Solid(solid.Reversed())
    if not BRepCheck_Analyzer(solid).IsValid():               # border lines that touch or run in another order
        fixed = _tidy(solid)
        if fixed is not None:
            solid = fixed
    return solid, {"closed": True, "gap": worst, "valid": BRepCheck_Analyzer(solid).IsValid()}


def volume(shape, deflection: float = 0.01) -> float:
    """Volume from a fine mesh of the shape (within about 0.3%). OpenCascade's default formula is up to 8% off on slim
    curved solids, which is enough to accept a wrong boolean or refuse a right one; its adaptive one takes seconds."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, True)
    total, ex, c0 = 0.0, TopExp_Explorer(shape, TopAbs_FACE), None
    while ex.More():
        f = TopoDS.Face(ex.Current())
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        v = np.array([(lambda p: (p.X(), p.Y(), p.Z()))(tri.Node(k + 1).Transformed(tr)) for k in range(tri.NbNodes())])
        t = np.array([tri.Triangle(k + 1).Get() for k in range(tri.NbTriangles())], int).reshape(-1, 3) - 1
        if not len(t):
            continue
        c0 = v[0] if c0 is None else c0
        a, b, c = (v[t[:, k]] - c0 for k in range(3))
        q = float(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.0
        total += -q if f.Orientation() == TopAbs_REVERSED else q
    return total


def _tidy(solid):
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_SOLID
    fx = ShapeFix_Shape(solid)
    fx.SetPrecision(1e-4)
    fx.SetMaxTolerance(5e-3)
    fx.Perform()
    r = fx.Shape()
    if r.ShapeType() != TopAbs_SOLID or not BRepCheck_Analyzer(r).IsValid():
        return None
    r = TopoDS.Solid(r)
    v = volume(r)
    return TopoDS.Solid(r.Reversed()) if v < 0 else r


def to_solid(brep: rhino3dm.Brep):
    """(shape, is a valid closed solid). Exact reader first, the older closest-point reader as fallback."""
    try:
        s, info = exact_shape(brep)
        if info["closed"] and info["valid"] and info["gap"] < 0.02:
            return s, True
    except Exception as e:
        log.warning("exact reader failed (%s); using the closest-point reader", e)
    from . import nurbs
    return nurbs.to_solid(brep)
