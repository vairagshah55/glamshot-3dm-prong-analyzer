"""Tessellate raw NURBS Breps (files saved with 'Save Small' carry no render meshes).

rhino3dm Brep -> OpenCascade (OCP) shape -> BRepMesh -> trimesh. All open source (LGPL).
"""
from __future__ import annotations
import logging
import numpy as np
import trimesh
import rhino3dm

from OCP import collections as _C
TColgp_Array2OfPnt, TColgp_Array1OfPnt, TColgp_Array1OfPnt2d = _C.Array2_gp_Pnt, _C.Array1_gp_Pnt, _C.Array1_gp_Pnt2d
TColStd_Array2OfReal, TColStd_Array1OfReal, TColStd_Array1OfInteger = _C.Array2_double, _C.Array1_double, _C.Array1_int
from OCP.IMeshTools import IMeshTools_Parameters
from OCP.Geom import Geom_BSplineSurface, Geom_BSplineCurve
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_TrsfForm, gp_Vec
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCP.ShapeFix import ShapeFix_Face
from OCP.TopoDS import TopoDS_Face, TopoDS_Wire
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.TopoDS import TopoDS
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepLib import BRepLib_ToolTriangulatedShape

from . import shading

log = logging.getLogger("prong.tessellate")


def _knots(rh_knots, order, ncv):
    """rhino knot vector (n+order-2 values) -> OCC (distinct values, multiplicities)."""
    k = [rh_knots[0]] + list(rh_knots) + [rh_knots[-1]]
    vals, mults = [], []
    for x in k:
        if vals and abs(x - vals[-1]) < 1e-12:
            mults[-1] += 1
        else:
            vals.append(x)
            mults.append(1)
    return vals, mults


def _real1(vals):
    a = TColStd_Array1OfReal(1, len(vals))
    for i, v in enumerate(vals):
        a.SetValue(i + 1, float(v))
    return a


def _int1(vals):
    a = TColStd_Array1OfInteger(1, len(vals))
    for i, v in enumerate(vals):
        a.SetValue(i + 1, int(v))
    return a


def _pt(p):
    """Euclidean xyz and weight. rhino3dm hands back homogeneous (weight-premultiplied) coordinates."""
    w = getattr(p, "W", 1.0) or 1.0
    return p.X / w, p.Y / w, p.Z / w, w


def _make_surface(ns: rhino3dm.NurbsSurface):
    nu, nv = ns.Points.CountU, ns.Points.CountV
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    wts = TColStd_Array2OfReal(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            x, y, z, w = _pt(ns.Points[i, j])
            poles.SetValue(i + 1, j + 1, gp_Pnt(x, y, z))
            wts.SetValue(i + 1, j + 1, w)
    uk, um = _knots(list(ns.KnotsU), ns.OrderU, nu)
    vk, vm = _knots(list(ns.KnotsV), ns.OrderV, nv)
    return Geom_BSplineSurface(poles, wts, _real1(uk), _real1(vk), _int1(um), _int1(vm),
                               ns.OrderU - 1, ns.OrderV - 1)


def _make_curve(nc: rhino3dm.NurbsCurve):
    n = len(nc.Points)
    poles = TColgp_Array1OfPnt(1, n)
    wts = TColStd_Array1OfReal(1, n)
    for i in range(n):
        x, y, z, w = _pt(nc.Points[i])
        poles.SetValue(i + 1, gp_Pnt(x, y, z))
        wts.SetValue(i + 1, w)
    k, m = _knots(list(nc.Knots), nc.Order, n)
    return Geom_BSplineCurve(poles, wts, _real1(k), _int1(m), nc.Order - 1)


def _border(face):
    """Every border edge of the face with its flat (u, v) curve and its parameters, one point about every 1/240 of length."""
    out = []
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        e = TopoDS.Edge(exp.Current())
        exp.Next()
        flat = BRep_Tool.CurveOnSurface_s(e, face, 0.0, 1.0)
        flat = flat[0] if isinstance(flat, tuple) else flat
        if flat is None:
            continue
        a, b = BRep_Tool.Range_s(e)
        t = np.linspace(a, b, int(np.clip((b - a) * 240, 16, 4000)))
        out.append((e, t, np.array([[q.X(), q.Y()] for q in map(flat.Value, t)])))
    return out


def _crossings(uvs):
    """Which steps of the border (counted over all its edges) cross another one."""
    from .surface_fit import _crosses
    a = np.concatenate([u[:-1] for u in uvs]) @ np.array([1, 1j])
    b = np.concatenate([u[1:] for u in uvs]) @ np.array([1, 1j])
    return _crosses(a, b, True)


def _untangle(face, surf) -> bool:
    """ShapeFix finds the flat border by closest points. Where a surface folds just outside its border, a point can land on
    the wrong side of the fold: two borders then cross by a hundredth of a millimetre and the mesher drops the WHOLE
    surface. The points around a crossing are found again, starting from their neighbours along the border.
    True when the border was replaced (only ever by one with fewer crossings)."""
    from scipy.interpolate import make_interp_spline
    border = _border(face)
    if len(border) < 2:
        return False
    hit = _crossings([uv for _, _, uv in border])
    if not len(hit):
        return False
    fresh, first = [], 0
    for e, t, uv in border:
        doubt = np.zeros(len(uv), bool)
        for j in hit[(hit >= first) & (hit < first + len(uv) - 1)] - first:
            doubt[max(j - 8, 0):j + 10] = True
        first += len(uv) - 1
        doubt[[0, -1]] = False                                      # the corners are shared and stay
        guess = np.stack([np.interp(t, t[~doubt], uv[~doubt, k]) for k in (0, 1)], 1)
        curve = BRep_Tool.Curve_s(e, 0.0, 1.0)
        curve = curve[0] if isinstance(curve, tuple) else curve
        if curve is None:
            return False
        out, off = [], 0.0
        for ti, (u, v) in zip(t, guess):
            goal, p, du, dv = curve.Value(float(ti)), gp_Pnt(), gp_Vec(), gp_Vec()
            for _ in range(6):
                surf.D1(float(u), float(v), p, du, dv)
                d = gp_Vec(p, goal)
                a, b, c = du.Dot(du), du.Dot(dv), dv.Dot(dv)
                det = a * c - b * b
                if det < 1e-12:
                    return False
                su, sv = (c * d.Dot(du) - b * d.Dot(dv)) / det, (a * d.Dot(dv) - b * d.Dot(du)) / det
                u, v = u + su, v + sv
                if abs(su) + abs(sv) < 1e-10:
                    break
            out.append((u, v))
            off = max(off, surf.Value(float(u), float(v)).Distance(goal))
        out = np.array(out)
        out[[0, -1]] = uv[[0, -1]]
        if np.abs(out - guess).max() > 0.1 * max(np.ptp(uv, axis=0).max(), 1e-6):    # ran off to another part of the surface
            return False
        fresh.append((e, t, out, off))
    if len(_crossings([f[2] for f in fresh])) >= len(hit):
        return False
    builder = BRep_Builder()
    for e, t, uv, off in fresh:
        sp = make_interp_spline(t, uv, k=3)
        poles = TColgp_Array1OfPnt2d(1, len(sp.c))
        for i, (u, v) in enumerate(sp.c):
            poles.SetValue(i + 1, gp_Pnt2d(float(u), float(v)))
        k, m = np.unique(sp.t, return_counts=True)
        builder.UpdateEdge(e, Geom2d_BSplineCurve(poles, _real1(k), _int1(m), 3), face, max(1.5 * off, 1e-6))
    return True


def brep_to_shape(brep: rhino3dm.Brep):
    builder = BRep_Builder()
    edges = {}

    verts = {}

    def vertex(i):
        if i not in verts:
            q = brep.Vertices[i].Location
            verts[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(q.X, q.Y, q.Z)).Vertex()
        return verts[i]

    def edge(idx, v0, v1):
        if idx not in edges:
            nc = brep.Edges[idx].ToNurbsCurve()
            edges[idx] = BRepBuilderAPI_MakeEdge(_make_curve(nc)).Edge()
        return edges[idx]

    faces = []
    for fi in range(len(brep.Faces)):
        face = brep.Faces[fi]
        ns = face.UnderlyingSurface().ToNurbsSurface()
        surf = _make_surface(ns)
        empty = TopoDS_Face()
        builder.MakeFace(empty, surf, TopLoc_Location(), 1e-7)    # no wires yet (natural bounds would add one)
        fix = ShapeFix_Face(empty)
        for loop in face.Loops:
            wire = TopoDS_Wire()
            builder.MakeWire(wire)
            n = 0
            for trim in loop.Trims:
                if trim.EdgeIndex < 0:       # degenerate (pole) trim; ShapeFix recreates it
                    continue
                a, b = (trim.EndVertexIndex, trim.StartVertexIndex) if trim.IsReversed else (trim.StartVertexIndex, trim.EndVertexIndex)
                e = edge(trim.EdgeIndex, a, b)
                builder.Add(wire, e.Reversed() if trim.IsReversed else e)
                n += 1
            if n:
                fix.Add(wire)
        fix.Perform()
        f = fix.Face()
        _untangle(f, surf)
        faces.append(f.Reversed() if face.OrientationIsReversed else f)

    sew = BRepBuilderAPI_Sewing(1e-3)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    return sew.SewedShape()


def _fill_lost(shape, deflection: float, angle: float) -> int:
    """A surface the mesher gives up on would show as a hole. It is tried again on its own with other settings.
    Returns how many are still missing."""
    lost, exp = 0, TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        exp.Next()
        for d, a in ((1, 1), (2, 1.7), (0.5, 0.7), (4, 2), (0.3, 1), (8, 2.5)):
            if BRep_Tool.Triangulation_s(face, TopLoc_Location()) is not None:
                break
            BRepTools.Clean_s(face)
            BRepMesh_IncrementalMesh(face, deflection * d, False, min(angle * a, 0.7), False)
        lost += BRep_Tool.Triangulation_s(face, TopLoc_Location()) is None
    return lost


def _surface_of(face):
    """The face's surface as an originals.Surface (many points at once), or None when it is of another kind."""
    from .originals import Surface
    g = BRep_Tool.Surface_s(face)
    if not isinstance(g, Geom_BSplineSurface):
        return None
    nu, nv, rational = g.NbUPoles(), g.NbVPoles(), g.IsURational() or g.IsVRational()
    cv = np.ones((nu, nv, 4))
    for i in range(nu):
        for j in range(nv):
            q = g.Pole(i + 1, j + 1)
            w = g.Weight(i + 1, j + 1) if rational else 1.0
            cv[i, j] = q.X() * w, q.Y() * w, q.Z() * w, w
    ku = np.repeat([g.UKnot(i + 1) for i in range(g.NbUKnots())], [g.UMultiplicity(i + 1) for i in range(g.NbUKnots())])
    kv = np.repeat([g.VKnot(i + 1) for i in range(g.NbVKnots())], [g.VMultiplicity(i + 1) for i in range(g.NbVKnots())])
    return Surface.of(cv, ku, kv, g.UDegree(), g.VDegree())


def _finer(surf, uv, X, N, T, off: float, turn_deg: float = 1.5, most: int = 200000):
    """The triangles T of one face cut smaller where the surface between two points faces another way than those points
    suggest, or lies more than `off` beside them: light is drawn from the points alone, and a big triangle that reaches
    from a rounded edge into a plain area would carry the edge's shine far across it. Edges on the border of the face stay,
    so neighbouring faces still meet. Returns (points, directions, triangles)."""
    limit = 2.0 * np.sin(np.radians(turn_deg) / 2.0)
    fine = np.empty(0, np.int64)                                    # edges known to be good, as one number each
    big = np.int64(1) << 31
    for _ in range(10):
        side = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1).astype(np.int64)
        key, back, count = np.unique(side[:, 0] * big + side[:, 1], return_inverse=True, return_counts=True)
        a, b = key // big, key % big
        ask = np.where((count == 2) & ~np.isin(key, fine, assume_unique=True))[0]
        ask = ask[np.linalg.norm(X[a[ask]] - X[b[ask]], axis=1) > 6.0 * off]
        if not len(ask) or len(T) > most:
            break
        mid = (uv[a[ask]] + uv[b[ask]]) / 2
        P, du, dv = surf.at(mid)
        n = np.cross(du, dv)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        flat = N[a[ask]] + N[b[ask]]
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-300)
        n = n * np.sign((n * flat).sum(1))[:, None]
        cut = (np.linalg.norm(n - flat, axis=1) > limit) | (np.linalg.norm(P - (X[a[ask]] + X[b[ask]]) / 2, axis=1) > off)
        if not cut.any():
            break
        fine = np.union1d(fine, key[ask[~cut]])
        new = np.full(len(key), -1)
        new[ask[cut]] = len(X) + np.arange(int(cut.sum()))
        uv, X, N = np.vstack([uv, mid[cut]]), np.vstack([X, P[cut]]), np.vstack([N, n[cut]])
        m = new[back.reshape(-1, 3)]                                # new point on each side of every triangle, or -1
        k = (m >= 0).sum(1)
        out = [T[k == 0]]
        for want in (1, 2):                                         # turn the triangle so that its first side(s) are cut
            t, h = T[k == want], m[k == want]
            r = (h >= 0).argmax(1) if want == 1 else ((h < 0).argmax(1) + 1) % 3
            i = np.arange(len(t))[:, None], (r[:, None] + np.arange(3)) % 3
            (p, q, s), (x, y, _) = t[i].T, h[i].T
            out += ([np.stack([p, x, s], 1), np.stack([x, q, s], 1)] if want == 1 else
                    [np.stack([x, q, y], 1), np.stack([p, x, y], 1), np.stack([p, y, s], 1)])
        (p, q, s), (x, y, z) = T[k == 3].T, m[k == 3].T
        T = np.vstack(out + [np.stack(t, 1) for t in ((p, x, z), (x, q, y), (z, y, s), (x, y, z))])
    return X, N, T


def _extract(shape, finer: float = 0.0) -> trimesh.Trimesh | None:
    """All faces as one mesh. finer > 0: cut smaller to this accuracy, see _finer."""
    verts, tris, dirs, off = [], [], [], 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n = tri.NbNodes()
            verts.append(np.array([[q.X(), q.Y(), q.Z()] for q in
                                   (tri.Node(i).Transformed(trsf) for i in range(1, n + 1))]))
            rev = face.Orientation() == TopAbs_REVERSED
            t = []
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                t.append((a - 1 + off, c - 1 + off, b - 1 + off) if rev else (a - 1 + off, b - 1 + off, c - 1 + off))
            tris.append(np.array(t))
            BRepLib_ToolTriangulatedShape.ComputeNormals_s(face, tri)          # of the surface itself, not of the triangles
            nrm = np.array([[q.X(), q.Y(), q.Z()] for q in (tri.Normal(i).Transformed(trsf) for i in range(1, n + 1))])
            surf = _surface_of(face) if finer and tri.HasUVNodes() and trsf.Form() == gp_TrsfForm.gp_Identity else None
            if surf is not None:
                uv = np.array([[q.X(), q.Y()] for q in (tri.UVNode(i) for i in range(1, n + 1))])
                t, m = tris[-1] - off, np.nan_to_num(nrm)
                X, m, t = _finer(surf, uv, verts[-1], m, t, finer)
                if len(X) > n:
                    verts[-1], tris[-1], nrm, n = X, t + off, m, len(X)
            dirs.append(shading.corners(verts[-1], tris[-1] - off, nrm))
            off += n
        exp.Next()
    if not verts:
        return None
    tris = np.vstack(tris)
    m = trimesh.Trimesh(np.vstack(verts), tris, process=False)
    m.merge_vertices(digits_vertex=5)          # weld seams/poles that differ by < 1e-5
    good = m.nondegenerate_faces()
    m.update_faces(good)
    m.remove_unreferenced_vertices()
    return shading.attach(m, np.concatenate(dirs)[good])


def _mesh(shape, deflection: float, angle: float, fine_light: bool) -> int:
    """Triangles for every surface of the shape. Returns how many surfaces are left without."""
    if fine_light:                                                  # few triangles inside at first; _finer adds them where needed
        q = IMeshTools_Parameters()
        q.Deflection, q.Angle, q.InParallel = deflection, angle, True
        q.DeflectionInterior, q.AngleInterior = 5.0 * deflection, 1.0
        BRepMesh_IncrementalMesh(shape, q)
    else:
        BRepMesh_IncrementalMesh(shape, deflection, False, angle, True)
    return _fill_lost(shape, deflection, angle)


def _open_length(m: trimesh.Trimesh) -> float:
    """Length of the mesh's open border: 0 for a closed mesh, far more than a hairline when a piece of a surface is missing."""
    e, n = np.unique(m.edges_sorted, axis=0, return_counts=True)
    e = m.vertices[e[n == 1]]
    return float(np.linalg.norm(e[:, 1] - e[:, 0], axis=1).sum())


def tessellate(brep: rhino3dm.Brep, deflection: float = 0.01, angle: float = 0.3, fine_light: bool = False) -> trimesh.Trimesh | None:
    """Mesh in the Brep's own units. `deflection` is the max chord error in those units. fine_light: more triangles where
    the picture needs them (see _finer)."""
    finer = 0.5 * deflection if fine_light else 0.0
    shape = brep_to_shape(brep)
    lost = _mesh(shape, deflection, angle, fine_light)
    m = _extract(shape, finer)
    if lost or (brep.IsSolid and m is not None and _open_length(m) > 50 * deflection):      # hairline slits do not matter
        # The thin roundings and round tips of a finished part need their borders read more exactly than this quick reader does
        # it. Without this a finished file showed holes and notches when it was opened again, although the file itself was right.
        try:
            from . import brepread
            exact = brepread.exact_shape(brep)[0]
            left = _mesh(exact, deflection, angle, fine_light)
            x = _extract(exact, finer)
            if x is not None and (left < lost or left == lost and (m is None or _open_length(x) < _open_length(m))):
                m, lost = x, left
        except Exception as e:
            log.info("[tessellate] the exact reader could not help: %s", e)
    if lost:
        log.warning("[tessellate] %d of %d surfaces could not be meshed and are missing from the picture", lost, len(brep.Faces))
    return m
