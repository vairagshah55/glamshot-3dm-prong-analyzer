"""Tessellate raw NURBS Breps (files saved with 'Save Small' carry no render meshes).

rhino3dm Brep -> OpenCascade (OCP) shape -> BRepMesh -> trimesh. All open source (LGPL).
"""
from __future__ import annotations
import numpy as np
import trimesh
import rhino3dm

from OCP import collections as _C
TColgp_Array2OfPnt, TColgp_Array1OfPnt = _C.Array2_gp_Pnt, _C.Array1_gp_Pnt
TColStd_Array2OfReal, TColStd_Array1OfReal, TColStd_Array1OfInteger = _C.Array2_double, _C.Array1_double, _C.Array1_int
from OCP.Geom import Geom_BSplineSurface, Geom_BSplineCurve
from OCP.gp import gp_Pnt
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCP.ShapeFix import ShapeFix_Face
from OCP.TopoDS import TopoDS_Face, TopoDS_Wire
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopoDS import TopoDS
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex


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
        faces.append(f.Reversed() if face.OrientationIsReversed else f)

    sew = BRepBuilderAPI_Sewing(1e-3)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    return sew.SewedShape()


def _extract(shape) -> trimesh.Trimesh | None:
    verts, tris, off = [], [], 0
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
            off += n
        exp.Next()
    if not verts:
        return None
    m = trimesh.Trimesh(np.vstack(verts), np.vstack(tris), process=False)
    m.merge_vertices(digits_vertex=5)          # weld seams/poles that differ by < 1e-5
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    return m


def tessellate(brep: rhino3dm.Brep, deflection: float = 0.01, angle: float = 0.3) -> trimesh.Trimesh | None:
    """Mesh in the Brep's own units. `deflection` is the max chord error in those units."""
    shape = brep_to_shape(brep)
    BRepMesh_IncrementalMesh(shape, deflection, False, angle, True)
    return _extract(shape)
