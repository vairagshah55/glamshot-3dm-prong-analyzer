"""Files saved with 'Save Small' hold raw NURBS Breps and no render meshes: they must still load."""
import numpy as np
import pytest
import rhino3dm

from app import parser, tessellate
from app.exporter import to_rhino_mesh


def _cyl():
    return rhino3dm.Cylinder(rhino3dm.Circle(rhino3dm.Point3d(0, 0, 0), 0.3), 3.0).ToBrep(True, True)


def test_box_exact():
    b = rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(0, 0, 0), rhino3dm.Point3d(1, 2, 3))))
    m = tessellate.tessellate(b, 0.01)
    assert m.is_watertight and m.volume == pytest.approx(6.0, rel=1e-6)


def test_cylinder_rational_surface():
    m = tessellate.tessellate(_cyl(), 0.005)
    assert m.is_watertight and m.volume == pytest.approx(np.pi * 0.09 * 3, rel=0.01)


def test_sphere_poles_and_seam():
    s = rhino3dm.Brep.CreateFromSphere(rhino3dm.Sphere(rhino3dm.Point3d(1, 2, 3), 5.0))
    m = tessellate.tessellate(s, 0.01)
    assert m.is_watertight and m.volume == pytest.approx(4 / 3 * np.pi * 125, rel=0.01)


def test_brep_only_file_loads_and_classifies(tmp_path):
    f = rhino3dm.File3dm()
    lay = {}
    for n in ("Gems", "Prongs"):
        l = rhino3dm.Layer(); l.Name = n; lay[n] = f.Layers.Add(l)
    at = rhino3dm.ObjectAttributes(); at.LayerIndex = lay["Prongs"]
    f.Objects.AddBrep(_cyl(), at)
    p = str(tmp_path / "brep.3dm")
    assert f.Write(p, 7)
    _, parts, _ = parser.load(p)
    assert parts[0].mesh is not None and parts[0].mesh.is_watertight
    assert parts[0].kind == "PRONG"


def _faces(shape):
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(TopoDS.Face(exp.Current()))
        exp.Next()
    return out


def _box():
    return tessellate.brep_to_shape(rhino3dm.Brep.CreateFromBox(
        rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(0, 0, 0), rhino3dm.Point3d(1, 2, 3)))))


def test_border_that_jumped_across_its_neighbour_is_found_again():
    """Regression: one border point on the wrong side of a fold made two borders cross, and the biggest surface of the
    band was missing from the preview."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt2d
    from scipy.interpolate import make_interp_spline
    face = _faces(_box())[0]
    surf = BRep_Tool.Surface_s(face)
    border = tessellate._border(face)
    assert not len(tessellate._crossings([uv for _, _, uv in border]))
    e, t, uv = border[0]
    others = np.vstack([b[2] for b in border[1:]])
    bent = uv.copy()
    k = 6                                                           # pushed out past the border that starts at this corner
    near = others[np.argmin(np.linalg.norm(others - uv[0], axis=1) + 9 * (np.linalg.norm(others - uv[0], axis=1) < 0.02))]
    bent[k] = uv[0] - 0.02 * (uv[-1] - uv[0]) / np.linalg.norm(uv[-1] - uv[0]) + 0.5 * (near - uv[0])
    sp = make_interp_spline(t, bent, k=1)
    poles = tessellate.TColgp_Array1OfPnt2d(1, len(sp.c))
    for i, (u, v) in enumerate(sp.c):
        poles.SetValue(i + 1, gp_Pnt2d(float(u), float(v)))
    kn, m = np.unique(sp.t, return_counts=True)
    BRep_Builder().UpdateEdge(e, Geom2d_BSplineCurve(poles, tessellate._real1(kn), tessellate._int1(m), 1), face, 1e-6)
    assert len(tessellate._crossings([b[2] for b in tessellate._border(face)]))
    assert tessellate._untangle(face, surf)
    fixed = tessellate._border(face)
    assert not len(tessellate._crossings([b[2] for b in fixed]))
    assert np.abs(fixed[0][2] - uv).max() < 1e-6


def test_surface_the_mesher_gave_up_on_is_tried_again():
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    shape = _box()
    BRepMesh_IncrementalMesh(shape, 0.01, False, 0.3, True)
    BRepTools.Clean_s(_faces(shape)[2])
    assert tessellate._extract(shape).area < 21.9
    assert tessellate._fill_lost(shape, 0.01, 0.3) == 0
    assert tessellate._extract(shape).area == pytest.approx(22.0)
