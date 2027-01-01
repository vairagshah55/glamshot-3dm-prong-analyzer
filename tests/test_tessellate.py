"""Files saved with 'Save Small' hold raw NURBS Breps and no render meshes: they must still load."""
import numpy as np
import pytest
import rhino3dm

from app import parser, shading, tessellate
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


def test_finished_metal_is_drawn_with_the_light_of_its_true_surface():
    """Regression: a large face holding a rounded edge and a plain area got triangles reaching from one into the other. The
    edge's shine was drawn far across the plain area although the surface was fine."""
    from app import surface_fit as sf
    from tests.test_surface_fit import angles, ridge, tris, torus
    V, q = torus(240, 100)
    V = ridge(*np.divmod(np.arange(len(V)), 100) * np.array([[2 * np.pi / 240], [2 * np.pi / 100]]))[0]
    brep, _ = sf.fit_brep(V, tris(q))
    def wrong(m):
        """How far the drawn light is off in the middle of the triangles: average over the metal, in degrees."""
        n = m.metadata[shading.KEY].astype(float).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        true = ridge(*angles(m.triangles_center))[1]
        return np.average(np.degrees(np.arccos(np.clip((n * true).sum(1), -1, 1))), weights=m.area_faces)
    plain, fine = tessellate.tessellate(brep), tessellate.tessellate(brep, fine_light=True)
    assert wrong(fine) < 0.5 * wrong(plain)
    assert abs(fine.volume - plain.volume) < 0.005 * plain.volume
    edges = np.sort(fine.edges, axis=1)
    assert len(fine.edges_unique) < 1.02 * len(edges) / 2           # cut triangles still share their edges: no cracks
    assert not parser._fitted(brep)                                 # only two or three faces: treated like any CAD part


def test_only_finished_metal_gets_the_finer_picture(tmp_path):
    """Regression: read from a file, a surface no longer says that it is a NURBS surface, and no finished file was ever
    recognised. So the faces here come from saved files."""
    from app import surface_fit as sf
    from tests.test_surface_fit import tris, torus
    def saved(brep):
        f = rhino3dm.File3dm()
        f.Objects.AddBrep(brep)
        f.Write(str(tmp_path / "x.3dm"), 5)
        b = rhino3dm.File3dm.Read(str(tmp_path / "x.3dm")).Objects[0].Geometry
        return [b.Faces[i] for i in range(len(b.Faces))]
    many = lambda faces, n: type("Brep", (), {"Faces": (faces * n)[:n]})()
    V, q = torus(240, 100)
    fitted = saved(sf.fit_brep(V, tris(q))[0])
    points = lambda s: s.Points.CountU * s.Points.CountV
    dense = [f for f in fitted if points(f.UnderlyingSurface().ToNurbsSurface()) > 1000]
    assert dense and parser._fitted(many(dense, 25))
    assert not parser._fitted(many(dense, 5))                       # a CAD part with a few free-form faces
    ball = saved(rhino3dm.Sphere(rhino3dm.Point3d(0, 0, 0), 1.0).ToBrep())
    assert not parser._fitted(many(ball, 25))
    assert not parser._fitted(type("Brep", (), {"Faces": dense * 25 + ball})())


@pytest.mark.parametrize("fault", ["a surface is lost", "a piece is missing"])
def test_a_part_the_quick_reader_gets_wrong_is_read_exactly(monkeypatch, caplog, fault):
    """Regression: a finished multi-solid file (thin roundings along every edge) showed holes, some as large as half a band,
    or notches in its prong tips, when it was opened again. The file was right; the quick reader's borders did not fit the surfaces well enough."""
    import rhino3dm
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    box = rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(0, 0, 0), rhino3dm.Point3d(1, 2, 3))))
    sides = _faces(_box())[:5]

    def quick(brep):                      # a surface that cannot be meshed, as the quick reader makes them now and then
        from OCP.TopoDS import TopoDS_Face
        from OCP.Geom import Geom_Plane
        from OCP.gp import gp_Pnt, gp_Dir
        c, bb, bare = TopoDS_Compound(), BRep_Builder(), TopoDS_Face()
        bb.MakeCompound(c)
        bb.MakeFace(bare, Geom_Plane(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 1e-7)
        for f in sides + [bare] * (fault == "a surface is lost"):
            bb.Add(c, f)
        return c

    monkeypatch.setattr(tessellate, "brep_to_shape", quick)
    m = tessellate.tessellate(box)
    assert m.is_watertight and m.volume == pytest.approx(6.0), (m.is_watertight, m.volume)
    assert "missing from the picture" not in caplog.text
