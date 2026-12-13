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
