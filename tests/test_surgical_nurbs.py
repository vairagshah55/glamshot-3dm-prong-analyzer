import numpy as np
import rhino3dm
import trimesh
import pytest
from fastapi.testclient import TestClient

from app import nurbs, nurbs_polish as npol, preview, geometry_engine as ge
from app.exporter import to_rhino_mesh
from app.main import app
from app.pipeline import process
from tests.test_pipeline import GIRDLE_R, HEIGHT, make_gem


def _box_brep(x0, y0, z0, x1, y1, z1):
    return rhino3dm.Brep.CreateFromBox(
        rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(x0, y0, z0), rhino3dm.Point3d(x1, y1, z1)))
    )


def test_preview_suggest_defaults_to_100(tmp_path):
    from tests.test_pipeline import build_file
    src = str(tmp_path / "in.3dm")
    build_file(src)
    pv = preview.preview(src)
    stones = (pv.get("suggest") or {}).get("stones") or {}
    assert stones
    for st in stones.values():
        assert st["scale"] == 100


def test_edge_dihedral_cube_all_convex():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    box = BRepPrimAPI_MakeBox(2.0, 2.0, 2.0).Shape()
    ef = npol._edge_face_map(box)
    assert len(ef) == 12
    angs = [npol.edge_dihedral(e, fs[0], fs[1]) for e, fs in ef if len(fs) == 2]
    assert len(angs) == 12
    assert all(a is not None and 89.0 <= a <= 91.0 for a in angs), angs


def test_clean_azur_bore_removes_poking_prong():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.BRepCheck import BRepCheck_Analyzer

    gem = make_gem()
    fr = ge.analyze_gem(gem)
    # Hollow collet under the gem: outer r=2.8, inner open azur bore r=1.5, from z=-2.2 to z=-0.3
    outer = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -2.2), gp_Dir(0, 0, 1)), 2.8, 1.9).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -2.3), gp_Dir(0, 0, 1)), 1.5, 2.1).Shape()
    collet = BRepAlgoAPI_Cut(outer, bore).Shape()
    # A sharp prong wedge poking through the collet wall inside the bore (x from 1.0 to 2.9, y -0.35..0.35)
    wedge = BRepPrimAPI_MakeBox(gp_Pnt(1.0, -0.35, -2.0), gp_Pnt(2.9, 0.35, -0.5)).Shape()
    dirty = BRepAlgoAPI_Fuse(collet, wedge).Shape()
    v_dirty = nurbs._volume(dirty)

    cleaned, stats, bores = npol.clean_azur_bores(dirty, [fr])
    assert stats["detected"] == 1, stats
    assert stats["cleaned"] == 1, stats
    assert len(bores) == 1 and bores[0]["has_intrusion"]
    assert nurbs._volume(cleaned) < v_dirty - 0.1
    assert BRepCheck_Analyzer(cleaned).IsValid()

    # Re-running on the cleaned solid should detect no remaining intrusion
    _, stats2, bores2 = npol.clean_azur_bores(cleaned, [fr])
    assert stats2["cleaned"] == 0
    assert bores2 and not bores2[0]["has_intrusion"]


def test_trim_and_round_retainers_on_boxy_walls():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.gp import gp_Pnt
    from OCP.BRepCheck import BRepCheck_Analyzer

    gem = make_gem()
    fr = ge.analyze_gem(gem)
    # Build a static ring base with two sharp flat-topped boxy retaining walls around the stone (height 1.55 > crown 1.2)
    base = BRepPrimAPI_MakeBox(gp_Pnt(-3.6, -3.6, -0.8), gp_Pnt(3.6, 3.6, -0.1)).Shape()
    wall1 = BRepPrimAPI_MakeBox(gp_Pnt(2.3, -0.5, -0.2), gp_Pnt(3.1, 0.5, 1.55)).Shape()
    wall2 = BRepPrimAPI_MakeBox(gp_Pnt(-3.1, -0.5, -0.2), gp_Pnt(-2.3, 0.5, 1.55)).Shape()
    body = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(base, wall1).Shape(), wall2).Shape()
    v0 = nurbs._volume(body)

    out, stats = npol.trim_and_round_retainers(body, [fr], roundness=0.7)
    assert stats["zones"] == 1, stats
    assert stats["trimmed"] == 1, stats
    assert (stats["rounded_edges"] + stats["chamfered_edges"]) >= 1, stats
    assert nurbs._volume(out) < v0
    assert BRepCheck_Analyzer(out).IsValid()


def test_soften_convex_edges_rounds_cube():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.BRepCheck import BRepCheck_Analyzer
    box = BRepPrimAPI_MakeBox(4.0, 4.0, 4.0).Shape()
    v0 = nurbs._volume(box)
    out, stats = npol.soften_convex_edges(box, [], [], radius=0.05)
    assert (stats["outer_filleted"] + stats["outer_chamfered"]) >= 1, stats
    assert nurbs._volume(out) < v0
    assert BRepCheck_Analyzer(out).IsValid()


def test_nurbs_merges_static_and_static_and_keeps_materials(tmp_path):
    src, dst, nurbs3dm = (str(tmp_path / n) for n in ("in.3dm", "out.3dm", "out_nurbs.3dm"))
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    mat = rhino3dm.Material()
    mat.Name = "Gold18k"
    mat.DiffuseColor = (212, 175, 55, 255)
    mi = f.Materials.Add(mat)
    l_metal = rhino3dm.Layer(); l_metal.Name = "Metal"
    li = f.Layers.Add(l_metal)
    # Two overlapping STATIC boxes forming a real 90-deg T-joint seam (must merge & fillet/chamfer when blend=True!)
    for box_args in ((0.0, 0.0, 0.0, 2.0, 2.0, 2.0), (1.5, 0.3, 0.3, 3.5, 1.7, 1.7)):
        at = rhino3dm.ObjectAttributes()
        at.LayerIndex = li
        at.MaterialIndex = mi
        at.MaterialSource = rhino3dm.ObjectMaterialSource.MaterialFromObject
        f.Objects.AddBrep(_box_brep(*box_args), at)
    assert f.Write(src, 7)

    rep = process(src, dst, HEIGHT, nurbs3dm_path=nurbs3dm, blend=True)
    nb = rep["nurbs"]
    assert nb["joined"]["solids"] == 1 and nb["joined"]["merged"] == 1, nb
    assert (nb["joined"].get("filleted", 0) + nb["joined"].get("chamfered", 0)) >= 1, nb
    out = rhino3dm.File3dm.Read(nurbs3dm)
    assert len(out.Materials) == 1 and out.Materials[0].Name == "Gold18k"
    breps = [o.Geometry for o in out.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 1 and breps[0].IsValid and breps[0].IsSolid


def test_nurbs_flush_and_low_roundness_skip_smooth_tip(tmp_path):
    from tests.test_pipeline import _brep_prongs_file
    src, dst, nurbs3dm = (str(tmp_path / n) for n in ("in.3dm", "out.3dm", "out_nurbs.3dm"))
    _brep_prongs_file(src, top=2.6)
    rep = process(src, dst, HEIGHT, tip_roundness=0.7, finish="flush", nurbs3dm_path=nurbs3dm)
    assert rep["nurbs"].get("smooth_prongs", 0) == 0, rep["nurbs"]
    rep2 = process(src, dst, HEIGHT, tip_roundness=0.2, finish="dome", nurbs3dm_path=nurbs3dm)
    assert rep2["nurbs"].get("smooth_prongs", 0) == 0, rep2["nurbs"]


def test_process_3dm_supports_nurbs_flag(tmp_path):
    from tests.test_pipeline import _brep_prongs_file
    src = str(tmp_path / "in.3dm")
    _brep_prongs_file(src, top=2.6)
    with open(src, "rb") as fh:
        r = TestClient(app).post("/process-3dm", files={"file": ("in.3dm", fh)},
                                 data={"prong_height_mm": "0.35", "nurbs": "true"})
    assert r.status_code == 200, r.text
    assert 'trimmed_nurbs.3dm' in r.headers.get("content-disposition", "")
    out = tmp_path / "out.3dm"
    out.write_bytes(r.content)
    f = rhino3dm.File3dm.Read(str(out))
    breps = [o.Geometry for o in f.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 4 and all(b.IsValid and b.IsSolid for b in breps)
