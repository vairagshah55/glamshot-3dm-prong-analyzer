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
    assert 'trimmed_nurbs_rhino5.3dm' in r.headers.get("content-disposition", "")
    out = tmp_path / "out.3dm"
    out.write_bytes(r.content)
    f = rhino3dm.File3dm.Read(str(out))
    breps = [o.Geometry for o in f.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 4 and all(b.IsValid and b.IsSolid for b in breps)


def test_surface_polish_merges_removes_bore_overshoot_and_smooths():
    from app import surface_polish
    gem = make_gem()
    fr = ge.analyze_gem(gem)
    # Hollow collet + poking prong wedge inside bore + side strut
    outer = trimesh.creation.cylinder(radius=2.8, height=1.9, sections=48)
    outer.apply_translation([0, 0, -1.25])
    inner = trimesh.creation.cylinder(radius=1.5, height=2.2, sections=48)
    inner.apply_translation([0, 0, -1.25])
    import manifold3d as m3d
    from app import trimmer
    collet = trimmer._from_manifold(trimmer._to_manifold(outer) - trimmer._to_manifold(inner))
    wedge = trimesh.creation.box([1.8, 0.7, 1.3])
    wedge.apply_translation([1.9, 0.0, -1.25])  # pokes from x=1.0 into bore (r=1.5)
    strut = trimesh.creation.box([2.0, 0.7, 0.7])
    strut.apply_translation([3.4, 0.0, -1.25])

    sm, stats = surface_polish.unify_and_smooth(
        [collet, wedge, strut], [fr], gem_meshes=[gem], voxel=0.05, sigma_mm=0.075, max_faces=40000
    )
    assert stats["fused"] == 3 and stats["bores_detected"] == 1 and stats["bores_cleaned"] == 1, stats
    assert stats["watertight"] and len(sm.faces) > 1000
    # Verify the poking wedge inside r < 1.35 at z in [-1.7, -0.7] is gone!
    v = np.asarray(sm.vertices)
    r = np.hypot(v[:, 0], v[:, 1])
    in_bore = (v[:, 2] > -1.7) & (v[:, 2] < -0.7) & (r < 1.35)
    assert not in_bore.any(), f"metal still poking inside bore: min_r={r[in_bore].min():.3f}"


def test_round_beads_protects_lower_wall_from_denting():
    from app import extend as ext
    gem = make_gem()
    fr = ge.analyze_gem(gem)
    # Wall extending below and above girdle: lower wall vertices (z < -0.05) must NOT move!
    wall = trimesh.creation.box([0.6, 0.6, 1.2]).subdivide().subdivide()
    wall.apply_translation([fr.radius + 0.05, 0.0, -0.35])  # z from -0.95 to +0.25
    v0 = wall.vertices.copy()
    new, n = ext.round_beads(wall, [fr], [0], gem_pts=np.asarray(gem.vertices))
    assert n == 1 and new.is_watertight
    low = v0[:, 2] < -0.05
    # refine_local only appends vertices inside the upper zone, preserving original indices at [:len(v0)]
    assert np.allclose(new.vertices[:len(v0)][low], v0[low], atol=1e-6)


def test_mixed_stone_rec_layer_heights_and_shallow_bore_detection():
    from types import SimpleNamespace
    from app import analysis
    def _scaled_gem(target_r):
        g = make_gem()
        s = target_r / ge.analyze_gem(g).radius
        g.apply_scale(s)
        return g
    # 1) Mixed stone layers: big stones get crown_h + 0.05, small stones end just under the table
    g_big = _scaled_gem(1.25)
    g_sm = _scaled_gem(0.83)
    p_big = SimpleNamespace(index=0, kind="GEM", layer="Gem 01", mesh=g_big, name="big", obj_id=0)
    p_sm = SimpleNamespace(index=1, kind="GEM", layer="Gem 03", mesh=g_sm, name="sm", obj_id=1)
    pr = trimesh.creation.cylinder(radius=0.3, height=1.8, sections=24)
    pr.apply_translation([1.3, 0.0, 0.2])
    p_pr = SimpleNamespace(index=2, kind="PRONG", layer="Metal", mesh=pr, name="p", obj_id=2)
    a = analysis.analyze([p_big, p_sm, p_pr])
    assert "Gem 01" in a["rec_layer_heights"] and "Gem 03" in a["rec_layer_heights"]
    sm = ge.analyze_gem(g_sm)
    assert a["rec_layer_heights"]["Gem 01"] > a["rec_layer_heights"]["Gem 03"] + 0.05
    assert 0.7 * (sm.table_h - sm.girdle_h) < a["rec_layer_heights"]["Gem 03"] < sm.table_h - sm.girdle_h

    # 2) Shallow 0.035 mm bore intrusion is caught (matching real ring collet wedges)
    fr = ge.analyze_gem(g_big)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeBox
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
    outer = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, fr.girdle_h - 1.8), gp_Dir(0, 0, 1)), 1.05, 1.35).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, fr.girdle_h - 2.0), gp_Dir(0, 0, 1)), 0.62, 1.75).Shape()
    collet = BRepAlgoAPI_Cut(outer, hole).Shape()
    wedge = BRepPrimAPI_MakeBox(gp_Pnt(0.585, -0.06, fr.girdle_h - 1.5), gp_Pnt(0.75, 0.06, fr.girdle_h - 1.1)).Shape()
    bad = BRepAlgoAPI_Fuse(collet, wedge).Shape()
    bores = npol.detect_bores(npol._mesh(bad), [fr])
    assert bores and bores[0]["has_intrusion"], bores


def test_retainer_zones_trim_only_castle_walls_that_stand_too_tall():
    g_sm = make_gem()
    g_sm.apply_scale(0.83 / ge.analyze_gem(g_sm).radius)
    fr = ge.analyze_gem(g_sm)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    cr = fr.table_h - fr.girdle_h
    gz = float(fr.center[2] + fr.girdle_h)
    wall = lambda top: npol._mesh(BRepPrimAPI_MakeBox(gp_Pnt(0.75, -0.2, gz - 0.3), gp_Pnt(1.15, 0.2, gz + top)).Shape())
    zones = npol._retainer_zones(wall(1.4 * cr), [fr])
    assert zones and zones[0]["trim"] and zones[0]["target_h"] < zones[0]["cur_top"] - 0.02, zones
    zones = npol._retainer_zones(wall(0.72 * cr), [fr])              # already below the table: keeps its height
    assert zones and not zones[0]["trim"] and zones[0]["apex"] >= zones[0]["cur_top"], zones


def test_surface_polish_reports_exact_band_voxels():
    from app import surface_polish
    a = trimesh.creation.box([2.0, 2.0, 2.0])
    b = trimesh.creation.box([1.2, 1.2, 2.4])
    b.apply_translation([0.5, 0.0, 0.0])
    sm, stats = surface_polish.unify_and_smooth([a, b], [], voxel=0.08, sigma_mm=0.10, max_faces=20000)
    assert sm.is_watertight and stats["exact_band_voxels"] > 0


def test_thin_strands_removes_hair_wire_keeps_prong():
    from types import SimpleNamespace
    from app import extend as ext
    prong = trimesh.creation.cylinder(radius=0.35, height=3.0, sections=24)
    hair = trimesh.creation.cylinder(radius=0.02, height=2.0, sections=16)  # 0.04 mm diameter stray wire
    hair.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    parts = [
        SimpleNamespace(index=10, kind="PRONG", layer="Heads", mesh=prong),
        SimpleNamespace(index=11, kind="STATIC", layer="Metal", mesh=hair),
    ]
    assert ext.thin_strands(parts) == [11]


def test_groove_preserving_smooth_retains_narrow_slit_depth():
    from app import surface_polish as sp
    # Two blocks separated by a 0.14 mm narrow vertical slit along X=0
    left = trimesh.creation.box([1.0, 1.5, 1.5]); left.apply_translation([-0.57, 0.0, 0.0])
    right = trimesh.creation.box([1.0, 1.5, 1.5]); right.apply_translation([0.57, 0.0, 0.0])
    base = trimesh.creation.box([2.14, 1.5, 0.6]); base.apply_translation([0.0, 0.0, -0.75])
    import manifold3d as m3d
    from app import trimmer
    fused = m3d.Manifold.batch_boolean([trimmer._to_manifold(m) for m in (left, right, base)], m3d.OpType.Add)
    raw = trimmer._from_manifold(fused)
    vx = 0.035
    lo, hi = raw.bounds[0] - 0.3, raw.bounds[1] + 0.3
    dims = np.ceil((hi - lo) / vx).astype(int) + 1
    occ = sp._rasterize_occ(raw, lo, dims, vx)
    sdf_raw = sp._vtk_edt(~occ, vx) - sp._vtk_edt(occ, vx)
    sp._refine_narrow_band_exact_sdf(sdf_raw, occ, raw, lo, vx, 0.20)
    from scipy import ndimage
    sdf_global = ndimage.gaussian_filter(sdf_raw, sigma=0.078 / vx, mode="nearest")
    sdf_gp = sp._groove_preserving_smooth(sdf_raw, vx, sigma_mm=0.078, groove_sigma_mm=0.022)
    # Sample inside the middle of the narrow air slit (x=0, y=0, z=0.0): positive = open air (unfilled)
    ix = int(round((0.0 - lo[0]) / vx))
    iy = int(round((0.0 - lo[1]) / vx))
    iz = int(round((0.0 - lo[2]) / vx))
    assert sdf_gp[iz, iy, ix] > sdf_global[iz, iy, ix] + 0.015, (sdf_gp[iz, iy, ix], sdf_global[iz, iy, ix])


def test_strip_thin_bridges_removes_fused_wire_and_keeps_thick_prongs():
    from app import surface_polish as sp
    import manifold3d as m3d
    from app import trimmer
    p1 = trimesh.creation.cylinder(radius=0.35, height=2.5, sections=24); p1.apply_translation([-0.9, 0, 0])
    p2 = trimesh.creation.cylinder(radius=0.35, height=2.5, sections=24); p2.apply_translation([0.9, 0, 0])
    wire = trimesh.creation.cylinder(radius=0.03, height=1.8, sections=16)
    wire.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    fused = m3d.Manifold.batch_boolean([trimmer._to_manifold(m) for m in (p1, p2, wire)], m3d.OpType.Add)
    raw = trimmer._from_manifold(fused)
    vx = 0.035
    lo, hi = raw.bounds[0] - 0.25, raw.bounds[1] + 0.25
    dims = np.ceil((hi - lo) / vx).astype(int) + 1
    occ = sp._rasterize_occ(raw, lo, dims, vx)
    cleaned = sp._strip_thin_bridges(occ, vx)
    ix_mid = int(round((0.0 - lo[0]) / vx))
    ix_p1 = int(round((-0.9 - lo[0]) / vx))
    iy = int(round((0.0 - lo[1]) / vx))
    iz = int(round((0.0 - lo[2]) / vx))
    assert not cleaned[iz, iy, ix_mid], "thin bridge wire should be stripped"
    assert cleaned[iz, iy, ix_p1], "thick prong core must stay intact"


def test_static_meshes_protects_standalone_prongs_from_retainer_trim():
    from app import surface_polish as sp
    g = make_gem()
    g.apply_scale(0.83 / GIRDLE_R)
    fr = ge.analyze_gem(g)
    gz = float(fr.center[2] + fr.girdle_h)
    # Small-stone ring with tall standalone prong (no STATIC castle wall): must keep full height!
    prong = trimesh.creation.box([0.35, 0.35, 1.0])
    prong.apply_translation([0.85, 0.0, gz - 0.25])  # top at gz + 0.25
    sm, stats = sp.unify_and_smooth([prong], [fr], voxel=0.06, sigma_mm=0.05, static_meshes=[], max_faces=20000)
    assert stats["retainers_trimmed"] == 0, stats





def test_protect_meshes_keeps_prong_beside_a_retainer_wall_from_being_notched():
    """Reshaping a castle wall must not cut a prong part that grows out of it (the stem got a notch and the smoothing
    then sagged it). Prong parts passed as protect_meshes stay whole."""
    from app import surface_polish as sp
    g = make_gem()
    g.apply_scale(0.83 / GIRDLE_R)
    fr = ge.analyze_gem(g)
    gz = float(fr.center[2] + fr.girdle_h)
    wall = trimesh.creation.box([0.45, 0.45, 1.2])
    wall.apply_translation([0.95, 0.0, gz + 0.25])             # flat-topped boxy wall in the ring, well above the cut height
    prong = trimesh.creation.cylinder(radius=0.17, height=1.2, sections=32)
    prong.apply_translation([0.95, 0.05, gz + 0.6])             # round prong growing out of the wall, top at gz + 1.2

    def prong_top(mesh):
        v = np.asarray(mesh.vertices)
        near = (np.hypot(v[:, 0] - 0.95, v[:, 1] - 0.05) < 0.12)
        return float(v[near, 2].max() - gz)

    kw = dict(voxel=0.05, sigma_mm=0.04, static_meshes=[wall], max_faces=40000)
    cut, st_cut = sp.unify_and_smooth([wall, prong], [fr], **kw)
    kept, st_kept = sp.unify_and_smooth([wall, prong], [fr], protect_meshes=[prong], **kw)
    assert st_cut["retainers_trimmed"] >= 1 and st_kept["retainers_trimmed"] >= 1, (st_cut, st_kept)
    assert len(kept.split()) == 1                              # a cut stem would leave the tip floating
    assert prong_top(kept) > 1.1, prong_top(kept)              # with it the prong keeps its height (1.20)


def test_tiled_isosurface_matches_single_tile_and_is_watertight():
    from app import surface_polish as sp
    raw = trimesh.creation.box(extents=(3.0, 1.2, 0.2))
    lo, hi = raw.bounds[0] - 0.4, raw.bounds[1] + 0.4
    kw = dict(vx=0.05, sigma_mm=0.08, groove_sigma_mm=0.08, bores=[], gem_meshes=None, workers=1)
    many, st = sp._tiled_isosurface(raw, lo, hi, tile_mm=1.0, **kw)
    one, _ = sp._tiled_isosurface(raw, lo, hi, tile_mm=50.0, **kw)
    assert st["tiles"] > 1
    a, b = sp._vtk_to_trimesh(many), sp._vtk_to_trimesh(one)
    assert a.is_watertight and b.is_watertight
    assert len(a.faces) == len(b.faces)
    assert abs(a.volume - b.volume) < 1e-6 * abs(b.volume)


def test_repair_watertight_removes_three_way_edge():
    from app import surface_polish as sp
    m = trimesh.creation.box(extents=(1, 1, 1))
    v = m.vertices
    a, b = m.edges_sorted[0]
    extra = np.vstack([v, v[a] + np.array([0.3, 0.3, 0.3])])
    f = np.vstack([m.faces, [[a, b, len(v)]]])
    bad = trimesh.Trimesh(extra, f, process=False)
    assert not bad.is_watertight
    fixed, ok = sp._repair_watertight(bad)
    assert ok and fixed.is_watertight


def test_tiled_isosurface_is_watertight_when_a_face_lies_on_a_sample_plane():
    from app import surface_polish as sp
    vx = 0.05
    # flat stem ends exactly on lattice planes that are also tile seams (z = lo + 20 * vx and lo + 40 * vx)
    lo = np.array([-1.0, -1.0, -1.0])
    cyl = trimesh.creation.cylinder(radius=0.3, height=40 * vx, sections=48)
    cyl.apply_translation([0.0, 0.0, lo[2] + 40 * vx / 2 + 20 * vx])
    hi = np.array([1.0, 1.0, lo[2] + 60 * vx + 0.4])
    poly, st = sp._tiled_isosurface(cyl, lo, hi, vx, sigma_mm=0.078, groove_sigma_mm=0.078, bores=[], gem_meshes=None,
                                    tile_mm=1.0, workers=1)
    m = sp._vtk_to_trimesh(poly)
    assert st["tiles"] > 1
    assert m.is_watertight and abs(m.volume) > 0.1
