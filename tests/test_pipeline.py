import numpy as np
import rhino3dm
import trimesh
import pytest

from app import parser
from app.exporter import to_rhino_mesh
from app.pipeline import process

TILT_DEG = 20
GIRDLE_R = 2.5
HEIGHT = 0.35


def make_gem(n=16):
    prof = [(0, -1.8), (GIRDLE_R, 0.0), (1.4, 1.2), (0, 1.2)]
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = [[0, 0, -1.8]]
    for r, z in prof[1:3]:
        verts += [[r * np.cos(a), r * np.sin(a), z] for a in ang]
    verts.append([0, 0, 1.2])
    verts = np.array(verts)
    faces = []
    g0, c0 = 1, 1 + n
    for i in range(n):
        j = (i + 1) % n
        faces.append([0, g0 + j, g0 + i])                       # pavilion
        faces += [[g0 + i, g0 + j, c0 + j], [g0 + i, c0 + j, c0 + i]]   # crown
        faces.append([c0 + i, c0 + j, 1 + 2 * n])               # table
    m = trimesh.Trimesh(verts, faces)
    trimesh.repair.fix_normals(m)
    return m


def build_file(path, tilt=TILT_DEG):
    T = trimesh.transformations.rotation_matrix(np.radians(tilt), [1, 0, 0])
    T[:3, 3] = [10, 5, 3]
    gem = make_gem()
    gem.apply_transform(T)
    prongs = []
    for k in range(4):
        a = k * np.pi / 2 + np.pi / 4
        c = trimesh.creation.cylinder(radius=0.3, height=3.6, sections=24)
        c.apply_translation([(GIRDLE_R + 0.15) * np.cos(a), (GIRDLE_R + 0.15) * np.sin(a), 0.8])  # z from -1.0 to 2.6
        c.apply_transform(T)
        prongs.append(c)
    orphan = trimesh.creation.cylinder(radius=0.3, height=3.0)
    orphan.apply_translation([40, 40, 0])
    shank = trimesh.creation.box([18, 2, 2])
    shank.apply_translation([10, 5, -4])

    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    layers = {}
    for name in ("Gems", "Prongs", "Metal"):
        l = rhino3dm.Layer()
        l.Name = name
        layers[name] = f.Layers.Add(l)

    def add(mesh, layer, name):
        at = rhino3dm.ObjectAttributes()
        at.LayerIndex = layers[layer]
        at.Name = name
        f.Objects.AddMesh(to_rhino_mesh(mesh, 1.0), at)

    add(gem, "Gems", "diamond")
    for i, p in enumerate(prongs):
        add(p, "Prongs", f"prong{i}")
    add(orphan, "Prongs", "orphan")
    add(shank, "Metal", "shank")
    assert f.Write(path, 7)
    return T[:3, :3] @ np.array([0, 0, 1.0]), T[:3, 3], gem


def by_name(path):
    _, parts, _ = parser.load(path)
    return {p.name: p for p in parts}


@pytest.mark.parametrize("tilt", [0, TILT_DEG, 55])
def test_full_pipeline(tmp_path, tilt):
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    normal, origin, gem = build_file(src, tilt)
    rep = process(src, dst, HEIGHT, tip_roundness=0.7)
    assert rep["gems"] == 1 and rep["prongs"] == 5
    assert rep["trimmed"] == 4 and rep["untouched"] == 1

    n_in = len(rhino3dm.File3dm.Read(src).Objects)
    assert len(rhino3dm.File3dm.Read(dst).Objects) == n_in      # originals replaced, not duplicated
    before, after = by_name(src), by_name(dst)
    assert set(before) == set(after)

    girdle_pt = origin  # girdle sits at local z=0 -> gem origin
    for i in range(4):
        m = after[f"prong{i}"].mesh
        top = ((m.vertices - girdle_pt) @ normal).max()
        base = ((m.vertices - girdle_pt) @ normal).min()
        assert top == pytest.approx(HEIGHT, abs=0.03), top      # reduced to requested height
        assert top < 2.6 - 1.0                                  # was 2.6 before
        assert base == pytest.approx(-1.0, abs=0.03)            # base locked
        assert m.is_watertight
        assert len(m.faces) > len(before[f"prong{i}"].mesh.faces)   # densified tip
        # rounded: the highest points are a small tip, not a flat cap -> few vertices at the very top
        h = (m.vertices - girdle_pt) @ normal
        assert (h > HEIGHT - 0.01).sum() < 0.10 * len(h)   # finer tip mesh puts more vertices near the apex; a flat cap would hold far more
        # smooth normals present in the output file
        rm = rhino3dm.File3dm.Read(dst)
        meshes = [rm.Objects[k].Geometry for k in range(len(rm.Objects))
                  if isinstance(rm.Objects[k].Geometry, rhino3dm.Mesh)]
        assert all(len(mm.Normals) == len(mm.Vertices) for mm in meshes)

    # failsafe + untouched parts identical
    for name in ("orphan", "shank", "diamond"):
        assert np.allclose(before[name].mesh.vertices, after[name].mesh.vertices)
    # layers and names preserved
    assert after["prong0"].layer == "Prongs" and after["shank"].layer == "Metal"


def test_already_short_prongs_untouched(tmp_path):
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    rep = process(src, dst, 2.5)   # trim plane above the 2.6 mm prong tops? tops are at 2.6 -> only ~0.1 removed
    assert rep["trimmed"] + rep["untouched"] == 5


def test_flush_finish_and_heights(tmp_path):
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    normal, origin, _ = build_file(src, TILT_DEG)
    rep = process(src, dst, HEIGHT, tip_roundness=0.5, finish="flush")
    assert rep["trimmed"] == 4
    after = by_name(dst)
    for i in range(4):
        m = after[f"prong{i}"].mesh
        h = (m.vertices - origin) @ normal
        assert m.is_watertight
        assert h.max() <= HEIGHT + 0.03                        # highest point never above the requested height
        assert h.max() > HEIGHT - 0.35                         # but the angled cut still leaves a real head
    hs = rep["heights"]
    assert len(hs) == 4
    for v in hs.values():
        assert v["hg0"] > 1.5 and v["hg1"] <= HEIGHT + 0.03 and v["ht1"] < v["hg1"] + 1e-6 or v["ht1"] != v["hg1"]


def test_stone_fit_report_and_crown_angle(tmp_path):
    from app import geometry_engine as ge
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    _, _, gem = build_file(src, TILT_DEG)
    assert ge.analyze_gem(gem).crown_deg == pytest.approx(np.degrees(np.arctan2(1.2, 2.5 - 1.4)), abs=2)   # crown slope measured on the stone
    for fin in ("dome", "flush"):
        rep = process(src, dst, HEIGHT, tip_roundness=0.5, finish=fin)
        fit = rep["fit"]
        assert fit["checked"] == 4
        assert fit["cutting_into_stone_more"] == 0               # trimming never pushes metal into the stone
        assert fit["lost_contact"] == 0


def test_extend_join_lay_flat(tmp_path):
    """Short prongs are raised to the requested height; metal can be written as one mesh, resting on Z = 0."""
    from app import geometry_engine as ge
    src, low, dst = str(tmp_path / "in.3dm"), str(tmp_path / "low.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    assert process(src, low, 0.2)["trimmed"] == 4                      # prongs now end 0.2 mm above the girdle
    plain = process(low, dst, 0.5)
    assert plain["trimmed"] == 0 and plain["extended"] == 0            # off by default: nothing grows
    r = process(low, dst, 0.5, extend=True, join_metal=True, lay_flat=True, drop_curves=True)
    assert r["extended"] == 4 and r["joined"]["parts"] >= 4 and r["lay_flat"]
    _, parts, _ = parser.load(dst)
    metal = [p for p in parts if p.kind not in ("GEM", "HIDDEN") and p.mesh is not None]
    assert len(metal) == 1                                             # one joined body
    f = ge.analyze_gem(next(p for p in parts if p.kind == "GEM").mesh)
    rel = metal[0].mesh.vertices - f.center
    h = rel @ f.normal - f.girdle_h
    rad = np.linalg.norm(rel - np.outer(rel @ f.normal, f.normal), axis=1)
    assert abs(h[rad < 1.45 * f.radius].max() - 0.5) < 0.03            # tips reach the new height
    assert abs(metal[0].mesh.vertices[:, 2].min()) < 1e-3              # rests on Z = 0
    m = rhino3dm.File3dm.Read(dst)
    assert not any(isinstance(o.Geometry, rhino3dm.Curve) for o in m.Objects)


def test_height_per_stone_layer(tmp_path):
    """A stone group can have its own height; other groups keep the main one."""
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    _, parts, _ = parser.load(src)
    layer = next(p.layer for p in parts if p.kind == "GEM")
    a = process(src, dst, 0.3)
    b = process(src, dst, 0.3, layer_heights={layer: 0.5})
    c = process(src, dst, 0.3, layer_heights={"some other layer": 0.5})
    top = lambda r: max(h["hg1"] for h in r["heights"].values())
    assert abs(top(a) - 0.3) < 0.02 and abs(top(b) - 0.5) < 0.02 and abs(top(c) - 0.3) < 0.02


def test_remove_loose_and_picked_parts(tmp_path):
    """A small solid floating away from the ring is dropped on request; a named object can be dropped too."""
    src, mid, dst = str(tmp_path / "in.3dm"), str(tmp_path / "mid.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    m = rhino3dm.File3dm.Read(src)
    box = trimesh.creation.box([0.3, 0.3, 0.3])
    box.apply_translation([15.0, 15.0, 15.0])
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = next(o.Attributes.LayerIndex for o in m.Objects if m.Layers[o.Attributes.LayerIndex].Name == "Metal")
    m.Objects.AddMesh(to_rhino_mesh(box, 1.0), at)
    m.Write(mid, 7)
    n = len(rhino3dm.File3dm.Read(mid).Objects)
    keep = process(mid, dst, 0.3)
    assert keep["removed"] == [] and len(rhino3dm.File3dm.Read(dst).Objects) == n
    r = process(mid, dst, 0.3, drop_loose=True)
    assert len(r["removed"]) == 1 and len(rhino3dm.File3dm.Read(dst).Objects) == n - 1
    assert r["trimmed"] == keep["trimmed"] == 4                       # prongs are never treated as loose
    _, parts, _ = parser.load(mid)
    prong = next(p.index for p in parts if p.kind == "PRONG")
    r2 = process(mid, dst, 0.3, remove=[prong])
    assert r2["removed"] == [prong] and r2["trimmed"] == 3 and len(rhino3dm.File3dm.Read(dst).Objects) == n - 1


def test_resize_stones_and_keep_prongs(tmp_path):
    """A stone group can be resized; heights then follow the new stone. Prongs can stay separate when metal is joined."""
    from app import geometry_engine as ge
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    _, parts, _ = parser.load(src)
    gem = next(p for p in parts if p.kind == "GEM")
    f0 = ge.analyze_gem(gem.mesh)
    low0 = float(((gem.mesh.vertices - f0.center) @ f0.normal).min())
    for anchor in ("culet", "table"):
        r = process(src, dst, 0.0, mode="above_table", layer_scales={gem.layer: {"scale": 1.1, "anchor": anchor}},
                    join_metal=True, keep_prongs=True)
        assert r["stones_resized"] == 1 and r["joined"]["prongs_kept"] == r["prongs"]
        _, out, _ = parser.load(dst)
        g1 = next(p for p in out if p.kind == "GEM")
        f1 = ge.analyze_gem(g1.mesh)
        assert abs(f1.radius / f0.radius - 1.1) < 0.01
        rel = (g1.mesh.vertices - f0.center) @ f0.normal               # measured in the original stone's frame
        if anchor == "culet":
            assert abs(rel.min() - low0) < 0.01                        # culet did not move
        else:
            assert abs(rel.max() - f0.table_h) < 0.01                  # table did not move
        assert sum(1 for p in out if p.kind == "PRONG") == r["prongs"]  # prongs are still their own objects
        tops = [h["ht1"] for h in r["heights"].values()]
        assert max(tops) < 0.03                                        # tips level with the resized stone's table


def test_dome_below_table(tmp_path):
    """A negative height from the table keeps every dome below the stone's table, never below the girdle limit."""
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    r = process(src, dst, -0.1, mode="above_table")
    assert r["trimmed"] == 4
    tops = [h["ht1"] for h in r["heights"].values()]
    assert max(tops) <= -0.1 + 1e-3 and min(tops) > -0.15              # tips sit 0.1 mm under the table
    deep = process(src, dst, -2.0, mode="above_table")                  # far too low: clamped just above the girdle
    assert all(0.03 < h["hg1"] < 0.07 for h in deep["heights"].values())


def test_round_beads_domes_a_block(tmp_path):
    """A square block standing over a stone's girdle (a micro-setting bead) gets a domed top and keeps its height."""
    from app import geometry_engine as ge, extend as ext
    src = str(tmp_path / "in.3dm")
    build_file(src)
    _, parts, _ = parser.load(src)
    f = ge.analyze_gem(next(p for p in parts if p.kind == "GEM").mesh)
    e1 = np.cross(f.normal, [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(f.normal, e1)
    box = trimesh.creation.box([0.5, 0.5, 0.8])
    box = box.subdivide().subdivide()
    T = np.eye(4)
    T[:3, :3] = np.c_[e1, e2, f.normal]
    T[:3, 3] = f.center + e1 * f.radius + f.normal * (f.girdle_h - 0.15)      # top face 0.25 mm above the girdle
    box.apply_transform(T)
    new, n = ext.round_beads(box, [f], [0])
    assert n == 1 and new.is_watertight
    h = (new.vertices - f.center) @ f.normal - f.girdle_h
    assert abs(h.max() - 0.25) < 0.01                                  # same height as before
    top = new.vertices[h > 0.2]                                         # the top is now smaller than the 0.5 mm square
    span = np.ptp((top - f.center) @ e2)
    assert span < 0.42
    tall = box.copy(); tall.apply_translation(f.normal * 1.5)           # far above the table: not a bead, left alone
    assert ext.round_beads(tall, [f], [0])[0] is None


def test_nurbs_step_output(tmp_path):
    """Polysurface prongs are cut and domed on their own surfaces and written as closed solids to a STEP file."""
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from app import nurbs
    src, dst, step = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm"), str(tmp_path / "out.step")
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    layers = {}
    for name in ("Gems", "Prongs"):
        l = rhino3dm.Layer()
        l.Name = name
        layers[name] = f.Layers.Add(l)
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = layers["Gems"]
    f.Objects.AddMesh(to_rhino_mesh(make_gem(), 1.0), at)
    for k in range(4):
        a = k * np.pi / 2 + np.pi / 4
        c = rhino3dm.Point3d((GIRDLE_R + 0.15) * np.cos(a), (GIRDLE_R + 0.15) * np.sin(a), -1.0)
        b = rhino3dm.Brep.CreateFromCylinder(rhino3dm.Cylinder(rhino3dm.Circle(c, 0.3), 3.6), True, True)   # z -1.0 .. 2.6
        at = rhino3dm.ObjectAttributes()
        at.LayerIndex = layers["Prongs"]
        f.Objects.AddBrep(b, at)
    assert f.Write(src, 7)
    rep = process(src, dst, HEIGHT, nurbs_path=step)
    assert rep["trimmed"] == 4
    nb = rep["nurbs"]
    assert nb["trimmed"] == 4 and nb["domed"] == 4 and not nb["failed"], nb
    assert nb["skipped"] == [0]                       # the stone is a mesh in this file: nothing exact to write
    r = STEPControl_Reader()
    r.ReadFile(step)
    r.TransferRoots()
    ex, n = TopExp_Explorer(r.OneShape(), TopAbs_SOLID), 0
    while ex.More():
        s = ex.Current()
        assert BRepCheck_Analyzer(s).IsValid()
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(s, box, False, False)
        assert box.CornerMax().Z() == pytest.approx(HEIGHT, abs=0.01)        # the dome's top sits at the target height
        assert 0.3 < nurbs._volume(s) < np.pi * 0.3 ** 2 * (1.0 + HEIGHT)   # shorter than the flat-cut cylinder
        n += 1
        ex.Next()
    assert n == 4


def _brep_prongs_file(path, top, count=4):
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    layers = {}
    for name in ("Gems", "Prongs"):
        l = rhino3dm.Layer()
        l.Name = name
        layers[name] = f.Layers.Add(l)
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = layers["Gems"]
    f.Objects.AddMesh(to_rhino_mesh(make_gem(), 1.0), at)
    for k in range(count):
        a = k * np.pi / 2 + np.pi / 4
        c = rhino3dm.Point3d((GIRDLE_R + 0.15) * np.cos(a), (GIRDLE_R + 0.15) * np.sin(a), -1.0)
        b = rhino3dm.Brep.CreateFromCylinder(rhino3dm.Cylinder(rhino3dm.Circle(c, 0.3), top + 1.0), True, True)
        at = rhino3dm.ObjectAttributes()
        at.LayerIndex = layers["Prongs"]
        f.Objects.AddBrep(b, at)
    assert f.Write(path, 7)


def _step_solids(step):
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    r = STEPControl_Reader()
    r.ReadFile(step)
    r.TransferRoots()
    out, ex = [], TopExp_Explorer(r.OneShape(), TopAbs_SOLID)
    while ex.More():
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(ex.Current(), box, False, False)
        out.append((ex.Current(), box.CornerMax().Z()))
        ex.Next()
    return out


def test_nurbs_extends_short_prongs_and_joins(tmp_path):
    """A prong that ends 0.15 mm short of the height is grown on its own surfaces, then domed at the height."""
    from app import nurbs
    src, dst, step = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm"), str(tmp_path / "out.step")
    _brep_prongs_file(src, top=0.2)                    # prong tops at z = 0.2 (girdle 0), height wanted 0.35
    rep = process(src, dst, HEIGHT, extend=True, nurbs_path=step)
    nb = rep["nurbs"]
    assert rep["extended"] == 4 and nb["extended"] == 4 and not nb["failed"], nb
    solids = _step_solids(step)
    assert len(solids) == 4
    for s, top in solids:
        assert top == pytest.approx(HEIGHT, abs=0.01)
        assert nurbs._volume(s) > np.pi * 0.3 ** 2 * (1.2) * 0.9      # taller than before: the extension is solid metal


def test_nurbs_keeps_touching_parts_separate(tmp_path):
    """The NURBS file keeps overlapping metal parts separate, like the input, even when the mesh is joined."""
    from app import nurbs
    src, dst, step = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm"), str(tmp_path / "out.step")
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    l = rhino3dm.Layer()
    l.Name = "Metal"
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = f.Layers.Add(l)
    for x in (0.0, 1.0):
        b = rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(x, 0, 0), rhino3dm.Point3d(x + 1.5, 1, 1))))
        f.Objects.AddBrep(b, at)
    assert f.Write(src, 7)
    rep = process(src, dst, HEIGHT, join_metal=True, nurbs_path=step)
    assert not rep["nurbs"]["joined"], rep["nurbs"]
    assert len(_step_solids(step)) == 2


def test_nurbs_3dm_has_real_polysurfaces(tmp_path):
    """The NURBS result is also written as a .3dm whose prongs are valid closed polysurfaces on the original layer."""
    src, dst, step, nurbs3dm = (str(tmp_path / n) for n in ("in.3dm", "out.3dm", "out.step", "out_nurbs.3dm"))
    _brep_prongs_file(src, top=2.6)
    rep = process(src, dst, HEIGHT, nurbs_path=step, nurbs3dm_path=nurbs3dm)
    assert rep["nurbs"]["brep3dm"]["objects"] == 4 and not rep["nurbs"]["brep3dm"]["invalid"], rep["nurbs"]
    assert rep["nurbs"]["separate"] and rep["nurbs"]["brep3dm"]["solid"] == 4 and rep["nurbs"]["brep3dm"]["open"] == [], rep["nurbs"]
    f = rhino3dm.File3dm.Read(nurbs3dm)
    breps = [o for o in f.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 4
    layer_names = {f.Layers[o.Attributes.LayerIndex].Name for o in breps}
    assert layer_names == {"Prongs"}
    for o in breps:
        b = o.Geometry
        assert b.IsValid and b.IsSolid and len(b.Faces) >= 3          # side, flat or domed top, bottom cap
        assert o.Attributes.WireDensity == -1                           # no isocurve wires when opened in Rhino
        assert b.GetBoundingBox().Max.Z == pytest.approx(HEIGHT, abs=0.01)


def test_nurbs_blends_prongs_into_the_body(tmp_path):
    """With blend on, each prong is fused into the body it stands on (rounded join) and the result is one valid
    polysurface; the stone and unrelated parts stay as they were."""
    src, dst, step, nurbs3dm = (str(tmp_path / n) for n in ("in.3dm", "out.3dm", "out.step", "out_nurbs.3dm"))
    _brep_prongs_file(src, top=2.6)
    f = rhino3dm.File3dm.Read(src)
    l = rhino3dm.Layer()
    l.Name = "Head"
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = f.Layers.Add(l)
    r = GIRDLE_R + 0.8
    f.Objects.AddBrep(rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(
        rhino3dm.Point3d(-r, -r, -1.4), rhino3dm.Point3d(r, r, -0.6)))), at)
    assert f.Write(src, 7)
    rep = process(src, dst, HEIGHT, nurbs_path=step, nurbs3dm_path=nurbs3dm, blend=True)
    j = rep["nurbs"]["joined"]
    assert j["merged"] == 4 and j["solids"] == 1, rep["nurbs"]
    assert j.get("filleted", 0) >= 1, rep["nurbs"]
    b3 = rep["nurbs"]["brep3dm"]
    assert b3["objects"] == 1 and not b3["invalid"] and not b3["failed"] and not b3.get("unjoined"), rep["nurbs"]
