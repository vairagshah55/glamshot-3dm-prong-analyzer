"""Small prongs cut from the band beside small stones: one dome each, no flat cut, right height."""
import numpy as np
import trimesh
import manifold3d as m3d

from app import castle, geometry_engine as ge, surface_polish as sp, trimmer
from tests.test_pipeline import make_gem

KW = dict(voxel=0.036, sigma_mm=0.078, max_faces=60000)


def _stone(x=0.0, r=0.83):
    g = make_gem()
    g.apply_scale(r / ge.analyze_gem(g).radius)
    fr = ge.analyze_gem(g)
    g.apply_translation([x, 0.0, -float(fr.center[2] + fr.girdle_h)])       # girdle plane on z = 0
    return g, ge.analyze_gem(g)


def _posts(top, x=0.0):
    """Two flat-topped posts of one stone, standing on a base plate below the girdle."""
    parts = [m3d.Manifold.cube([0.5, 0.5, 0.8 + top]).translate([x - 0.25, y - 0.25, -0.8]) for y in (0.95, -0.95)]
    parts.append(m3d.Manifold.cube([0.9, 2.6, 0.5]).translate([x - 0.45, -1.3, -1.2]))
    return trimmer._from_manifold(m3d.Manifold.batch_boolean(parts, m3d.OpType.Add))


def _top(mesh, x, y, r=0.05):
    v = np.asarray(mesh.vertices)
    near = np.hypot(v[:, 0] - x, v[:, 1] - y) < r
    return float(v[near, 2].max())


def test_low_castle_prongs_get_a_dome_and_keep_their_height():
    _, fr = _stone()
    crown = fr.table_h - fr.girdle_h
    want = castle.castle_height(crown)
    body = _posts(top=0.68 * crown)
    out, st = sp.unify_and_smooth([body], [fr], static_meshes=[body], **KW)
    assert st["castle_prongs_domed"] == 2 and out.is_watertight, st
    for y in (0.95, -0.95):
        mid = _top(out, 0.0, y)
        assert abs(mid - want) < 0.03, (mid, want)                     # not sliced below the metal in the file
        assert mid - max(_top(out, dx, y) for dx in (-0.2, 0.2)) > 0.035     # curved, not flat
    flat, _ = sp.unify_and_smooth([body], [fr], static_meshes=[body], trim_retainers=False, **KW)
    assert _top(flat, 0.0, 0.95) - max(_top(flat, dx, 0.95) for dx in (-0.2, 0.2)) < 0.02      # smoothing alone leaves it flat


def test_default_height_is_a_little_above_the_table():
    from app import analysis, parser
    g, fr = _stone()
    crown = fr.table_h - fr.girdle_h
    assert 1.05 * crown < castle.castle_height(crown) < 1.2 * crown
    other, _ = _stone(8.0, 1.3)
    part = lambda i, layer, m: parser.Part(i, str(i), "", layer, m, "GEM")
    body = parser.Part(2, "2", "", "Metal", _posts(top=0.2), "STATIC")
    post = trimesh.creation.cylinder(radius=0.3, height=3.0)
    post.apply_translation([8.0, 1.4, 0.5])
    a = analysis.analyze([part(0, "small", g), part(1, "big", other), body, parser.Part(3, "3", "", "Prongs", post, "PRONG")])
    assert abs(a["rec_layer_heights"]["small"] - castle.castle_height(crown)) < 0.006       # what the page suggests


def test_prong_with_a_sloping_top_keeps_its_full_width():
    """The flat tops follow the band and fall away from the stone. The raised dome must still cover the whole prong."""
    _, fr = _stone()
    cut = trimesh.creation.box([4, 6, 2])
    cut.apply_transform(trimesh.transformations.rotation_matrix(np.radians(9), [0, 1, 0]))
    cut.apply_translation([0.0, 0.0, 1.17])                              # top from about 0.21 down to 0.13 across the prong
    body = trimmer._from_manifold(trimmer._to_manifold(_posts(top=0.5)) - trimmer._to_manifold(cut))
    v = body.vertices
    assert v[v[:, 0] < -0.2, 2].max() - v[v[:, 0] > 0.2, 2].max() > 0.05
    out, st = sp.unify_and_smooth([body], [fr], static_meshes=[body], retainer_heights=[0.34], **KW)
    assert st["castle_prongs_domed"] == 2 and out.is_watertight, st
    left, mid, right = (_top(out, x, 0.95) for x in (-0.15, 0.0, 0.15))
    assert abs(mid - 0.34) < 0.03 and abs(left - right) < 0.02, (left, mid, right)            # level, no slanted fin
    assert 0.005 < mid - max(left, right) < 0.09


def test_bead_rounding_leaves_prongs_alone_that_get_a_dome(tmp_path):
    """The "hand-finished preset" also ticks bead rounding. Done first, it melted the small prongs into thin, uneven ones."""
    import rhino3dm
    from app.exporter import to_rhino_mesh
    from app.pipeline import process
    g, fr = _stone()
    src, f = str(tmp_path / "in.3dm"), rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    post = trimesh.creation.cylinder(radius=0.3, height=3.0)
    post.apply_translation([1.05, 0.0, 0.5])
    for name, m in (("Gems", g), ("Shank", _posts(top=0.2)), ("Prongs", post)):
        layer, at = rhino3dm.Layer(), rhino3dm.ObjectAttributes()
        layer.Name = name
        at.LayerIndex, at.Name = f.Layers.Add(layer), name.lower()
        f.Objects.AddMesh(to_rhino_mesh(m, 1.0), at)
    assert f.Write(src, 7)
    tops = []
    for beads in (False, True):
        dst = str(tmp_path / f"out{beads}.3dm")
        rep = process(src, dst, 0.01, mode="above_table", blend=True, round_beads=beads)
        assert rep["beads_rounded"] == 0, rep
        out = max((o.Geometry for o in rhino3dm.File3dm.Read(dst).Objects if isinstance(o.Geometry, rhino3dm.Mesh)
                   and o.Attributes.Name != "gems"), key=lambda m: len(m.Vertices))
        v = np.array([[p.X, p.Y, p.Z] for p in out.Vertices])
        near = lambda x, y: float(v[np.hypot(v[:, 0] - x, v[:, 1] - y) < 0.05, 2].max())
        tops.append([near(x, y) for y in (0.95, -0.95) for x in (-0.15, 0.0, 0.15)])
    assert np.abs(np.subtract(*tops)).max() < 0.005, tops
    assert min(tops[0]) > fr.table_h - fr.girdle_h - 0.05, tops             # high and full width


def test_tall_castle_prongs_come_down_to_a_dome():
    _, fr = _stone()
    crown = fr.table_h - fr.girdle_h
    body = _posts(top=crown + 0.3)
    out, st = sp.unify_and_smooth([body], [fr], static_meshes=[body], **KW)
    assert st["castle_prongs_domed"] == 2 and out.is_watertight, st
    assert abs(_top(out, 0.0, 0.95) - castle.castle_height(crown)) < 0.03


def test_height_typed_for_the_stone_group_is_used():
    _, fr = _stone()
    body = _posts(top=0.3)
    out, _ = sp.unify_and_smooth([body], [fr], static_meshes=[body], retainer_heights=[0.18], **KW)
    assert abs(_top(out, 0.0, 0.95) - 0.18) < 0.03, _top(out, 0.0, 0.95)


def test_band_behind_the_last_stone_is_not_domed():
    _, fr = _stone()
    top = 0.68 * (fr.table_h - fr.girdle_h)
    band = trimesh.creation.box([6.0, 1.6, 1.0 + top])
    band.apply_translation([3.7, 0.0, 0.5 * (top - 1.0)])               # starts beside the stone and runs far past it
    out, st = sp.unify_and_smooth([band], [fr], static_meshes=[band], **KW)
    assert st["castle_prongs_domed"] == 0, st
    assert abs(_top(out, 1.1, 0.0) - top) < 0.02 and abs(_top(out, 3.0, 0.0) - top) < 0.02      # level, no lump


def _end_wall(fr, top, length=1.62):
    """The block a row of stones ends in: as wide as the band, cut out round the last stone, ending just behind it."""
    block = m3d.Manifold.cube([length, 1.75, 1.0 + top]).translate([0.0, -0.875, -1.0])
    return trimmer._from_manifold(block - m3d.Manifold.cylinder(3.0, 0.8, 0.8, 64).translate([0.0, 0.0, -1.5]))


def test_wall_behind_an_enlarged_last_stone_is_not_domed():
    """On a stone made larger the wall lies almost wholly inside the stone's own area; it is still the band, and a
    dome on it shows as a horseshoe-shaped lump round the stone (DR100180SB, stones + 6 %, 2027-01-02)."""
    for r in (0.83, 0.88, 0.95):                                        # the size in the file, + 6 %, + 14 %
        _, fr = _stone(r=r)
        top = 0.68 * (fr.table_h - fr.girdle_h)
        wall = _end_wall(fr, top)
        out, st = sp.unify_and_smooth([wall], [fr], static_meshes=[wall], **KW)
        assert st["castle_prongs_domed"] == 0, (r, st)
        assert abs(_top(out, 1.3, 0.0) - top) < 0.02, (r, _top(out, 1.3, 0.0), top)      # level behind the stone, no lump


def test_metal_growing_out_of_a_wall_keeps_its_stem():
    _, fr = _stone()
    body = _posts(top=0.25)
    pin = trimesh.creation.cylinder(radius=0.12, height=1.6, sections=32)
    pin.apply_translation([0.1, 1.05, 0.4])                              # part of the body, top at 1.2, not a named prong
    both = trimmer._from_manifold(trimmer._to_manifold(body) + trimmer._to_manifold(pin))
    out, st = sp.unify_and_smooth([both], [fr], static_meshes=[both], **KW)
    assert out.is_watertight and len(out.split()) == 1, st               # a cut stem would leave the tip floating
    assert _top(out, 0.1, 1.05) > 1.1


def test_shared_post_between_two_stones_is_worked_on_once():
    (_, a), (_, b) = _stone(0.0), _stone(2.0)
    parts = m3d.Manifold.cube([0.4, 0.5, 1.0]).translate([0.8, -0.25, -0.8]) + m3d.Manifold.cube([2.6, 0.9, 0.5]).translate([-0.3, -0.45, -1.2])
    body = trimmer._from_manifold(parts)
    out, st = sp.unify_and_smooth([body], [a, b], static_meshes=[body], **KW)
    want = min(castle.castle_height(a.table_h - a.girdle_h), 0.2 + castle.MAX_RAISE_MM)         # the post is 0.2 mm high in the file
    assert out.is_watertight and abs(_top(out, 1.0, 0.0) - want) < 0.03, (_top(out, 1.0, 0.0), want, st)


def _seat_case():
    g, fr = _stone()
    crown = fr.table_h - fr.girdle_h
    posts = [m3d.Manifold.cube([0.5, 0.6, 1.0 + 0.7 * crown]).translate([-0.25, y - 0.3, -1.0]) for y in (0.9, -0.9)]
    body = trimmer._from_manifold(posts[0] + posts[1] + m3d.Manifold.cube([0.9, 2.4, 0.5]).translate([-0.45, -1.2, -1.4]))
    return g, fr, body


def _inside(mesh, gem):
    a, b = trimmer._to_manifold(mesh), trimmer._to_manifold(gem)
    return float((a ^ b).volume()) / float(b.volume())


def test_cut_seats_empties_the_stone_and_keeps_the_prongs_over_it():
    from scipy.spatial import cKDTree
    g, fr, body = _seat_case()
    kw = dict(gem_meshes=[g], static_meshes=[body], **KW)
    plain, s0 = sp.unify_and_smooth([body], [fr], **kw)
    cut, s1 = sp.unify_and_smooth([body], [fr], cut_seats=True, **kw)
    assert s0["seats_cut"] == 0 and s1["seats_cut"] == 1 and cut.is_watertight, (s0, s1)
    assert _inside(plain, g) > 0.02 and _inside(cut, g) < 0.002, (_inside(plain, g), _inside(cut, g))
    v = np.asarray(cut.vertices)
    assert abs(_top(cut, 0.0, 0.9) - _top(plain, 0.0, 0.9)) < 0.02                     # same prong height
    over = (np.hypot(v[:, 0], v[:, 1]) < 0.93 * fr.radius) & (v[:, 2] > 0.02)
    assert over.any()                                                                 # still reaches over the stone's edge
    gap = cKDTree(np.asarray(g.subdivide_to_size(0.04).vertices)).query(v)[0].min()
    assert gap < 0.05                                                                 # and stays close to it


def test_cut_seats_is_the_same_in_the_tiled_path():
    g, fr, body = _seat_case()
    kw = dict(gem_meshes=[g], static_meshes=[body], cut_seats=True, voxel=0.036, sigma_mm=0.078, max_faces=60000)
    one, _ = sp.unify_and_smooth([body], [fr], **kw)
    tiled, st = sp.unify_and_smooth([body], [fr], tile_mm=1.0, **kw)
    assert st["tiled"] and st["seats_cut"] == 1 and tiled.is_watertight, st
    assert abs(tiled.volume - one.volume) < 0.03 * one.volume      # the two paths differ by about 2% here without seats too
    assert _inside(tiled, g) < 0.002


def test_seat_plan_leaves_untouched_stones_alone():
    from app import seats
    g, _ = _stone()
    far = m3d.Manifold.cube([1.0, 1.0, 1.0]).translate([5.0, 5.0, 5.0])
    cuts, st = seats.plan(far, [g])
    assert cuts == [] and st["seats_cut"] == 0 and st["seats_skipped"] == 0
