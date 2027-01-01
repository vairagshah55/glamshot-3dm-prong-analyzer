"""Long curved claws: found as prongs although their bounding box is fat, and bent in over the stone: pointed ones keep
their point, blunt ones are cut first. And nothing is drilled where their arms meet under the stone."""
import manifold3d as m3d
import numpy as np
import trimesh

from app import analysis, geometry_engine as ge, nurbs_polish, parser, trimmer
from app.parser import Part
from tests.test_pipeline import GIRDLE_R, make_gem

SCALE = 2.0                                   # a 8 mm stone: girdle at z = 0, table at z = 2.4
R = GIRDLE_R * SCALE


def _gem():
    g = make_gem(32)
    g.apply_scale(SCALE)
    return g


def _claw(top=4.5, point=False, start=1.0):
    """A 1.1 mm bar sweeping from under the stone out and up past its girdle to `top`, just outside the girdle.
    point: its last 2 mm taper to a point."""
    t = np.linspace(0.0, 1.0, 60 if point else 30)
    x = start + (R + 0.35 - start) * np.sin(t * np.pi / 2)
    z = -5.0 + (top + 5.0) * (1 - np.cos(t * np.pi / 2))
    thick = np.clip((top - z) / 2.0, 0.03, 1.0) ** 0.7 if point else np.ones_like(z)
    balls = [m3d.Manifold.sphere(0.55 * float(k), 24).translate([float(a), 0.0, float(b)]) for a, b, k in zip(x, z, thick)]
    out = m3d.Manifold()
    for a, b in zip(balls[:-1], balls[1:]):
        out += m3d.Manifold.batch_hull([a, b])
    return trimmer._from_manifold(out)


def _parts(*metal):
    return [Part(0, "g", "", "Gem", _gem())] + [Part(i + 1, f"m{i}", "", "Metal", m) for i, m in enumerate(metal)]


def test_curved_claw_is_a_prong_and_a_bezel_is_not():
    claw = _claw()
    assert np.sort(parser._pca_extents(claw))[1] > 2.5                  # too fat for the straight-prong rule
    bezel = trimesh.creation.annulus(R + 0.1, R + 0.9, 1.6)            # a wall right round the stone, up over the girdle
    plate = trimesh.creation.box([1.0, 5.0, 12.0])                     # a long thin part that stays under the stone
    plate.apply_translation([0, 0, -9.0])
    parts = _parts(claw, bezel, plate)
    parser.classify(parts)
    assert [(p.kind, p.claw) for p in parts[1:]] == [("PRONG", True), ("STATIC", False), ("STATIC", False)]


def test_large_stone_claws_are_suggested_below_the_table():
    claws = []
    for k in range(4):
        c = _claw()
        c.apply_transform(trimesh.transformations.rotation_matrix(k * np.pi / 2 + np.pi / 4, [0, 0, 1]))
        claws.append(c)
    small = make_gem()
    small.apply_scale(0.4)
    small.apply_translation([30, 0, 0])
    parts = _parts(*claws) + [Part(9, "g2", "", "Diamond", small)]
    parser.classify(parts)
    rec = analysis.analyze(parts)["rec_layer_heights"]
    crown = 1.2 * SCALE
    assert abs(rec["Gem"] - analysis.LARGE_CROWN_SHARE * crown) < 0.011
    assert rec["Gem"] < crown


def test_cut_claw_is_bent_in_over_the_crown():
    gem, claw = _gem(), _claw()
    f = ge.analyze_gem(gem)
    h = 0.56 * (f.table_h - f.girdle_h)
    cut, info = trimmer.trim_and_polish(claw, f.plane_origin(h, "above_girdle"), f.normal, 0.8)
    assert info["status"] == "trimmed"
    top = lambda m: m.vertices[m.vertices[:, 2] > m.vertices[:, 2].max() - 0.05].mean(0)
    assert top(cut)[0] > R                                             # cut short it stands beside the stone
    bent, lean = trimmer.lean_claw(cut, f, gem, trimmer._to_manifold(gem))
    assert bent is not None and bent.is_watertight and lean > 0.3
    assert top(bent)[0] < R - 0.2                                      # now its tip is over the crown
    assert abs(bent.vertices[:, 2].max() - cut.vertices[:, 2].max()) < 1e-6      # at the same height
    low = lambda m: m.vertices[m.vertices[:, 2] < -2.0]
    assert np.allclose(low(bent).min(0), low(cut).min(0), atol=1e-4)   # and the stem has not moved
    assert np.allclose(low(bent).max(0), low(cut).max(0), atol=1e-4)
    shared = lambda m: float((trimmer._to_manifold(m) ^ trimmer._to_manifold(gem)).volume())
    assert shared(bent) <= shared(cut) + 1e-3                          # without cutting further into the stone


def test_pointed_claw_is_bent_in_with_its_own_point():
    gem, claw = _gem(), _claw(point=True)
    f = ge.analyze_gem(gem)
    high = 0.56 * (f.table_h - f.girdle_h)
    bent, lean = trimmer.curl_claw(claw, f, gem, high, trimmer._to_manifold(gem))
    assert bent is not None and bent.is_watertight and lean > 0.5
    v, top = bent.vertices, bent.vertices[:, 2].max()
    z0 = float((f.center + f.normal * f.girdle_h)[2])
    assert abs(top - z0 - high) < 0.01                                 # exactly as high as asked
    tip = v[v[:, 2] > top - 0.02].mean(0)
    assert R - 1.1 < tip[0] < R - 0.3                                  # the point is over the stone
    width = lambda d: np.ptp(v[np.abs(v[:, 2] - (top - d)) < 0.03][:, 1])
    assert width(0.05) < 0.6 < 1.0 < width(high)                       # still a point, on a stem as thick as before
    low = lambda m: m.vertices[m.vertices[:, 2] < z0 - high - 0.1]
    assert np.allclose(low(bent).min(0), low(claw).min(0), atol=0.01)  # below the bend nothing has moved
    assert np.allclose(low(bent).max(0)[:2], low(claw).max(0)[:2], atol=0.03)


def test_a_blunt_claw_has_no_point_to_keep():
    gem = _gem()
    assert trimmer.curl_claw(_claw(), ge.analyze_gem(gem), gem, 1.3)[0] is None


def test_no_hole_is_cut_where_the_claw_arms_meet_under_a_large_stone():
    f = ge.analyze_gem(_gem())
    turn = lambda m, a: m.copy().apply_transform(trimesh.transformations.rotation_matrix(a, [0, 0, 1]))
    arms = [turn(_claw(start=0.0), k * np.pi / 2) for k in range(4)]
    cup = trimesh.creation.annulus(2.6, R + 0.2, 0.8, sections=96)      # the low ring that joins the claws
    cup.apply_translation([0, 0, -1.1])
    open_setting = trimesh.util.concatenate(arms + [cup]).subdivide().subdivide()
    assert nurbs_polish.detect_bores(open_setting, [f]) == []
    drilled = trimesh.creation.annulus(2.2, R + 0.2, 2.6, sections=96)  # a real hole under the same stone is still found
    drilled.apply_translation([0, 0, -1.9])
    found = nurbs_polish.detect_bores(drilled.subdivide().subdivide(), [f])
    assert len(found) == 1 and abs(found[0]["r_bore"] - 2.2) < 0.02
