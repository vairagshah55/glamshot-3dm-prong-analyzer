"""Long curved claws: found as prongs although their bounding box is fat, and bent in over the stone once cut."""
import manifold3d as m3d
import numpy as np
import trimesh

from app import analysis, geometry_engine as ge, parser, trimmer
from app.parser import Part
from tests.test_pipeline import GIRDLE_R, make_gem

SCALE = 2.0                                   # a 8 mm stone: girdle at z = 0, table at z = 2.4
R = GIRDLE_R * SCALE


def _gem():
    g = make_gem(32)
    g.apply_scale(SCALE)
    return g


def _claw(top=4.5):
    """A 1.1 mm bar sweeping from under the stone out and up past its girdle to `top`, just outside the girdle."""
    t = np.linspace(0.0, 1.0, 30)
    x = 1.0 + (R + 0.35 - 1.0) * np.sin(t * np.pi / 2)
    z = -5.0 + (top + 5.0) * (1 - np.cos(t * np.pi / 2))
    balls = [m3d.Manifold.sphere(0.55, 24).translate([float(a), 0.0, float(b)]) for a, b in zip(x, z)]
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
