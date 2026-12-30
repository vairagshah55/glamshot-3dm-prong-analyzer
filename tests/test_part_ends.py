"""Where a part ends as a small step on a level neighbour it must run into it smoothly; steps of the design stay."""
import numpy as np
import pytest
import rhino3dm
import trimesh

from app import extend as ext, part_ends, surface_polish as sp, tessellate, trimmer

STEP = 0.07


def _box(lo, hi):
    b = rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(*map(float, lo)), rhino3dm.Point3d(*map(float, hi)))))
    return b, tessellate.tessellate(b, 0.002, 0.08)


BAND = _box((-3, -1, -0.8), (3, 1, 0))
ROW = _box((-3, -0.97, -0.7), (0, 0.97, STEP))                    # ends at x = 0, STEP above the band


def _raw(*meshes):
    return trimmer._from_manifold(sum((ext._solid(m) for m in meshes[1:]), ext._solid(meshes[0])))


def _top(mesh, x, y=0.0):
    """Height of the top at every x."""
    r = part_ends._Rays(mesh)
    return np.array([r.height(np.array([a, y, 0.0]), np.array([0, 0, 1.0]), 0.5, 0.5) for a in np.atleast_1d(x)])


def _steepest(mesh, y=0.0):
    x = np.arange(-1.0, 1.0, 0.04)
    return float(np.degrees(np.arctan(np.abs(np.diff(_top(mesh, x, y)) / 0.04).max())))


@pytest.fixture(scope="module")
def finished():
    items = [(b, m, 1.0) for b, m in (BAND, ROW)]
    kw = dict(voxel=0.05, original_surfaces=items)
    return [sp.unify_and_smooth([m for _, m, _ in items], [], blend_ends=on, **kw) for on in (False, True)]


def test_the_end_of_a_part_is_found():
    e = part_ends.find(_raw(BAND[1], ROW[1]), [BAND[1], ROW[1]])
    assert len(e["ends"]) == 1 and e["ends"][0]["upper"] == 1 and e["ends"][0]["lower"] == 0
    assert e["gap"] == pytest.approx(STEP, abs=1e-4) and np.abs(e["p"][:, 0]).max() < 1e-4
    assert np.ptp(e["p"][:, 1]) > 1.7                              # along the whole end


def test_blend_closes_the_step_and_keeps_the_solid_closed():
    raw = _raw(BAND[1], ROW[1])
    out = part_ends.blend(raw, part_ends.find(raw, [BAND[1], ROW[1]]))
    assert out.is_watertight and out.is_winding_consistent
    assert _top(out, [-0.02, 0.02]) == pytest.approx(STEP / 2, abs=0.004)       # both sides meet half way
    assert _top(out, [-0.7, 0.7]) == pytest.approx([STEP, 0.0], abs=1e-6)       # and nothing moves further away
    assert _steepest(out) < 7.0 < 45.0 < _steepest(raw)


def test_finished_metal_runs_in_smoothly_and_stays_exact_elsewhere(finished):
    (old, s0), (new, s1) = finished
    assert s0["part_ends_blended"] == 0 and s1["part_ends_blended"] == 1 and new.is_watertight
    for y in (-0.5, 0.0, 0.5):
        assert _steepest(new, y) < 7.0 < 12.0 < _steepest(old, y), (_steepest(new, y), _steepest(old, y))
        x = np.arange(-0.6, 0.61, 0.1)
        want = STEP * part_ends._curve(0.5 - 0.5 * x / part_ends.REACH_MM)
        assert np.abs(_top(new, x, y) - want).max() < 0.004
        assert (np.diff(_top(new, np.arange(-0.7, 0.7, 0.05), y)) < 1e-4).all()             # downhill all the way: no dent, no bump
    far = np.array([-1.6, -1.2, -0.8, 0.8, 1.2, 1.6])
    assert np.abs(_top(new, far) - np.where(far < 0, STEP, 0.0)).max() < 1e-4              # original surfaces, as before


def test_directions_on_the_blend_belong_to_its_shape():
    e = part_ends.find(_raw(BAND[1], ROW[1]), [BAND[1], ROW[1]])
    x = np.array([-0.4, -0.2, 0.2, 0.4])
    P = np.c_[x, np.zeros(4), np.where(x < 0, STEP, 0.0)]
    Q, N = part_ends.on_surface(e, P, np.tile([0, 0, 1.0], (4, 1)))
    t = 0.5 - 0.5 * x / part_ends.REACH_MM
    assert Q[:, 2] == pytest.approx(STEP * part_ends._curve(t), abs=1e-4)
    slope = -STEP * 30 * t ** 2 * (1 - t) ** 2 / (2 * part_ends.REACH_MM)
    assert -N[:, 0] / N[:, 2] == pytest.approx(slope, abs=2e-3)


@pytest.mark.parametrize("what", ["same part", "too high", "narrow strip", "angle", "short"])
def test_steps_of_the_design_stay(what):
    band, row = BAND[1], ROW[1]
    parts = [band, row]
    if what == "too high":
        parts[1] = _box((-3, -0.97, -0.7), (0, 0.97, 0.3))[1]
    elif what == "narrow strip":
        parts[1] = _box((-3, -0.15, -0.7), (3, 0.15, STEP))[1]
    elif what == "short":
        parts[1] = _box((-3, -0.15, -0.7), (0, 0.15, STEP))[1]
    elif what == "angle":
        m = row.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(12), [0, 1, 0], [0, 0, STEP]))
        parts[1] = m
    raw = _raw(*parts)
    assert part_ends.find(raw, [raw] if what == "same part" else parts) is None
