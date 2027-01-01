"""Round prong tips must sit in the middle of their prong, however finely the prong is meshed and however many stones it holds."""
import numpy as np
import pytest
import trimesh

from app import geometry_engine as ge, trimmer
from tests.test_pipeline import make_gem

WANT = 0.45


def _stone(x=0.0, tilt=0.0, r=1.25):
    g = make_gem()
    g.apply_scale(r / ge.analyze_gem(g).radius)
    g.apply_translation([0, 0, -float(ge.analyze_gem(g).center[2] + ge.analyze_gem(g).girdle_h)])      # girdle on z = 0
    g.apply_transform(trimesh.transformations.rotation_matrix(np.radians(tilt), [0, 1, 0]))
    g.apply_translation([x, 0, 0])
    return ge.analyze_gem(g)


def _prong(uneven: bool, r=0.36):
    """Round upright prong on the z axis, from -2 to 2. uneven: one half of it is meshed far more finely than the other."""
    a = np.linspace(0, np.pi, 13)[:-1]
    b = np.linspace(np.pi, 2 * np.pi, 161 if uneven else 13)[:-1]
    c = r * np.c_[np.cos(np.r_[a, b]), np.sin(np.r_[a, b])]
    n, i = len(c), np.arange(len(c))
    j = (i + 1) % n
    v = np.vstack([np.c_[c, np.full(n, -2.0)], np.c_[c, np.full(n, 2.0)], [[0, 0, -2.0], [0, 0, 2.0]]])
    f = np.vstack([np.c_[i, j, j + n], np.c_[i, j + n, i + n], np.c_[j, i, np.full(n, 2 * n)], np.c_[i + n, j + n, np.full(n, 2 * n + 1)]])
    return trimesh.Trimesh(v, f, process=False)


def _off_axis(mesh):
    v = np.asarray(mesh.vertices)
    return float(np.linalg.norm(v[v[:, 2] > v[:, 2].max() - 0.05].mean(0)[:2]))


def _over(mesh, fr):
    return float(((np.asarray(mesh.vertices) - fr.center) @ fr.normal).max()) - fr.girdle_h


@pytest.mark.parametrize("uneven", [False, True])
def test_prong_shared_by_two_stones_stands_straight(uneven):
    frames = [_stone(-1.55, -9.0), _stone(1.55, 9.0)]             # neighbours on a ring lean away from each other
    p = _prong(uneven)
    o, n = ge.choose_plane(frames, [0, 1], WANT, "above_girdle", prong=p)
    assert np.degrees(np.arccos(n[2])) < 0.5                       # square to the prong, not to one of the stones
    out, info = trimmer.trim_and_polish(p, o, n, 0.75, edge=0.035, smooth_iters=14)
    assert info["status"] == "trimmed" and out.is_watertight
    assert _off_axis(out) < 0.012, _off_axis(out)
    assert all(_over(out, f) > WANT - 0.01 for f in frames), [_over(out, f) for f in frames]      # high enough on both


def test_tip_stays_centred_on_an_unevenly_meshed_prong():
    fr = _stone(1.55)
    p = _prong(True)
    o, n = ge.choose_plane([fr], [0], WANT, "above_girdle", prong=p)
    out, _ = trimmer.trim_and_polish(p, o, n, 0.75, edge=0.035, smooth_iters=14)
    assert _off_axis(out) < 0.012, _off_axis(out)
    assert abs(_over(out, fr) - WANT) < 0.01


def test_a_lower_stone_nearby_does_not_tilt_the_cut():
    big, low = _stone(1.55), _stone(-1.55, -20.0, r=0.85)
    low.center = low.center - [0, 0, 1.0]                          # its plane meets the prong 0.4 mm lower, as on the test ring
    p = _prong(False)
    o, n = ge.choose_plane([big, low], [0, 1], WANT, "above_girdle", prong=p)
    assert n == pytest.approx(big.normal) and (o - big.center) @ n - big.girdle_h == pytest.approx(WANT)


def test_plane_without_a_prong_is_the_highest_stones_own():
    frames = [_stone(-1.55, -9.0), _stone(1.55, 9.0)]
    o, n = ge.choose_plane(frames, [0, 1], [0.3, 0.5], "above_girdle")
    assert n == pytest.approx(frames[1].normal) and (o - frames[1].center) @ n - frames[1].girdle_h == pytest.approx(0.5)
