"""Large-face NURBS: few faces, true to the shape, and closed all along the seams, not only at the fitted points."""
import inspect

import numpy as np
import pytest
import rhino3dm
import trimesh

from app import main, mesh_to_nurbs as m2n, parser, surface_fit as sf
from app.subd3dm import quads_to_subd


def torus(nu=120, nv=48, R=4.0, r=1.0):
    u, v = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b = 2 * np.pi * u / nu, 2 * np.pi * v / nv
    V = np.stack([(R + r * np.cos(b)) * np.cos(a), (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)], -1).reshape(-1, 3)
    at = lambda i, j: (i % nu) * nv + j % nv
    q = np.stack([at(u, v), at(u + 1, v), at(u + 1, v + 1), at(u, v + 1)], -1).reshape(-1, 4)
    return V, q


def tris(q):
    return np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


@pytest.fixture(scope="module")
def fitted():
    V, q = torus()
    kept, build = {}, sf._to_brep
    def spy(curves, nodes, charts):
        kept.update(curves=curves, charts=charts)
        return build(curves, nodes, charts)
    sf._to_brep = spy
    try:
        brep, info = sf.fit_brep(V, tris(q))
    finally:
        sf._to_brep = build
    return brep, info, kept


def test_few_faces_closed_and_true_to_the_shape(fitted):
    brep, info, _ = fitted
    assert brep.IsValid and brep.IsSolid
    assert len(brep.Faces) == info["faces"] < 40
    assert info["m2n"].max() < 0.02 and info["tangled"] == 0 and info["turned"] == 0


def test_seams_stay_closed_between_the_fitted_points(fitted):
    """Regression: edges matched to microns at their sample points but wandered off by up to 1.7 mm between them."""
    from scipy.interpolate import make_interp_spline
    _, info, kept = fitted
    worst = 0.0
    for i, c in enumerate(kept["curves"]):
        u = np.linspace(0, c["x"][-1], 11 * len(c["x"]))
        P = make_interp_spline(c["x"], c["Q"], k=3)(u)
        for side in ("left", "right"):
            ch = kept["charts"][c[side]]
            uv = np.clip(make_interp_spline(c["x"], ch.line_uv[i], k=3)(u), 0, ch.size)
            worst = max(worst, float(np.linalg.norm(ch.at(uv) - P, axis=1).max()))
    assert worst < 0.01
    assert info["gap_max_mm"] > 0.5 * worst                         # and the reported figure is that same gap


def test_something_always_holds_the_surface_outside_its_border(fitted):
    """Regression: guide points just outside a border were dropped completely, and the surface folded beside its corner."""
    charts = fitted[2]["charts"]
    assert any((~ch.real).any() for ch in charts)
    assert all((ch.weight > 0).all() for ch in charts)


def test_border_that_nearly_touches_itself_is_refused():
    t = np.linspace(0, 1, 30)
    a = np.stack([t, np.zeros(30)], 1)
    P = np.vstack([np.c_[a, np.zeros(30)], np.c_[a, np.ones(30)]])  # 1 mm apart in space
    assert sf._too_close(np.vstack([a, a + [0, 0.02]]), P)          # 0.02 apart in the plane
    assert not sf._too_close(np.vstack([a, a + [0, 1.0]]), P)


def test_seam_is_not_smoothed_across_a_groove():
    x = np.linspace(0, 4, 161)
    z = -0.4 * np.exp(-((x - 2) / 0.12) ** 2)
    V = np.vstack([np.c_[x, np.full(161, y), z] for y in np.linspace(-1, 1, 21)])
    i, j = np.meshgrid(np.arange(20), np.arange(160), indexing="ij")
    at = lambda i, j: (i * 161 + j).ravel()
    q = np.stack([at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)], 1)
    on = sf._OnMesh(V, tris(q))
    L = sf._seam_line(np.c_[x, np.zeros(161), z], 0.08, 30, on)
    assert L[:, 2].min() < -0.3                                     # still goes down into the groove


def test_metal_hides_isocurves_and_rhino_5_is_the_default(tmp_path):
    V, q = torus()
    src, out = tmp_path / "in.3dm", tmp_path / "out.3dm"
    m = rhino3dm.File3dm()
    m.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    rm = rhino3dm.Mesh()
    for p in V:
        rm.Vertices.Add(*map(float, p))
    for f in tris(q):
        rm.Faces.AddFace(*map(int, f))
    oid = m.Objects.AddMesh(rm)
    m.Write(str(src), 7)
    version = inspect.signature(main.api_process).parameters["rhino_version"].default.default
    assert version == main.DEFAULT_RHINO == 5
    st = m2n.convert_3dm(str(src), str(out), rhino_version=version, metal_ids={str(oid)})
    f = rhino3dm.File3dm.Read(str(out))
    metal = [o for o in f.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert f.ArchiveVersion in (5, 50) and len(metal) == 1 and metal[0].Geometry.IsSolid
    assert metal[0].Attributes.WireDensity == -1
    assert st["quality_ok"] and st["seam_gap_max_mm"] < 0.01


def test_viewer_shows_subd_metal():
    """Regression: a SubD file opened in the viewer showed the stones but no metal."""
    V, q = torus(40, 24)
    m, native = parser.geometry_to_mesh(quads_to_subd(V, q), 1.0)
    assert native and isinstance(m, trimesh.Trimesh) and m.is_watertight
    assert abs(m.volume) == pytest.approx(2 * np.pi ** 2 * 4.0, rel=0.06)


def test_corner_between_nearly_parallel_seams_is_opened():
    """A needle-sharp corner made CAD programs leave the whole surface unfilled."""
    g = trimesh.creation.box([8, 8, 0.2]).subdivide_to_size(0.4)
    top = 0.1
    on = sf._OnMesh(np.asarray(g.vertices), np.asarray(g.faces))
    ends = [np.array([1.5, 1.35, top]), np.array([1.5, -1.35, top]), np.array([-2, 0, top])]
    nodes = {-1: {"pos": np.array([0, 0, top])}, **{-2 - i: {"pos": e} for i, e in enumerate(ends)}}
    x = np.linspace(0, 1.5, 40)[1:-1, None]
    part = lambda sign: np.c_[x, sign * 0.6 * x ** 2, np.full_like(x, top)]         # side by side at first, then apart
    curves = [{"nodes": (-1, -2), "pts": part(1)}, {"nodes": (-3, -1), "pts": part(-1)[::-1]},
              {"nodes": (-1, -4), "pts": np.linspace(nodes[-1]["pos"], ends[2], 40)[1:-1]}]
    assert sf.open_corners(curves, nodes, 0.08, on) == 1
    angle, _ = sf._corners(curves)[-1]
    assert angle > 20, angle
    assert all(np.array_equal(nodes[-2 - i]["pos"], e) for i, e in enumerate(ends))
    assert abs(nodes[-1]["pos"][2] - top) < 1e-6                                    # still on the metal
    assert abs(nodes[-1]["pos"][0]) < 0.6                                           # a small slide, not a new layout


def ridge(a, b):
    """A torus with a low step winding around it, plain elsewhere: (points, directions) for the two angles."""
    def at(a, b):
        d = (b - a + np.pi) % (2 * np.pi) - np.pi
        r = 0.8 + 0.04 * np.tanh(d / 0.05) * np.exp(-(d / 0.7) ** 2)
        return np.stack([(2 + r * np.cos(b)) * np.cos(a), (2 + r * np.cos(b)) * np.sin(a), r * np.sin(b)], -1)
    h = 1e-5
    n = np.cross(at(a + h, b) - at(a - h, b), at(a, b + h) - at(a, b - h))
    return at(a, b), n / np.linalg.norm(n, axis=-1, keepdims=True)


def angles(P):
    return np.arctan2(P[:, 1], P[:, 0]), np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1]) - 2)


def test_plain_areas_stay_calm_between_the_mesh_points(monkeypatch):
    """Regression: the step needs control points close together, and they run on through the plain areas, where the mesh has
    only few points. Nothing held the surface in between, and it wobbled there: streaks on polished metal."""
    V, q = torus(480, 200)
    V = ridge(*np.divmod(np.arange(len(V)), 200) * np.array([[2 * np.pi / 480], [2 * np.pi / 200]]))[0]
    V, F = sf._decimate(V, tris(q), 9000)
    V, N = ridge(*angles(V))
    V = V.astype(np.float32).astype(float)                          # a .3dm keeps mesh points at single precision
    kept, build = [], sf._to_brep
    monkeypatch.setattr(sf, "_to_brep", lambda curves, nodes, charts: kept.extend(charts) or build(curves, nodes, charts))
    brep, info = sf.fit_brep(V, F, N=N)
    assert brep.IsValid and brep.IsSolid and info["m2n"].max() < 0.02
    off = []
    for c in kept:
        T = c.uv[c.T[c.inside[c.T].all(1)]]
        uv = np.vstack([np.einsum("k,tkd->td", w, T) for w in ([1 / 3] * 3, [4 / 6, 1 / 6, 1 / 6], [1 / 6, 1 / 6, 4 / 6])])
        a, b = angles(c.at(uv))
        plain = np.abs((b - a + np.pi) % (2 * np.pi) - np.pi) > 0.3
        off.append(np.degrees(np.arccos(np.clip((c.normals(uv) * ridge(a, b)[1]).sum(1), -1, 1)))[plain])
    off = np.concatenate(off)
    assert np.percentile(off, 50) < 0.06 and np.percentile(off, 90) < 0.2          # were 0.11 and 0.30 degrees


def test_the_smoothing_steps_true_directions_reach_the_fit(tmp_path, monkeypatch):
    """The finished mesh knows the exact direction of the surface at its points. The NURBS step has to use it, turned back
    together with a ring that was laid flat."""
    from app import exporter, shading
    V, q = torus(60, 24)
    n = V - np.stack([4 * V[:, 0], 4 * V[:, 1], 0 * V[:, 0]], 1) / np.hypot(V[:, 0], V[:, 1])[:, None]
    n = n + 0.05 * np.array([1.0, 0, 0])                            # slightly different from what the triangles suggest
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    turn = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3], [0.5, 0, 0])
    m = shading.moved(shading.attach(trimesh.Trimesh(V, tris(q), process=False), n), turn)
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    f.Objects.AddMesh(exporter.to_rhino_mesh(m, 1.0))
    f.Write(str(tmp_path / "mesh.3dm"), 5)
    class Seen(Exception):
        pass
    got = {}
    def spy(V, F, **k):
        got.update(V=np.array(V), **k)
        raise Seen
    monkeypatch.setattr(sf, "fit_brep", spy)
    monkeypatch.setattr(m2n, "_quad_breps", spy)
    with pytest.raises(Exception):
        m2n.convert_3dm(str(tmp_path / "mesh.3dm"), str(tmp_path / "out.3dm"), rhino_version=5, lay_flat_xform=turn)
    assert np.abs(got["V"] - V).max() < 1e-5
    assert np.abs(got["N"] - n).max() < 1e-3


def _two_flat_faces(line):
    """Two flat 4 x 1 surfaces that share the seam `line` (points with z = 0)."""
    class Flat:
        def __init__(self, uv):
            self.line_uv, self.size = {0: uv.copy()}, np.array([4.0, 1.0])
        at = staticmethod(lambda uv, du=0, dv=0: np.c_[uv, np.zeros(len(uv))])
        pull = staticmethod(lambda uv, Q, rounds=4: Q[:, :2].copy())
    c = {"nodes": ("a", "b"), "left": 0, "right": 1, "line": line, "x": np.arange(len(line), dtype=float)}
    return sf._Seams([c], {"a": {}, "b": {}}, [Flat(line[:, :2]), Flat(line[:, :2])], lambda P: (P, None))


def test_a_seam_with_crowded_points_keeps_its_shape():
    """Regression: two points almost on top of each other had the whole seam smoothed. That straightened a real bend near its
    end and pushed the seam across its neighbour."""
    bend = lambda x: np.c_[x, 0.5 + 0.3 * np.tanh((x - 3.5) / 0.12), np.zeros(len(x))]
    step = np.full(40, 0.1)
    step[17:24] = 0.08, 0.05, 0.025, 0.01, 0.025, 0.05, 0.08
    x = np.r_[0, np.cumsum(step)] * 4 / step.sum()
    seams = _two_flat_faces(bend(x))
    seams.meet(0)
    assert seams.crowded() == {0} and not seams.tangled()
    assert seams.untangle() == 0
    assert not seams.crowded()
    Q = seams.Q[seams.curves[0]["pid"]]
    path = bend(np.linspace(0, 4, 4001))
    assert np.linalg.norm(Q[:, None] - path[None], axis=2).min(1).max() < 0.01                      # was 0.04


def test_a_seam_that_loops_back_is_still_smoothed():
    x = np.linspace(0, 4, 41)
    line = np.c_[x, np.full(41, 0.5), np.zeros(41)]
    line[20, 0] = line[23, 0]
    seams = _two_flat_faces(line)
    seams.meet(0)
    assert seams.tangled() == {0}
    assert seams.untangle() == 0 and not seams.tangled()


def test_a_surface_whose_borders_cross_is_cut_in_two_and_fitted_again(monkeypatch):
    """Regression: on the second test ring two borders of one surface crossed beside their shared corner. The file was valid,
    but another CAD program could not fill that surface. The better of the tries is written, never a worse one."""
    V, q = torus(60, 24, 1.6, 0.4)
    real, seen = sf._Seams.untangle, []

    def first_try_is_bad(self, rounds=12):
        seen.append(len(self.charts))
        return real(self, rounds) if len(seen) > 1 else 2
    monkeypatch.setattr(sf._Seams, "untangle", first_try_is_bad)
    monkeypatch.setattr(sf._Seams, "_crossing", lambda self, ch: {0} if ch is self.charts[0] and len(seen) < 2 else set())
    brep, info = sf.fit_brep(V, tris(q))
    assert seen == [seen[0], seen[0] + 1]
    assert info["tangled"] == 0 and info["faces"] == len(brep.Faces) == seen[0] + 1
    assert brep.IsValid and brep.IsSolid and info["m2n"].max() < 0.02

    n = seen[0]
    seen.clear()                                          # every further try is worse: the first one is written
    monkeypatch.setattr(sf._Seams, "untangle", lambda self, rounds=12: seen.append(len(self.charts)) or len(seen) + 1)
    monkeypatch.setattr(sf._Seams, "_crossing", lambda self, ch: {0} if ch is self.charts[0] else set())
    brep, info = sf.fit_brep(V, tris(q))
    assert len(seen) == 3 and info["tangled"] == 2 and info["faces"] == len(brep.Faces) == n
    assert brep.IsValid and brep.IsSolid and info["m2n"].max() < 0.02
