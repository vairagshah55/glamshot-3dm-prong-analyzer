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
