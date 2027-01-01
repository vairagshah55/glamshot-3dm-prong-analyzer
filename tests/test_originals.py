"""Smooth faces of the CAD file must come out of the smoothing exactly as they went in, and be shown and saved as smooth."""
import base64

import numpy as np
import pytest
import rhino3dm
import trimesh

from app import exporter, originals, parser, preview, shading, surface_polish as sp, tessellate, trimmer


def _cylinder(r=2.0, h=1.5, z=0.0):
    return rhino3dm.Cylinder(rhino3dm.Circle(rhino3dm.Point3d(0, 0, z), r), h).ToBrep(True, True)


def _saved(tmp_path):
    f, at = rhino3dm.File3dm(), rhino3dm.ObjectAttributes()
    at.Name = "shank"
    f.Objects.AddBrep(_cylinder(), at)
    p = str(tmp_path / "c.3dm")
    assert f.Write(p, 7)
    return p


def _degrees(a, b):
    a, b = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b))
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def _side(V, r=2.0, h=1.5, clear=0.3):
    """Points on the round wall, well away from both rims."""
    return (np.abs(np.linalg.norm(V[:, :2], axis=1) - r) < 0.1) & (V[:, 2] > clear) & (V[:, 2] < h - clear)


@pytest.fixture(scope="module")
def smoothed():
    b = _cylinder()
    m = tessellate.tessellate(b, 0.002, 0.08)
    old, _ = sp.unify_and_smooth([m], [], voxel=0.05)
    new, stats = sp.unify_and_smooth([m], [], voxel=0.05, original_surfaces=[(b, m, 1.0)])
    return old, new, stats


def test_surface_follows_rhino_and_finds_the_closest_point():
    s = originals.Surface(_cylinder(1.5).Faces[0].UnderlyingSurface().ToNurbsSurface())
    a = np.random.default_rng(1).uniform(0, 2 * np.pi, 200)
    z = np.linspace(0.1, 1.4, 200)
    on = np.stack([1.5 * np.cos(a), 1.5 * np.sin(a), z], 1)
    off = on * [1.01, 1.01, 1]
    uv, P = s.samples(0.2)
    start = uv[np.linalg.norm(P[:, None] - off[None], axis=2).argmin(0)]
    _, foot, n = s.foot(off, start)
    assert np.abs(foot - on).max() < 1e-6                         # mm; over the closing line of the cylinder too
    assert _degrees(np.abs((n * on * [1, 1, 0]).sum(1))[:, None] / 1.5, np.ones((200, 1))).max() < 1e-3


def test_untouched_wall_is_exactly_the_original_again(smoothed):
    old, new, stats = smoothed
    assert new.is_watertight and stats["original_share"] > 0.4
    V, N = np.asarray(new.vertices), shading.of(new) / shading.STEP
    k = _side(V)
    r = np.abs(np.linalg.norm(V[k][:, :2], axis=1) - 2.0)
    assert k.sum() > 200 and r.max() < 1e-4                       # before: several thousandths off
    assert _degrees(N[k], V[k] * [1, 1, 0]).max() < 0.05
    top = (V[:, 2] > 1.4) & (np.linalg.norm(V[:, :2], axis=1) < 1.6)
    assert np.abs(V[top][:, 2] - 1.5).max() < 1e-4 and _degrees(N[top], np.tile([0, 0, 1.0], (top.sum(), 1))).max() < 0.05


def test_edges_stay_softened(smoothed):
    old, new, _ = smoothed
    corner = np.array([[2.0 * np.cos(a), 2.0 * np.sin(a), 1.5] for a in np.linspace(0, 6, 40)])
    gap = [np.abs(sp._exact_distance(m, corner)) for m in (old, new)]
    assert gap[1].min() > 0.02                                     # still rounded, not the sharp edge of the CAD file
    assert np.abs(gap[0] - gap[1]).max() < 0.012


def test_a_new_cut_is_not_taken_for_an_original_surface():
    b = _cylinder()
    m = tessellate.tessellate(b, 0.002, 0.08)
    box = trimesh.creation.box((6, 6, 3), trimesh.transformations.translation_matrix([0, 0, -0.5]))      # up to z = 1
    cut = trimmer._from_manifold(trimmer._to_manifold(m) ^ trimmer._to_manifold(box))
    out, _ = sp.unify_and_smooth([cut], [], voxel=0.05, original_surfaces=[(b, m, 1.0)])
    V = np.asarray(out.vertices)
    flat = np.linalg.norm(V[:, :2], axis=1) < 1.6
    assert np.abs(V[flat & (V[:, 2] > 0.5)][:, 2] - 1.0).max() < 0.02        # the trimmed top does not grow back
    k = _side(V, h=1.0)
    assert np.abs(np.linalg.norm(V[k][:, :2], axis=1) - 2.0).max() < 1e-4


def test_metal_without_surfaces_still_works():
    m = trimesh.creation.box((2, 2, 2))
    assert not originals.Originals([(None, m, 1.0)]).ok
    out, stats = sp.unify_and_smooth([m], [], voxel=0.05, original_surfaces=[])
    assert out.is_watertight and stats["original_share"] == 0.0


def test_shared_distance_gives_the_same_numbers(monkeypatch):
    m = trimesh.creation.icosphere(3, 1.0)
    P = np.random.default_rng(3).uniform(-1.2, 1.2, (320000, 3)).astype(np.float32)
    from app import resources
    monkeypatch.setattr(resources, "worker_count", lambda *a: 0)
    one = sp._exact_distance(m, P)
    monkeypatch.setattr(resources, "worker_count", lambda *a: 2)
    assert np.array_equal(one, sp._exact_distance(m, P))


def test_fine_meshes_are_finer_and_closed(tmp_path):
    p = _saved(tmp_path)
    model, parts, scale = parser.load(p)
    m = parser.fine_meshes(p, model, parts, scale)[0]
    assert m.is_watertight and len(m.faces) > 1.5 * len(parts[0].mesh.faces)
    k = _side(np.asarray(m.triangles_center), clear=0.0)
    assert np.abs(np.linalg.norm(m.triangles_center[k][:, :2], axis=1) - 2.0).max() < 0.0025


# ---- true directions for shading ----

def test_directions_survive_loading_cache_and_preview(tmp_path):
    p = _saved(tmp_path)
    for fresh in (True, False):                                    # just meshed, then read back from the cache on disk
        _, parts, _ = parser.load(p)
        o = preview.from_parts(parts)["objects"][0]
        V, N = (np.frombuffer(base64.b64decode(o[k]), t).reshape(-1, 3).astype(float) for k, t in (("v", np.float32), ("n", np.int16)))
        assert len(V) == len(N) == o["nv"]
        wall = np.abs(N[:, 2]) < 20000
        assert wall.any() and _degrees(N[wall], V[wall] * [1, 1, 0]).max() < 0.05        # outward, and that of the true cylinder
        assert np.abs(np.abs(N[~wall][:, 2]) - 32767).max() < 5                          # the flat ends stay sharp against the wall
        parser._CACHE.clear()


def test_directions_turn_with_the_mesh_and_are_dropped_when_stale():
    m = shading.attach(trimesh.creation.icosphere(3), trimesh.creation.icosphere(3).vertices)
    T = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3], [4, 5, 6])
    t = shading.moved(m, T)
    assert _degrees(shading.of(t).astype(float), np.asarray(t.vertices) - t.vertices.mean(0)).max() < 0.05
    mirrored = shading.moved(m, np.diag([1, 1, -1.0, 1]))
    assert mirrored.volume > 0 and _degrees(shading.of(mirrored).astype(float), np.asarray(mirrored.vertices)).max() < 0.05
    t.vertices = np.asarray(t.vertices)[:, [1, 0, 2]]
    assert shading.of(t) is None
    assert shading.of(trimesh.creation.box()) is None


def test_exported_mesh_carries_the_true_directions(tmp_path):
    from app import rhino_version
    m = shading.attach(trimesh.creation.icosphere(2), trimesh.creation.icosphere(2).vertices)
    f = rhino3dm.File3dm()
    f.Objects.AddMesh(exporter.to_rhino_mesh(m, 1.0), rhino3dm.ObjectAttributes())
    T = np.eye(4)
    T[:3, :3] = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])[:3, :3]
    p = str(tmp_path / "m.3dm")
    exporter.export(f, {}, 1.0, p, xform=T)
    assert not rhino_version.resave(p, 5)
    g = rhino3dm.File3dm.Read(p).Objects[0].Geometry
    V = np.array([[g.Vertices[i].X, g.Vertices[i].Y, g.Vertices[i].Z] for i in range(len(g.Vertices))])
    N = np.array([[g.Normals[i].X, g.Normals[i].Y, g.Normals[i].Z] for i in range(len(g.Normals))])
    assert len(N) == len(V) and _degrees(N, V).max() < 0.05
