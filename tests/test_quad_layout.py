"""Patch layout: few faces, identical surface, smooth joins, valid closed Breps."""
import numpy as np
import pytest
import trimesh

from app import mesh_to_nurbs as m2n, quad_layout as ql


def torus_quads(nu=40, nv=24, R=4.0, r=1.0):
    u, v = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a, b = 2 * np.pi * u / nu, 2 * np.pi * v / nv
    V = np.stack([(R + r * np.cos(b)) * np.cos(a), (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)], -1).reshape(-1, 3)
    at = lambda i, j: (i % nu) * nv + j % nv
    return V, np.stack([at(u, v), at(u + 1, v), at(u + 1, v + 1), at(u, v + 1)], -1).reshape(-1, 4)


def ball_quads(n=8):
    """Subdivided cube on a sphere: 8 valence-3 corners."""
    box = trimesh.creation.box((2, 2, 2))
    P, F = [], []
    g = np.linspace(-1, 1, n + 1)
    for ax in range(3):
        for sg in (-1, 1):
            base = len(P) * 0 + sum(len(p) for p in P)
            x, y = np.meshgrid(g, g, indexing="ij")
            pts = np.zeros((n + 1, n + 1, 3))
            pts[..., ax], pts[..., (ax + 1) % 3], pts[..., (ax + 2) % 3] = sg, x, y
            P.append(pts.reshape(-1, 3))
            i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            q = np.stack([i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1], -1).reshape(-1, 4)
            F.append((q if sg > 0 else q[:, ::-1]) + base)
    V, inv = np.unique(np.round(np.vstack(P), 9), axis=0, return_inverse=True)
    assert box.is_watertight
    return V / np.linalg.norm(V, axis=1, keepdims=True) * 2.0, inv.ravel()[np.vstack(F)]


def build(V, F):
    q = ql.QuadMesh(len(V), F)
    _, rings, opp, _ = m2n._build_halfedge(len(V), F)
    V_lim, B = m2n._evaluate_patches(V, q, rings, opp, q.val)
    grids = ql.patch_layout(q)
    return q, V_lim, B, grids


@pytest.mark.parametrize("mesh, most_faces", [(torus_quads(), 4), (ball_quads(), 6)])
def test_layout_covers_every_quad_once_with_few_patches(mesh, most_faces):
    q, V_lim, B, grids = build(*mesh)
    cells = np.concatenate([g.ravel() // 4 for g in grids])
    assert np.array_equal(np.sort(cells), np.arange(len(q.F)))
    assert len(grids) <= most_faces
    brep, info = m2n._build_closed_brep(V_lim, q, B, grids)
    assert brep.IsValid and brep.IsSolid, brep.IsValidWithLog[1][:300]
    assert info["faces"] == len(brep.Faces) == len(grids)
    assert info["edges"] == len(brep.Edges) <= 4 * len(grids)


@pytest.mark.parametrize("mesh", [torus_quads(), ball_quads()])
def test_merged_faces_reproduce_the_per_quad_surface_exactly(mesh):
    q, V_lim, B, grids = build(*mesh)
    brep, _ = m2n._build_closed_brep(V_lim, q, B, grids)
    mid = np.array([1, 3, 3, 1]) / 8.0
    for k, g in enumerate(grids):
        centre = np.einsum("i,mnijd,j->mnd", mid, ql.oriented_patches(B, g), mid)
        s = brep.Faces[k].UnderlyingSurface()
        for i, j in ((0, 0), (g.shape[0] - 1, g.shape[1] - 1), (g.shape[0] // 2, g.shape[1] // 2)):
            p = s.PointAt(i + 0.5, j + 0.5)
            assert np.allclose([p.X, p.Y, p.Z], centre[i, j], atol=1e-9)


def test_patches_are_smooth_inside_and_nearly_smooth_at_extraordinary_points():
    q, _, B, _ = build(*ball_quads())
    h = np.arange(len(q.a))
    ang = ql.seam_angles(q, B, h).max(1)
    at_ev = (q.val[q.a] != 4) | (q.val[q.b] != 4)
    assert ang[~at_ev].max() < 1e-4          # C1 everywhere else: regression for the skewed corner tangents
    assert ang[at_ev].max() < 3.0


def test_open_mesh_is_rejected():
    V, F = torus_quads(8, 6)
    with pytest.raises(ValueError):
        ql.QuadMesh(len(V), F[1:])


def test_subd_is_one_closed_object_with_the_same_control_net():
    import rhino3dm
    from app.subd3dm import quads_to_subd
    V, F = ball_quads()
    s = quads_to_subd(V, F)
    assert isinstance(s, rhino3dm.SubD) and s.IsValid and s.IsSolid
    bb = s.GetBoundingBox()
    assert np.allclose([bb.Min.X, bb.Max.Z], [V[:, 0].min(), V[:, 2].max()], atol=0.2)


def test_arrow_shaped_quad_is_opened_without_disturbing_its_neighbourhood():
    V, F = torus_quads()
    V = V.copy()
    f = 100
    v = F[f, 0]
    V[v] += 1.25 * (V[F[f, 2]] - V[v]) * 0.75                  # push one corner past the diagonal of its quad
    bad = np.where(m2n._quad_flatness(V, F) < 0)[0]
    assert len(bad)
    before = V.copy()
    m2n._repair_folded_quads(V, F, bad)
    assert (m2n._quad_flatness(V, F) >= 0).all()
    moved = np.where(np.abs(V - before).max(1) > 0)[0]
    assert np.isin(moved, F[bad]).all()
