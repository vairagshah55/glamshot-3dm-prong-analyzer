"""Let a part that ends as a small step on a nearly level neighbour run into it smoothly.

Where two parts of a ring follow each other (a row of stones that ends on the band), the CAD file often leaves the end of
one standing a few hundredths of a millimetre proud of the other. The ordinary smoothing (sigma 0.08 mm) only rounds such
a step into a short bump that catches the light. Here the step is taken out before the smoothing: the upper part comes
down and the lower one comes up, each by half the step at the end itself and by nothing at all REACH_MM further on, along
a curve without kinks. Only the outside skin around the step moves; everything else keeps its exact shape.

Steps that belong to the design are left alone: where the surfaces meet at an angle, where one of them is a narrow or
bent strip, or where both belong to the same part."""
from __future__ import annotations

import numpy as np
import trimesh
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import trimmer
from .logging_setup import get_logger

log = get_logger()

REACH_MM = 0.65          # how far the blend goes on either side of the end (the hand-finished reference: 1 to 1.5 mm in all)
STEP_MM = (0.03, 0.15)   # the highest spot of a step must lie in this range; lower ones vanish in the ordinary smoothing
LEVEL_DEG = 6.0          # the two surfaces must run in the same direction to within this
FLAT_MM = 0.006          # and each must be this straight across the step, over 0.45 mm
LENGTH_MM = 0.4          # shorter ends are corners of something else
SAMPLE_MM = 0.05
_AT = np.array([0.04, 0.15, 0.30, 0.45])      # where the profile across a step is measured, on both sides


class _Rays:
    def __init__(self, mesh: trimesh.Trimesh):
        from .surface_polish import _trimesh_to_vtk
        self.pd = _trimesh_to_vtk(mesh, double=True)
        self.loc = vtk.vtkStaticCellLocator()
        self.loc.SetDataSet(self.pd)
        self.loc.BuildLocator()
        self.t, self.s, self.c = vtk.mutable(0.0), vtk.mutable(0), vtk.mutable(0)
        self.x, self.w = [0.0] * 3, [0.0] * 3

    def height(self, p, n, up: float, down: float) -> float:
        """Height of the first metal met when looking down along -n at p, seen from `up` above it. NaN: none."""
        if not self.loc.IntersectWithLine(p + up * n, p - down * n, 1e-7, self.t, self.x, self.w, self.s, self.c):
            return np.nan
        return up - float(self.t) * (up + down)


def _line(h, x):
    """(value at 0, slope, largest miss) of the straight line through heights h [m, k] at x [k]."""
    A = np.c_[np.ones(len(x)), x]
    c = np.linalg.lstsq(A, h.T, rcond=None)[0]
    return c[0], c[1], np.abs(A @ c - h.T).max(0)


def _on_part(points: np.ndarray, parts: list) -> np.ndarray:
    """Index of the part whose surface each point lies on, or -1."""
    from . import seats
    out, best = np.full(len(points), -1), np.full(len(points), 0.004)
    for i, m in enumerate(parts):
        k = np.where(((points > m.bounds[0] - 0.01) & (points < m.bounds[1] + 0.01)).all(1))[0]
        if not len(k):
            continue
        d = np.abs(seats._distance(np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), points[k]))
        k, d = k[d < best[k]], d[d < best[k]]
        out[k], best[k] = i, d
    return out


def _across(rays, parts, p, n, o):
    """Measure the profile across the edge at every sample. Keeps (p, n, o, gap, slope, upper part, lower part) of those
    where two different parts run level with each other on both sides of it."""
    if not len(p):
        return None
    H = np.full((2, len(p), len(_AT)), np.nan)
    go = np.arange(len(p))
    for j in (2, 0, 1, 3):                                     # most samples drop out at the first look
        for s, side in enumerate((-1, 1)):
            H[s, go, j] = [rays.height(p[i] + side * _AT[j] * o[i], n[i], 0.3, 0.5) for i in go]
        lim = np.tan(np.radians(2 * LEVEL_DEG)) * _AT[j] + FLAT_MM
        go = go[(np.abs(H[0, go, j]) < lim) & (H[1, go, j] < lim) & (H[1, go, j] > -STEP_MM[1] - lim)]
        if not len(go):
            return None
    p, n, o, up, low = p[go], n[go], o[go], H[0, go], H[1, go]
    (a0, a1, am), (b0, b1, bm) = _line(up, -_AT), _line(low, _AT)
    ok = (am < FLAT_MM) & (bm < FLAT_MM) & (np.abs(np.degrees(np.arctan(a1) - np.arctan(b1))) < LEVEL_DEG) \
        & (np.abs(a0) < FLAT_MM) & (a0 - b0 > 0.0) & (a0 - b0 < STEP_MM[1])
    p, n, o, up, low, gap, slope = (x[ok] for x in (p, n, o, up, low, a0 - b0, a1 - b1))
    if not len(p):
        return None
    pa = _on_part(p - _AT[1] * o + up[:, 1:2] * n, parts)
    pb = _on_part(p + _AT[1] * o + low[:, 1:2] * n, parts)
    ok = (pa >= 0) & (pb >= 0) & (pa != pb)
    return [x[ok] for x in (p, n, o, gap, slope, pa, pb)] if ok.any() else None


def find(raw: trimesh.Trimesh, parts: list) -> dict | None:
    """All ends of parts that are small steps on a level neighbour. raw: the joined, unsmoothed metal; parts: its parts.
    Returns samples along the ends: p (on the upper edge), n (outward), o (from the upper part to the lower one), gap and
    slope (height of the upper surface above the lower one is gap + slope * distance along o). `ends` lists the ends
    found, with the position of the upper and lower part in `parts`. None when there is nothing to do."""
    adj, N, area = raw.face_adjacency, np.asarray(raw.face_normals), 2 * raw.area_faces
    E = np.asarray(raw.vertices)[raw.face_adjacency_edges]
    ln = np.maximum(np.linalg.norm(E[:, 1] - E[:, 0], axis=1), 1e-9)
    real = area[adj] > 1e-3 * ln[:, None]                      # needle-thin triangles have no direction of their own
    k = np.where(raw.face_adjacency_convex & (raw.face_adjacency_angles > np.radians(35)) | (real[:, 0] != real[:, 1]))[0]
    if not len(k):
        return None
    m = np.maximum(np.ceil(ln[k] / SAMPLE_MM).astype(int), 1)
    i = np.repeat(np.arange(len(k)), m)
    f = ((np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(m)[:-1]], m) + 0.5) / m[i])[:, None]
    i = k[i]
    mid, along = E[i, 0] * (1 - f) + E[i, 1] * f, (E[i, 1] - E[i, 0]) / ln[i, None]
    P, Nn, O = [], [], []
    for c in (0, 1):                                           # either side of the edge may be the upper part
        n = N[adj[i, c]]
        o = np.cross(along, n)
        o *= -np.sign(((np.asarray(raw.triangles_center)[adj[i, c]] - mid) * o).sum(1))[:, None]      # away from that side
        ok = real[i, c] & (np.linalg.norm(o, axis=1) > 0.9)
        P.append(mid[ok]), Nn.append(n[ok]), O.append(o[ok])
    p, n, o = np.vstack(P), np.vstack(Nn), np.vstack(O)
    # a fine mesh has thousands of edges per millimetre: one sample per spot and direction is enough
    _, one = np.unique(np.c_[np.round(p / SAMPLE_MM), np.round(n * 4), np.round(o * 2)].astype(int), axis=0, return_index=True)
    p, n, o = p[one], n[one], o[one]
    rays = _Rays(raw)
    first = np.array([rays.height(a + 0.03 * c, b, 0.03, 0.22) for a, b, c in zip(p, n, o)])
    near = (first < -0.0002) & (first > -STEP_MM[1] - 0.01)
    p, n, o, high = p[near], n[near], o[near], first[near] < -0.8 * STEP_MM[0]
    # the spots high enough to matter first, then the lower ones they run out into
    top = _across(rays, parts, p[high], n[high], o[high])
    if top is None:
        return None
    low = np.where(~high)[0]
    low = low[cKDTree(top[0]).query(p[low], distance_upper_bound=2.0)[0] < np.inf] if len(low) else low
    more = _across(rays, parts, p[low], n[low], o[low])
    p, n, o, gap, slope, pa, pb = top if more is None else [np.concatenate(x) for x in zip(top, more)]
    pr = cKDTree(p).query_pairs(4 * SAMPLE_MM, output_type="ndarray")
    pr = pr[(pa[pr[:, 0]] == pa[pr[:, 1]]) & ((n[pr[:, 0]] * n[pr[:, 1]]).sum(1) > 0.8) & ((o[pr[:, 0]] * o[pr[:, 1]]).sum(1) > 0.8)]
    c, end = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (len(p),) * 2), False)
    keep, ends = np.zeros(len(p), bool), []
    for e in range(c):
        q = end == e
        cells = len(np.unique(np.round(p[q] / SAMPLE_MM), axis=0)) * SAMPLE_MM
        if cells >= LENGTH_MM and gap[q].max() >= STEP_MM[0]:
            keep |= q
            ends.append({"upper": int(np.bincount(pa[q]).argmax()), "lower": int(np.bincount(pb[q]).argmax()),
                         "at": p[q].mean(0).round(2).tolist(), "step_mm": round(float(gap[q].max()), 3)})
    if not ends:
        return None
    return {"p": p[keep], "n": n[keep], "o": o[keep], "gap": gap[keep], "slope": slope[keep], "ends": ends}


def _curve(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def shift(ends: dict, V: np.ndarray, reach: float = REACH_MM):
    """How points on the skin around the ends have to move (nothing for all others)."""
    p, n, o = ends["p"], ends["n"], ends["o"]
    tree = cKDTree(p)
    move = np.zeros_like(V)
    near = np.where(tree.query(V, distance_upper_bound=1.3 * reach)[0] < np.inf)[0]
    if not len(near):
        return move
    Q = V[near]
    d, j = tree.query(Q, k=min(24, len(p)))
    d, j = d.reshape(len(Q), -1), j.reshape(len(Q), -1)
    w = np.exp(-(d ** 2 - d[:, :1] ** 2) / (2 * 0.07 ** 2))
    w = (w / w.sum(1, keepdims=True))[..., None]
    P, N, O = (p[j] * w).sum(1), (n[j] * w).sum(1), (o[j] * w).sum(1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    O -= (O * N).sum(1, keepdims=True) * N
    O /= np.maximum(np.linalg.norm(O, axis=1, keepdims=True), 1e-9)
    gap, slope = (ends["gap"][j] * w[..., 0]).sum(1), (ends["slope"][j] * w[..., 0]).sum(1)
    r = Q - P
    u, z = (r * O).sum(1), (r * N).sum(1)
    side = np.linalg.norm(r - u[:, None] * O - z[:, None] * N, axis=1)                    # past the end of the step line
    share = _curve(0.5 - 0.5 * u / reach)                                                 # 1 on the upper part, 0 on the lower
    step = np.maximum(gap + slope * u, 0.0)
    bend = 0.03 + 0.12 * u * u
    top, bottom = np.abs(z) < bend, np.abs(z + step) < bend
    h = np.where(u < 0, -(1.0 - share) * step, share * step)
    wall = np.abs(u) < 0.004                                                              # the step's own face closes up
    h = np.where(wall, np.clip(-0.5 * gap - z, -0.5 * gap, 0.5 * gap), h)
    on = (np.abs(u) < reach) & np.where(u < 0, top, bottom) | wall & (z < bend) & (z > -gap - bend)
    h = np.where(on, h * (1.0 - _curve(side / 0.25)), 0.0)
    move[near] = h[:, None] * N
    return move


def blend(raw: trimesh.Trimesh, ends: dict, reach: float = REACH_MM) -> trimesh.Trimesh:
    """`raw` with the steps taken out. The skin around them is divided finely first; its shape does not change by that."""
    V, F = np.asarray(raw.vertices, float), np.asarray(raw.faces)
    tree = cKDTree(ends["p"])
    near = lambda v, e, ln: tree.query(0.5 * (v[e[:, 0]] + v[e[:, 1]]))[0] < reach + 0.1 + 0.5 * ln
    # only the triangles with an edge near a step are touched; no edge they share with the others is ever split
    mine = np.zeros(len(F), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        mine |= near(V, F[:, [a, b]], np.linalg.norm(V[F[:, a]] - V[F[:, b]], axis=1))
    V, new = trimmer.refine_local(V, F[mine], 0.05, near, iters=14)
    F = np.vstack([F[~mine], new])
    move = shift(ends, V, reach)
    # only the skin that looks the same way as the step moves, not what lies beside or behind it
    t = V[new]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    d = move / np.maximum(np.linalg.norm(move, axis=1, keepdims=True), 1e-300)
    skin = np.zeros(len(V), bool)
    for c in range(3):
        skin[new[(n * d[new[:, c]]).sum(1) ** 2 > 0.64, c]] = True
    move[~skin] = 0.0
    return trimesh.Trimesh(V + move, F, process=False)


def on_surface(ends: dict, P: np.ndarray, N: np.ndarray, reach: float = REACH_MM):
    """(points, unit normals) of original surface points P with normals N after the blend. Exact, unlike the triangles."""
    P, N = P.copy(), N.copy()
    k = np.where(cKDTree(ends["p"]).query(P, distance_upper_bound=1.3 * reach)[0] < np.inf)[0]
    if not len(k):
        return P, N
    p, n = P[k], N[k]
    m = shift(ends, p, reach)
    a = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b, e = np.cross(n, a), 0.01
    da, db = (t + (shift(ends, p + e * t, reach) - shift(ends, p - e * t, reach)) / (2 * e) for t in (a, b))
    c = np.cross(da, db)
    P[k] = p + m
    N[k] = np.where((m != 0).any(1, keepdims=True), c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-9), n)
    return P, N
