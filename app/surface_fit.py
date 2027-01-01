"""Smooth closed mesh -> closed NURBS polysurface with as few, as large faces as possible (Rhino 5 and newer).

A quad-grid layout needs thousands of faces on a ring full of holes, because every face must be a four-sided grid.
Trimmed faces have no such limit. So:
  1. segment():      merge the mesh into large regions that can each be unrolled flat without folding;
  2. seam_network(): turn the region borders into smooth curves on the mesh;
  3. Chart:          unroll each region and fit ONE bicubic B-spline surface through it;
  4. build():        trim the surfaces along the shared curves and join them into one closed solid.
"""
from __future__ import annotations

import copy
import heapq
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import vtk
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import coo_matrix, csr_matrix, diags, hstack, identity, kron
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import brep3dm, surface_polish as sp
from .logging_setup import get_logger

log = get_logger()


# ------------------------------------------------------------------ mesh helpers
def _cross(a, b):
    return (np.conj(a) * b).imag


def _border(F: np.ndarray, nv: int) -> np.ndarray:
    """Directed border half-edges of a triangle set."""
    h = np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2)
    return h[~np.isin(h[:, 0] * nv + h[:, 1], h[:, 1] * nv + h[:, 0])]


def _loop_count(b: np.ndarray) -> int:
    """Number of border loops, or 0 when the border touches itself at a vertex (or there is none)."""
    if not len(b) or len(np.unique(b[:, 0])) != len(b):
        return 0
    ids, k = np.unique(b, return_inverse=True)
    k = k.reshape(-1, 2)
    return int(connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), shape=(len(ids),) * 2), directed=False)[0])


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Angle-weighted vertex normals."""
    P = V[F]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    out = np.zeros_like(V)
    for k in range(3):
        a, b = P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]
        w = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
        np.add.at(out, F[:, k], n * w[:, None])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)


def _planar_loops(T: np.ndarray, nv: int) -> int:
    """Border loop count when the triangles form one sphere-like region with holes, else 0."""
    b = _border(T, nv)
    n = _loop_count(b)
    return n if n and nv - (3 * len(T) + len(b)) // 2 + len(T) == 2 - n else 0


def _frames(P: np.ndarray, T: np.ndarray):
    """(flat corner coordinates [m, 3] complex, twice the area) of every triangle in its own plane."""
    e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
    ln = np.maximum(np.linalg.norm(e1, axis=1), 1e-12)
    x = e1 / ln[:, None]
    n = np.cross(e1, e2)
    a2 = np.maximum(np.linalg.norm(n, axis=1), 1e-14)
    y = np.cross(n / a2[:, None], x)
    return np.stack([np.zeros(len(T)) + 0j, ln + 0j, (e2 * x).sum(1) + 1j * (e2 * y).sum(1)], 1), a2


def _unroll(P: np.ndarray, T: np.ndarray, frames) -> np.ndarray:
    """Least-squares conformal map of a region into the plane (complex coordinates)."""
    q, a2 = frames
    n = len(P)
    w = np.stack([q[:, 2] - q[:, 1], q[:, 0] - q[:, 2], q[:, 1] - q[:, 0]], 1) / np.sqrt(a2)[:, None]
    M = csr_matrix((w.ravel(), (np.repeat(np.arange(len(T)), 3), T.ravel())), shape=(len(T), n))
    p0 = int(((P - P.mean(0)) ** 2).sum(1).argmax())
    p1 = int(((P - P[p0]) ** 2).sum(1).argmax())
    free = np.setdiff1d(np.arange(n), [p0, p1])
    u = np.zeros(n, complex)
    u[p1] = np.linalg.norm(P[p1] - P[p0])
    Mf = M[:, free]
    H = (Mf.conj().T @ Mf + 1e-12 * identity(len(free))).tocsc()
    u[free] = splu(H).solve(-(Mf.conj().T @ (M @ u)))
    return u


def _even_out(u: np.ndarray, T: np.ndarray, frames, iters: int = 12) -> np.ndarray:
    """As-rigid-as-possible rounds: pull the unrolled region towards true lengths."""
    q, a2 = frames
    n = len(u)
    i, j = T, np.roll(T, -1, axis=1)
    dq = np.roll(q, -1, axis=1) - q
    opp = np.roll(q, -2, axis=1)
    cot = np.clip((np.conj(q - opp) * (np.roll(q, -1, axis=1) - opp)).real / a2[:, None], 0.05, 10.0)
    I, J, W = i.ravel(), j.ravel(), cot.ravel()
    L = csr_matrix((np.concatenate([W, W, -W, -W]), (np.concatenate([I, J, I, J]), np.concatenate([I, J, J, I]))), shape=(n, n))
    lu = splu((L + 1e-9 * identity(n)).tocsc())
    for _ in range(iters):
        r = (cot * np.conj(dq) * (u[j] - u[i])).sum(1)
        r /= np.maximum(np.abs(r), 1e-15)
        d = (cot * dq * r[:, None]).ravel()
        rhs = np.bincount(J, d.real, n) - np.bincount(I, d.real, n) + 1j * (np.bincount(J, d.imag, n) - np.bincount(I, d.imag, n))
        u = lu.solve(rhs.real) + 1j * lu.solve(rhs.imag)
    return u


def _stretch(u: np.ndarray, T: np.ndarray, frames, border: bool = True) -> np.ndarray | None:
    """Linear scale of every triangle in the unrolled region, or None when it folds over (or its border crosses itself)."""
    q = u[T]
    ar = _cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    if ar.min() <= 0:
        return None
    if border:
        b = _border(T, len(u))
        if _crosses(u[b[:, 0]], u[b[:, 1]]):
            return None
    return np.sqrt(ar / frames[1])


def _crosses(p: np.ndarray, r: np.ndarray, which: bool = False):
    """Do any two of the plane segments p[i] -> r[i] cross each other? (which=True: the indices of those that do)"""
    mid, rad = (p + r) / 2, np.abs(r - p) / 2
    tree = cKDTree(np.stack([mid.real, mid.imag], 1))
    pairs = tree.query_pairs(2 * float(rad.max()) + 1e-12, output_type="ndarray")
    if len(pairs):
        a, c = pairs.T
        touch = np.minimum(np.minimum(abs(p[a] - p[c]), abs(p[a] - r[c])), np.minimum(abs(r[a] - p[c]), abs(r[a] - r[c])))
        s1 = _cross(r[a] - p[a], p[c] - p[a]) * _cross(r[a] - p[a], r[c] - p[a])
        s2 = _cross(r[c] - p[c], p[a] - p[c]) * _cross(r[c] - p[c], r[a] - p[c])
        hit = (s1 < 0) & (s2 < 0) & (touch > 1e-9)
        return np.unique(pairs[hit]) if which else bool(hit.any())
    return np.empty(0, int) if which else False


# ------------------------------------------------------------------ 1. segmentation
def _too_close(uv, P, room: float = 0.12) -> bool:
    """Do two different stretches of a border come closer than `room` in the plane although they are apart in space?
    One smooth surface cannot be in two places across such a sliver: it buckles there."""
    a, b = cKDTree(uv).query_pairs(room, output_type="ndarray").T
    return bool((np.linalg.norm(P[a] - P[b], axis=1) > 3.0 * np.linalg.norm(uv[a] - uv[b], axis=1) + 0.05).any())


def _flatten_ok(V, F, faces, limit: float) -> bool:
    ids, T = np.unique(F[faces], return_inverse=True)
    T = T.reshape(-1, 3)
    if not _planar_loops(T, len(ids)):
        return False
    P = V[ids]
    fr = _frames(P, T)
    try:
        s = _stretch(_unroll(P, T, fr), T, fr)
    except RuntimeError:
        return False
    return s is not None and np.quantile(s, 0.995) <= limit * np.quantile(s, 0.005)


def _decimate(V, F, target: int):
    import trimesh
    if len(F) <= target * 1.2:
        return V, F
    d = vtk.vtkQuadricDecimation()
    d.SetInputData(sp._trimesh_to_vtk(trimesh.Trimesh(V, F, process=False)))
    d.SetTargetReduction(1.0 - target / len(F))
    d.Update()
    m = sp._vtk_to_trimesh(d.GetOutput())
    if not m.is_watertight or m.euler_number != trimesh.Trimesh(V, F, process=False).euler_number:
        return V, F
    return np.asarray(m.vertices), np.asarray(m.faces)


def segment(V: np.ndarray, F: np.ndarray, limit: float = 3.0, cone_deg: float = 85.0, coarse: int = 40000) -> np.ndarray:
    """Region label per triangle. First merges neighbours while all normals stay inside a cone, then keeps merging as
    long as the region can still be unrolled without folding and with at most `limit` times uneven scale."""
    import trimesh
    cV, cF = _decimate(V, F, coarse)
    m = trimesh.Trimesh(cV, cF, process=False)
    N, A, adj = m.face_normals, m.area_faces, m.face_adjacency
    ends = cV[m.face_adjacency_edges]
    el = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    nf, cc = len(cF), np.cos(np.radians(cone_deg))
    R = {i: [i] for i in range(nf)}
    an, area, per = N * A[:, None], A.copy(), np.zeros(nf)
    nb: list[dict] = [{} for _ in range(nf)]
    for (a, b), ln in zip(adj.tolist(), el.tolist()):
        nb[a][b] = nb[b][a] = nb[a].get(b, 0.0) + ln
        per[a] += ln
        per[b] += ln
    ver = [0] * nf

    def join(a, b):
        if len(R[a]) < len(R[b]):
            a, b = b, a
        R[a] = R[a] + R.pop(b)
        an[a] += an[b]
        area[a] += area[b]
        per[a] += per[b] - 2 * nb[a][b]
        ver[a] += 1
        nb[a].pop(b)
        nb[b].pop(a)
        for k, ln in nb[b].items():
            nb[a][k] = nb[k][a] = nb[a].get(k, 0.0) + ln
            nb[k].pop(b)
        nb[b] = {}
        return a

    def run(cost, allowed, stop=np.inf):
        heap = [(cost(a, b), a, b, ver[a], ver[b]) for a in R for b in nb[a] if a < b]
        heapq.heapify(heap)
        while heap:
            c, a, b, va, vb = heapq.heappop(heap)
            if c > stop:
                break
            if a not in R or b not in R or ver[a] != va or ver[b] != vb or not allowed(a, b):
                continue
            a = join(a, b)
            for k in nb[a]:
                heapq.heappush(heap, (cost(a, k), a, k, ver[a], ver[k]))

    def bend(a, b):
        flat = np.linalg.norm(an[a]) + np.linalg.norm(an[b]) - np.linalg.norm(an[a] + an[b])
        p = per[a] + per[b] - 2 * nb[a][b]
        return flat + 5e-4 * (p * p - 0.5 * per[a] ** 2 - 0.5 * per[b] ** 2) - 0.02 * nb[a][b]

    def in_cone(a, b):
        s = an[a] + an[b]
        ln = np.linalg.norm(s)
        if ln < 1e-12:
            return False
        idx, ax = np.array(R[a] + R[b]), s / ln
        for _ in range(13):
            d = N[idx] @ ax
            if d.min() >= cc:
                break
            ax = ax + 0.15 * N[idx[d.argmin()]]
            ax /= np.linalg.norm(ax)
        else:
            return False
        if len(idx) <= 60:
            return True
        ids, T = np.unique(cF[idx], return_inverse=True)
        return _planar_loops(T.reshape(-1, 3), len(ids)) > 0

    run(bend, in_cone)
    first = len(R)
    run(lambda a, b: -nb[a][b] / min(per[a], per[b]), lambda a, b: _flatten_ok(cV, cF, R[a] + R[b], limit), stop=-0.12)
    log.info("[surface-fit] regions: %d by direction, %d after unrolling", first, len(R))
    lab = np.zeros(nf, int)
    for i, fs in enumerate(R.values()):
        lab[fs] = i
    if cF is F:
        return lab
    # nearest coarse triangle that also faces the same way (thin walls!)
    fm = trimesh.Trimesh(V, F, process=False)
    _, k = cKDTree(np.hstack([m.triangles_center, 0.3 * N])).query(np.hstack([fm.triangles_center, 0.3 * fm.face_normals]))
    return lab[k]


# ------------------------------------------------------------------ 2. seams
def smooth_labels(V, F, face_lab, rounds: int = 12):
    """(soft membership [nv, K] sparse, vertex adjacency) after spreading the labels a little, which rounds off borders."""
    nv, K = len(V), int(face_lab.max()) + 1
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    adj = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv))
    adj.data[:] = 1.0
    W = diags(0.5 / np.maximum(np.asarray(adj.sum(1)).ravel(), 1)) @ adj + 0.5 * identity(nv)
    X = csr_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(face_lab, 3))), shape=(nv, K))
    X = diags(1.0 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
    for _ in range(rounds):
        X = (W @ X).tocsr()
    return X, adj


def _one_piece(X, adj, own_region: int = 60):
    """(vertex label, X) with every region connected: big stray pieces become regions of their own, small ones go to
    whichever neighbour is next strongest there."""
    for _ in range(30):
        lab = np.asarray(X.argmax(1)).ravel()
        a = adj.tocoo()
        k = lab[a.row] == lab[a.col]
        _, comp = connected_components(coo_matrix((a.data[k], (a.row[k], a.col[k])), shape=adj.shape), directed=False)
        size = np.bincount(comp)
        best = np.zeros(X.shape[1], int)
        np.maximum.at(best, lab, size[comp])
        main = (size[comp] == best[lab]) & (size[comp] > 1)
        stray = np.where(~main)[0]
        if not len(stray):
            break
        X = X.tolil()
        for c in np.unique(comp[stray]):
            vs = np.where(comp == c)[0]
            old = int(lab[vs[0]])
            if len(vs) >= own_region:
                X.resize((X.shape[0], X.shape[1] + 1))
                X[vs, X.shape[1] - 1] = X[vs, old].toarray()
                X[vs, old] = 0.0
                continue
            for v in vs:
                X[v, old] = 0.0
                if not X.rows[v] or max(X.data[v]) <= 0:
                    for w in adj.indices[adj.indptr[v]:adj.indptr[v + 1]]:
                        if lab[w] != old:
                            X[v, lab[w]] = 1.0
        X = X.tocsr()
    used, lab = np.unique(lab, return_inverse=True)
    return lab, X[:, used].tocsr()


def _halve(V, adj, X, lab, regions):
    """Split regions in two across their long direction (walking distance from one far end). Only the new border is
    added; every other border stays exactly where it was."""
    from scipy.sparse.csgraph import dijkstra
    X = X.tocsc()
    extra = []
    for k in regions:
        a, b = X.indptr[k], X.indptr[k + 1]
        vs = X.indices[a:b]
        g = adj[vs][:, vs].tocoo()
        g = csr_matrix((np.linalg.norm(V[vs[g.row]] - V[vs[g.col]], axis=1) + 1e-9, (g.row, g.col)), shape=g.shape)
        own = lab[vs] == k
        d = dijkstra(g, indices=int(np.argmax(own)))
        far = int(np.where(np.isfinite(d) & own, d, -1).argmax())
        d = dijkstra(g, indices=far)
        d[~np.isfinite(d)] = d[np.isfinite(d)].max()
        w = 1.0 / (1.0 + np.exp(np.clip((np.median(d[own]) - d) / 0.05, -40, 40)))
        extra.append(csr_matrix((X.data[a:b] * w, (vs, np.zeros(len(vs), int))), shape=(X.shape[0], 1)))
        X.data[a:b] *= 1.0 - w
    return hstack([X, *extra]).tocsr()


def seam_network(V, F, lab, X):
    """Border curves between regions: list of dict(nodes=(n0, n1), left, right, pts, tri) and node dict(pos, tri).
    A curve runs with region `left` on its left seen from outside. Every point stores the triangle it lies in."""
    nv = len(V)
    L = lab[F]
    mixed = np.where((L[:, 0] != L[:, 1]) | (L[:, 1] != L[:, 2]))[0]
    cross: dict[int, tuple[int, np.ndarray]] = {}

    def crossing(i, j):
        key = min(i, j) * nv + max(i, j)
        if key not in cross:
            a, b = lab[i], lab[j]
            di, dj = X[i, a] - X[i, b], X[j, a] - X[j, b]
            t = min(max(di / (di - dj), 0.03), 0.97) if di - dj > 1e-12 else 0.5
            cross[key] = V[i] + t * (V[j] - V[i])
        return key

    nodes, link = {}, {}                       # link[(crossing or -node)] -> [(next, left, right, tri)]
    for f in mixed.tolist():
        c = F[f]
        ks = [(k, crossing(int(c[k]), int(c[(k + 1) % 3]))) for k in range(3) if lab[c[k]] != lab[c[(k + 1) % 3]]]
        if len(ks) == 2:
            # walking from crossing p (edge a->b of the triangle) into it keeps label(a) on the left
            for (kp, p), (_, n) in ((ks[0], ks[1]), (ks[1], ks[0])):
                link.setdefault(p, []).append((n, int(lab[c[kp]]), int(lab[c[(kp + 1) % 3]]), f))
        else:
            nid = -1 - len(nodes)
            nodes[nid] = {"pos": np.mean([cross[k] for _, k in ks], axis=0), "tri": f}
            for kp, p in ks:
                a, b = int(lab[c[kp]]), int(lab[c[(kp + 1) % 3]])
                link.setdefault(p, []).append((nid, a, b, f))
                link.setdefault(nid, []).append((p, b, a, f))
    curves, seen = [], set()

    def walk(start, first):
        nxt, left, right, f = first
        pts, tris, prev = [], [f], start
        while nxt not in nodes and nxt != start:
            pts.append(cross[nxt])
            seen.add(nxt)
            step = [s for s in link[nxt] if s[3] != tris[-1]]
            prev = nxt
            nxt, _, _, f = step[0]
            tris.append(f)
        return nxt, left, right, pts, tris

    for nid in list(nodes):
        for first in link[nid]:
            if first[0] in seen:
                continue
            end, left, right, pts, tris = walk(nid, first)
            curves.append({"nodes": (nid, end), "left": left, "right": right, "pts": np.array(pts)})
    for start in [k for k in link if k not in nodes]:              # closed borders without a corner: cut in two
        if start in seen:
            continue
        seen.add(start)
        _, left, right, pts, tris = walk(start, link[start][0])
        if len(pts) < 5:
            raise ValueError("a region border is only a few triangles long")
        h = len(pts) // 2
        n0, n1 = -1 - len(nodes), -2 - len(nodes)
        nodes[n0] = {"pos": cross[start], "tri": tris[0]}
        nodes[n1] = {"pos": pts[h], "tri": tris[h]}
        curves.append({"nodes": (n0, n1), "left": left, "right": right, "pts": np.array(pts[:h])})
        curves.append({"nodes": (n1, n0), "left": left, "right": right, "pts": np.array(pts[h + 1:])})
    return curves, nodes


class _OnMesh:
    """Closest points on a triangle mesh."""

    def __init__(self, V, F):
        import trimesh
        self.F = F
        self.loc = vtk.vtkStaticCellLocator()
        self.loc.SetDataSet(sp._trimesh_to_vtk(trimesh.Trimesh(V, F, process=False)))
        self.loc.BuildLocator()

    def __call__(self, pts):
        """(triangle index, closest point) for every point."""
        c, cid, sid, d2 = [0.0] * 3, vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
        hit, on = np.empty(len(pts), int), np.empty((len(pts), 3))
        for i, p in enumerate(np.asarray(pts).tolist()):
            self.loc.FindClosestPoint(p, c, cid, sid, d2)
            hit[i], on[i] = int(cid), c
        return hit, on


def _bary(P, F, hit, on):
    """Barycentric weights of the points `on` lying in triangles `hit`."""
    a, b, c = (P[F[hit, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    d = np.maximum((n * n).sum(1), 1e-24)
    wb = (np.cross(on - a, c - a) * n).sum(1) / d
    wc = (np.cross(b - a, on - a) * n).sum(1) / d
    w = np.clip(np.stack([1 - wb - wc, wb, wc], 1), 0, 1)
    return w / w.sum(1, keepdims=True)


class _Shape:
    """The smooth shape a triangle mesh stands for: closest points, bulged off the flat triangles to follow the vertex
    normals (Phong tessellation). Neighbouring surfaces are fitted to the same points of this shape along their seam."""

    def __init__(self, V, F, N):
        self.V, self.F, self.N, self.closest = V, F, N, _OnMesh(V, F)

    def __call__(self, pts):
        """(point on the shape, unit normal) nearest to every given point."""
        hit, on = self.closest(pts)
        w = _bary(self.V, self.F, hit, on)
        C, N = self.V[self.F[hit]], self.N[self.F[hit]]
        lift = np.einsum("mk,mk,mkd->md", w, ((on[:, None] - C) * N).sum(2), N)
        n = np.einsum("mk,mkd->md", w, N)
        return on - 0.75 * lift, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _smooth_polyline(P: np.ndarray, spacing: float, rounds: int, on_mesh: _OnMesh) -> np.ndarray:
    """Even out a polyline with fixed ends, resampled at about `spacing` and kept on the mesh all along."""
    def resample(P, n):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        keep = np.r_[True, np.diff(s) > 1e-9]
        return np.stack([np.interp(np.linspace(0, s[-1], n), s[keep], P[keep, k]) for k in range(3)], 1)
    ln = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    n = max(4, int(np.ceil(ln / spacing)) + 1)
    P = resample(P, n)
    for k in range(rounds):
        P[1:-1] += 0.5 * (0.5 * (P[:-2] + P[2:]) - P[1:-1])
        if k % 6 == 5:
            P[1:-1] = on_mesh(P[1:-1])[1]
    P = resample(P, n)
    P[1:-1] = on_mesh(P[1:-1])[1]
    return P


# ------------------------------------------------------------------ 3. one surface per region
def _seam_line(P, spacing, rounds, on_mesh, slack: float = 0.01):
    """The smoothest version of a seam, up to `rounds`, whose curve still lies on the metal between its points too.
    Too much smoothing pulls a seam straight across small grooves."""
    for r, gap in [(r, spacing) for r in (30, 12, 6, 3, 1) if r <= rounds] + [(1, spacing / 2), (0, spacing / 2)]:
        L = _smooth_polyline(P, gap, r, on_mesh)
        if len(L) < 4:
            return L
        x = np.r_[0.0, np.cumsum(np.maximum(np.linalg.norm(np.diff(L, axis=0), axis=1), 1e-4))]
        M = make_interp_spline(x, L, k=3)(_between(x, 4))
        if np.linalg.norm(on_mesh(M)[1] - M, axis=1).max() < slack:
            break
    return L


def _corners(curves, reach: float = 0.1):
    """Sharpest angle between two seams at every corner, in degrees: {node: (angle, [(curve, starts here), ...])}."""
    ends: dict = {}
    for i, c in enumerate(curves):
        for n, first in zip(c["nodes"], (True, False)):
            if n is not None:
                ends.setdefault(n, []).append((i, first))
    out = {}
    for n, at in ends.items():
        d = []
        for i, first in at:
            L = curves[i]["line"] if first else curves[i]["line"][::-1]
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            v = np.array([np.interp(min(reach, 0.5 * s[-1]), s, L[:, k]) for k in range(3)]) - L[0]
            d.append(v / max(np.linalg.norm(v), 1e-12))
        a = [np.degrees(np.arccos(np.clip(d[p] @ d[q], -1, 1))) for p in range(len(d)) for q in range(p)]
        out[n] = (float(min(a, default=180.0)), at)
    return out


def open_corners(curves, nodes, spacing: float, on_mesh, sharp: float = 30.0, rounds: int = 120) -> int:
    """Where two seams leave a corner almost side by side, let the corner slide until they part properly. The sliver
    between such seams makes CAD programs fail to fill the whole surface. A corner only slides a little: seams that stay side by
    side for a long way are reported (corner_min_deg), not bent. Returns the number of corners moved."""
    for c in curves:
        P = np.vstack([nodes[c["nodes"][0]]["pos"], c["pts"].reshape(-1, 3), nodes[c["nodes"][1]]["pos"]])
        c["line"] = _smooth_polyline(P, spacing, 6, on_mesh)
    moved = 0
    for n, (angle, at) in _corners(curves).items():
        if angle >= sharp or len(at) != 3 or len({i for i, _ in at}) != 3:
            continue
        L = [(curves[i]["line"] if first else curves[i]["line"][::-1]).copy() for i, first in at]
        for k in range(rounds):
            mid = np.mean([l[1] for l in L], axis=0)
            for l in L:
                l[1:-1] += 0.25 * (l[:-2] + l[2:] - 2 * l[1:-1])
                l[0] += 0.5 * (mid - l[0])
            if k % 6 == 5 or k == rounds - 1:
                for l in L:
                    l[:-1] = on_mesh(l[:-1])[1]
            if k % 40 == 39:
                now = [{"nodes": (n, None), "line": l} for l in L]
                if _corners(now)[n][0] >= sharp:
                    break
        nodes[n]["pos"] = L[0][0].copy()
        for (i, first), l in zip(at, L):
            curves[i]["line"] = l if first else l[::-1]
            curves[i]["pts"] = curves[i]["line"][1:-1].copy()
        moved += 1
    return moved


def _between(x, m: int):
    """Every step of x cut into m equal parts."""
    return np.r_[(x[:-1, None] + np.diff(x)[:, None] * np.arange(m) / m).ravel(), x[-1]]


def _basis(x, t, der=0):
    """(column indices [m, 4], values [m, 4]) of the cubic basis or its derivative on the clamped knots t."""
    n = len(t) - 4
    x = np.clip(x, t[3], t[n])
    seg = np.clip(np.searchsorted(t, x, side="right") - 1, 3, n - 1)

    def cox(k):
        N = [np.ones(len(x))]
        for d in range(1, k + 1):
            out = [np.zeros(len(x)) for _ in range(d + 1)]
            for r in range(d):
                lo, hi = t[seg + 1 - d + r], t[seg + 1 + r]
                w = N[r] / np.where(hi > lo, hi - lo, 1.0)
                out[r] += w * (hi - x)
                out[r + 1] += w * (x - lo)
            N = out
        return np.stack(N, 1)

    idx = seg[:, None] + np.arange(-3, 1)
    if not der:
        return idx, cox(3)
    Q = cox(2)                                                      # derivative = differences of quadratic basis
    lo = np.stack([t[seg - 2 + r] for r in range(3)], 1)
    hi = np.stack([t[seg + 1 + r] for r in range(3)], 1)
    g = 3.0 * Q / (hi - lo)
    out = np.zeros((len(x), 4))
    out[:, :3] -= g
    out[:, 1:] += g
    return idx, out


def _grid_solver(H, nu, nv):
    """Solver for the symmetric fit equations of an nu x nv control grid, as a band matrix (much faster than a general
    one). Called with a right-hand side as often as needed."""
    order = np.arange(nu * nv).reshape(nu, nv)
    order = order.ravel() if nv <= nu else order.T.ravel()          # short side innermost keeps the band narrow
    pos = np.empty(len(order), int)
    pos[order] = np.arange(len(order))
    H = H.tocoo()
    r, c = pos[H.row], pos[H.col]
    up = r <= c
    r, c, v = r[up], c[up], H.data[up]
    band = int((c - r).max())
    ab = np.zeros((band + 1, len(order)))
    np.add.at(ab, (band + r - c, c), v)
    half = cholesky_banded(ab, overwrite_ab=True, check_finite=False)
    return lambda rhs: cho_solve_banded((half, False), rhs[order], check_finite=False)[pos]


def _curved(P, N, u):
    """(points, directions) at the weights u [s, k] of every edge (k = 2) or triangle (k = 3) with corners P [m, k, 3] and
    directions N there, bulged so that it leaves each corner along the surface (PN triangles). In one list, [m * s, 3]."""
    m, k = P.shape[:2]
    p = np.einsum("sk,mkd->msd", u ** 3, P)
    q = np.einsum("sk,mkd->msd", u ** 2, N)
    mid = 0.0
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            d = P[:, j] - P[:, i]
            b = P[:, i] + (d - (d * N[:, i]).sum(1)[:, None] * N[:, i]) / 3.0
            p += 3.0 * (u[:, i] ** 2 * u[:, j])[None, :, None] * b[:, None]
            mid = mid + b
            if i < j:
                t = N[:, i] + N[:, j]
                t = t - 2.0 * ((t * d).sum(1) / np.maximum((d * d).sum(1), 1e-18))[:, None] * d
                q += (u[:, i] * u[:, j])[None, :, None] * t[:, None]
    if k == 3:
        c = mid / 6.0
        p += 6.0 * u.prod(1)[None, :, None] * (c + (c - P.mean(1)) / 2.0)[:, None]
    return p.reshape(-1, 3), (q / np.maximum(np.linalg.norm(q, axis=2, keepdims=True), 1e-12)).reshape(-1, 3)


class Chart:
    """One region: its flat (u, v) picture and the B-spline surface fitted over it."""

    seam_weight = 5.0
    reach = 0.07             # mm: a surface turned by an angle counts as much as one that is off by the angle times this

    def __init__(self, V, N, F, inside, around):
        """`inside`: the region's triangles; `around`: vertex -> triangle matrix, used to look a little past the border
        so that neighbouring surfaces are fitted to the same points there and meet smoothly."""
        self.V, self.N, self.F = V, N, F
        self.rings = [inside]
        for _ in range(3):
            touch = np.zeros(len(V))
            touch[F[self.rings[-1]]] = 1.0
            self.rings.append(np.where(around @ touch > 0)[0])
        self._views = {}
        self._loc = None

    def _view(self, ring, rounds):
        """Flat picture of the region grown by `ring` triangles, after `rounds` of length correction (None = unusable)."""
        key = (ring, rounds)
        if key not in self._views:
            if rounds:
                base = self._view(ring, 0)
                out = None
                if base is not None:
                    u = _even_out(base[2], base[1], base[3], rounds)
                    s = _stretch(u, base[1], base[3], border=False)
                    out = None if s is None else (base[0], base[1], u, base[3], s)
            else:
                ids, T = np.unique(self.F[self.rings[ring]], return_inverse=True)
                T = T.reshape(-1, 3)
                out = None
                if _planar_loops(T, len(ids)):
                    fr = _frames(self.V[ids], T)
                    u = _unroll(self.V[ids], T, fr)
                    s = _stretch(u, T, fr, border=False)
                    if s is not None:
                        out = (ids, T, u / np.median(s), fr, s / np.median(s))
            self._views[key] = out
        return self._views[key]

    def lay_out(self, k, lab, loops, curves, strict: bool = False) -> bool:
        """Choose a flat picture in which the seam curves bound one clean area: the widest overlap and true lengths if
        possible, the plain unrolling as the last resort. False when none works."""
        for key in ((3, 12), (3, 3), (2, 12), (1, 12), (3, 1), (3, 0), (2, 0), (1, 0), (0, 12), (0, 3), (0, 1), (0, 0)):
            view = self._view(*key)
            if view is None:
                continue
            self.ids, self.T, u, self._fr, s = view
            self.P, self._loc, self.view = self.V[self.ids], None, key
            self._place(u, s)
            if self.stretch > 4.0:                                  # squeezed areas would make a poor surface
                continue
            if self.set_trims(loops, curves, strict) and not _too_close(
                    np.vstack(list(self.line_uv.values())), np.vstack([curves[i]["line"] for i in self.line_uv])):
                self.inside = lab[self.ids] == k
                self.seam = np.vstack([curves[i]["line"] for i in self.line_uv])
                return True
        return False

    def _samples(self, step: float = 0.04):
        """Points of the smooth shape the mesh stands for, with their directions: the mesh points, and more along every
        edge and inside every triangle so that they lie about `step` apart. Plain areas have large triangles; without
        points in between, the control points there would have nothing to hold on to."""
        N, T = self.N[self.ids], self.T
        side = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1)
        e, back = np.unique(side, axis=0, return_inverse=True)
        cuts = np.clip(np.ceil(np.linalg.norm(self.P[e[:, 0]] - self.P[e[:, 1]], axis=1) / step).astype(int), 2, 12)
        many = cuts[back.reshape(-1, 3)].max(1)                     # parts per side of every triangle
        area = self._fr[1] / 2.0
        small = area / many ** 2
        w = [np.bincount(T.ravel(), np.repeat(small, 3), len(self.P)) / 3.0]
        beside = np.bincount(back.ravel(), np.repeat(area, 3), len(e))
        uv, P, n, ok = [self.uv], [self.P], [N], [self.inside]
        for m in np.unique(cuts):                                   # along the edges
            k = np.where(cuts == m)[0]
            x = np.arange(1, m) / m
            u = np.stack([1 - x, x], 1)
            p, q = _curved(self.P[e[k]], N[e[k]], u)
            uv.append(np.einsum("sk,mkd->msd", u, self.uv[e[k]]).reshape(-1, 2))
            P.append(p)
            n.append(q)
            w.append(np.repeat(beside[k] / m ** 2, m - 1))
            ok.append(np.repeat(self.inside[e[k]].all(1), m - 1))
        for m in np.unique(many[many > 2]):                         # inside the triangles
            k = np.where(many == m)[0]
            i, j = np.array([(i, j) for i in range(1, m) for j in range(1, m - i)]).T
            u = np.stack([m - i - j, i, j], 1) / m
            p, q = _curved(self.P[T[k]], N[T[k]], u)
            uv.append(np.einsum("sk,mkd->msd", u, self.uv[T[k]]).reshape(-1, 2))
            P.append(p)
            n.append(q)
            w.append(np.repeat(2.0 * small[k], len(u)))
            ok.append(np.repeat(self.inside[T[k]].all(1), len(u)))
        uv, P, n, w, ok = np.vstack(uv), np.vstack(P), np.vstack(n), np.concatenate(w), np.concatenate(ok)
        real = ok.copy()
        # In the flat picture the overlap can come to lie on, or right beside, a different part of the region. An outside
        # point counts only where its own stretch of seam is clearly the closest one in the plane as well.
        out = np.where(~ok)[0]
        if len(out):
            seam_uv = np.vstack(list(self.line_uv.values()))
            near, own = cKDTree(self.seam).query(P[out])
            d_own = np.linalg.norm(uv[out] - seam_uv[own], axis=1)
            d, i = cKDTree(seam_uv).query(uv[out], k=min(48, len(seam_uv)))
            foreign = np.linalg.norm(self.seam[i] - P[out][:, None], axis=2) > 3.0 * near[:, None] + 0.15
            d_other = np.where(foreign, d, np.inf).min(1)
            di, m = cKDTree(uv[ok]).query(uv[out])
            on_top = (di < 0.08) & (np.linalg.norm(P[ok][m] - P[out], axis=1) > 0.25)
            ok[out] = (d_own < 0.7 * d_other) & ~on_top
        w = w / w[ok].mean()
        if len(out):                                                # the overlap matters less the further out it is
            w[out] *= np.exp(-near / 0.08)
        # The seam itself always counts: without it a surface whose overlap was dropped runs unsupported up to its border.
        buv, bP, bN = self.border
        m = len(bP)
        return (np.vstack([uv[ok], buv]), np.vstack([P[ok], bP]), np.vstack([n[ok], bN]), np.r_[w[ok], np.full(m, self.seam_weight)],
                np.r_[real[ok], np.ones(m, bool)])

    def _place(self, u, s):
        d = np.stack([(u - u.mean()).real, (u - u.mean()).imag], 1)
        ax = np.linalg.eigh(d.T @ d)[1][:, 1]                       # long side along u
        u = u * np.conj(ax[0] + 1j * ax[1])
        self.uv = np.stack([u.real - u.real.min(), u.imag - u.imag.min()], 1)
        self.size = self.uv.max(0)
        self.scale = float(np.quantile(s, 0.01))
        self.stretch = float(np.quantile(s, 0.995) / np.quantile(s, 0.005))

    def fit(self, tol: float = 0.004, coarse: float = 0.5, fine: float = 0.03, smooth: float = 1e-3):
        """Least-squares surface through the region's mesh points. Starts with few control points and halves only the
        knot spans that still miss a point by more than `tol`, so plain areas stay light and easy to edit."""
        key = (self.view, self.seam.tobytes())
        if getattr(self, "_fitted", None) == key:                   # nothing changed since the last round
            return self
        self._fitted = key
        self.D_uv, self.D, self.D_n, self.weight, self.real = self._samples()
        full = self.weight
        cuts = [np.linspace(0, s, max(1, int(np.ceil(s / (coarse * self.scale)))) + 1) for s in self.size]
        for step in range(8):
            self._solve(cuts, smooth)
            if step >= 2:                                           # overlap points that still disagree hardly count, but
                # they are never dropped: with nothing outside to hold on to, a surface can fold right beside its corner
                self.weight = np.where(~self.real & (self.err > 0.02), np.minimum(self.weight, 0.02 * full), self.weight)
            bad = (self.err > tol) & (self.real | (self.weight > 0.5))
            if not bad.any():
                break
            grew = False
            for k in (0, 1):
                c = cuts[k]
                span = np.unique(np.clip(np.searchsorted(c, self.D_uv[bad, k], side="right") - 1, 0, len(c) - 2))
                span = span[np.diff(c)[span] > 1.5 * fine * self.scale]
                if len(span):
                    cuts[k] = np.sort(np.r_[c, (c[span] + c[span + 1]) / 2])
                    grew = True
            if not grew:
                break
        self._align(6)
        self.err = self.err[self.real]
        return self

    def sound(self) -> bool:
        """Does the surface follow the mesh everywhere in the region, facing the right way?"""
        k = self.inside
        away = np.linalg.norm(self.at(self.uv[k]) - self.P[k], axis=1) > 0.03
        turned = (self.normals(self.uv[k]) * self.N[self.ids[k]]).sum(1) < 0
        return int((away | turned).sum()) < 3

    def _solve(self, cuts, smooth):
        self._cuts, self._smooth = cuts, smooth
        uv, P, w = self.D_uv, self.D, self.weight
        self.t = [np.r_[np.zeros(3), c, np.full(3, c[-1])] for c in cuts]
        n = self.n = [len(t) - 4 for t in self.t]

        def roughness(t, k):                                       # second difference scaled to the local spacing
            g = np.array([(t[i + 1] + t[i + 2] + t[i + 3]) / 3 for i in range(k)])
            h = np.maximum(np.diff(g), 1e-9)
            m = 0.5 * (h[:-1] + h[1:])
            return diags([m / h[:-1], -m / h[:-1] - m / h[1:], m / h[1:]], [0, 1, 2], shape=(k - 2, k))
        def slope(k):
            return diags([-1.0, 1.0], [0, 1], shape=(k - 1, k))
        B = self._matrix(uv)
        BW = B.T @ diags(w)
        Du, Dv = kron(roughness(self.t[0], n[0]), identity(n[1])), kron(identity(n[0]), roughness(self.t[1], n[1]))
        Dm = kron(slope(n[0]), slope(n[1]))
        lam = smooth * max(1.0, len(uv) / (n[0] * n[1]))
        H = (BW @ B + lam * (Du.T @ Du + Dv.T @ Dv + 2 * Dm.T @ Dm) + 1e-11 * identity(n[0] * n[1])).tocsc()
        o = P.mean(0)
        self._eq = H, np.asarray(BW @ (P - o)), o
        self.cv = (_grid_solver(H, *n)(self._eq[1]) + o).reshape(n[0], n[1], 3)
        self.err = np.linalg.norm(self.at(uv) - P, axis=1)

    def _align(self, rounds: int):
        """Fit the surface to the directions known at its points as well. Control points lie closer together than the points
        in places; with positions alone the surface is free to wobble in between, by a fraction of a micrometre, which
        polished metal shows as streaks. Met in a few steps, starting from the surface as it is: each one takes out the part
        of the surface's slopes that leaves the known tangent plane."""
        uv, n = self.D_uv, self.n
        H, rhs, o = self._eq
        A = [self._matrix(uv, 1, 0), self._matrix(uv, 0, 1)]
        AW = [a.T @ diags(self.weight * self.reach ** 2) for a in A]
        solve = _grid_solver((H + AW[0] @ A[0] + AW[1] @ A[1]).tocsc(), *n)
        for _ in range(rounds):
            C = self.cv.reshape(-1, 3)
            goal = [d - (d * self.D_n).sum(1)[:, None] * self.D_n for d in (a @ C for a in A)]
            self.cv = (solve(rhs + AW[0] @ goal[0] + AW[1] @ goal[1]) + o).reshape(n[0], n[1], 3)
        self.err = np.linalg.norm(self.at(uv) - self.D, axis=1)
        self._eq = None                                             # large, and not needed again

    def _matrix(self, uv, du=0, dv=0):
        (i, a), (j, b) = _basis(uv[:, 0], self.t[0], du), _basis(uv[:, 1], self.t[1], dv)
        col = (i[:, :, None] * self.n[1] + j[:, None, :]).reshape(len(uv), -1)
        return csr_matrix(((a[:, :, None] * b[:, None, :]).ravel(), col.ravel(), np.arange(0, 16 * len(uv) + 1, 16)),
                          shape=(len(uv), self.n[0] * self.n[1]))

    def at(self, uv, du=0, dv=0):
        (i, a), (j, b) = _basis(uv[:, 0], self.t[0], du), _basis(uv[:, 1], self.t[1], dv)
        return np.einsum("ma,mb,mabd->md", a, b, self.cv[i[:, :, None], j[:, None, :]])

    def normals(self, uv):
        n = np.cross(self.at(uv, 1, 0), self.at(uv, 0, 1))
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)

    def locate(self, pts, far=False):
        """(u, v) of the points of this region closest to `pts` (far=True: and how far away those are)."""
        if self._loc is None:
            self._loc = _OnMesh(self.P, self.T)
        hit, on = self._loc(pts)
        w = _bary(self.P, self.T, hit, on)
        uv = np.einsum("mk,mkd->md", w, self.uv[self.T[hit]])
        return (uv, np.linalg.norm(on - pts, axis=1)) if far else uv

    def set_trims(self, loops, curves, strict: bool = False) -> bool:
        """Place the seam curves in the plane. False when they do not bound one clean area."""
        self.line_uv = {}
        for loop in loops:
            for i, _ in loop:
                P = curves[i]["dense"]
                uv, away = self.locate(P, far=True)
                jump = np.linalg.norm(np.diff(uv, axis=0), axis=1) / np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-3)
                # the seam leaves the part of the shape seen here
                if away[::DENSE].max() > 0.01 or strict and (away.max() > 0.006 or jump.max() > 4.0):
                    return False
                self.line_uv[i] = uv[::DENSE]
        z = {i: uv @ np.array([1, 1j]) for i, uv in self.line_uv.items()}
        area = [sum((1 - 2 * r) * float(_cross(z[i][:-1], z[i][1:]).sum()) for i, r in loop) for loop in loops]
        self.loops = [loops[j] for j in np.argsort(area)[::-1]]     # outer loop first
        return sum(a > 0 for a in area) == 1 and not _crosses(np.concatenate([x[:-1] for x in z.values()]),
                                                              np.concatenate([x[1:] for x in z.values()]))

    def pull(self, uv, Q, rounds=4):
        """Newton steps moving (u, v) to the surface point closest to Q."""
        for _ in range(rounds):
            r = Q - self.at(uv)
            Su, Sv = self.at(uv, 1, 0), self.at(uv, 0, 1)
            a, b, c = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
            x, y = (Su * r).sum(1), (Sv * r).sum(1)
            det = np.maximum(a * c - b * b, 1e-12)
            step = np.stack([c * x - b * y, a * y - b * x], 1) / det[:, None]
            uv = np.clip(uv + np.clip(step, -0.05, 0.05), 0, self.size)
        return uv


# ------------------------------------------------------------------ 4. trimmed, joined solid
def _loops_of(k, curves):
    """Trim loops of region k: lists of (curve index, reversed) chained node to node."""
    start = {}
    for i, c in enumerate(curves):
        if c["left"] == k:
            start[c["nodes"][0]] = (i, False)
        elif c["right"] == k:
            start[c["nodes"][1]] = (i, True)
    out = []
    while start:
        first, (i, rev) = start.popitem()
        loop, at = [(i, rev)], curves[i]["nodes"][0 if rev else 1]
        while at != first:
            i, rev = start.pop(at)
            loop.append((i, rev))
            at = curves[i]["nodes"][0 if rev else 1]
        out.append(loop)
    return out


DENSE = 4


def _thicken(c, shape):
    """Closely spaced points along a seam. Both its surfaces are fitted through them, so that they cannot drift apart
    between the points the seam curve itself is drawn through."""
    x = c["x"] = np.r_[0.0, np.cumsum(np.maximum(np.linalg.norm(np.diff(c["line"], axis=0), axis=1), 1e-4))]
    c["dense"], c["dir"] = shape(make_interp_spline(x, c["line"], k=3)(_between(x, DENSE)))
    c["dense"][::DENSE] = c["line"]


class _Planner:
    """Regions, seam curves and unrolled charts. Where the curves of a region would cross in the plane, they are first
    smoothed less (narrow necks); if that does not help the region is cut in two."""

    def __init__(self, V, F, limit, spacing, N=None):
        self.V, self.F, self.spacing = V, F, spacing
        self.X, self.adj = smooth_labels(V, F, segment(V, F, limit))
        self.N = _vertex_normals(V, F)
        if N is not None:                                           # the true directions, except where they cannot be right
            self.N = np.where(((N * self.N).sum(1) > 0.8)[:, None], N, self.N)
        self.shape = _Shape(V, F, self.N)
        self.on_mesh = self.shape.closest
        self.around = csr_matrix((np.ones(3 * len(F)), (np.repeat(np.arange(len(F)), 3), F.ravel())), shape=(len(F), len(V)))
        self.cache: dict = {}

    def split(self, regions):
        self.X = _halve(self.V, self.adj, self.X, self.lab, sorted(regions))

    def plan(self, ex):
        V, F, on_mesh, spacing, cache = self.V, self.F, self.on_mesh, self.spacing, self.cache
        for attempt in range(16):
            lab, self.X = _one_piece(self.X, self.adj)
            self.lab = lab
            K = int(lab.max()) + 1
            curves, nodes = seam_network(V, F, lab, self.X)
            opened = open_corners(curves, nodes, spacing, on_mesh)
            L = lab[F]
            loops = [_loops_of(k, curves) for k in range(K)]
            charts, todo = [None] * K, set(range(K))

            def one(k, strict):
                fs = np.where((L == k).any(1))[0]
                key = fs.tobytes()
                try:
                    if key not in cache:
                        cache[key] = Chart(V, self.N, F, fs, self.around)
                    return cache[key] if cache[key].lay_out(k, lab, loops[k], curves, strict) else None
                except (ValueError, RuntimeError):
                    return None

            for rounds, strict in ((30, True), (6, True), (1, True), (30, False), (6, False), (1, False)):
                for c in curves:
                    if c["left"] in todo or c["right"] in todo:
                        ends = [nodes[n]["pos"] for n in c["nodes"]]
                        c["line"] = _seam_line(np.vstack([ends[:1], c["pts"].reshape(-1, 3), ends[1:]]), spacing, rounds, on_mesh)
                        _thicken(c, self.shape)
                again = sorted(todo | {k for c in curves for a, b in ((c["left"], c["right"]), (c["right"], c["left"])) if a in todo for k in (b,)})
                for k, ch in zip(again, ex.map(lambda k: one(k, strict), again)):
                    charts[k] = ch
                todo = {k for k in range(K) if charts[k] is None}
                if not todo:
                    log.info("[surface-fit] %d regions, %d seam curves, after %d round(s) of splitting; %d sharp corner(s) opened, sharpest now %.0f deg",
                             K, len(curves), attempt, opened, min(a for a, _ in _corners(curves).values()))
                    for ch in charts:
                        P = np.vstack([curves[i]["dense"] for i in ch.line_uv])
                        ch.border = ch.locate(P), P, np.vstack([curves[i]["dir"] for i in ch.line_uv])
                    return curves, nodes, charts
            log.info("[surface-fit] round %d: %d of %d regions need splitting", attempt + 1, len(todo), K)
            self.split(todo)
        raise RuntimeError(f"{len(todo)} region(s) could not be unrolled")


class _Seams:
    """All seam points at once. A point shared by several curves (a corner) or surfaces has one id."""

    def __init__(self, curves, nodes, charts, shape):
        self.curves, self.nodes, self.charts, self.shape = curves, nodes, charts, shape
        self.node_id = {n: i for i, n in enumerate(nodes)}
        n = len(nodes)
        for c in curves:
            m = len(c["line"]) - 2
            if len(c.get("x", ())) != m + 2:
                c["x"] = np.arange(m + 2, dtype=float)
            c["pid"] = np.r_[self.node_id[c["nodes"][0]], np.arange(n, n + m), self.node_id[c["nodes"][1]]]
            n += m
        self.Q = np.zeros((n, 3))
        self.inner = np.zeros(n, bool)
        for c in curves:
            self.Q[c["pid"]] = c["line"]
            self.inner[c["pid"][1:-1]] = True
        for ch in charts:
            pid = np.concatenate([curves[i]["pid"] for i in ch.line_uv])
            ch.pid, first = np.unique(pid, return_index=True)
            ch.puv = np.vstack(list(ch.line_uv.values()))[first]

    def _mean(self, values):
        total, count = np.zeros_like(self.Q), np.zeros(len(self.Q))
        for ch, v in zip(self.charts, values):
            total[ch.pid] += v
            count[ch.pid] += 1
        return total / count[:, None]

    def meet(self, rounds: int = 3) -> float:
        """Move every seam point to the average of its surfaces' closest points (rounds=0: of its surfaces at the place
        the flat pictures give it, where trims can never cross; -1: leave it, only measure). Returns the largest gap left."""
        if rounds < 1:
            S = [ch.at(ch.puv) for ch in self.charts]
            self.Q = self._mean(S) if not rounds else self.Q
        for _ in range(rounds):
            for ch in self.charts:
                ch.puv = ch.pull(ch.puv, self.Q[ch.pid])
            S = [ch.at(ch.puv) for ch in self.charts]
            self.Q = self._mean(S)
        self.gap = np.zeros(len(self.Q))
        for ch, v in zip(self.charts, S):
            np.maximum.at(self.gap, ch.pid, 2.0 * np.linalg.norm(v - self.Q[ch.pid], axis=1))
        return float(self.gap.max())

    def true_gap(self, m: int = 6):
        """Per curve, per step between its points: the largest distance from the edge to the trims of its two surfaces.
        `gap` only looks at the points themselves, and an edge can be right there and still wander off in between."""
        self.store()
        out = []
        for i, c in enumerate(self.curves):
            u = _between(c["x"], m)
            P, g = make_interp_spline(c["x"], c["Q"], k=3)(u), 0.0
            for ch in (self.charts[c["left"]], self.charts[c["right"]]):
                uv = np.clip(make_interp_spline(c["x"], ch.line_uv[i], k=3)(u), 0, ch.size)
                g = np.maximum(g, np.linalg.norm(ch.at(uv) - P, axis=1))
            out.append(np.maximum(g[:-1].reshape(-1, m).max(1), g[m::m]))
        return out

    def refine(self, tol: float = 0.003, rounds: int = 5) -> "_Seams":
        """Add points to the seam curves where edge and surfaces are further apart than `tol`, each one placed on both
        surfaces, and nowhere else. Returns the seams with the added points."""
        now = self
        for _ in range(rounds):
            gaps = now.true_gap()
            if max(g.max() for g in gaps) <= tol:
                break
            for i, (c, g) in enumerate(zip(now.curves, gaps)):
                cut = g > tol
                if len(cut) > 1:                                    # a spline step also depends on its neighbours
                    cut = cut | np.r_[cut[1:], False] | np.r_[False, cut[:-1]]
                cut = np.where(cut & (np.linalg.norm(np.diff(c["Q"], axis=0), axis=1) > 0.004))[0]
                c["line"] = c["Q"]
                if not len(cut):
                    continue
                mid = (c["x"][cut] + c["x"][cut + 1]) / 2
                P = make_interp_spline(c["x"], c["Q"], k=3)(mid)
                P = now.shape(P)[0]
                pos = 0.0
                for ch in (now.charts[c["left"]], now.charts[c["right"]]):
                    new = ch.locate(P)
                    pos = pos + ch.at(new) / 2
                    ch.line_uv[i] = np.insert(ch.line_uv[i], cut + 1, new, axis=0)
                c["line"], c["x"] = np.insert(c["Q"], cut + 1, pos, axis=0), np.insert(c["x"], cut + 1, mid)
            now = _Seams(now.curves, now.nodes, now.charts, now.shape)
            now.meet(0)
        return now

    def crowded(self) -> set:
        """Curves with two points almost on top of each other: a small shift more and they would loop back."""
        out = set()
        for i, c in enumerate(self.curves):
            ln = np.linalg.norm(np.diff(self.Q[c["pid"]], axis=0), axis=1)
            if ln.min() < 0.15 * np.median(ln):
                out.add(i)
        return out

    def tangled(self) -> set:
        """Curves that loop back on themselves, or belong to a surface whose finished trim curves cross. Rhino's own
        validity check accepts such curves, but later edits (booleans, offsets) fail on them."""
        out = set()
        for i, c in enumerate(self.curves):
            d = np.diff(self.Q[c["pid"]], axis=0)
            ln = np.linalg.norm(d, axis=1)
            if ((d[1:] * d[:-1]).sum(1) < 0.2 * ln[1:] * ln[:-1]).any():
                out.add(i)
        return out.union(*(self._crossing(ch) for ch in self.charts))

    def _crossing(self, ch) -> set:
        """Curves that cross another one (or themselves) in the flat picture of this surface."""
        ends = []
        for i in ch.line_uv:
            uv = ch.puv[np.searchsorted(ch.pid, self.curves[i]["pid"])]
            x = self.curves[i]["x"]
            z = make_interp_spline(x, uv, k=3)(_between(x, 5)) @ np.array([1, 1j])
            ends.append((z[:-1], z[1:]))
        p, r = (np.concatenate(a) for a in zip(*ends))
        hit = _crosses(p, r, which=True)
        return set(np.concatenate([np.full(len(a), i) for i, (a, _) in zip(ch.line_uv, ends)])[hit].tolist())

    def untangle(self, rounds: int = 12) -> int:
        """Even out tangled curves until none is left. Returns how many could not be fixed."""
        best = before = None
        for k in range(rounds + 1):
            bad, close = self.tangled(), self.crowded()
            if best is None or (len(bad), len(close)) < best[0]:
                best = (len(bad), len(close)), self.Q.copy(), [ch.puv.copy() for ch in self.charts]
            if not bad and (not close or close == before) or k == rounds:       # fine, or as even as it gets
                break
            before = close
            for i in bad | close:
                c = self.curves[i]
                pid, x = c["pid"], c["x"]
                P = self.Q[pid]
                s = np.r_[0.0, np.cumsum(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-6))]
                def even(A):
                    if i in bad:                                    # smooth the line itself
                        for _ in range(2 + k):
                            A[1:-1] = 0.5 * A[1:-1] + 0.25 * (A[:-2] + A[2:])
                        return A
                    # only its points are badly spread: slide them along the line, which keeps its shape
                    return PchipInterpolator(s, A)(x / x[-1] * s[-1])
                self.Q[pid[1:-1]] = self.shape(even(P)[1:-1])[0]
                for side in ("left", "right"):                      # start the closest-point search from evened-out (u, v)
                    ch = self.charts[c[side]]
                    j = np.searchsorted(ch.pid, pid)
                    ch.puv[j[1:-1]] = even(ch.puv[j])[1:-1]
            self.meet()
        if (len(bad), len(close)) != best[0]:                       # a later round made it worse again
            self.Q = best[1]
            for ch, uv in zip(self.charts, best[2]):
                ch.puv = uv
            self.meet(-1)
        return best[0][0]

    def store(self):
        """Write the result back to the curves, corners and surfaces."""
        for c in self.curves:
            c["Q"], c["gap"] = self.Q[c["pid"]], float(self.gap[c["pid"]].max())
        for n, i in self.node_id.items():
            self.nodes[n]["pos"] = self.Q[i]
        for ch in self.charts:
            for i in ch.line_uv:
                ch.line_uv[i] = ch.puv[np.searchsorted(ch.pid, self.curves[i]["pid"])]


def _to_brep(curves, nodes, charts):
    """rhino3dm Brep from the stored seam curves, corners and surfaces."""
    ids = list(nodes)
    vid = {n: i for i, n in enumerate(ids)}
    gap = max(c["gap"] for c in curves)
    verts = [[nodes[n]["pos"].tolist(), [], 1.5 * gap] for n in ids]
    edges, c3 = [], []
    for i, c in enumerate(curves):
        x = c["x"]
        sp3 = c["spline"] = make_interp_spline(x, c["Q"], k=3)
        c3.append(brep3dm._curve_record(3, False, 4, sp3.c, sp3.t))
        vi = [vid[n] for n in c["nodes"]]
        edges.append({"c3i": i, "vi": vi, "ti": [], "tol": 1.5 * c["gap"] + 1e-6, "f": 0.0, "l": x[-1]})
        for v in vi:
            verts[v][1].append(i)
    c2, trims, loops, faces, surfs = [], [], [], [], []
    for fi, ch in enumerate(charts):
        surfs.append(brep3dm._surface_record(False, (4, 4), ch.n, ch.cv.reshape(-1, 3), ch.t[0], ch.t[1]))
        lis = []
        for li, loop in enumerate(ch.loops):
            tis = []
            for i, rev in loop:
                uv = ch.line_uv[i][::-1] if rev else ch.line_uv[i]
                x = curves[i]["x"]
                sp2 = make_interp_spline(x[-1] - x[::-1] if rev else x, uv, k=3)
                ti = len(trims)
                c2.append(brep3dm._curve_record(2, False, 4, np.clip(sp2.c, 0, ch.size), sp2.t))
                vi = edges[i]["vi"][::-1] if rev else edges[i]["vi"]
                tol = edges[i]["tol"]
                trims.append({"c2i": ti, "f": 0.0, "l": float(x[-1]), "ei": i, "vi": vi, "rev": rev, "type": 2,
                              "iso": 0, "li": len(loops), "tol": (tol, tol)})
                edges[i]["ti"].append(ti)
                tis.append(ti)
            lis.append(len(loops))
            loops.append({"ti": tis, "type": 1 if li == 0 else 2, "fi": fi})
        faces.append({"li": lis, "si": fi, "rev": False})
    return brep3dm._assemble(verts, edges, c2, c3, surfs, trims, loops, faces)


def fit_brep(V: np.ndarray, F: np.ndarray, limit: float = 3.0, tol: float = 0.004, spacing: float = 0.08, workers: int = 5, N=None):
    """(rhino3dm Brep, info) for a closed, outward-facing triangle mesh. N: true directions of the shape at its points,
    when known (otherwise estimated from the triangles)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    planner = _Planner(V, F, limit, spacing, N)
    best = None
    with ThreadPoolExecutor(workers) as ex:
        for again in range(3):
            for attempt in range(5):
                curves, nodes, charts = planner.plan(ex)
                list(ex.map(lambda c: c.fit(tol), charts))
                weak = [k for k, c in enumerate(charts) if len(c.P) > 400 and not c.sound()]
                if not weak or attempt == 4:
                    break
                log.info("[surface-fit] %d surface(s) do not follow the shape closely enough: splitting them", len(weak))
                planner.split(weak)
            seams = _Seams(curves, nodes, charts, planner.shape)
            seams.meet(0)
            seams = seams.refine(rounds=2)
            tangled = seams.untangle()
            for c, g in zip(curves, seams.true_gap()):              # what is written, and reported, is the gap all along
                c["gap"] = float(g.max())
            if best is None or tangled < best[0]:                   # the planner uses its surfaces again: keep them as they are now
                best = tangled, curves, nodes, [copy.copy(c) for c in charts]
                for c in best[3]:
                    c.line_uv = dict(c.line_uv)
            twisted = [k for k, c in enumerate(charts) if seams._crossing(c)]
            if not tangled or not twisted or again == 2:
                break
            # Borders that still cross mean that a surface is bad in one of its corners. Valid for Rhino, but other programs
            # cannot fill such a surface and cuts there can fail. Halves of it fit better.
            log.info("[surface-fit] borders of %d surface(s) cross each other: splitting them", len(twisted))
            planner.split(twisted)
    tangled, curves, nodes, charts = best
    log.info("[surface-fit] seams joined, largest gap %.4f mm, %d tangled", max(c["gap"] for c in curves), tangled)
    angles = []
    for i, c in enumerate(curves):
        a, b = (charts[k].normals(charts[k].line_uv[i]) for k in (c["left"], c["right"]))
        c["angle"] = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
        angles.append(c["angle"])

    brep = _to_brep(curves, nodes, charts)
    ang = np.concatenate(angles)
    # the finished surface sampled back: at the mesh points, and (independently of the fit) inside every triangle
    W, WN, err, off, turned = V.copy(), planner.N.copy(), [], [], 0
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k, ch in enumerate(charts):
        ids = ch.ids[ch.inside]
        W[ids], WN[ids] = ch.at(ch.uv[ch.inside]), ch.normals(ch.uv[ch.inside])
        err.append(np.linalg.norm(W[ids] - V[ids], axis=1))
        t = ch.inside[ch.T].all(1)
        mid = ch.uv[ch.T[t]].mean(1)
        off.append(ch.at(mid))
        turned += int(((ch.normals(mid) * np.cross(ch.P[ch.T[t, 1]] - ch.P[ch.T[t, 0]], ch.P[ch.T[t, 2]] - ch.P[ch.T[t, 0]])).sum(1) < 0).sum())
    off = np.vstack(off)
    n2m = np.linalg.norm(off - planner.on_mesh(off)[1], axis=1)
    lines = np.vstack([np.stack([c["Q"][:-1], c["Q"][1:]], 1) for c in curves])
    info = {"faces": len(charts), "edges": len(curves), "seam_mm": float(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1).sum()),
            "control_points": int(sum(c.n[0] * c.n[1] for c in charts)), "gap_max_mm": max(c["gap"] for c in curves), "angles": ang, "seam_lines": lines,
            "verts": W, "normals": WN, "m2n": np.concatenate(err), "n2m": n2m, "turned": turned, "tangled": tangled,
            "corner_min_deg": min(a for a, _ in _corners(curves).values())}
    return brep, info
