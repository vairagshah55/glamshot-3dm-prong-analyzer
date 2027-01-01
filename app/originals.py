"""Give finished metal its original surfaces back wherever nothing had to change.

Smoothing all metal in a voxel field and meshing it again leaves tiny waves everywhere, also on faces that were plain and
smooth in the CAD file and only had to stay as they were. The exact surfaces are still in the file, so after smoothing
every point that belongs to one of them is put back onto it, with that surface's own direction (normal). Points near an
edge, a cut or a stone keep the smoothed shape; in between the correction fades in, so no line shows.
"""
from __future__ import annotations

import numpy as np
import rhino3dm
import trimesh
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .logging_setup import get_logger

log = get_logger()

SAMPLE_MM = 0.12         # spacing of the look-up points on every original surface
FOUND_MM = 0.014         # a piece of the unsmoothed metal this close to an original surface is that surface (the mesh of a part may be 0.01 off)
CREASE_DEG = 3.0         # two original surfaces meeting at more than this form an edge, which stays softened
EDGE_MM = (0.10, 0.24)   # up to the first distance from an edge the softened shape stays, beyond the second it is all original
STONE_MM = (0.02, 0.12)  # closer to a stone than the first the metal is the stone's seat, a new shape; beyond the second it is original
MOVE_MM = 0.05           # a point further off than this was changed on purpose


def _basis(x, t, p):
    """(first control point [m], values [m, p+1], derivatives [m, p+1]) of the B-spline basis on the full knot vector t."""
    n = len(t) - p - 1
    seg = np.clip(np.searchsorted(t, x, side="right") - 1, p, n - 1)
    N, low = [np.ones(len(x))], None
    for d in range(1, p + 1):
        low = N
        out = [np.zeros(len(x)) for _ in range(d + 1)]
        for r in range(d):
            lo, hi = t[seg + 1 - d + r], t[seg + 1 + r]
            w = N[r] / np.where(hi > lo, hi - lo, 1.0) * (hi > lo)
            out[r] += w * (hi - x)
            out[r + 1] += w * (x - lo)
        N = out
    D = [np.zeros(len(x)) for _ in range(p + 1)]
    for r in range(p):
        lo, hi = t[seg + 1 - p + r], t[seg + 1 + r]
        g = p * low[r] / np.where(hi > lo, hi - lo, 1.0) * (hi > lo)
        D[r] -= g
        D[r + 1] += g
    return seg - p, np.stack(N, 1), np.stack(D, 1)


class Surface:
    """One original NURBS surface, evaluated for many points at once."""

    def __init__(self, ns: rhino3dm.NurbsSurface, scale: float = 1.0):
        self.p, self.q = ns.OrderU - 1, ns.OrderV - 1
        nu, nv = ns.Points.CountU, ns.Points.CountV
        cv = np.empty((nu, nv, 4))
        for i in range(nu):
            for j in range(nv):
                c = ns.Points[i, j]                            # rhino3dm gives weight-premultiplied coordinates
                cv[i, j] = c.X * scale, c.Y * scale, c.Z * scale, getattr(c, "W", 1.0) or 1.0
        ends = lambda k: np.array([k[0], *k, k[len(k) - 1]], float)
        self._set(cv, ends(list(ns.KnotsU)), ends(list(ns.KnotsV)))

    @classmethod
    def of(cls, cv, ku, kv, p, q):
        """From weighted control points [nu, nv, 4], full knot vectors and degrees."""
        s = cls.__new__(cls)
        s.p, s.q = p, q
        s._set(cv, np.asarray(ku, float), np.asarray(kv, float))
        return s

    def _set(self, cv, tu, tv):
        nu, nv = cv.shape[:2]
        self.cv, self.t = cv, (tu, tv)
        self.lo = np.array([self.t[0][self.p], self.t[1][self.q]])
        self.hi = np.array([self.t[0][nu], self.t[1][nv]])
        P = cv[..., :3] / cv[..., 3:]
        near = 1e-6 + 1e-6 * float(np.ptp(P.reshape(-1, 3), axis=0).max())
        self.closed = np.array([np.abs(P[0] - P[-1]).max() < near, np.abs(P[:, 0] - P[:, -1]).max() < near])

    def at(self, uv):
        """(points, derivative along u, derivative along v)."""
        i, a, da = _basis(uv[:, 0], self.t[0], self.p)
        j, b, db = _basis(uv[:, 1], self.t[1], self.q)
        C = self.cv[(i[:, None] + np.arange(self.p + 1))[:, :, None], (j[:, None] + np.arange(self.q + 1))[:, None, :]]
        S, Su, Sv = (np.einsum("ma,mb,mabd->md", x, y, C) for x, y in ((a, b), (da, b), (a, db)))
        w = S[:, 3:]
        P = S[:, :3] / w
        return P, (Su[:, :3] - P * Su[:, 3:]) / w, (Sv[:, :3] - P * Sv[:, 3:]) / w

    def normals(self, uv):
        _, a, b = self.at(uv)
        n = np.cross(a, b)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return np.where(ln > 1e-12, n / np.maximum(ln, 1e-300), 0.0)

    def samples(self, step: float):
        """(uv, points) in a grid about `step` apart over the whole surface."""
        g = []
        for k, (t, p) in enumerate(((self.t[0], self.p), (self.t[1], self.q))):
            cuts = np.unique(t[(t >= self.lo[k]) & (t <= self.hi[k])])
            P = self.cv[..., :3] / self.cv[..., 3:]
            P = P if k == 0 else P.transpose(1, 0, 2)
            long = float(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).max())
            m = int(np.clip(np.ceil(long / step / max(len(cuts) - 1, 1)), 1 if p == 1 else 2, 400))
            g.append(np.r_[(cuts[:-1, None] + np.diff(cuts)[:, None] * (np.arange(m) / m)).ravel(), cuts[-1]])
        uv = np.stack(np.meshgrid(*g, indexing="ij"), 2).reshape(-1, 2)
        return uv, self.at(uv)[0]

    def foot(self, Q, uv, rounds: int = 8):
        """(uv, points, unit normals) of the surface points closest to Q, starting from uv."""
        uv = uv.copy()
        size = self.hi - self.lo
        near = 1e-6 * size                                      # the step after this one would be far smaller still
        live = np.arange(len(uv))                              # points still on their way
        for _ in range(rounds):
            old = uv[live]
            P, a, b = self.at(old)
            r = Q[live] - P
            aa, ab, bb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
            x, y = (a * r).sum(1), (b * r).sum(1)
            det = aa * bb - ab * ab
            ok = det > 1e-14 * np.maximum(aa * bb, 1e-300)
            det = np.where(ok, det, 1.0)
            step = np.where(ok[:, None], np.stack([bb * x - ab * y, aa * y - ab * x], 1) / det[:, None], 0.0)
            new = old + np.clip(step, -0.1 * size, 0.1 * size)
            for d in (0, 1):
                if self.closed[d]:
                    new[:, d] = self.lo[d] + np.mod(new[:, d] - self.lo[d], size[d])
            new = np.clip(new, self.lo, self.hi)
            uv[live] = new
            live = live[(np.abs(new - old) > near).any(1)]
            if not len(live):
                break
        P, a, b = self.at(uv)
        n = np.cross(a, b)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return uv, P, np.where(ln > 1e-12, n / np.maximum(ln, 1e-300), 0.0)


class Originals:
    """All original surfaces of the metal, with a quick look-up of the one a point lies on."""

    def __init__(self, items):
        """items: [(rhino3dm Brep or Extrusion, mesh of the part in mm, scale to mm)]. Parts without surfaces are skipped."""
        self.surfaces, P, N, uv, own = [], [], [], [], []
        for geom, mesh, scale in items:
            if isinstance(geom, rhino3dm.Extrusion):
                geom = geom.ToBrep(True)
            if not isinstance(geom, rhino3dm.Brep) or mesh is None or not len(mesh.faces):
                continue
            got = []
            for i in range(len(geom.Faces)):
                try:
                    s = Surface(geom.Faces[i].UnderlyingSurface().ToNurbsSurface(), scale)
                    a, b = s.samples(SAMPLE_MM)
                except Exception as e:
                    log.warning("[originals] a surface could not be read: %s", e)
                    continue
                k = ((b > mesh.bounds[0] - 0.05) & (b < mesh.bounds[1] + 0.05)).all(1)
                if k.any():
                    got.append((s, a[k], b[k]))
            if not got:
                continue
            on = np.abs(_distance(mesh, np.vstack([b for _, _, b in got]))) < 0.02
            at = 0
            for s, a, b in got:                               # only the part of each surface that the metal really uses
                k = on[at:at + len(b)]
                at += len(b)
                if k.any():
                    own.append(np.full(int(k.sum()), len(self.surfaces)))
                    self.surfaces.append(s)
                    P.append(b[k])
                    uv.append(a[k])
                    N.append(s.normals(a[k]))
        self.ok = bool(self.surfaces)
        if self.ok:
            self.P, self.N, self.uv, self.own = np.vstack(P), np.vstack(N), np.vstack(uv), np.concatenate(own)
            self.tree = cKDTree(self.P)
            at = np.searchsorted(self.own, np.arange(len(self.surfaces) + 1))
            self.rows = list(zip(at[:-1], at[1:]))
            self.trees = {}

    def _foot(self, which, Q, uv=None, rounds: int = 8):
        P, N = np.zeros_like(Q), np.zeros_like(Q)
        order = np.argsort(which, kind="stable")
        ids, first = np.unique(which[order], return_index=True)
        for k, a, b in zip(ids, first, np.r_[first[1:], len(order)]):
            if k < 0:
                continue
            if uv is None and k not in self.trees:
                self.trees[k] = cKDTree(self.P[slice(*self.rows[k])])
            for i in range(a, b, 4000):                        # small enough to stay in the processor's cache
                m = order[i:min(i + 4000, b)]
                start = self.uv[self.rows[k][0] + self.trees[k].query(Q[m])[1]] if uv is None else uv[m]
                _, P[m], N[m] = self.surfaces[k].foot(Q[m], start, rounds)
        return P, N, np.where(which >= 0, np.linalg.norm(P - Q, axis=1), np.inf)

    def foot(self, which, Q):
        """(points, normals, how far) on surface which[i] closest to Q[i]; which < 0: infinitely far."""
        return self._foot(which, Q)

    def find(self, Q, N, near: float = FOUND_MM, agree: float = 0.94, k: int = 12):
        """Which original surface every point of Q with normal N lies on, or -1."""
        out, left = np.full(len(Q), -1), np.arange(len(Q))
        d, j = self.tree.query(Q, k=min(k, len(self.P)), distance_upper_bound=2.0 * SAMPLE_MM, workers=-1)
        d, j = d.reshape(len(Q), -1), j.reshape(len(Q), -1)
        some = np.isfinite(d)
        j = np.where(some, j, 0)
        # how far the point is off the flat plane through each look-up point: tells good candidates from bad ones quickly
        off = np.abs(np.einsum("mkd,mkd->mk", Q[:, None] - self.P[j], self.N[j]))
        bad = ~some | (np.abs(np.einsum("mkd,md->mk", self.N[j], N)) < agree - 0.15) | (off > near + 0.02)
        cost = np.where(bad, np.inf, off + 0.05 * np.where(some, d, 0.0))
        own = self.own[j]
        for _ in range(4):
            b = cost[left].argmin(1)
            ok = np.isfinite(cost[left, b])
            left, b = left[ok], b[ok]
            if not len(left):
                break
            c = own[left, b]
            _, n, far = self._foot(c, Q[left], self.uv[j[left, b]], rounds=4)
            good = (far < near) & (np.abs((n * N[left]).sum(1)) > agree)
            out[left[good]] = c[good]
            left, c = left[~good], c[~good]
            cost[left] = np.where(own[left] == c[:, None], np.inf, cost[left])
        return out


def _distance(mesh, pts):
    from . import seats
    return seats._distance(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64), pts)


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _edge_points(P, step=0.03):
    """Points every `step` along the segments P [m, 2, 3]."""
    n = np.maximum(np.ceil(np.linalg.norm(P[:, 1] - P[:, 0], axis=1) / step).astype(int), 1) + 1
    i = np.repeat(np.arange(len(P)), n)
    k = np.arange(len(i)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    f = (k / (n[i] - 1))[:, None]
    return P[i, 0] * (1 - f) + P[i, 1] * f


def _surface_points(mesh, step=0.05):
    """(points, triangle of each) spread over a mesh about `step` apart, at least one in every triangle."""
    n = np.clip(np.ceil(np.sqrt(mesh.area_faces) / step).astype(int), 1, 60) ** 2
    f = np.repeat(np.arange(len(mesh.faces)), n)
    r = np.random.default_rng(7).random((len(f), 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    r[np.r_[0, np.cumsum(n)[:-1]]] = 1 / 3
    t = np.asarray(mesh.triangles, float)
    return t[f, 0] + r[:, :1] * (t[f, 1] - t[f, 0]) + r[:, 1:] * (t[f, 2] - t[f, 0]), f


def _spread(F, X, V, h, fixed):
    """Values h at the `fixed` points carried on smoothly (no kinks) over all other points of the mesh."""
    n = len(V)
    free = np.where(~fixed)[0]
    if not len(free) or not fixed.any():
        return h
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    w = 1.0 / np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 0.005)
    # across a sharp turn the correction of one side means nothing for the other: loosen the link
    w *= np.clip((X[e[:, 0]] * X[e[:, 1]]).sum(1), 0.05, 1.0)
    A = csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    d = np.asarray(A.sum(1)).ravel()
    L = identity(n) - diags(1.0 / np.maximum(d, 1e-12)) @ A
    M = (L.T @ L + 1e-7 * identity(n)).tocsr()[free]
    out = h.copy()
    out[free] = splu(M[:, free].tocsc()).solve(-(M[:, np.where(fixed)[0]] @ h[fixed]))
    return np.clip(out, h[fixed].min(), h[fixed].max())


def restore(out: trimesh.Trimesh, raw: trimesh.Trimesh, originals: Originals, gem_meshes=None, normals=None, reshaped=None):
    """Put the points of the smoothed metal `out` that lie on an original surface back onto it.
    raw: the same metal before smoothing (cuts and new prong tips included), which tells what is original and where edges are.
    Softened edges and new shapes keep their form and only move along with their surroundings (a few thousandths of a mm).
    normals: true directions of the points of `out`, when known.
    reshaped: (points, normals) -> (points, normals), where an original surface was given a new shape on purpose before the
    smoothing (app/part_ends.py): those points go onto the new shape instead.
    Returns (mesh, unit normals of its points, which points are original again, info)."""
    V, F = np.asarray(out.vertices, float), np.asarray(out.faces)
    N = np.asarray(out.vertex_normals if normals is None else normals, float)
    # 1. which original surface every triangle of the unsmoothed metal belongs to
    tri = np.asarray(raw.triangles, float)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    n = n / np.maximum(a2, 1e-300)[:, None]
    which = originals.find(tri.mean(1), n)
    # 2. its edges: where two surfaces meet at an angle, or original metal ends at a cut or a new prong tip
    adj, ends = raw.face_adjacency, np.asarray(raw.vertices)[raw.face_adjacency_edges]
    a, b = which[adj[:, 0]], which[adj[:, 1]]
    wide = np.minimum(a2[adj[:, 0]], a2[adj[:, 1]]) > 1e-3 * np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)      # slivers have no direction
    edge = ((a < 0) != (b < 0)) & wide
    two = np.where((a >= 0) & (b >= 0) & (a != b))[0]
    mid = ends[two].mean(1)
    na, nb = originals.foot(a[two], mid)[1], originals.foot(b[two], mid)[1]
    turn = np.degrees(np.arccos(np.clip(np.abs((na * nb).sum(1)), 0, 1)))
    edge[two] = (turn > CREASE_DEG) | wide[two] & (raw.face_adjacency_angles[two] > np.radians(60))
    edge |= (a >= 0) & (a == b) & wide & (raw.face_adjacency_angles > np.radians(35))
    pts = _edge_points(ends[edge]) if edge.any() else np.full((1, 3), 1e9)
    # 3. points clear of edges and stones go back to their surface, the rest moves along
    cloud = _surface_points(raw)
    mine = which[cloud[1][cKDTree(cloud[0]).query(V, workers=-1)[1]]]
    P, exact, far = originals.foot(mine, V)
    if reshaped is not None:
        P, exact = reshaped(P, exact)
        far = np.where(mine >= 0, np.linalg.norm(P - V, axis=1), np.inf)
    exact = exact * np.sign((exact * N).sum(1))[:, None]
    h = ((P - V) * N).sum(1)
    # share of the way every point goes: 0 = softened shape, 1 = all the way home
    clear = _smoothstep((cKDTree(pts).query(V, workers=-1)[0] - EDGE_MM[0]) / (EDGE_MM[1] - EDGE_MM[0]))
    seat = np.zeros(len(V), bool)
    for g in gem_meshes or []:
        if g is None or not len(g.faces):
            continue
        near = np.where(((V > g.bounds[0] - STONE_MM[1]) & (V < g.bounds[1] + STONE_MM[1])).all(1))[0]
        if len(near):
            d = np.abs(_distance(g, V[near]))
            clear[near] *= _smoothstep((d - STONE_MM[0]) / (STONE_MM[1] - STONE_MM[0]))
            seat[near[d < STONE_MM[0]]] = True
    w = np.where((mine >= 0) & (far < MOVE_MM) & ((exact * N).sum(1) > 0.97), clear, 0.0)
    home = w > 0.999
    if not home.any():
        return out, N, home, {"original_share": 0.0, "moved_max_mm": 0.0}
    h = _spread(F, N, V, np.where(home, h, 0.0), home | seat)
    soft = V + h[:, None] * N
    w = w[:, None]
    new = trimesh.Trimesh(np.where(w > 0, soft + w * (P - soft), soft), F, process=False)
    nn = (1 - w) * (np.asarray(new.vertex_normals) if normals is None else N) + w * exact
    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    share = float(new.area_faces[home[F].all(1)].sum() / new.area)
    return new, nn, home, {"original_share": round(share, 3), "moved_max_mm": round(float(np.abs(h).max()), 4)}
