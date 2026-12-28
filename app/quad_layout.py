"""Coarse patch layout for quad meshes: the fewest practical NURBS faces for a given quad mesh.

The old packer kept every quad touching an extraordinary vertex (valence != 4) as its own 1x1 face and filled the
rest greedily, which covered the ring in thousands of small rectangles. Here seams run only where topology needs
them: from each extraordinary vertex along its edges, straight on, until they meet another seam (a "motorcycle
graph"). Every region left over is a plain M x N grid of quads, so extraordinary vertices sit at patch CORNERS and
the region becomes one multi-span bicubic B-spline surface.

The surface itself does not change: a patch net is read off the existing per-quad Bezier patches by blossoming and
each interior knot gets just enough multiplicity to reproduce them (C2 -> 1, C1 -> 2, C0 -> 3).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class QuadMesh:
    """Half-edge arrays of a closed 2-manifold quad mesh. Half-edge h = 4 * face + k runs a[h] -> b[h]."""

    def __init__(self, nv: int, qf: np.ndarray):
        self.nv, self.F = int(nv), np.asarray(qf, np.int64)
        self.a = self.F.ravel()
        self.b = np.roll(self.F, -1, axis=1).ravel()
        key = self.a * self.nv + self.b
        order = np.argsort(key)
        srt = key[order]
        if len(srt) > 1 and (srt[1:] == srt[:-1]).any():
            raise ValueError("Non-manifold duplicate half-edge")
        rkey = self.b * self.nv + self.a
        pos = np.clip(np.searchsorted(srt, rkey), 0, len(srt) - 1)
        if (srt[pos] != rkey).any():
            raise ValueError("Open boundary or non-manifold half-edge")
        self.twin = order[pos]
        self.edge = np.minimum(np.arange(len(self.a)), self.twin)  # one id shared by both half-edges
        self.val = np.bincount(self.a, minlength=self.nv)


def _turn(h, k):
    """Half-edge k steps further round the same quad."""
    return (h // 4) * 4 + (h + k) % 4


def _trace(q: QuadMesh, heads: list[int], seam: np.ndarray, visited: np.ndarray) -> None:
    """Advance all seam heads one quad edge at a time; each stops at the first vertex another seam already uses."""
    twin, b = q.twin, q.b
    while heads:
        nxt = []
        for h in heads:
            v = int(b[h])
            if visited[v]:
                continue
            visited[v] = True
            g = int(_turn(int(twin[_turn(h, 1)]), 1))  # straight across a valence-4 vertex
            seam[q.edge[g]] = True
            nxt.append(g)
        heads = nxt


def _cut(q: QuadMesh, h: int, seam: np.ndarray, visited: np.ndarray) -> None:
    """Add a seam through half-edge h and run it straight on in both directions."""
    seam[q.edge[h]] = True
    _trace(q, [int(h), int(q.twin[h])], seam, visited)


def _unfold(q: QuadMesh, faces: np.ndarray, seam: np.ndarray):
    """Lay one region out on an integer grid. Returns (grid of south half-edges [M, N], None), or (None, h) where
    h is an edge to cut because the region wraps around onto itself."""
    twin, edge = q.twin, q.edge
    f0 = int(faces[0])
    at = {f0: (0, 0, 4 * f0)}
    stack = [f0]
    while stack:
        f = stack.pop()
        i, j, s = at[f]
        for k, di, dj, back in ((0, 0, -1, 2), (1, 1, 0, 1), (2, 0, 1, 0), (3, -1, 0, 3)):
            h = int(_turn(s, k))
            if seam[edge[h]]:
                continue
            t = int(twin[h])
            g = t // 4
            here = (i + di, j + dj, int(_turn(t, back)))
            known = at.get(g)
            if known is None:
                at[g] = here
                stack.append(g)
            elif known != here:
                return None, h
    ij = np.array([(i, j) for i, j, _ in at.values()])
    lo = ij.min(0)
    M, N = (ij.max(0) - lo + 1).tolist()
    if M * N != len(at) or len(np.unique((ij[:, 0] - lo[0]) * N + ij[:, 1] - lo[1])) != len(at):
        raise ValueError("patch region is not a rectangle")
    grid = np.empty((M, N), np.int64)
    for i, j, s in at.values():
        grid[i - lo[0], j - lo[1]] = s
    return grid, None


def grid_sides(grid: np.ndarray) -> list[np.ndarray]:
    """Boundary half-edges S, E, N, W of a patch grid, in counter-clockwise order."""
    return [grid[:, 0], _turn(grid[-1, :], 1), _turn(grid[::-1, -1], 2), _turn(grid[0, ::-1], 3)]


def patch_layout(q: QuadMesh) -> list[np.ndarray]:
    """Split the quad mesh into rectangular patches; each is an [M, N] array of the quads' south half-edges."""
    ev = q.val != 4
    visited = ev.copy()
    seam = np.zeros(len(q.a), bool)
    heads = np.where(ev[q.a])[0]
    seam[q.edge[heads]] = True
    _trace(q, heads.tolist(), seam, visited)

    nf = len(q.F)
    done: list[np.ndarray] = []
    todo = np.arange(nf)
    h_all = np.arange(len(q.a))
    while len(todo):
        inside = np.zeros(nf, bool)
        inside[todo] = True
        hs = h_all[~seam[q.edge] & inside[h_all // 4]]
        _, lab = connected_components(coo_matrix((np.ones(len(hs), np.int8), (hs // 4, q.twin[hs] // 4)), shape=(nf, nf)),
                                      directed=False)
        order = todo[np.argsort(lab[todo], kind="stable")]
        groups = np.split(order, np.where(np.diff(lab[order]))[0] + 1)
        again = []
        for faces in groups:
            grid, bad = _unfold(q, faces, seam)
            if grid is not None:
                # A patch wrapped all the way round a tube meets itself along a seam: halve it so that every
                # Brep edge separates two different faces.
                sides = grid_sides(grid)
                e = q.edge[np.concatenate(sides)]
                if len(np.unique(e)) == len(e):
                    done.append(grid)
                    continue
                M, N = grid.shape
                we = np.isin(q.edge[sides[1]], q.edge[sides[3]]).any()
                if (we and M > 1) or N == 1:
                    if M == 1:
                        raise ValueError("a single quad touches itself; the quad mesh is too coarse here")
                    bad = int(_turn(grid[M // 2, 0], 3))
                else:
                    bad = int(grid[0, N // 2])
            before = int(seam.sum())
            _cut(q, bad, seam, visited)
            if int(seam.sum()) == before:
                raise ValueError("patch layout made no progress")
            again.append(faces)
        # A cut may run on into regions that were already accepted only where they share no interior edge with it,
        # because every accepted region is bounded by seams; so only the regions just cut need another look.
        todo = np.concatenate(again) if again else np.empty(0, np.int64)
    return done


# ------------------------------------------------------------------ Bezier grid -> one B-spline net
def _axis(mult: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(full knot vector, source segment per CV, 4 blossom weights per CV) for len(mult) + 1 unit cubic segments."""
    M = len(mult) + 1
    t = np.concatenate([np.zeros(4), np.repeat(np.arange(1.0, M), mult), np.full(4, float(M))])
    n = len(t) - 4
    a = np.arange(n)
    args = np.stack([t[a + 1], t[a + 2], t[a + 3]], 1)
    seg = np.clip(np.floor(args.mean(1)), np.floor(t[a]), t[a + 4] - 1).astype(int)
    x = args - seg[:, None]
    y = 1.0 - x
    w = np.stack([
        y.prod(1),
        x[:, 0] * y[:, 1] * y[:, 2] + y[:, 0] * x[:, 1] * y[:, 2] + y[:, 0] * y[:, 1] * x[:, 2],
        x[:, 0] * x[:, 1] * y[:, 2] + x[:, 0] * y[:, 1] * x[:, 2] + y[:, 0] * x[:, 1] * x[:, 2],
        x.prod(1),
    ], 1)
    return t, seg, w


def _joint_mult(B: np.ndarray, tol: float) -> np.ndarray:
    """Knot multiplicity needed between consecutive cubic segments B[seg, 4, ...]."""
    L, R = B[:-1], B[1:]
    ax = tuple(range(1, B.ndim - 1))
    c1 = np.abs((R[:, 1] - R[:, 0]) - (L[:, 3] - L[:, 2])).max(axis=ax)
    c2 = np.abs((R[:, 2] - 2 * R[:, 1] + R[:, 0]) - (L[:, 1] - 2 * L[:, 2] + L[:, 3])).max(axis=ax)
    return np.where(c1 > tol, 3, np.where(c2 > tol, 2, 1)).astype(int)


def curve_net(B: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """(CVs, full knots) of the cubic B-spline through consecutive Bezier segments B[M, 4, 3]."""
    t, s, w = _axis(_joint_mult(B, tol))
    return np.einsum("ai,aid->ad", w, B[s]), t


def surface_net(B: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(CVs [nu, nv, 3], full knots u, full knots v) of the bicubic B-spline made of Bezier patches B[M, N, 4, 4, 3]."""
    mu = _joint_mult(B.transpose(0, 2, 1, 3, 4), tol)
    mv = _joint_mult(B.transpose(1, 3, 0, 2, 4), tol)
    tu, su, wu = _axis(mu)
    tv, sv, wv = _axis(mv)
    half = np.einsum("ai,anijd->anjd", wu, B[su])
    return np.einsum("bj,abjd->abd", wv, half[:, sv]), tu, tv


def oriented_patches(patches: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Per-quad Bezier nets [M, N, 4, 4, 3] turned so that u runs along M and v along N for the whole grid."""
    f, k = grid // 4, grid % 4
    B = patches[f]
    out = np.empty_like(B)
    # South edge k of a quad starts at its corner k: rotate the net by k quarter turns.
    for r, turn in enumerate((
        lambda X: X,
        lambda X: X[:, ::-1].transpose(0, 2, 1, 3),
        lambda X: X[:, ::-1, ::-1],
        lambda X: X[:, :, ::-1].transpose(0, 2, 1, 3),
    )):
        m = k == r
        if m.any():
            out[m] = turn(B[m])
    return out


def seam_angles(q: QuadMesh, patches: np.ndarray, half_edges: np.ndarray, ts=(0.1, 0.3, 0.5, 0.7, 0.9)) -> np.ndarray:
    """Degrees between the two surface normals at points along each given quad edge (0 = visually seamless)."""
    def normals(h, rev):
        B = np.empty((len(h), 4, 4, 3))
        B[:] = oriented_patches(patches, np.asarray(h)[:, None])[:, 0]
        t = 1.0 - np.asarray(ts) if rev else np.asarray(ts)
        b = np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], 1)
        d = np.stack([-3 * (1 - t) ** 2, 3 * (1 - t) * (1 - 3 * t), 3 * t * (2 - 3 * t), 3 * t ** 2], 1)
        n = np.cross(np.einsum("ti,hid->htd", d, B[:, :, 0]), np.einsum("ti,hid->htd", b, B[:, :, 1] - B[:, :, 0]))
        return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-15)
    dot = (normals(half_edges, False) * normals(q.twin[half_edges], True)).sum(-1)
    return np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))


# ------------------------------------------------------------------ Catmull-Clark limit surface as Bezier patches
def bezier_patches(q: QuadMesh, V: np.ndarray, V_lim: np.ndarray, tangent_weights) -> np.ndarray:
    """Bicubic Bezier net [nf, 4, 4, 3] per quad: the exact uniform B-spline on regular quads, and C1 with every
    neighbour except across the edges that leave an extraordinary vertex (those only share a tangent plane there)."""
    h = np.arange(len(q.a))
    t = q.twin
    a, b = V[q.a], V[q.b]
    c, d = V[q.b[_turn(h, 1)]], V[q.b[_turn(h, 2)]]            # far side of the quad on the left (d next to a)
    e, f = V[q.b[_turn(t, 1)]], V[q.b[_turn(t, 2)]]            # far side of the quad on the right (e next to a)
    near = (8 * a + 4 * b + 2 * d + c + 2 * e + f) / 18.0      # control point next to a on edge a -> b
    verts, first = np.unique(q.a, return_index=True)
    for h0 in first[q.val[verts] != 4]:
        n = int(q.val[q.a[h0]])
        ring = [int(h0)]
        while len(ring) < n:
            ring.append(int(t[_turn(ring[-1], 3)]))            # next edge out of the same vertex, counter-clockwise
        ring = np.array(ring)
        P, D = V[q.b[ring]], V[q.b[_turn(ring, 1)]]            # D[j] is the diagonal between P[j] and P[j + 1]
        w_e, w_c = tangent_weights(n)
        for j in range(n):
            near[ring[j]] = V_lim[q.a[h0]] + w_e @ np.roll(P, -j, axis=0) + w_c @ np.roll(D, -j, axis=0)
    nf = len(q.F)
    B = np.empty((nf, 4, 4, 3))
    n4, back = near.reshape(nf, 4, 3), near[t].reshape(nf, 4, 3)   # back[k]: control point next to the END of edge k
    L, X = V_lim[q.F], V[q.F]
    B[:, 0, 0], B[:, 3, 0], B[:, 3, 3], B[:, 0, 3] = L[:, 0], L[:, 1], L[:, 2], L[:, 3]
    B[:, 1, 0], B[:, 2, 0] = n4[:, 0], back[:, 0]
    B[:, 3, 1], B[:, 3, 2] = n4[:, 1], back[:, 1]
    B[:, 2, 3], B[:, 1, 3] = n4[:, 2], back[:, 2]
    B[:, 0, 2], B[:, 0, 1] = n4[:, 3], back[:, 3]
    for k, ij in enumerate(((1, 1), (2, 1), (2, 2), (1, 2))):
        B[:, ij[0], ij[1]] = (4 * X[:, k] + 2 * X[:, (k + 1) % 4] + X[:, (k + 2) % 4] + 2 * X[:, (k + 3) % 4]) / 9.0
    return B


_CORNER = np.array([(1, 1), (2, 1), (2, 2), (1, 2)])


def fair_corner_twists(q: QuadMesh, B: np.ndarray, iters: int = 3) -> None:
    """Move the one free control point each quad has beside an extraordinary corner (along the surface normal only)
    so that normals agree as well as possible across the seams leaving that corner. Every other joint, including all
    C1/C2 joints inside a patch, is left exactly as it is."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import spsolve
    ev = q.val != 4
    corner = np.where(ev[q.a])[0]                    # half-edge leaving the corner = (quad, corner) id
    if not len(corner):
        return
    slot = np.full(len(q.a), -1)
    slot[corner] = np.arange(len(corner))
    # each seam edge once, seen from its left (L) and right (R) quad
    h = corner[(corner < q.twin[corner]) | ~ev[q.b[corner]]]
    r = q.twin[h]
    ts = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9])
    b = np.stack([(1 - ts) ** 3, 3 * ts * (1 - ts) ** 2, 3 * ts ** 2 * (1 - ts), ts ** 3], 1)
    d = np.stack([-3 * (1 - ts) ** 2, 3 * (1 - ts) * (1 - 3 * ts), 3 * ts * (2 - 3 * ts), 3 * ts ** 2], 1)
    f, k = corner // 4, corner % 4
    ci, cj = _CORNER[k].T
    start = B[f, ci, cj].copy()
    size = np.linalg.norm(B[f, 3 * (ci - 1), 3 * (cj - 1)] - start, axis=1)
    for _ in range(iters):
        L = oriented_patches(B, h[:, None])[:, 0]
        R = oriented_patches(B, r[:, None])[:, 0][:, ::-1]          # turned to run a -> b as well
        T = np.einsum("ti,hid->htd", d, L[:, :, 0])
        DL = np.einsum("ti,hid->htd", b, L[:, :, 1] - L[:, :, 0])
        DR = np.einsum("ti,hid->htd", b, R[:, :, 1] - R[:, :, 0])
        nL, nR = np.cross(T, DL), -np.cross(T, DR)
        lL, lR = np.linalg.norm(nL, axis=-1), np.linalg.norm(nR, axis=-1)
        T_len = np.maximum(np.linalg.norm(T, axis=-1), 1e-12)
        n = nL / np.maximum(lL, 1e-15)[..., None] + nR / np.maximum(lR, 1e-15)[..., None]
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        wL, wR = T_len / np.maximum(lL, 1e-9), T_len / np.maximum(lR, 1e-9)     # 1 / cross-seam slope length
        rhs = -((DL * n).sum(-1) * wL + (DR * n).sum(-1) * wR)
        # corner normal per unknown = the seam normal nearest that corner
        m = np.zeros((len(corner), 3))
        ends = [(slot[h], 0, 1, wL), (slot[_turn(r, 1)], 0, 1, wR), (slot[_turn(h, 1)], -1, 2, wL), (slot[r], -1, 2, wR)]
        for s, at, _, _ in ends:
            ok = s >= 0
            np.add.at(m, s[ok], n[ok, at])
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        rows, cols, vals = [], [], []
        nt = len(ts)
        for s, _, col, w in ends:
            ok = np.where(s >= 0)[0]
            rows.append((ok[:, None] * nt + np.arange(nt)).ravel())
            cols.append(np.repeat(s[ok], nt))
            vals.append((b[None, :, col] * w[ok] * np.einsum("hd,htd->ht", m[s[ok]], n[ok])).ravel())
        A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(h) * nt, len(corner)))
        reg = 0.05 / np.maximum(size, 1e-6) ** 2
        x = spsolve((A.T @ A + diags(reg)).tocsc(), A.T @ rhs.ravel())
        x = np.clip(x, -0.25 * size, 0.25 * size)
        B[f, ci, cj] += x[:, None] * m
    # Undo any corner whose quad folded over
    for face in np.unique(f):
        P = B[face]
        nn = np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1])
        if ((nn @ nn.mean((0, 1))) < 0).any():
            s = f == face
            B[face, ci[s], cj[s]] = start[s]
