"""Watertight plane trim (manifold3d) + dome and Taubin polish of the cut tip."""
from __future__ import annotations
import numpy as np
import trimesh
import manifold3d as m3d
import scipy.sparse as sp


class TrimError(Exception):
    pass


def _to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    return m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(mesh.vertices, np.float32),
                                 tri_verts=np.asarray(mesh.faces, np.uint32)))


def _from_manifold(m: m3d.Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3].astype(float),
                           np.asarray(mm.tri_verts), process=False)   # manifold output is already welded; merging again can pinch thin features


def cap_holes(m: trimesh.Trimesh):
    """Close every open boundary loop with a fan around its centroid. None if a boundary is not a simple loop."""
    f = np.asarray(m.faces)
    he = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(he, axis=1), axis=0, return_inverse=True, return_counts=True)
    nxt = {}
    for u, v in he[cnt[inv.reshape(-1)] == 1]:           # boundary half-edges, in face winding order
        if u in nxt:
            return None
        nxt[int(u)] = int(v)
    verts, faces, n, seen = [np.asarray(m.vertices)], [f], len(m.vertices), set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, c = [start], nxt[start]
        seen.add(start)
        while c != start:
            if c in seen or c not in nxt:
                return None
            loop.append(c)
            seen.add(c)
            c = nxt[c]
        L = np.array(loop)
        verts.append(np.asarray(m.vertices)[L].mean(0)[None])
        faces.append(np.c_[np.roll(L, -1), L, np.full(len(L), n)])     # reversed edge keeps the winding consistent
        n += 1
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)


def _prepare(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    if not m.is_watertight:                      # tessellated seams can stay open by a hair: weld a little wider
        w = mesh.copy()
        w.merge_vertices(digits_vertex=4)
        w.update_faces(w.nondegenerate_faces())
        w.remove_unreferenced_vertices()
        if w.is_watertight:
            m = w
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_watertight:                      # fill_holes only closes small simple holes
        capped = cap_holes(m)
        if capped is not None:
            m = capped
    if not m.is_watertight:
        raise TrimError("prong mesh is not watertight")
    # fix_normals is slow; only run it when the winding is actually inconsistent or inside-out
    if not m.is_winding_consistent:
        trimesh.repair.fix_normals(m)
    else:
        t = m.vertices[m.faces]
        if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
            m.invert()
    return m


def _rotation_z_to(normal: np.ndarray) -> np.ndarray:
    z = np.array([0, 0, 1.0])
    ax = np.cross(z, normal)
    s, c = np.linalg.norm(ax), float(z @ normal)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    k = ax / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _box_below(origin, normal, size=60.0) -> m3d.Manifold:
    """Large box whose top face lies on the plane and extends against +normal."""
    box = m3d.Manifold.cube([size, size, size], center=True).translate([0, 0, -size / 2])
    R = _rotation_z_to(normal)
    M = np.hstack([R, np.asarray(origin, float).reshape(3, 1)])
    return box.transform(M)


def _taubin(mesh: trimesh.Trimesh, weights: np.ndarray, iters=8, lam=0.5, mu=-0.53) -> None:
    """Volume-preserving smoothing, weighted per vertex (0 = locked)."""
    n = len(mesh.vertices)
    e = mesh.edges_unique
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    P = sp.diags(1.0 / deg) @ A
    v = mesh.vertices.copy()
    for _ in range(iters):
        for f in (lam, mu):
            v += f * weights[:, None] * (P @ v - v)
    mesh.vertices = v


def refine_local(v: np.ndarray, f: np.ndarray, max_edge: float, zone, iters: int = 5):
    """Conformal local refinement: split every edge longer than `max_edge` whose two endpoints are inside
    `zone` (bool per vertex, or a function (points, edges, lengths) -> which edges to split). Neighbouring faces are re-triangulated so the mesh stays watertight, and
    nothing outside the zone is touched."""
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    for _ in range(iters):
        fe = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)          # (nf, 3 edges, 2)
        key = np.sort(fe, axis=2)
        flat = key.reshape(-1, 2)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        inv = inv.reshape(-1, 3)
        length = np.linalg.norm(v[uniq[:, 0]] - v[uniq[:, 1]], axis=1)
        split = (length > max_edge) & (zone(v, uniq, length) if callable(zone) else zone[uniq[:, 0]] & zone[uniq[:, 1]])
        if not split.any():
            break
        mid_id = np.full(len(uniq), -1, np.int64)
        mid_id[split] = len(v) + np.arange(split.sum())
        v = np.vstack([v, 0.5 * (v[uniq[split, 0]] + v[uniq[split, 1]])])
        zone = zone if callable(zone) else np.concatenate([zone, np.ones(int(split.sum()), bool)])
        s = split[inv]                                                           # (nf, 3) which edges split
        m = mid_id[inv]                                                          # midpoint vertex per edge
        n_split = s.sum(1)
        out = [f[n_split == 0]]
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        m0, m1, m2 = m[:, 0], m[:, 1], m[:, 2]                                   # on ab, bc, ca
        k = n_split == 3
        out.append(np.stack([np.c_[a[k], m0[k], m2[k]], np.c_[m0[k], b[k], m1[k]],
                             np.c_[m2[k], m1[k], c[k]], np.c_[m0[k], m1[k], m2[k]]]).reshape(-1, 3))
        k = (n_split == 1)
        for edge, (p, q, r, mm) in enumerate(((a, b, c, m0), (b, c, a, m1), (c, a, b, m2))):
            kk = k & s[:, edge]
            out.append(np.stack([np.c_[p[kk], mm[kk], r[kk]], np.c_[mm[kk], q[kk], r[kk]]]).reshape(-1, 3))
        k = (n_split == 2)
        for unsplit, (p, q, r, mp, mq) in enumerate(((a, b, c, m0, m1), (b, c, a, m1, m2), (c, a, b, m2, m0))):
            # edges (p,q)->mp and (q,r)->mq are split; (r,p) is not. unsplit index: edge ca for the first tuple (=2)
            kk = k & s[:, unsplit] & s[:, (unsplit + 1) % 3]
            out.append(np.stack([np.c_[mp[kk], q[kk], mq[kk]], np.c_[p[kk], mp[kk], mq[kk]],
                                 np.c_[p[kk], mq[kk], r[kk]]]).reshape(-1, 3))
        f = np.vstack(out)
    return v, f


def trim_and_polish(prong: trimesh.Trimesh, origin, normal, roundness: float = 0.7,
                    tip_zone: float = 0.4, edge: float = 0.06, smooth_iters: int = 8, keep_out=None):
    """Cut `prong` at plane (origin, normal), keep the side opposite `normal`, round the tip."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    origin = np.asarray(origin, float)
    m = _prepare(prong)
    d = (m.vertices - origin) @ normal
    if d.max() <= 1e-4:
        return prong, {"status": "skipped", "reason": "already at or below trim plane"}
    if d.min() >= 0:
        raise TrimError("trim plane is below the whole prong")
    cut = _to_manifold(m) ^ _box_below(origin, normal)
    if cut.is_empty():
        raise TrimError("trim produced empty result")
    out = _from_manifold(cut)
    info = {"status": "trimmed", "removed_mm": float(d.max())}

    dd = (out.vertices - origin) @ normal
    cap = out.vertices[np.abs(dd) < 1e-4]
    if len(cap) >= 3 and roundness > 0:
        # centre and directions come from the area of the cut, not from its corner points: those crowd where the mesh is
        # fine and would pull the round tip off the prong's axis
        t = out.vertices[out.faces[(np.abs(dd) < 1e-4)[out.faces].all(1)]]
        a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        if a.sum() < 1e-6:                                # no flat cut left: fall back to its corner points
            t, a = np.repeat(cap[:, None], 3, axis=1), np.ones(len(cap))
        ctr = (t.mean(1) * a[:, None]).sum(0) / a.sum()
        # the cut section is a circle for a flat cut but an ellipse for an angled one: fit its two half-axes so the
        # dome covers the whole section (otherwise a flat ledge is left on the long side)
        e1 = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(normal, e1)
        q = np.stack([(t - ctr) @ e1, (t - ctr) @ e2], -1)
        s = np.einsum("i,ijk,ijl->kl", a, q, q) + np.einsum("i,ik,il->kl", a, q.sum(1), q.sum(1))      # second moments
        long = np.linalg.eigh(s)[1][:, -1]
        ax0 = long[0] * e1 + long[1] * e2
        ax1 = np.cross(normal, ax0)
        sa = float(np.abs((cap - ctr) @ ax0).max())
        sb = max(float(np.abs((cap - ctr) @ ax1).max()), 1e-3)
        r = 0.5 * (sa + sb)
        dh = min(roundness * r, 0.6 * float(-dd.min()))
        flat = out                                    # the clean flat cut: our safe fallback
        if dh > 0.01:
            # spherical cap of height dh over the cut section: flat cut moves down by dh, dome fills back to the plane.
            # The boolean can leave sliver edges when surfaces nearly coincide, so verify and retry with small changes.
            for k, seg in ((1.0, 48), (0.93, 44), (0.85, 40), (0.7, 32)):
                d_k = dh * k
                R = (r * r + d_k * d_k) / (2 * d_k)
                M = np.c_[ax0 * (sa / r), ax1 * (sb / r), normal, ctr - normal * R]     # sphere -> ellipsoid over the section
                sphere = m3d.Manifold.sphere(R, seg).transform(M)
                domed = cut ^ (_box_below(origin - normal * d_k, normal) + sphere)
                if domed.is_empty():
                    continue
                cand = _from_manifold(domed)
                if cand.is_watertight:
                    out = cand
                    info["dome_height_mm"] = d_k
                    break
            else:
                info["note"] = "dome skipped, flat cut kept"
        # densify the tip zone, then smooth only there; the base is locked
        v, f = out.vertices, out.faces
        zone = ((v - origin) @ normal) > -(tip_zone + edge)           # only the tip is densified
        v, f = refine_local(v, f, edge, zone)
        out = trimesh.Trimesh(v, f, process=False)
        h = (out.vertices - origin) @ normal
        w = np.clip(1.0 + h / tip_zone, 0, 1)
        w = w * w * (3 - 2 * w)
        if keep_out is not None and len(keep_out):
            # where the prong touches the stone, nothing may move: smoothing there could push metal into the stone
            from scipy.spatial import cKDTree
            near = cKDTree(keep_out).query(out.vertices)[0] < 0.08
            w = np.where(near, 0.0, w)
        _taubin(out, w, iters=smooth_iters)
        # smoothing can overshoot the plane a little: the requested prong height is a hard limit. Lower the tip zone
        # smoothly by the overshoot (weights fall to 0 at the base) so the dome keeps its shape instead of being cut flat.
        over = float(((out.vertices - origin) @ normal).max())
        if over > 0:
            out.vertices = out.vertices - np.outer(w * over, normal)
            out.vertices = out.vertices - np.outer(np.maximum((out.vertices - origin) @ normal, 0.0), normal)  # residual
        if not out.is_watertight:                     # never hand back a worse mesh than the plain trim
            out = flat
            info["note"] = "polish skipped, flat cut kept"
    return out, info                                 # manifold output is already outward-oriented


def trim_job(job):
    """Process-pool entry point: (key, verts, faces, origin, normal, roundness) -> (key, info, verts|None, faces|None)."""
    key, v, f, origin, normal, roundness, edge, iters, keep = job
    try:
        out, info = trim_and_polish(trimesh.Trimesh(v, f, process=False), origin, normal, roundness, edge=edge, smooth_iters=iters, keep_out=keep)
        if info["status"] != "trimmed":
            return key, info, None, None
        return key, info, np.asarray(out.vertices), np.asarray(out.faces)
    except Exception as e:
        return key, {"status": "untouched", "reason": str(e)}, None, None


CLAW_COVER = 0.9           # a leaned claw tip ends with its middle this many tip half-widths inside the stone's outline
CLAW_MAX_LEAN = 1.6        # and is never moved by more than this many half-widths


def _off_the_stone(bent: trimesh.Trimesh, before: trimesh.Trimesh, gem_solid) -> trimesh.Trimesh:
    """Take the stone out of a bent claw, except where the claw already sat in it before. The claw as it is when that fails:
    it still holds the stone."""
    try:
        parts = (_to_manifold(bent) - (gem_solid - _to_manifold(before))).decompose()
        if parts:
            best = _from_manifold(max(parts, key=lambda m: m.volume()))
            if best.is_watertight and best.volume > 0.5 * abs(bent.volume):
                return best
    except Exception:
        pass
    return bent


def lean_claw(mesh: trimesh.Trimesh, frame, gem: trimesh.Trimesh, gem_solid=None):
    """Bend the cut tip of a long claw in over its stone. Such a claw holds the stone with the part that curls over the
    crown; cut lower down it is left standing beside the girdle, holding nothing. The tip is pushed towards the stone's
    axis, nothing at 0.6 tip heights under the girdle and growing with the square of the height above that, so the
    stem keeps its place and the tip height does not change. Stone the claw did not already sit in is then taken out
    of it, so the tip rests on the crown. Returns (mesh, lean in mm), or (None, 0.0) when there is nothing to do."""
    n, c = np.asarray(frame.normal, float), np.asarray(frame.center, float)
    v = np.asarray(mesh.vertices, float)
    h = (v - c) @ n
    H = float(h.max()) - frame.girdle_h
    if H < 0.1:
        return None, 0.0
    seg = trimesh.intersections.mesh_plane(mesh, n, c + n * (frame.girdle_h + 0.5 * H))
    if not len(seg):
        return None, 0.0
    ln = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    if ln.sum() < 1e-6:
        return None, 0.0
    mid = (seg.mean(1) * ln[:, None]).sum(0) / ln.sum() - c
    u = mid - n * float(mid @ n)
    r_c = float(np.linalg.norm(u))
    if r_c < 1e-6:
        return None, 0.0
    u /= r_c
    w = np.cross(n, u)
    pts = seg.reshape(-1, 3) - c
    a = 0.5 * float((pts @ u).max() - (pts @ u).min())
    g = np.asarray(gem.vertices, float) - c
    beside = np.abs(g @ w) <= max(a, 0.25 * frame.radius)
    if a < 0.05 or not beside.any():
        return None, 0.0
    r_g = float((g[beside] @ u).max())                               # the stone's outline where this claw stands
    lean = float(np.clip((r_c - r_g) + CLAW_COVER * a, 0.0, CLAW_MAX_LEAN * a))
    if lean < 0.02:
        return None, 0.0
    t = np.clip((h - (frame.girdle_h - 0.6 * H)) / (1.6 * H), 0.0, 1.0)
    bent = trimesh.Trimesh(v - np.outer(lean * t * t, u), np.asarray(mesh.faces), process=False)
    if gem_solid is not None:
        bent = _off_the_stone(bent, mesh, gem_solid)
    return (bent, lean) if bent.is_watertight else (None, 0.0)


CLAW_POINTED = 0.25        # a claw is pointed when, 0.3 half-widths under its tip, it is thinner than this share of its stem
CLAW_POINT_IN = 1.1        # its point ends this many half-widths inside the stone's outline; hand-finished AJLRG-212: 1.1
CLAW_MAX_CURL = 2.5        # and is never bent in by more than this many half-widths
CLAW_POINT_WORN = 0.045    # mm that smoothing the whole ring later takes off such a point (measured on AJLRG-212)


def claw_law(m: trimesh.Trimesh, frame, gem: trimesh.Trimesh, height: float):
    """How a long claw that ends in a point is finished by hand: not cut off, but shortened and bent in over the stone with
    its own taper, so that its point ends over the crown, `height` mm above the girdle. From one `height` under the girdle
    upwards every level of the claw moves down (least at the start, most at the tip) and in towards the stone; below that
    nothing moves. Returns (function that moves points, lean in mm), or (None, 0.0) when the claw has no point: then it has
    to be cut (trim_and_polish) and bent (lean_claw)."""
    n = np.asarray(frame.normal, float)
    c = np.asarray(frame.center, float) + n * frame.girdle_h
    h = (m.vertices - c) @ n
    top = float(h.max())
    if height < 0.1 or top < height + 0.1 or h.min() > -height:
        return None, 0.0
    tip = m.vertices[h > top - 0.02].mean(0) - c
    u = tip - n * float(tip @ n)
    r_tip = float(np.linalg.norm(u))
    if r_tip < 1e-6:
        return None, 0.0
    u /= r_tip
    w = np.cross(n, u)

    def area(z):                                                      # of the claw's cross section at height z, and its half-width
        s = m.section(plane_origin=c + n * z, plane_normal=n)
        if s is None:
            return 0.0, 0.0
        q = (s.vertices - c) @ np.c_[u, w]
        return float(np.ptp(q[:, 0]) * np.ptp(q[:, 1])), 0.25 * float(np.ptp(q[:, 0]) + np.ptp(q[:, 1]))

    stem, a = area(0.0)
    if stem <= 0 or area(top - 0.3 * a)[0] > CLAW_POINTED * stem:
        return None, 0.0                                              # round or flat on top: nothing to keep
    g = np.asarray(gem.vertices, float) - c
    beside = np.abs(g @ w) <= max(a, 0.25 * frame.radius)
    if not beside.any():
        return None, 0.0
    lean = max(r_tip - (float((g[beside] @ u).max()) - CLAW_POINT_IN * a), 0.0)
    if lean > CLAW_MAX_CURL * a:
        return None, 0.0
    long, short = top + height, 2.0 * height                          # the stretch that changes, before and after
    end = min(0.25, 0.6 * short / long)                               # how much of its steepness the very tip keeps
    p = (1.0 - end) / (short / long - end) - 1.0

    def law(points):
        v = np.asarray(points, float)
        h = (v - c) @ n
        z = np.clip((h + height) / long, 0.0, 1.0)
        new = long * (end * z + (1.0 - end) * (1.0 - (1.0 - z) ** (p + 1.0)) / (p + 1.0))
        move = np.where(h > -height, new - height - h, 0.0)
        return v + np.outer(move, n) - np.outer(lean * np.clip(new / short, 0.0, 1.0) ** 2.5, u)

    law.level = lambda points: (np.asarray(points, float) - c) @ n + height      # above 0: this point moves
    return law, lean


def curl_claw(mesh: trimesh.Trimesh, frame, gem: trimesh.Trimesh, height: float, gem_solid=None, edge: float = 0.06):
    """A long pointed claw finished as in claw_law. Returns (mesh, lean in mm), or (None, 0.0) when the claw has no point."""
    m = _prepare(mesh)
    law, lean = claw_law(m, frame, gem, height)
    if law is None:
        return None, 0.0
    v, f = refine_local(np.asarray(m.vertices, float), np.asarray(m.faces), edge, law.level(m.vertices) > -edge)
    bent = trimesh.Trimesh(law(v), f, process=False)
    if gem_solid is not None:
        bent = _off_the_stone(bent, m, gem_solid)
    return (bent, lean) if bent.is_watertight and bent.volume > 0 else (None, 0.0)
