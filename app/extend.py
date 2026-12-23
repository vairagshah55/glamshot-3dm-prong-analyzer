"""Raise prong / bead tips that end below the requested height, and fuse all metal into one body."""
from __future__ import annotations
import numpy as np
import trimesh
import manifold3d as m3d
from . import trimmer

MAX_GAIN_MM = 0.5      # never grow a tip by more than this
MIN_TIP_MM = 0.05      # metal must already stand this far above the girdle to count as a tip


def target_height(frame, height_mm: float, mode: str) -> float:
    """Requested tip height above this stone's girdle."""
    return (frame.table_h - frame.girdle_h if mode == "above_table" else 0.0) + height_mm


def _bead_zone(v, f, lo=0.02):
    """Per vertex: height above the stone's girdle, distance from its axis, and a 0..1 weight that is 1 on the metal
    standing over the stone and fades out right above the girdle (never pulling down into the lower band wall)."""
    rel = v - f.center
    along = rel @ f.normal
    h = along - f.girdle_h
    rad = np.linalg.norm(rel - np.outer(along, f.normal), axis=1)
    t = np.clip((1.65 * f.radius - rad) / (0.25 * f.radius), 0, 1)
    u = np.clip((h - lo) / 0.14, 0, 1)
    w = t * t * (3 - 2 * t) * u * u * (3 - 2 * u) * (h < 2.5)
    return h, rad, w


def bead_stones(v, frames, idxs, max_top_mm: float = 0.45):
    """Stones (of idxs) with low bead-like metal standing over them: ([stone index], {stone index -> top height above its girdle})."""
    stones, tops = [], {}
    for i in idxs:
        fr = frames[i]
        h, rad, _ = _bead_zone(v, fr)
        core = (h > 0) & (h < 2.5) & (rad < 1.45 * fr.radius)
        if not core.any():
            continue
        top = float(h[core].max())
        if MIN_TIP_MM <= top <= (fr.table_h - fr.girdle_h) + max_top_mm:
            stones.append(i)
            tops[i] = top
    return stones, tops


def round_beads(mesh: trimesh.Trimesh, frames, idxs, edge: float = 0.05, iters: int = 100, max_top_mm: float = 0.45,
                gem_pts=None):
    """Dome the bead tips of a micro setting without denting thin outer band walls under stones.
    Uses volume-preserving damped Taubin smoothing restricted above the girdle with optional stone keep-out lock,
    then restores each bead's apex height. Returns (new mesh | None, number of stones worked on)."""
    v = np.asarray(mesh.vertices, float)
    f = np.asarray(mesh.faces)
    stones, tops = bead_stones(v, frames, idxs, max_top_mm)
    if not stones:
        return None, 0
    zone = np.zeros(len(v), bool)
    for i in stones:
        zone |= _bead_zone(v, frames[i])[2] > 0
    v, f = trimmer.refine_local(v, f, edge, zone)
    w = np.zeros(len(v))
    for i in stones:
        w = np.maximum(w, _bead_zone(v, frames[i])[2])
    # Lock vertices touching the stone cutout so the lower/inner curved wall can never pinch or collapse
    if gem_pts is not None and len(gem_pts):
        from scipy.spatial import cKDTree
        near = cKDTree(gem_pts).query(v)[0] < 0.05
        w = np.where(near, 0.0, w)
    m = trimesh.Trimesh(v, f, process=False)
    e = m.edges_unique
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    A = (A + A.T).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    P = sp.diags(1.0 / deg) @ A
    # Laplacian smoothing strictly above the girdle (`lo=0.02`) + stone keep-out lock:
    # domes sharp square bead corners cleanly while preventing the lower outer band wall from denting/collapsing.
    for _ in range(iters):
        v = v + 0.5 * w[:, None] * (P @ v - v)
    out = trimesh.Trimesh(v, f, process=False)
    back, _ = extend_tips(out, frames, stones, 0.0, "above_girdle", tops=tops)
    return (back if back is not None else out), len(stones)


def extend_tips(mesh: trimesh.Trimesh, frames, idxs, height_mm: float, mode: str, tops: dict | None = None,
                used: dict | None = None):
    """Stretch the metal standing above each stone's girdle so its top reaches the requested height.
    Vertices only move along the stone's own normal, by an amount that is zero at the girdle and fades out away from
    the stone, so the mesh keeps its topology and the seat below the girdle is untouched.
    tops: {stone index -> wanted tip height above its girdle}, used in place of height_mm / mode.
    used: filled with {stone index -> (target height above its girdle, current top)} for every stone that was raised.
    Returns (new mesh | None, largest gain in mm)."""
    v = np.asarray(mesh.vertices, float)
    best_w = np.zeros(len(v))
    move = np.zeros_like(v)
    gain = 0.0
    hs = np.broadcast_to(np.asarray(height_mm, float), (len(frames),))      # one height, or one per stone
    for i in idxs:
        f = frames[i]
        rel = v - f.center
        along = rel @ f.normal
        h = along - f.girdle_h
        rad = np.linalg.norm(rel - np.outer(along, f.normal), axis=1)
        core = (h > 0) & (h < 2.5) & (rad < 1.45 * f.radius)
        if not core.any():
            continue
        top = float(h[core].max())
        target = tops[i] if tops is not None else target_height(f, float(hs[i]), mode)
        if top < MIN_TIP_MM or top >= target - (1e-4 if tops is not None else 0.02) or target - top > MAX_GAIN_MM:
            continue                                   # not a tip, already tall enough, or too far to grow safely
        t = np.clip((1.7 * f.radius - rad) / (0.25 * f.radius), 0, 1)
        w = t * t * (3 - 2 * t) * ((h > 0) & (h < 2.5))
        d = w * (target / top - 1.0) * np.clip(h, 0, None)
        take = w > best_w                               # a bead between two stones follows the nearer one
        move[take] = np.outer(d, f.normal)[take]
        best_w[take] = w[take]
        gain = max(gain, target - top)
        if used is not None:
            used[i] = (target, top)
    if gain <= 0:
        return None, 0.0
    return trimesh.Trimesh(v + move, np.asarray(mesh.faces), process=False), gain


def _solid(mesh: trimesh.Trimesh) -> m3d.Manifold:
    """The part as a closed solid, repairing what tessellated CAD surfaces commonly get wrong: faces hanging off an
    edge that three or more faces share, and seams left open. Raises if it still is not a solid."""
    try:
        m = trimmer._prepare(mesh)
    except Exception:
        m = mesh.copy()
        m.merge_vertices()
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        for _ in range(3):
            if m.is_watertight:
                break
            e = np.sort(m.edges, axis=1)
            _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
            over = (cnt[inv.reshape(-1)] > 2).reshape(-1, 3).any(axis=1)
            if over.any():
                m.update_faces(~over)
                m.remove_unreferenced_vertices()
            trimesh.repair.fill_holes(m)
        if not m.is_watertight:
            m = trimmer.cap_holes(m)
        if m is None or not m.is_watertight:
            raise ValueError("not a closed solid")
        if not m.is_winding_consistent:
            trimesh.repair.fix_normals(m)
        if m.volume < 0:
            m.invert()
    s = trimmer._to_manifold(m)
    if s.is_empty() or s.volume() <= 0:
        raise ValueError("not a solid")
    return s


def _drop_voids(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Remove closed shells that face inwards: pockets sealed inside the metal when parts are fused."""
    lab = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    if lab.max() == 0:
        return mesh
    t = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    vol = np.bincount(lab, weights=np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0)
    keep = vol[lab] > 1e-6                               # also drops zero-volume specks the boolean can leave
    if keep.all() or not keep.any():
        return mesh
    out = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)[keep], process=False)
    out.remove_unreferenced_vertices()
    return out


def join(meshes: list) -> tuple:
    """One mesh from many. Solids are fused with a boolean union (shared volume and duplicate copies disappear);
    anything that cannot be made a closed solid is appended as it is. Returns (mesh, fused count, appended count)."""
    solids, loose = [], []
    for m in meshes:
        try:
            solids.append(_solid(m))
        except Exception:
            loose.append(m)
    out = []
    if solids:
        fused = m3d.Manifold.batch_boolean(solids, m3d.OpType.Add) if len(solids) > 1 else solids[0]
        out.append(_drop_voids(trimmer._from_manifold(fused)))
    out.extend(trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False) for m in loose)
    if not out:
        raise ValueError("no metal to join")
    return (out[0] if len(out) == 1 else trimesh.util.concatenate(out)), len(solids), len(loose)


def lay_flat_matrix(points: np.ndarray, center_mass=None) -> np.ndarray:
    """4x4 transform that lays the ring down the way it rests on a table and puts its lowest point on Z = 0.
    The resting side is the most likely stable pose of the ring's convex hull for the given centre of mass. If that
    cannot be worked out, the finger axis (the direction in which the metal is thinnest) is made vertical instead."""
    up = None
    try:
        hull = trimesh.PointCloud(points).convex_hull
        cm = np.asarray(center_mass, float) if center_mass is not None else points.mean(0)
        poses, prob = trimesh.poses.compute_stable_poses(hull, center_mass=cm, n_samples=1, threshold=0.01)
        ups = [np.asarray(t)[:3, :3][2] for t in poses]  # direction that points up once the ring has come to rest
        # a ring rests about as well on either side, so which side scores highest can flip with tiny changes. Always
        # take the side that keeps the model's own "up" end of the finger axis on top.
        even, _ = trimesh.sample.sample_surface(hull, 20000, seed=0)   # even over the surface: the raw vertices bunch
        _, vec = np.linalg.eigh(np.cov((even - even.mean(0)).T))        # up wherever the mesh is fine, and skew the axis
        a = vec[:, 0]
        a = a if a[np.argmax(np.abs(a))] > 0 else -a
        side = [u for u in ups if float(u @ a) > 0.8]    # poses lying on a side, model's "up" side on top (most likely first)
        up = side[0] if side else ups[0]
    except Exception:
        pass
    if up is None:
        c = points.mean(0)
        _, vec = np.linalg.eigh(np.cov((points - c).T))
        up = vec[:, 0]
        up = up if up[np.argmax(np.abs(up))] > 0 else -up
        k = int(np.argmax(np.abs(up)))
        if abs(up[k]) > np.cos(np.radians(25)):
            up = np.eye(3)[k]
    R = trimmer._rotation_z_to(up / np.linalg.norm(up)).T   # takes that direction onto +Z
    p = points @ R.T
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [0.0, 0.0, -float(p[:, 2].min())]
    return M


def resize_matrix(frame, verts: np.ndarray, scale: float, anchor: str) -> np.ndarray:
    """4x4 uniform scaling of a stone. anchor "culet": the point of the pavilion stays put, so the larger stone keeps
    resting on the same seat and rises in it. anchor "table": the table stays at its level and the stone grows down."""
    h = (np.asarray(verts) - frame.center) @ frame.normal
    a = frame.center + frame.normal * (frame.table_h if anchor == "table" else float(h.min()))
    T = np.eye(4)
    T[:3, :3] *= scale
    T[:3, 3] = a * (1.0 - scale)
    return T


def loose_parts(parts, gap_mm: float = 0.1, max_share: float = 0.05) -> list:
    """Indices of metal parts that are not attached to the ring: groups of parts that touch nothing in the main body
    (construction leftovers, cutters). Prongs are never reported, and a group as large as `max_share` of the main
    body is kept, because that is more likely a second piece of the design than a leftover."""
    from scipy.spatial import cKDTree
    n = len(parts)
    if n < 2:
        return []
    pts = [np.vstack([np.asarray(p.mesh.vertices),
                      trimesh.sample.sample_surface(p.mesh, int(p.mesh.area * 100) + 50, seed=7)[0]]) for p in parts]
    trees = [None] * n
    lo = np.array([q.min(0) for q in pts]) - gap_mm
    hi = np.array([q.max(0) for q in pts]) + gap_mm
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j) or np.any(lo[i] > hi[j]) or np.any(lo[j] > hi[i]):
                continue
            a, b = (i, j) if len(pts[i]) >= len(pts[j]) else (j, i)      # tree on the bigger part, query the smaller
            if trees[a] is None:
                trees[a] = cKDTree(pts[a])
            if np.isfinite(trees[a].query(pts[b], distance_upper_bound=gap_mm)[0]).any():
                root[find(i)] = find(j)
    area = {}
    for i, p in enumerate(parts):
        area[find(i)] = area.get(find(i), 0.0) + float(p.mesh.area)
    main = max(area, key=area.get)
    return [p.index for i, p in enumerate(parts)
            if find(i) != main and area[find(i)] < max_share * area[main] and p.kind != "PRONG"]


def thin_strands(parts, max_thickness_mm: float = 0.10, max_vol_mm3: float = 0.05) -> list:
    """Indices of ultra-thin stray CAD wires / hair-thin slivers (< ~0.10 mm diameter) that otherwise turn
    into stubby cones during SDF smoothing. Conservative: never touches real prongs, bezels, or gallery bars."""
    out = []
    for p in parts:
        m = p.mesh
        if m is None or not len(m.faces):
            continue
        try:
            area = float(m.area)
            if area <= 1e-9:
                out.append(p.index)
                continue
            if m.is_watertight:
                vol = abs(float(m.volume))
                # For a cylinder of diameter d, 4*V/A == d; for a flat sheet of thickness t, 2*V/A == t.
                if vol < max_vol_mm3 and (4.0 * vol / area) < max_thickness_mm:
                    out.append(p.index)
                    continue
            # Also catch open/non-watertight hair wires via principal extents (e0 <= e1 <= e2)
            v = np.asarray(m.vertices, float)
            c = v.mean(0)
            _, _, vt = np.linalg.svd(v - c, full_matrices=False) if len(v) > 3 else (None, None, np.eye(3))
            proj = (v - c) @ vt.T
            extents = np.sort(np.ptp(proj, axis=0))
            if extents[1] < max_thickness_mm and extents[2] > 3.0 * max(extents[1], 1e-4):
                out.append(p.index)
            elif extents[0] < 0.03 and area < 0.3:
                out.append(p.index)
        except Exception:
            continue
    return out
