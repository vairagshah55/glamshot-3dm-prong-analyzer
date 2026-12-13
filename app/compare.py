"""Compare our result with a reference .3dm: align the two, then measure how far each vertex of ours is from the reference."""
import base64
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from . import parser

_ROTS = None
BOUND = 3.0          # mm: points farther than this from the reference are ignored while aligning (keeps the search fast)


def _rotations():
    """The 24 proper rotations that map the coordinate axes onto themselves (a file may be saved Y-up or Z-up)."""
    global _ROTS
    if _ROTS is None:
        import itertools
        out = []
        for perm in itertools.permutations(range(3)):
            for sg in itertools.product((1, -1), repeat=3):
                m = np.zeros((3, 3))
                for r, (c, s) in enumerate(zip(perm, sg)):
                    m[r, c] = s
                if np.linalg.det(m) > 0:
                    out.append(m)
        _ROTS = out
    return _ROTS


def _meshes(parts, kinds):
    return [p.mesh for p in parts if p.kind in kinds and p.mesh is not None and len(p.mesh.faces)]


def _sample(meshes, n, seed=0):
    """Area-weighted surface points and their normals."""
    if not meshes:
        return np.zeros((0, 3)), np.zeros((0, 3))
    cat = trimesh.util.concatenate(meshes)
    pts, fi = trimesh.sample.sample_surface(cat, n, seed=seed)
    return np.asarray(pts), np.asarray(cat.face_normals[fi])


def _icp(src, tree, iters=25, keep_pct=80):
    """Rigid point-to-point ICP; returns a 4x4 mapping src into the reference frame."""
    T = np.eye(4)
    cur = src.copy()
    for _ in range(iters):
        d, j = tree.query(cur, distance_upper_bound=BOUND, workers=-1)
        ok = np.isfinite(d)
        if ok.sum() < 50:
            break
        keep = ok & (d <= np.percentile(d[ok], keep_pct))
        a, b = cur[keep], tree.data[j[keep]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = vt.T @ u.T
        if np.linalg.det(R) < 0:
            vt[-1] *= -1
            R = vt.T @ u.T
        t = cb - R @ ca
        cur = cur @ R.T + t
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, t
        T = step @ T
    return T


def align(ours_pts, ref_pts):
    """Best rigid transform ours -> reference: centroid match, try the 24 axis rotations, refine with ICP."""
    tree = cKDTree(ref_pts)
    ca, cb = ours_pts.mean(0), ref_pts.mean(0)
    sub = ours_pts[:: max(1, len(ours_pts) // 20000)]
    best = None
    for R in _rotations():
        x = (sub - ca) @ R.T + cb
        d, _ = tree.query(x, distance_upper_bound=BOUND, workers=-1)
        score = np.median(np.where(np.isfinite(d), d, 2 * BOUND))
        if best is None or score < best[0]:
            best = (score, R)
    R = best[1]
    pre = np.eye(4)
    pre[:3, :3], pre[:3, 3] = R, cb - R @ ca
    x = ours_pts @ R.T + pre[:3, 3]
    T = _icp(x[:: max(1, len(x) // 60000)], tree) @ pre
    return T


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def compare(our_path: str, ref_path: str) -> dict:
    """Per-vertex signed distance (mm) from our surface to the reference, keyed by our part index.
    Positive = ours sits outside the reference (extra metal), negative = ours is short."""
    _, ours, _ = parser.load(our_path)
    _, ref, _ = parser.load(ref_path)
    metal = ("PRONG", "STATIC")
    om, rm = _meshes(ours, metal), _meshes(ref, metal)
    if not om or not rm:
        om, rm = _meshes(ours, ("PRONG", "STATIC", "GEM")), _meshes(ref, ("PRONG", "STATIC", "GEM"))
    if not om or not rm:
        raise ValueError("nothing to compare: one of the files has no surfaces")
    op, _ = _sample(om, 150000)
    rp, rn = _sample(rm, 500000)
    tree = cKDTree(rp)
    og, _ = _sample(_meshes(ours, ("GEM",)), 60000)
    rg_, _ = _sample(_meshes(ref, ("GEM",)), 200000)
    if len(og) and len(rg_):                  # stones are the same in both files, so they pin the position best
        T = align(og, rg_)
    else:
        T = align(op, rp)
    x = op @ T[:3, :3].T + T[:3, 3]
    T = _icp(x[:: max(1, len(x) // 60000)], tree, 15, 60) @ T          # then settle on the metal itself
    R, t = T[:3, :3], T[:3, 3]

    allm = _meshes(ref, ("PRONG", "STATIC", "GEM"))
    gp, gn = _sample(allm, 700000, seed=1)
    gtree = cKDTree(gp)

    devs, tot, within = {}, 0.0, np.zeros(3)
    tols = (0.1, 0.2, 0.5)
    for p in ours:
        if p.mesh is None or p.kind == "HIDDEN":
            continue
        use_tree, use_n = (gtree, gn) if p.kind == "GEM" else (tree, rn)
        v = np.asarray(p.mesh.vertices) @ R.T + t
        d, j = use_tree.query(v, workers=-1)
        sign = np.sign(np.einsum("ij,ij->i", v - use_tree.data[j], use_n[j]))
        sign[sign == 0] = 1
        devs[p.index] = _b64((d * sign).astype(np.float32))
        # area-weighted stats on the faces, from the vertex distances
        f = np.asarray(p.mesh.faces)
        fd = d[f].mean(1)
        a = p.mesh.area_faces
        tot += a.sum()
        for k, tol in enumerate(tols):
            within[k] += a[fd <= tol].sum()
    pct = {str(tol): round(100.0 * within[k] / tot, 1) if tot else 0.0 for k, tol in enumerate(tols)}
    return {"dev": devs, "within_pct": pct, "transform": T.round(6).tolist()}
