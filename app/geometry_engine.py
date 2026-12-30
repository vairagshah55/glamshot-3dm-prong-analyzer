"""Per-gem local orientation (table normal, girdle) and trim plane; prong<->gem association."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import trimesh


MIN_ABOVE_GIRDLE_MM = 0.05     # lowest a prong tip may be cut, measured above the stone's girdle


@dataclass
class GemFrame:
    center: np.ndarray      # centroid of the gem (mm)
    normal: np.ndarray      # unit vector, table side up
    table_h: float          # signed height of table along normal (relative to center)
    girdle_h: float         # signed height of girdle along normal (relative to center)
    radius: float           # max radial extent at girdle
    reach: float = 0.0      # farthest vertex from center (for cheap bounding-box rejection)
    crown_deg: float = 30.0 # slope of the crown facets against the table plane

    def plane_origin(self, prong_height_mm: float, mode: str) -> np.ndarray:
        base = self.girdle_h if mode == "above_girdle" else self.table_h
        return self.center + self.normal * (base + prong_height_mm)


def _table_normal(mesh: trimesh.Trimesh):
    """Outward normal of the stone's largest flat facet (the table). None if the mesh has no flat facets."""
    m = mesh
    if not m.is_watertight:
        return None
    m = m.copy()
    trimesh.repair.fix_normals(m)            # make normals point outward
    try:
        fac = m.facets
    except Exception:
        return None
    if len(fac) == 0:
        return None
    k = int(np.argmax(m.facets_area))
    # the table should be a real facet, not a sliver
    if m.facets_area[k] < 0.05 * m.area:
        return None
    n = m.facets_normal[k]
    # facets_normal is area-weighted outward unit normal of the facet
    return n / np.linalg.norm(n)


def analyze_gem(mesh: trimesh.Trimesh) -> GemFrame:
    v = mesh.vertices
    c = mesh.centroid if mesh.is_watertight else v.mean(0)
    n = _table_normal(mesh)
    if n is None:                              # fallback: flattest principal axis, table on the "flatter" end
        _, _, vt = np.linalg.svd(v - c, full_matrices=False)
        n = vt[2]
        if np.abs((v - c) @ n).max() and ((v - c) @ n).max() < -((v - c) @ n).min():
            n = -n
    h = (v - c) @ n
    radial = np.linalg.norm((v - c) - np.outer(h, n), axis=1)
    outer = radial >= radial.max() * 0.97       # girdle = widest cross-section
    reach = float(np.linalg.norm(v - c, axis=1).max())
    return GemFrame(c, n, float(h.max()), float(h[outer].mean()), float(radial.max()), reach,
                    _crown_angle(mesh, c, n, float(h.max()), float(h[outer].mean())))


def _crown_angle(mesh: trimesh.Trimesh, c, n, table_h: float, girdle_h: float) -> float:
    """Slope (degrees) of the crown's main facets against the table plane, measured on the stone itself."""
    try:
        span = table_h - girdle_h
        if span <= 1e-6:
            return 30.0
        fh = (mesh.triangles_center - c) @ n
        sel = (fh > girdle_h + 0.08 * span) & (fh < table_h - 0.08 * span)
        nz = mesh.face_normals[sel] @ n
        if sel.sum() < 4:
            return 30.0
        if np.median(nz) < 0:                                   # inward-facing mesh
            nz = -nz
        nz = nz[(nz > 0.3) & (nz < 0.97)]                       # drop the table (flat) and girdle (steep) facets
        if len(nz) < 4:
            return 30.0
        return float(np.degrees(np.arccos(np.clip(np.median(nz), -1, 1))))
    except Exception:
        return 30.0


def associate(prong: trimesh.Trimesh, gems: list[GemFrame], max_gap_mm: float = 0.8, n_samples: int = 3000) -> list[int]:
    """Indices of gems whose girdle zone the prong touches (within a small radial gap)."""
    out = []
    lo, hi = prong.bounds
    cand = []
    for i, g in enumerate(gems):               # cheap reject: prong box farther from the stone than anything can reach
        d = np.linalg.norm(np.maximum(np.maximum(lo - g.center, g.center - hi), 0.0))
        if g.reach == 0.0 or d <= g.reach + max_gap_mm + 1.0:
            cand.append(i)
    if not cand:
        return out
    # surface samples (long prongs may have vertices only at their ends)
    pv, _ = trimesh.sample.sample_surface(prong, n_samples, seed=0)
    for i in cand:
        g = gems[i]
        rel = pv - g.center
        h = rel @ g.normal
        rad = np.linalg.norm(rel - np.outer(h, g.normal), axis=1)
        near = (h > g.girdle_h - 1.0) & (h < g.table_h + 1.0)   # beside the crown, not far above/below
        if near.any() and (rad[near] - g.radius).min() < max_gap_mm:
            out.append(i)
    return out


SHARED_MM = 0.10               # stones whose planes meet a prong this close together hold it equally


def _on_axis(prong: trimesh.Trimesh, origin, normal) -> np.ndarray:
    """Middle of the prong where the plane crosses it (or of its top, when it ends below the plane)."""
    seg = trimesh.intersections.mesh_plane(prong, normal, origin)
    ln = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) if len(seg) else np.zeros(0)
    if ln.sum() > 1e-6:
        return (seg.mean(1) * ln[:, None]).sum(0) / ln.sum()      # weighted by length: how finely it is meshed does not matter
    h = np.asarray(prong.vertices) @ normal
    return np.asarray(prong.vertices)[h > h.max() - 0.05].mean(0)


def choose_plane(gems: list[GemFrame], idxs: list[int], prong_height_mm, mode: str, prong: trimesh.Trimesh | None = None):
    """Trim plane (origin, normal). With several gems use the highest plane so a shared prong is never under-cut.
    prong_height_mm: one height for every stone, or a sequence with one height per gem.
    prong: when given, a prong standing between equal stones is cut square to the middle of their directions. The plane of
    just one of them is tilted against such a prong (about 9 degrees on a ring) and its round tip would lean to one side."""
    hs = np.broadcast_to(np.asarray(prong_height_mm, float), (len(gems),)) if gems else []
    cands = [(gems[i].plane_origin(float(hs[i]), mode), gems[i].normal) for i in idxs]
    if len(cands) == 1:
        return cands[0]
    mean_n = np.mean([n for _, n in cands], axis=0)
    nrm = np.linalg.norm(mean_n)
    mean_n = mean_n / nrm if nrm > 1e-9 else cands[0][1]
    best = max(cands, key=lambda c: float(c[0] @ mean_n))
    if prong is None:
        return best
    p = _on_axis(prong, *best)
    # height at which every stone's own plane meets the prong's axis, along the common direction
    up = [float((o - p) @ n) / max(float(mean_n @ n), 0.2) for o, n in cands]
    share = [n for t, (_, n) in zip(up, cands) if t > max(up) - SHARED_MM]
    if len(share) == 1:
        return cands[int(np.argmax(up))]
    m = np.mean(share, axis=0)
    m = m / np.linalg.norm(m)
    return p + m * max(float((o - p) @ n) / max(float(m @ n), 0.2) for o, n in cands), m
