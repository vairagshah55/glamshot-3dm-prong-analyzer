"""Cut the metal to the shape of each stone, so every stone sits in its own seat instead of inside solid metal.

The cut is made in the smoothed distance field, after the prongs are rounded. Cutting first and rounding afterwards wears
away the thin part of a prong that reaches over the stone, which is the part that holds it."""
from __future__ import annotations
import numpy as np
import trimesh
import manifold3d as m3d
import vtk
from vtk.util import numpy_support as vn
from . import extend as ext
from .logging_setup import get_logger

log = get_logger()

GAP_MM = 0.02            # play around a stone whose seat has to be cut
FITTED_SHARE = 0.03      # less metal than this inside a stone: its seat is already modelled, only the bite is removed
EDGE_MM = 0.02           # softening of the edge where a seat meets the outside of the metal
CHIP_MM3 = 0.05          # loose bits smaller than this that a cut leaves behind are thrown away


def _stone_solid(mesh: trimesh.Trimesh):
    """Closed solid of a stone; an open or damaged stone mesh is replaced by its hull when that is a fair stand-in."""
    try:
        s = ext._solid(mesh)
        if s.volume() > 0:
            return s
    except Exception:
        pass
    hull = m3d.Manifold.hull_points(np.asarray(mesh.vertices, np.float32))
    return hull if hull.volume() > 0 and float(mesh.area) > 0.9 * hull.surface_area() else None


def plan(metal: m3d.Manifold, gem_meshes: list) -> tuple:
    """([(vertices, faces, gap)], stats) of the stones the metal reaches into."""
    cuts, share, skipped = [], [], 0
    for g in gem_meshes or []:
        if g is None or not len(g.faces):
            continue
        s = _stone_solid(g)
        if s is None:
            skipped += 1
            continue
        part = float((metal ^ s).volume()) / float(s.volume())
        if part < 1e-4:
            continue
        share.append(part)
        m = s.to_mesh()
        cuts.append((np.asarray(m.vert_properties, float)[:, :3], np.asarray(m.tri_verts, np.int64),
                     GAP_MM if part > FITTED_SHARE else 0.0))
    if skipped:
        log.warning("[seats] %d stone(s) have no closed shape; their seats were not cut", skipped)
    return cuts, {"seats_cut": len(cuts), "seats_skipped": skipped, "stone_filled_max": round(max(share, default=0.0), 3)}


def _distance(v, f, pts):
    """Signed distance to a closed stone, negative inside."""
    pd, p, ca = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    p.SetDataTypeToDouble()
    p.SetData(vn.numpy_to_vtk(np.ascontiguousarray(v, np.float64), deep=True))
    ca.SetData(vn.numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64), deep=True),
               vn.numpy_to_vtkIdTypeArray(np.ascontiguousarray(f, np.int64).ravel(), deep=True))
    pd.SetPoints(p)
    pd.SetPolys(ca)
    imp, out = vtk.vtkImplicitPolyDataDistance(), vtk.vtkDoubleArray()
    imp.SetInput(pd)
    out.SetNumberOfTuples(len(pts))
    imp.FunctionValue(vn.numpy_to_vtk(np.ascontiguousarray(pts, np.float64), deep=True), out)
    return vn.vtk_to_numpy(out).copy()


def cut_field(sdf: np.ndarray, cuts: list, lo: np.ndarray, voxel: float, idx_origin=None) -> list[int]:
    """Take the stones out of the metal in place. sdf is (Z, Y, X), negative inside the metal; its sample (0, 0, 0) is
    lattice point `idx_origin` of the grid that starts at lo. Returns the indices of the cuts that touched this block."""
    vx, o = float(voxel), np.zeros(3, int) if idx_origin is None else np.asarray(idx_origin, int)
    n = np.array(sdf.shape[::-1])
    hit = []
    for i, (v, f, gap) in enumerate(cuts):
        pad = gap + 2 * EDGE_MM + 2 * vx
        a = np.maximum(np.floor((v.min(0) - pad - lo) / vx).astype(int) - o, 0)
        b = np.minimum(np.ceil((v.max(0) + pad - lo) / vx).astype(int) + 1 - o, n)
        if np.any(a >= b):
            continue
        sub = sdf[a[2]:b[2], a[1]:b[1], a[0]:b[0]]
        k = np.argwhere(sub < 3 * vx)                                  # only where there is metal, or its surface is near
        if not len(k):
            continue
        cut = gap - _distance(v, f, lo + (o + a + k[:, ::-1]) * vx)    # > 0 inside the seat
        old = sub[tuple(k.T)].astype(float)
        soft = np.maximum(EDGE_MM - np.abs(cut - old), 0.0)
        sub[tuple(k.T)] = np.maximum(old, cut) + soft * soft / (4 * EDGE_MM)
        if (cut > old).any():
            hit.append(i)
    return hit


def drop_chips(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Remove loose bits a seat cut left behind; every real body stays."""
    lab = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    if lab.max() == 0:
        return mesh
    t = mesh.triangles
    vol = np.bincount(lab, np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6.0)
    keep = np.abs(vol) >= CHIP_MM3
    if keep.all() or not keep.any():
        return mesh
    log.info("[seats] dropped %d loose chip(s)", int((~keep).sum()))
    out = mesh.copy()
    out.update_faces(keep[lab])
    out.remove_unreferenced_vertices()
    return out
