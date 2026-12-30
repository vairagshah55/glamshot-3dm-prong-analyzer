"""Unified one-metal finishing pipeline (overshoot adaptation -> SDF smooth -> volume-preserving polish).

Zero new dependencies: uses `manifold3d` (Apache 2.0), `vtk` 9.6 (BSD-3, installed with cadquery-ocp),
and `scipy` (BSD). Produces a single watertight, seamlessly filleted, bore-cleaned metal solid matching the
hand-finished reference look (`Expected/`), while keeping gems crisp and untouched.
"""
from __future__ import annotations
import threading
import time
import numpy as np
import trimesh
import manifold3d as m3d
import vtk
from scipy import ndimage
from vtk.util import numpy_support as vn

from . import castle, extend as ext, nurbs_polish as npol, originals, part_ends, seats, shading, trimmer
from .logging_setup import get_logger

log = get_logger()
_SERIAL_VTK_LOCK = threading.Lock()   # VTK C++ filters are not safe to run concurrently across threads in one process


def _trimesh_to_vtk(m: trimesh.Trimesh, double: bool = False) -> vtk.vtkPolyData:
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    if double:
        pts.SetDataTypeToDouble()
        arr = np.ascontiguousarray(m.vertices, dtype=np.float64)
    else:
        arr = np.ascontiguousarray(m.vertices, dtype=np.float32)
    pts.SetData(vn.numpy_to_vtk(arr, deep=True))
    pd.SetPoints(pts)
    f = np.ascontiguousarray(m.faces, dtype=np.int64)
    offsets = np.arange(0, (len(f) + 1) * 3, 3, dtype=np.int64)
    conn = f.ravel()
    ca = vtk.vtkCellArray()
    ca.SetData(
        vn.numpy_to_vtkIdTypeArray(offsets, deep=True),
        vn.numpy_to_vtkIdTypeArray(conn, deep=True),
    )
    pd.SetPolys(ca)
    return pd


def _vtk_to_trimesh(pd: vtk.vtkPolyData) -> trimesh.Trimesh:
    verts = vn.vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float64)
    ca = pd.GetPolys()
    conn = vn.vtk_to_numpy(ca.GetConnectivityArray()).astype(np.int64)
    faces = conn.reshape(-1, 3)
    return trimesh.Trimesh(verts, faces, process=False)


def _rasterize_occ_extent(mesh, global_origin: np.ndarray, ext6, voxel: float) -> np.ndarray:
    """Scanline voxelization on a canonical global lattice: `global_origin` stays fixed across tiles while
    `ext6 = (x0, x1, y0, y1, z0, z1)` selects the integer sub-extent. Guarantees identical inside/outside
    answers in overlapping tile regions."""
    pd = mesh if isinstance(mesh, vtk.vtkPolyData) else _trimesh_to_vtk(mesh, double=True)
    x0, x1, y0, y1, z0, z1 = (int(v) for v in ext6)
    sten = vtk.vtkPolyDataToImageStencil()
    sten.SetInputData(pd)
    sten.SetOutputOrigin(float(global_origin[0]), float(global_origin[1]), float(global_origin[2]))
    sten.SetOutputSpacing(float(voxel), float(voxel), float(voxel))
    sten.SetOutputWholeExtent(x0, x1, y0, y1, z0, z1)
    sten.SetTolerance(1e-5)
    sten.Update()

    ones = vtk.vtkImageData()
    ones.SetOrigin(float(global_origin[0]), float(global_origin[1]), float(global_origin[2]))
    ones.SetSpacing(float(voxel), float(voxel), float(voxel))
    ones.SetExtent(x0, x1, y0, y1, z0, z1)
    ones.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    ones.GetPointData().GetScalars().Fill(1)

    i2s = vtk.vtkImageStencil()
    i2s.SetInputData(ones)
    i2s.SetStencilConnection(sten.GetOutputPort())
    i2s.ReverseStencilOff()
    i2s.SetBackgroundValue(0)
    i2s.Update()
    return vn.vtk_to_numpy(i2s.GetOutput().GetPointData().GetScalars()).reshape(
        z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1
    ).astype(bool)


def _rasterize_occ(mesh: trimesh.Trimesh, origin: np.ndarray, dims: np.ndarray, voxel: float) -> np.ndarray:
    """Fast C++ scanline voxelization of a closed mesh -> bool array shaped (Z, Y, X). `mesh` may be a trimesh or an
    already converted vtkPolyData."""
    return _rasterize_occ_extent(mesh, origin, (0, int(dims[0]) - 1, 0, int(dims[1]) - 1, 0, int(dims[2]) - 1), voxel)


def _vtk_edt(binary_mask: np.ndarray, voxel: float) -> np.ndarray:
    """Fast C++ Saito Euclidean distance transform (distances from 0-voxels to nearest non-zero voxel? Wait:
    vtkImageEuclideanDistance computes distance from non-zero background to zero-valued objects!)."""
    img = vtk.vtkImageData()
    dz, dy, dx = binary_mask.shape
    img.SetDimensions(dx, dy, dz)
    img.SetSpacing(voxel, voxel, voxel)
    arr = vn.numpy_to_vtk(np.ascontiguousarray(binary_mask, dtype=np.uint8).ravel(order="C"), deep=True)
    img.GetPointData().SetScalars(arr)
    ed = vtk.vtkImageEuclideanDistance()
    ed.SetInputData(img)
    ed.SetAlgorithmToSaito()
    ed.SetConsiderAnisotropy(False)
    ed.InitializeOn()
    ed.Update()
    sq = vn.vtk_to_numpy(ed.GetOutput().GetPointData().GetScalars()).reshape(dz, dy, dx)
    return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32) * float(voxel)


def _choose_voxel(lo: np.ndarray, hi: np.ndarray, requested: float, max_voxels: float = 95e6) -> float:
    span = np.maximum(hi - lo, 1e-3)
    v = float(requested)
    while np.prod(np.ceil(span / v) + 1) > max_voxels and v < 0.12:
        v *= 1.12
    return round(v, 4)


def _clamp_bores(sdf: np.ndarray, bores: list[dict], lo: np.ndarray, dims: np.ndarray, voxel: float,
                 idx_origin: np.ndarray | None = None) -> int:
    """Clamp SDF inside open azur bores using canonical float64 global lattice coordinates so overlapping tiles agree bit-for-bit."""
    vx = float(voxel)
    ox, oy, oz = (0, 0, 0) if idx_origin is None else (int(idx_origin[0]), int(idx_origin[1]), int(idx_origin[2]))
    xs = float(lo[0]) + (ox + np.arange(int(dims[0]), dtype=np.float64)) * vx
    ys = float(lo[1]) + (oy + np.arange(int(dims[1]), dtype=np.float64)) * vx
    zs = float(lo[2]) + (oz + np.arange(int(dims[2]), dtype=np.float64)) * vx
    clamped = 0
    for b in bores:
        n = np.asarray(b["normal"], dtype=np.float64)
        c = np.asarray(b["center"], dtype=np.float64) + n * float(b["girdle_h"])
        r_keep = float(b["r_bore"] - 0.01)
        pad_b = r_keep + 0.25
        p0 = c + n * float(b["h_bot"])
        p1 = c + n * float(b["h_top"])
        blo = np.minimum(p0, p1) - pad_b
        bhi = np.maximum(p0, p1) + pad_b
        ix0 = max(0, int(np.floor((blo[0] - lo[0]) / vx)) - ox)
        ix1 = min(int(dims[0]), int(np.ceil((bhi[0] - lo[0]) / vx)) + 1 - ox)
        iy0 = max(0, int(np.floor((blo[1] - lo[1]) / vx)) - oy)
        iy1 = min(int(dims[1]), int(np.ceil((bhi[1] - lo[1]) / vx)) + 1 - oy)
        iz0 = max(0, int(np.floor((blo[2] - lo[2]) / vx)) - oz)
        iz1 = min(int(dims[2]), int(np.ceil((bhi[2] - lo[2]) / vx)) + 1 - oz)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue
        Z, Y, X = np.meshgrid(zs[iz0:iz1], ys[iy0:iy1], xs[ix0:ix1], indexing="ij")
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        along = dx * n[0] + dy * n[1] + dz * n[2]
        px, py, pz = dx - along * n[0], dy - along * n[1], dz - along * n[2]
        rad = np.sqrt(px * px + py * py + pz * pz)
        # Leave 0.05 mm inside both ends so rims stay softly rounded while the bore interior stays dead-round
        in_h = (along >= float(b["h_bot"]) + 0.05) & (along <= float(b["h_top"]) - 0.05)
        sub = sdf[iz0:iz1, iy0:iy1, ix0:ix1]
        sub[in_h] = np.maximum(sub[in_h], (r_keep - rad[in_h]).astype(np.float32))
        clamped += 1
    return clamped


def _clamp_gems(sdf: np.ndarray, sdf_before: np.ndarray, gem_meshes: list[trimesh.Trimesh], lo: np.ndarray,
                dims: np.ndarray, voxel: float, idx_origin: np.ndarray | None = None,
                gem_pds: list | None = None) -> int:
    """Keep rounded metal from swelling further into faceted stones than the original seat cutout,
    without carving jagged voxel bites out of existing contact seats. Uses canonical global lattice
    extents so overlapping tiles produce identical gem masks."""
    vx = float(voxel)
    ox, oy, oz = (0, 0, 0) if idx_origin is None else (int(idx_origin[0]), int(idx_origin[1]), int(idx_origin[2]))
    kept = 0
    for gi, gm in enumerate(gem_meshes):
        if gm is None or not len(gm.faces):
            continue
        try:
            glo, ghi = gm.bounds
            pad = 0.15
            ix0 = max(0, int(np.floor((glo[0] - pad - lo[0]) / vx)) - ox)
            ix1 = min(int(dims[0]), int(np.ceil((ghi[0] + pad - lo[0]) / vx)) + 1 - ox)
            iy0 = max(0, int(np.floor((glo[1] - pad - lo[1]) / vx)) - oy)
            iy1 = min(int(dims[1]), int(np.ceil((ghi[1] + pad - lo[1]) / vx)) + 1 - oy)
            iz0 = max(0, int(np.floor((glo[2] - pad - lo[2]) / vx)) - oz)
            iz1 = min(int(dims[2]), int(np.ceil((ghi[2] + pad - lo[2]) / vx)) + 1 - oz)
            if ix1 - ix0 < 1 or iy1 - iy0 < 1 or iz1 - iz0 < 1:
                continue
            ext6 = (ox + ix0, ox + ix1 - 1, oy + iy0, oy + iy1 - 1, oz + iz0, oz + iz1 - 1)
            src = gem_pds[gi] if (gem_pds is not None and gem_pds[gi] is not None) else gm
            g_occ = _rasterize_occ_extent(src, lo, ext6, vx)
            if not g_occ.any():
                continue
            g_sub = sdf[iz0:iz1, iy0:iy1, ix0:ix1]
            g_ref = sdf_before[iz0:iz1, iy0:iy1, ix0:ix1]
            g_sub[g_occ] = np.maximum(g_sub[g_occ], g_ref[g_occ])
            kept += 1
        except Exception:
            continue
    return kept


_DIST: dict = {}          # per worker process only: the metal whose distance is asked for


def _dist_init(v, f) -> None:
    _DIST["of"] = trimesh.Trimesh(v, f, process=False)
    _DIST["imp"] = None


def _dist_chunk(pts: np.ndarray) -> np.ndarray:
    if _DIST["imp"] is None:
        _DIST["imp"] = vtk.vtkImplicitPolyDataDistance()
        _DIST["imp"].SetInput(_trimesh_to_vtk(_DIST["of"]))
    out = vtk.vtkDoubleArray()
    out.SetNumberOfTuples(len(pts))
    _DIST["imp"].FunctionValue(vn.numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float64), deep=False), out)
    return np.abs(vn.vtk_to_numpy(out))


def _exact_distance(mesh: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    """Unsigned distance of every point to the surface; big jobs are shared by worker processes (the result is the same)."""
    from .resources import worker_count
    n = worker_count() if len(pts) > 300000 else 0
    if n >= 2:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(n, initializer=_dist_init, initargs=(np.asarray(mesh.vertices), np.asarray(mesh.faces))) as ex:
                return np.concatenate(list(ex.map(_dist_chunk, np.array_split(pts, n * 4))))
        except Exception as e:
            log.warning("[surface_polish] distance workers failed (%s); going on with one", e)
    with _SERIAL_VTK_LOCK:
        _dist_init(mesh.vertices, mesh.faces)
        try:
            return _dist_chunk(pts).copy()
        finally:
            _DIST.clear()


def _refine_narrow_band_exact_sdf(sdf: np.ndarray, occ: np.ndarray, mesh: trimesh.Trimesh,
                                  lo: np.ndarray, voxel: float, band_mm: float) -> int:
    """Replace binary-voxel EDT distances inside |sdf| <= band_mm with exact C++ triangle-surface distances
    (vtkImplicitPolyDataDistance). Removes ±0.5-voxel staircase / moiré zebra stripes on curved & flat walls
    while preserving robust scanline occupancy signs."""
    mask = np.abs(sdf) <= float(band_mm)
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return 0
    pts = np.empty((len(idx), 3), dtype=np.float64)
    pts[:, 0] = lo[0] + idx[:, 2] * voxel
    pts[:, 1] = lo[1] + idx[:, 1] * voxel
    pts[:, 2] = lo[2] + idx[:, 0] * voxel
    sdf[mask] = (np.where(occ[mask], -1.0, 1.0) * _exact_distance(mesh, pts)).astype(np.float32)
    return int(len(idx))


def _settle(m: trimesh.Trimesh, sdf: np.ndarray, lo: np.ndarray, voxel: float):
    """Thinning the mesh out leaves its points a few thousandths of a millimetre beside the smooth field they came from,
    which shows as streaks in the reflections. Pull them back onto it. Returns (mesh, unit normals taken from the field).
    At sharp creases (the edge of a stone seat) the field itself is jagged: there the points and their normals stay."""
    C = ndimage.spline_filter(sdf, order=3, output=np.float32)
    V = np.asarray(m.vertices, float)

    def at(P):
        return ndimage.map_coordinates(C, ((P - lo) / voxel)[:, ::-1].T, order=3, prefilter=False, mode="nearest")

    def slope(P):
        e = 0.25 * voxel * np.eye(3)
        return np.stack([at(P + e[k]) - at(P - e[k]) for k in range(3)], 1) / (0.5 * voxel)

    def unit(g):
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    around = sum(unit(slope(V + s * voxel * np.eye(3)[k])) for k in range(3) for s in (-1, 1)) / 6.0
    calm = np.clip((np.linalg.norm(around, axis=1) - 0.88) / 0.07, 0.0, 1.0)[:, None]
    P = V.copy()
    for _ in range(3):
        g = slope(P)
        P += np.clip(-(at(P) / np.maximum((g * g).sum(1), 0.25))[:, None] * g, -0.01, 0.01)
    calm = np.where(np.linalg.norm(P - V, axis=1, keepdims=True) < 0.02, calm, 0.0)
    out = trimesh.Trimesh(V + calm * (P - V), np.asarray(m.faces), process=False)
    own = np.asarray(out.vertex_normals)
    n = unit(slope(out.vertices))
    calm = np.where((n * own).sum(1, keepdims=True) > 0.7, calm, 0.0)
    return out, unit(calm * n + (1.0 - calm) * own)


def _groove_preserving_smooth(sdf_raw: np.ndarray, voxel: float, sigma_mm: float,
                              groove_sigma_mm: float = 0.022) -> np.ndarray:
    """Smooth convex tips, sharp outer edges, and wide structural seams (full `sigma_mm`) while preserving
    deep narrow ridges/grooves/divider slits (only gentle `groove_sigma_mm` rounding at the bottom).

    Uses the smoothed SDF gradient magnitude |∇ G(sdf_raw)|: flat walls (~1.0), convex tips (sdf_full >= sdf_mild),
    and wide 90° structural joins (~0.75-0.99) keep full filleting, whereas opposing walls across a narrow
    air gap cancel gradients (< 0.74) so filling metal is suppressed cleanly for any jewelry geometry.
    """
    sdf_full = ndimage.gaussian_filter(sdf_raw, sigma=max(sigma_mm / voxel, 0.7), mode="nearest")
    if groove_sigma_mm <= 0 or groove_sigma_mm >= sigma_mm:
        return sdf_full
    sdf_mild = ndimage.gaussian_filter(sdf_raw, sigma=max(groove_sigma_mm / voxel, 0.35), mode="nearest")
    sdf_g = ndimage.gaussian_filter(sdf_raw, sigma=max(0.052 / voxel, 0.6), mode="nearest")
    gz, gy, gx = np.gradient(sdf_g, voxel)
    del sdf_g
    g_mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    del gx, gy, gz
    w = np.clip((0.74 - g_mag) / 0.22, 0.0, 1.0).astype(np.float32)
    del g_mag
    # Dilate slightly so the groove bottom and inner side walls stay crisp, then feather C1 smoothly
    w = np.maximum(w, ndimage.maximum_filter(w, size=3))
    w = np.clip(ndimage.gaussian_filter(w, sigma=max(0.03 / voxel, 0.4), mode="nearest"), 0.0, 1.0)
    fill = np.maximum(sdf_mild - sdf_full, 0.0)
    del sdf_mild
    sdf_full += w * fill
    del w, fill
    return sdf_full


def _strip_thin_bridges(occ: np.ndarray, voxel: float, min_thickness_mm: float = 0.11) -> np.ndarray:
    """Euclidean morphological opening removing fused hair-thin wire strands (< min_thickness_mm thick)
    so SDF voxelization never turns a stray bridge wire into stubby cones."""
    r = 0.5 * float(min_thickness_mm)
    d_in = _vtk_edt(occ, voxel)
    core = d_in >= r
    del d_in
    if not core.any():
        return occ
    d_core = _vtk_edt(~core, voxel)
    del core
    return occ & (d_core <= r + 0.01)


_TILE: dict = {}          # per worker process ONLY: read-only inputs for ProcessPoolExecutor


def _make_tile_ctx(raw: trimesh.Trimesh, gem_meshes: list, bores: list, prm: dict) -> dict:
    gems = gem_meshes or []
    gem_pds = [_trimesh_to_vtk(g, double=True) if (g is not None and len(g.faces)) else None for g in gems]
    return {**prm, "raw_pd": _trimesh_to_vtk(raw, double=True), "gems": gems, "gem_pds": gem_pds, "bores": bores or []}


def _tile_init(raw: trimesh.Trimesh, gem_meshes: list, bores: list, prm: dict) -> None:
    _TILE.clear()
    _TILE.update(_make_tile_ctx(raw, gem_meshes, bores, prm))


def _tile_compute(ab, ctx: dict | None = None) -> tuple | None:
    """One tile: canonical-grid occupancy with padding -> smooth -> canonical clamps -> flying-edges on core samples.
    Pass `ctx` directly for serial calls (thread-safe across concurrent FastAPI requests); worker processes pass None
    and read their own process-local `_TILE`.
    Returns (vertices, faces, bore ids clamped, gem ids clamped, seat ids cut) or None when the tile holds no surface."""
    a, b = (np.asarray(x, dtype=int) for x in ab)
    c = _TILE if ctx is None else ctx
    vx, P, lo = float(c["vx"]), int(c["P"]), c["lo"]
    c_lo = lo + a * vx
    idx_orig = a - P
    idx_end = b + P
    t_dims = (idx_end - idx_orig) + 1
    ext6 = (int(idx_orig[0]), int(idx_end[0]), int(idx_orig[1]), int(idx_end[1]), int(idx_orig[2]), int(idx_end[2]))
    occ = _rasterize_occ_extent(c["raw_pd"], lo, ext6, vx)
    if not occ.any() or occ.all():
        return None
    d_out, d_in = _vtk_edt(~occ, vx), _vtk_edt(occ, vx)
    del occ
    sdf_raw = np.clip(d_out - d_in, -c["clip"], c["clip"]).astype(np.float32)
    del d_out, d_in
    sdf = _groove_preserving_smooth(sdf_raw, vx, c["sigma"], c["groove"])
    bore_hit = [i for i, bo in enumerate(c["bores"]) if _clamp_bores(sdf, [bo], lo, t_dims, vx, idx_origin=idx_orig)]
    gem_hit = [i for i, gm in enumerate(c["gems"]) if _clamp_gems(sdf, sdf_raw, [gm], lo, t_dims, vx, idx_origin=idx_orig, gem_pds=[c["gem_pds"][i]])]
    del sdf_raw
    seat_hit = seats.cut_field(sdf, c["seat_cuts"], lo, vx, idx_origin=idx_orig) if c.get("seat_cuts") else []
    nx, ny, nz = (b - a) + 1
    core = np.ascontiguousarray(sdf[P:P + nz, P:P + ny, P:P + nx])
    del sdf
    img = vtk.vtkImageData()
    img.SetSpacing(vx, vx, vx)
    img.SetOrigin(float(c_lo[0]), float(c_lo[1]), float(c_lo[2]))
    img.SetDimensions(int(nx), int(ny), int(nz))
    img.GetPointData().SetScalars(vn.numpy_to_vtk(core.ravel(order="C"), deep=True, array_type=vtk.VTK_FLOAT))
    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.Update()
    if not fe.GetOutput().GetNumberOfCells():
        return None
    m = _vtk_to_trimesh(fe.GetOutput())
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), bore_hit, gem_hit, seat_hit


def _tile_workers(P: int, n_t: int) -> int:
    """Parallel tile workers the free memory allows (a fine tile needs about 44 bytes per padded voxel)."""
    import os
    try:
        import psutil
        avail = psutil.virtual_memory().available / 2 ** 30
    except Exception:
        return 1
    per = ((n_t + 2 * P + 1) ** 3) * 44 / 2 ** 30 + 0.4
    return int(max(1, min(8, (os.cpu_count() or 2) - 1, (avail - 0.6) // per)))


def _tiled_isosurface(raw: trimesh.Trimesh, lo: np.ndarray, hi: np.ndarray, vx: float, sigma_mm: float,
                      groove_sigma_mm: float, bores: list, gem_meshes: list | None, tile_mm: float = 4.0,
                      clip_mm: float = 0.35, workers: int | None = None, seat_cuts: list | None = None) -> tuple[vtk.vtkPolyData, dict]:
    """Zero level set of the smoothed signed-distance field of `raw` on ONE global lattice of spacing `vx`, built tile
    by tile so a very fine voxel (0.02 mm) fits in memory, tiles with no metal surface cost nothing, and tiles run in
    parallel worker processes when memory allows.

    Why: on thin plates (castle walls, ~0.17 mm) a 0.04 mm lattice leaves sawtooth rims; 0.02 mm does not, while a
    single 0.02 mm grid over the whole ring would need ~500 M voxels.

    Seams: neighbouring tiles share the sample plane between them, and each tile is computed with enough padding
    (blur support + clip band) that the field on that plane is identical from both sides. Flying-edges therefore
    produces identical vertices on the plane and the tiles weld into one watertight surface.
    The signed distance is clipped to +-clip_mm (the Gaussian only ever needs values near the surface), which is what
    makes the padding finite. No exact-distance refinement: at this voxel size it changes nothing visible."""
    # Shift the lattice by a fixed fraction of a voxel per axis. CAD models are full of faces on round-number planes
    # (flat stem ends, flat bottoms); if such a plane lies exactly on a sample plane, whether the samples there count as
    # inside depends on float rounding of each tile's own origin, the neighbouring tiles disagree, and the seam opens
    # into a hole. Off the sample planes by a quarter voxel or so, every tile gives the same answer.
    lo = lo - vx * np.array([0.2713, 0.3719, 0.4241])
    dims = np.ceil((hi - lo) / vx).astype(int) + 1                       # samples per axis (x, y, z)
    n_t = max(8, int(round(tile_mm / vx)))                               # cells per tile edge
    P = int(np.ceil((4.0 * sigma_mm + clip_mm + 0.15) / vx))             # padding in samples: blur support + clip band
    tri = np.asarray(raw.triangles)
    tmin, tmax = tri.min(axis=1), tri.max(axis=1)
    near = clip_mm + 0.1
    jobs, skipped = [], 0
    for ax in range(0, dims[0] - 1, n_t):
        for ay in range(0, dims[1] - 1, n_t):
            for az in range(0, dims[2] - 1, n_t):
                a = np.array([ax, ay, az])
                b = np.minimum(a + n_t, dims - 1)                        # last core sample of the tile (shared with the next)
                if np.any(np.all((tmax >= lo + a * vx - near) & (tmin <= lo + b * vx + near), axis=1)):
                    jobs.append((a, b))
                else:
                    skipped += 1
    prm = dict(vx=vx, P=P, lo=lo, sigma=sigma_mm, groove=groove_sigma_mm, clip=clip_mm, seat_cuts=seat_cuts or [])
    gems = [g for g in (gem_meshes or [])]
    w = _tile_workers(P, n_t) if workers is None else int(workers)
    w = max(1, min(w, len(jobs)))
    if w > 1 and len(jobs) > 2:
        from concurrent.futures import ProcessPoolExecutor
        log.info("[surface_polish] %d tiles on %d worker processes", len(jobs), w)
        with ProcessPoolExecutor(w, initializer=_tile_init, initargs=(raw, gems, bores, prm)) as ex:
            results = list(ex.map(_tile_compute, jobs, chunksize=1))
    else:
        with _SERIAL_VTK_LOCK:
            ctx = _make_tile_ctx(raw, gems, bores, prm)
            results = [_tile_compute(j, ctx=ctx) for j in jobs]
    pieces = [r for r in results if r is not None]
    if not pieces:
        raise ValueError("tiled smoothing produced no surface")
    off = np.cumsum([0] + [len(p[0]) for p in pieces[:-1]])
    V = np.vstack([p[0] for p in pieces])
    F = np.vstack([p[1] + o for p, o in zip(pieces, off)])
    with _SERIAL_VTK_LOCK:
        cl = vtk.vtkCleanPolyData()                                          # weld the identical seam vertices
        cl.SetInputData(_trimesh_to_vtk(trimesh.Trimesh(V, F, process=False), double=True))
        cl.SetToleranceIsAbsolute(True)
        cl.SetAbsoluteTolerance(1e-5)
        cl.ConvertLinesToPointsOff()
        cl.ConvertPolysToLinesOff()
        cl.ConvertStripsToPolysOff()
        cl.Update()
        out_pd = cl.GetOutput()
    return out_pd, {"tiles": len(pieces), "tiles_skipped": skipped + len(results) - len(pieces), "workers": w,
                            "bores_clamped": len({i for p in pieces for i in p[2]}),
                            "gems_clamped": len({i for p in pieces for i in p[3]}),
                            "seats_cut": len({i for p in pieces for i in p[4]})}


def _edge_topology(m: trimesh.Trimesh) -> tuple[int, int]:
    """(open_edges, nonmanifold_edges) of `m`."""
    if not len(m.faces):
        return 0, 0
    _, cnt = np.unique(m.edges_sorted, axis=0, return_counts=True)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


def _signed_volume(m: trimesh.Trimesh) -> float:
    if not len(m.faces):
        return 0.0
    t = np.asarray(m.vertices, np.float64)[np.asarray(m.faces, np.int64)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def _ensure_outward(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Guarantee consistent, outward-pointing winding for both closed and open meshes."""
    if not len(m.faces):
        return m
    if not m.is_winding_consistent:
        trimesh.repair.fix_normals(m)
    if _signed_volume(m) < 0:
        m.invert()
    return m


def _unfold_triangles(m: trimesh.Trimesh, max_deg: float = 110.0, rounds: int = 15) -> tuple[trimesh.Trimesh, int]:
    """Relax vertices around folded/inverted cap triangles (dihedral > max_deg, commonly left behind by
    vtkQuadricDecimation) toward their 1-ring centroid. Preserves volume to ~1e-5 mm3 while removing
    120-177 deg folds that poison QuadriFlow's cross-field solver."""
    if not len(m.faces):
        return m, 0
    thr = np.radians(max_deg)
    V = np.asarray(m.vertices, np.float64).copy()
    F = np.asarray(m.faces, np.int64)
    src_e = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    dst_e = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    did = 0
    for _ in range(rounds):
        tmp = trimesh.Trimesh(V, F, process=False)
        bad = tmp.face_adjacency_angles > thr
        if not bad.any():
            break
        bf = np.unique(tmp.face_adjacency[bad].ravel())
        bv = np.unique(F[bf].ravel())
        bset = np.zeros(len(V), bool)
        bset[bv] = True
        mask = bset[src_e]
        s, t = src_e[mask], dst_e[mask]
        deg = np.bincount(s, minlength=len(V))
        acc = np.zeros_like(V)
        np.add.at(acc, s, V[t])
        ok = bset & (deg > 0)
        V[ok] = V[ok] + 0.5 * (acc[ok] / deg[ok, None] - V[ok])
        did += 1
    if did == 0:
        return m, 0
    return trimesh.Trimesh(V, F, process=False), did


def _repair_watertight(m: trimesh.Trimesh, rounds: int = 4) -> tuple[trimesh.Trimesh, bool]:
    """Marching cubes can leave a handful of open or 3-way edges where a thin feature is about one voxel wide. One such
    flaw makes the whole shell fail later steps (the NURBS conversion keeps only watertight shells), so drop the
    smallest extra face on each 3-way edge and fill the holes. Typically a few edges out of ~360 000 triangles."""
    for _ in range(rounds):
        if m.is_watertight:
            return m, True
        _, inv, cnt = np.unique(m.edges_sorted, axis=0, return_inverse=True, return_counts=True)
        inv = np.asarray(inv).ravel()
        drop = set()
        for ei in np.where(cnt > 2)[0]:
            fs = np.where(inv == ei)[0] // 3
            drop.update(fs[np.argsort(m.area_faces[fs])[:-2]].tolist())
        if drop:
            keep = np.ones(len(m.faces), bool)
            keep[list(drop)] = False
            m.update_faces(keep)
            m.remove_unreferenced_vertices()
        trimesh.repair.fill_holes(m)
    return m, bool(m.is_watertight)


def unify_and_smooth(
    metal_meshes: list[trimesh.Trimesh],
    gem_frames: list,
    gem_meshes: list[trimesh.Trimesh] | None = None,
    voxel: float = 0.036,
    sigma_mm: float = 0.078,
    max_faces: int = 360000,
    trim_retainers: bool = True,
    static_meshes: list[trimesh.Trimesh] | None = None,
    drop_thin_strands: bool = False,
    protect_meshes: list[trimesh.Trimesh] | None = None,
    tile_mm: float | None = None,
    retainer_heights: list | None = None,
    cut_seats: bool = False,
    original_surfaces: list | None = None,
    blend_ends: bool = True,
) -> tuple[trimesh.Trimesh, dict]:
    """Merge all metal -> remove overshoots (bores & excess boxy retainers) -> SDF smooth joins/edges/walls
    -> clamp bores & gems -> extract watertight smooth mesh with volume-preserving WindowedSinc polish.

    retainer_heights: per stone, the wanted height (mm above the girdle) of the small prongs cut from the band around it,
    or None for castle.castle_height(). Those prongs get one dome each (see app/castle.py).

    original_surfaces: [(Rhino geometry, mesh in mm, scale to mm)] of the parts. Metal that only had to stay as it was is put
    back onto these exact surfaces afterwards (see app/originals.py).

    blend_ends: where a part ends as a small step on a level neighbour, let it run in smoothly (see app/part_ends.py).

    cut_seats: take the shape of every stone out of the metal (see app/seats.py), after the smoothing.

    protect_meshes: closed prong solids that reshaping those small prongs must never cut (a prong can stand right next to
    a castle wall; notching its stem makes the smoothing sag it). Bore cuts are NOT protected: prong metal poking into a bore is still removed.

    tile_mm: when set, the smoothing field is built tile by tile (see _tiled_isosurface) at exactly `voxel`, with no
    voxel-count cap. Use voxel=0.02 for clean thin-plate rims. None keeps the single-grid path (voxel auto-coarsened)."""
    t0 = time.time()
    if tile_mm and drop_thin_strands:                  # the strand filter needs one global grid
        log.info("[surface_polish] thin-strand removal needs the single-grid path; tiled fine voxels are off for this run")
        tile_mm = None
    solids, loose = [], []
    for m in metal_meshes:
        if m is None or not len(m.faces):
            continue
        try:
            solids.append(ext._solid(m))
        except Exception:
            loose.append(m)
    if not solids:
        raise ValueError("no closed metal solids to merge and smooth")
    fused = m3d.Manifold.batch_boolean(solids, m3d.OpType.Add) if len(solids) > 1 else solids[0]
    raw = ext._drop_voids(trimmer._from_manifold(fused))
    log.info("[surface_polish] 1/5 fused %d/%d metal parts (loose=%d) in %.2fs -> %d tris",
             len(solids), len(metal_meshes), len(loose), time.time() - t0, len(raw.faces))

    # Stage 2: Overshoot removal / surface adaptation FIRST (before rounding & smoothing!)
    t1 = time.time()
    bores = npol.detect_bores(raw, gem_frames) if gem_frames else []
    cuts = []
    for b in bores:
        if not b["has_intrusion"]:
            continue
        r_cut = max(b["r_bore"] - 0.005, 0.15)
        length = float(b["h_top"] - b["h_bot"])
        if length <= 0.1:
            continue
        cyl = m3d.Manifold.cylinder(length, r_cut, r_cut, 48)
        R = trimmer._rotation_z_to(b["normal"])
        origin = b["center"] + b["normal"] * (b["girdle_h"] + b["h_bot"])
        cuts.append(cyl.transform(np.hstack([R, origin.reshape(3, 1)])))
    ret_trimmed = ret_domed = 0
    tool = tips = None
    if trim_retainers and gem_frames:
        # Inspect ONLY STATIC bodies when `static_meshes` is passed (even if empty `[]`!) so standalone
        # round/shared prongs (e.g. eternity bands) are never mistaken for flat boxy castle walls and chopped down.
        if static_meshes is not None:
            valid_st = [m for m in static_meshes if m is not None and len(m.faces)]
            ret_src = trimesh.util.concatenate(valid_st) if valid_st else None
        else:
            ret_src = raw
        rzones = npol._retainer_zones(ret_src, gem_frames, retainer_heights) if (ret_src is not None and len(ret_src.faces)) else []
        rzones = [z for z in rzones if z["small"] or z["trim"]]
        body = fused
        if rzones and static_meshes is not None:           # look for castle prongs in the bodies only, not in the prong parts
            closed = []
            for m in valid_st:
                try:
                    closed.append(ext._solid(m))
                except Exception:
                    log.warning("[surface_polish] an open body part could not be checked for castle prongs")
            body = m3d.Manifold.batch_boolean(closed, m3d.OpType.Add) if closed else None
        if rzones and body is not None:
            tool, tips, ret_domed = castle.dome_tools(body, rzones, gem_frames, sigma_mm)
            ret_trimmed = len(rzones) if tool is not None else 0
    bores_cut = len(cuts)
    unprotected_prongs = 0
    if tool is not None:
        keep = []
        for pi, pm in enumerate(protect_meshes or []):
            try:
                if pm is not None and len(pm.faces):
                    keep.append(ext._solid(pm))
            except Exception as e:
                unprotected_prongs += 1
                log.warning("[surface_polish] prong #%d could not be protected from retainer trim: %s", pi, e)
        if keep:
            tool = tool - (m3d.Manifold.batch_boolean(keep, m3d.OpType.Add) if len(keep) > 1 else keep[0])
        fused = fused - tool
        if tips is not None:
            fused = fused + tips                       # bores are cut afterwards, so a dome can never close one
        raw = ext._drop_voids(trimmer._from_manifold(fused))
    if cuts:
        fused = fused - m3d.Manifold.batch_boolean(cuts, m3d.OpType.Add)
        raw = ext._drop_voids(trimmer._from_manifold(fused))
    seat_stats = {"seats_cut": 0, "seats_skipped": 0}
    seat_cuts = []
    if cut_seats and gem_meshes:
        try:
            seat_cuts, seat_stats = seats.plan(fused, gem_meshes)
        except Exception as e:
            log.warning("[surface_polish] stone seats were not cut: %s", e)
            seat_stats = {"seats_cut": 0, "seats_skipped": len(gem_meshes)}
    log.info("[surface_polish] 2/5 overshoot cleanup in %.2fs | bores=%d cut=%d retainers=%d (prongs domed %d) seats_cut=%d unprotected_prongs=%d",
             time.time() - t1, len(bores), bores_cut, ret_trimmed, ret_domed, seat_stats["seats_cut"], unprotected_prongs)

    t1 = time.time()
    ends, body = None, raw                             # `raw` stays as it is: it tells later which surfaces are original
    if blend_ends:
        try:
            ends = part_ends.find(raw, [m for m in metal_meshes if m is not None and len(m.faces)])
            if ends is not None:
                body = part_ends.blend(raw, ends)
        except Exception as e:                         # the steps are then only rounded, as before
            log.exception("[surface_polish] part ends were not blended: %s", e)
            ends, body = None, raw
        log.info("[surface_polish] part ends checked in %.2fs | %s", time.time() - t1, 
                 "blended (place, step in mm): %s" % [(x["at"], x["step_mm"]) for x in ends["ends"]] if ends else "no small steps found")

    # Stage 3: High-res exact narrow-band SDF + Gaussian curvature smoothing
    t2 = time.time()
    field = None                                       # the smoothed field, when it is one grid over the whole ring
    pad = max(0.36, sigma_mm * 4.5)
    lo, hi = raw.bounds[0] - pad, raw.bounds[1] + pad
    if tile_mm:
        vx = float(voxel)
        iso_poly, tstat = _tiled_isosurface(body, lo, hi, vx, sigma_mm, 0.022, bores, gem_meshes, tile_mm=float(tile_mm),
                                             seat_cuts=seat_cuts)
        exact_vox, bores_clamped, gems_clamped = 0, tstat["bores_clamped"], tstat["gems_clamped"]
        if seat_cuts:
            seat_stats["seats_cut"] = tstat["seats_cut"]
        log.info("[surface_polish] 3/5 tiled SDF smooth in %.2fs | voxel=%.4fmm tiles=%d (skipped %d) workers=%d sigma=%.3fmm bores_clamped=%d gems_clamped=%d",
                 time.time() - t2, vx, tstat["tiles"], tstat["tiles_skipped"], tstat["workers"], sigma_mm, bores_clamped, gems_clamped)
        t3 = time.time()
    else:
        vx = _choose_voxel(lo, hi, voxel)
        dims = np.ceil((hi - lo) / vx).astype(int) + 1
        occ = _rasterize_occ(body, lo, dims, vx)
        if drop_thin_strands:
            occ = _strip_thin_bridges(occ, vx)
        # _vtk_edt computes distance from 1-voxels to nearest 0-voxel:
        # outside distance = edt(~occ), inside distance = edt(occ)
        d_out = _vtk_edt(~occ, vx)
        d_in = _vtk_edt(occ, vx)
        sdf_raw = d_out - d_in
        del d_out, d_in
        band_mm = max(0.18, 2.5 * sigma_mm)
        exact_vox = _refine_narrow_band_exact_sdf(sdf_raw, occ, body, lo, vx, band_mm)
        del occ
        sdf = _groove_preserving_smooth(sdf_raw, vx, sigma_mm, groove_sigma_mm=0.022)
        bores_clamped = _clamp_bores(sdf, bores, lo, dims, vx) if bores else 0
        gems_clamped = _clamp_gems(sdf, sdf_raw, gem_meshes, lo, dims, vx) if gem_meshes else 0
        del sdf_raw
        if seat_cuts:
            seat_stats["seats_cut"] = len(seats.cut_field(sdf, seat_cuts, lo, vx))
        log.info("[surface_polish] 3/5 exact-SDF groove-preserving smooth in %.2fs | voxel=%.4fmm dims=%s band=%.2fmm (%d vox) sigma=%.3fmm bores_clamped=%d gems_clamped=%d",
                 time.time() - t2, vx, dims.tolist(), band_mm, exact_vox, sigma_mm, bores_clamped, gems_clamped)

        # Stage 4: Extract smooth watertight mesh via C++ FlyingEdges3D + volume-preserving WindowedSinc
        t3 = time.time()
        out_img = vtk.vtkImageData()
        out_img.SetSpacing(vx, vx, vx)
        out_img.SetOrigin(float(lo[0]), float(lo[1]), float(lo[2]))
        out_img.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
        out_img.GetPointData().SetScalars(vn.numpy_to_vtk(sdf.ravel(order="C"), deep=True, array_type=vtk.VTK_FLOAT))
        field = sdf
        del sdf
        fe = vtk.vtkFlyingEdges3D()
        fe.SetInputData(out_img)
        fe.SetValue(0, 0.0)
        fe.ComputeNormalsOff()
        fe.Update()
        iso_poly = fe.GetOutput()

    ws = vtk.vtkWindowedSincPolyDataFilter()
    ws.SetInputData(iso_poly)
    ws.SetNumberOfIterations(30)
    ws.SetPassBand(0.04)
    ws.BoundarySmoothingOff()
    ws.FeatureEdgeSmoothingOff()
    ws.NonManifoldSmoothingOn()
    ws.NormalizeCoordinatesOn()
    ws.Update()
    poly = ws.GetOutput()
    n_cells = poly.GetNumberOfCells()
    if n_cells > max_faces:
        qd = vtk.vtkQuadricDecimation()
        qd.SetInputData(poly)
        qd.SetTargetReduction(1.0 - float(max_faces) / float(n_cells))
        qd.VolumePreservationOn()
        qd.Update()
        poly = qd.GetOutput()

    out_m = _vtk_to_trimesh(poly)
    out_m.merge_vertices(digits_vertex=5)
    out_m.update_faces(out_m.nondegenerate_faces())
    out_m.remove_unreferenced_vertices()
    _ensure_outward(out_m)
    out_m = ext._drop_voids(out_m)
    if seat_cuts:
        out_m = seats.drop_chips(out_m)
    repaired = False
    if not out_m.is_watertight:
        before = len(out_m.faces)
        out_m, repaired = _repair_watertight(out_m)
        _ensure_outward(out_m)
        log.info("[surface_polish] mesh was not watertight; repair %s (faces %d -> %d)", "succeeded" if repaired else "FAILED", before, len(out_m.faces))
    out_m, unfolded = _unfold_triangles(out_m)
    if unfolded:
        _ensure_outward(out_m)
        log.info("[surface_polish] unfolded decimated cap triangles in %d round(s)", unfolded)
    normals, restored = None, {"original_share": 0.0}
    t4 = time.time()
    if field is not None:
        try:
            out_m, normals = _settle(out_m, field, lo, vx)
        except MemoryError:
            log.warning("[surface_polish] not enough memory to refine the points; they stay as they are")
        field = None
    if original_surfaces:
        try:
            exact = originals.Originals(original_surfaces)
            if exact.ok:
                out_m, normals, _, restored = originals.restore(
                    out_m, raw, exact, gem_meshes, normals,
                    reshaped=(lambda P, N: part_ends.on_surface(ends, P, N)) if ends is not None else None)
        except Exception as e:                         # the smoothed metal is good without it
            log.exception("[surface_polish] original surfaces were not put back: %s", e)
            restored = {"original_share": 0.0, "original_error": str(e)}
    log.info("[surface_polish] points refined and original surfaces put back in %.2fs | %s", time.time() - t4, restored)
    open_e, nm_e = _edge_topology(out_m)
    out_vol = _signed_volume(out_m)
    # Re-append any unrepairable non-solid metal parts untouched so nothing is ever silently lost
    if loose:
        if normals is not None:
            normals = np.vstack([normals] + [np.asarray(m.vertex_normals) for m in loose])
        out_m = trimesh.util.concatenate([out_m] + [
            trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False) for m in loose
        ])
    if normals is not None:
        shading.attach(out_m, normals)                 # the true direction at every point, better than its triangles tell
    elapsed = time.time() - t0
    stats = {
        **restored,
        "fused": len(solids),
        "loose": len(loose),
        "bores_detected": len(bores),
        "bores_cleaned": bores_cut,
        "retainers_trimmed": ret_trimmed,
        "castle_prongs_domed": ret_domed,
        "part_ends_blended": len(ends["ends"]) if ends else 0,
        **seat_stats,
        "unprotected_prongs": unprotected_prongs,
        "gems_protected": gems_clamped,
        "voxel_mm": vx,
        "sigma_mm": sigma_mm,
        "exact_band_voxels": exact_vox,
        "tiled": bool(tile_mm),
        "repaired": bool(repaired),
        "open_edges": int(open_e),
        "nonmanifold_edges": int(nm_e),
        "signed_volume_mm3": round(float(out_vol), 4),
        "faces": int(len(out_m.faces)),
        "watertight": bool(out_m.is_watertight),
        "elapsed_s": round(elapsed, 2),
    }
    log.info("[surface_polish] 4-5/5 done in %.2fs (total %.2fs) | v=%d f=%d wt=%s",
             time.time() - t3, elapsed, len(out_m.vertices), len(out_m.faces), out_m.is_watertight)
    return out_m, stats
