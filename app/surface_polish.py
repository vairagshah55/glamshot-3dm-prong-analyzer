"""Unified one-metal finishing pipeline (overshoot adaptation -> SDF smooth -> volume-preserving polish).

Zero new dependencies: uses `manifold3d` (Apache 2.0), `vtk` 9.6 (BSD-3, installed with cadquery-ocp),
and `scipy` (BSD). Produces a single watertight, seamlessly filleted, bore-cleaned metal solid matching the
hand-finished reference look (`Expected/`), while keeping gems crisp and untouched.
"""
from __future__ import annotations
import time
import numpy as np
import trimesh
import manifold3d as m3d
import vtk
from scipy import ndimage
from vtk.util import numpy_support as vn

from . import extend as ext, nurbs_polish as npol, trimmer
from .logging_setup import get_logger

log = get_logger()


def _trimesh_to_vtk(m: trimesh.Trimesh) -> vtk.vtkPolyData:
    pd = vtk.vtkPolyData()
    pts = vtk.vtkPoints()
    pts.SetData(vn.numpy_to_vtk(np.ascontiguousarray(m.vertices, dtype=np.float32), deep=True))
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


def _rasterize_occ(mesh: trimesh.Trimesh, origin: np.ndarray, dims: np.ndarray, voxel: float) -> np.ndarray:
    """Fast C++ scanline voxelization of a closed mesh -> bool array shaped (Z, Y, X)."""
    pd = _trimesh_to_vtk(mesh)
    sten = vtk.vtkPolyDataToImageStencil()
    sten.SetInputData(pd)
    sten.SetOutputOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
    sten.SetOutputSpacing(voxel, voxel, voxel)
    sten.SetOutputWholeExtent(0, int(dims[0]) - 1, 0, int(dims[1]) - 1, 0, int(dims[2]) - 1)
    sten.SetTolerance(1e-5)
    sten.Update()

    ones = vtk.vtkImageData()
    ones.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
    ones.SetSpacing(voxel, voxel, voxel)
    ones.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    ones.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    ones.GetPointData().GetScalars().Fill(1)

    i2s = vtk.vtkImageStencil()
    i2s.SetInputData(ones)
    i2s.SetStencilConnection(sten.GetOutputPort())
    i2s.ReverseStencilOff()
    i2s.SetBackgroundValue(0)
    i2s.Update()
    return vn.vtk_to_numpy(i2s.GetOutput().GetPointData().GetScalars()).reshape(
        int(dims[2]), int(dims[1]), int(dims[0])
    ).astype(bool)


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


def _clamp_bores(sdf: np.ndarray, bores: list[dict], lo: np.ndarray, dims: np.ndarray, voxel: float) -> int:
    xs = lo[0] + np.arange(dims[0], dtype=np.float32) * voxel
    ys = lo[1] + np.arange(dims[1], dtype=np.float32) * voxel
    zs = lo[2] + np.arange(dims[2], dtype=np.float32) * voxel
    clamped = 0
    for b in bores:
        n = b["normal"].astype(np.float32)
        c = (b["center"] + b["normal"] * b["girdle_h"]).astype(np.float32)
        r_keep = float(b["r_bore"] - 0.01)
        pad_b = r_keep + 0.25
        p0 = c + n * b["h_bot"]
        p1 = c + n * b["h_top"]
        blo = np.minimum(p0, p1) - pad_b
        bhi = np.maximum(p0, p1) + pad_b
        ix0, ix1 = max(0, int((blo[0] - lo[0]) / voxel)), min(dims[0], int((bhi[0] - lo[0]) / voxel) + 1)
        iy0, iy1 = max(0, int((blo[1] - lo[1]) / voxel)), min(dims[1], int((bhi[1] - lo[1]) / voxel) + 1)
        iz0, iz1 = max(0, int((blo[2] - lo[2]) / voxel)), min(dims[2], int((bhi[2] - lo[2]) / voxel) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue
        Z, Y, X = np.meshgrid(zs[iz0:iz1], ys[iy0:iy1], xs[ix0:ix1], indexing="ij")
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        along = dx * n[0] + dy * n[1] + dz * n[2]
        px, py, pz = dx - along * n[0], dy - along * n[1], dz - along * n[2]
        rad = np.sqrt(px * px + py * py + pz * pz)
        # Leave 0.05 mm inside both ends so rims stay softly rounded while the bore interior stays dead-round
        in_h = (along >= b["h_bot"] + 0.05) & (along <= b["h_top"] - 0.05)
        sub = sdf[iz0:iz1, iy0:iy1, ix0:ix1]
        sub[in_h] = np.maximum(sub[in_h], r_keep - rad[in_h])
        clamped += 1
    return clamped


def _clamp_gems(sdf: np.ndarray, sdf_before: np.ndarray, gem_meshes: list[trimesh.Trimesh], lo: np.ndarray,
                dims: np.ndarray, voxel: float) -> int:
    """Keep rounded metal from swelling further into faceted stones than the original seat cutout,
    without carving jagged voxel bites out of existing contact seats."""
    kept = 0
    for gm in gem_meshes:
        if gm is None or not len(gm.faces):
            continue
        try:
            glo, ghi = gm.bounds
            pad = 0.15
            ix0, ix1 = max(0, int((glo[0] - pad - lo[0]) / voxel)), min(dims[0], int((ghi[0] + pad - lo[0]) / voxel) + 1)
            iy0, iy1 = max(0, int((glo[1] - pad - lo[1]) / voxel)), min(dims[1], int((ghi[1] + pad - lo[1]) / voxel) + 1)
            iz0, iz1 = max(0, int((glo[2] - pad - lo[2]) / voxel)), min(dims[2], int((ghi[2] + pad - lo[2]) / voxel) + 1)
            if ix1 - ix0 < 3 or iy1 - iy0 < 3 or iz1 - iz0 < 3:
                continue
            sub_orig = np.array([lo[0] + ix0 * voxel, lo[1] + iy0 * voxel, lo[2] + iz0 * voxel], float)
            sub_dims = np.array([ix1 - ix0, iy1 - iy0, iz1 - iz0], int)
            g_occ = _rasterize_occ(gm, sub_orig, sub_dims, voxel)
            if not g_occ.any():
                continue
            g_sub = sdf[iz0:iz1, iy0:iy1, ix0:ix1]
            g_ref = sdf_before[iz0:iz1, iy0:iy1, ix0:ix1]
            g_sub[g_occ] = np.maximum(g_sub[g_occ], g_ref[g_occ])
            kept += 1
        except Exception:
            continue
    return kept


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
    pd = _trimesh_to_vtk(mesh)
    imp = vtk.vtkImplicitPolyDataDistance()
    imp.SetInput(pd)
    in_arr = vn.numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float64), deep=False)
    out_arr = vtk.vtkDoubleArray()
    out_arr.SetNumberOfTuples(len(pts))
    imp.FunctionValue(in_arr, out_arr)
    d_exact = vn.vtk_to_numpy(out_arr)
    sgn = np.where(occ[mask], -1.0, 1.0)
    sdf[mask] = (sgn * np.abs(d_exact)).astype(np.float32)
    return int(len(idx))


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
) -> tuple[trimesh.Trimesh, dict]:
    """Merge all metal -> remove overshoots (bores & excess boxy retainers) -> SDF smooth joins/edges/walls
    -> clamp bores & gems -> extract watertight smooth mesh with volume-preserving WindowedSinc polish.

    protect_meshes: closed prong solids that the retainer-trim ring must never cut. The ring is built around a small
    stone and can pass straight through a prong standing next to a castle wall (it notches the stem, and the smoothing
    then sags it). Bore cuts are NOT protected: prong metal poking into a bore is still removed."""
    t0 = time.time()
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
    cuts, ret_cuts = [], []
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
    ret_trimmed = 0
    if trim_retainers and gem_frames:
        # Inspect ONLY STATIC bodies when `static_meshes` is passed (even if empty `[]`!) so standalone
        # round/shared prongs (e.g. eternity bands) are never mistaken for flat boxy castle walls and chopped down.
        if static_meshes is not None:
            valid_st = [m for m in static_meshes if m is not None and len(m.faces)]
            ret_src = trimesh.util.concatenate(valid_st) if valid_st else None
        else:
            ret_src = raw
        rzones = npol._retainer_zones(ret_src, gem_frames) if (ret_src is not None and len(ret_src.faces)) else []
        for z in rzones:
            if not z["trim"]:
                continue
            outer = m3d.Manifold.cylinder(0.9, float(1.50 * z["radius"]), float(1.50 * z["radius"]), 48)
            inner = m3d.Manifold.cylinder(0.95, float(0.85 * z["radius"]), float(0.85 * z["radius"]), 48)
            ring = outer - inner
            R = trimmer._rotation_z_to(z["normal"])
            base = z["center"] + z["normal"] * (z["girdle_h"] + z["target_h"])
            ret_cuts.append(ring.transform(np.hstack([R, base.reshape(3, 1)])))
            ret_trimmed += 1
    bores_cut = len(cuts)
    if ret_cuts:
        ret_tool = m3d.Manifold.batch_boolean(ret_cuts, m3d.OpType.Add)
        keep = []
        for pm in protect_meshes or []:
            try:
                if pm is not None and len(pm.faces):
                    keep.append(ext._solid(pm))
            except Exception:
                pass                                   # an open prong mesh simply stays unprotected
        if keep:
            ret_tool = ret_tool - (m3d.Manifold.batch_boolean(keep, m3d.OpType.Add) if len(keep) > 1 else keep[0])
        cuts.append(ret_tool)
    if cuts:
        fused = fused - m3d.Manifold.batch_boolean(cuts, m3d.OpType.Add)
        raw = ext._drop_voids(trimmer._from_manifold(fused))
    log.info("[surface_polish] 2/5 overshoot cleanup in %.2fs | bores=%d cut=%d retainers_trimmed=%d",
             time.time() - t1, len(bores), bores_cut, ret_trimmed)

    # Stage 3: High-res exact narrow-band SDF + Gaussian curvature smoothing
    t2 = time.time()
    pad = max(0.36, sigma_mm * 4.5)
    lo, hi = raw.bounds[0] - pad, raw.bounds[1] + pad
    vx = _choose_voxel(lo, hi, voxel)
    dims = np.ceil((hi - lo) / vx).astype(int) + 1
    occ = _rasterize_occ(raw, lo, dims, vx)
    if drop_thin_strands:
        occ = _strip_thin_bridges(occ, vx)
    # _vtk_edt computes distance from 1-voxels to nearest 0-voxel:
    # outside distance = edt(~occ), inside distance = edt(occ)
    d_out = _vtk_edt(~occ, vx)
    d_in = _vtk_edt(occ, vx)
    sdf_raw = d_out - d_in
    del d_out, d_in
    band_mm = max(0.18, 2.5 * sigma_mm)
    exact_vox = _refine_narrow_band_exact_sdf(sdf_raw, occ, raw, lo, vx, band_mm)
    del occ
    sdf = _groove_preserving_smooth(sdf_raw, vx, sigma_mm, groove_sigma_mm=0.022)
    bores_clamped = _clamp_bores(sdf, bores, lo, dims, vx) if bores else 0
    gems_clamped = _clamp_gems(sdf, sdf_raw, gem_meshes, lo, dims, vx) if gem_meshes else 0
    del sdf_raw
    log.info("[surface_polish] 3/5 exact-SDF groove-preserving smooth in %.2fs | voxel=%.4fmm dims=%s band=%.2fmm (%d vox) sigma=%.3fmm bores_clamped=%d gems_clamped=%d",
             time.time() - t2, vx, dims.tolist(), band_mm, exact_vox, sigma_mm, bores_clamped, gems_clamped)

    # Stage 4: Extract smooth watertight mesh via C++ FlyingEdges3D + volume-preserving WindowedSinc
    t3 = time.time()
    out_img = vtk.vtkImageData()
    out_img.SetSpacing(vx, vx, vx)
    out_img.SetOrigin(float(lo[0]), float(lo[1]), float(lo[2]))
    out_img.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    out_img.GetPointData().SetScalars(vn.numpy_to_vtk(sdf.ravel(order="C"), deep=True, array_type=vtk.VTK_FLOAT))
    del sdf
    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(out_img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.Update()

    ws = vtk.vtkWindowedSincPolyDataFilter()
    ws.SetInputConnection(fe.GetOutputPort())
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
    if not out_m.is_winding_consistent:
        trimesh.repair.fix_normals(out_m)
    elif out_m.is_watertight and out_m.volume < 0:
        out_m.invert()
    out_m = ext._drop_voids(out_m)
    # Re-append any unrepairable non-solid metal parts untouched so nothing is ever silently lost
    if loose:
        out_m = trimesh.util.concatenate([out_m] + [
            trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False) for m in loose
        ])
    elapsed = time.time() - t0
    stats = {
        "fused": len(solids),
        "loose": len(loose),
        "bores_detected": len(bores),
        "bores_cleaned": bores_cut,
        "retainers_trimmed": ret_trimmed,
        "gems_protected": gems_clamped,
        "voxel_mm": vx,
        "sigma_mm": sigma_mm,
        "exact_band_voxels": exact_vox,
        "faces": int(len(out_m.faces)),
        "watertight": bool(out_m.is_watertight),
        "elapsed_s": round(elapsed, 2),
    }
    log.info("[surface_polish] 4-5/5 done in %.2fs (total %.2fs) | v=%d f=%d wt=%s",
             time.time() - t3, elapsed, len(out_m.vertices), len(out_m.faces), out_m.is_watertight)
    return out_m, stats
