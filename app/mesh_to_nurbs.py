"""Open-source Mesh -> Quad (pyQuadriFlow, MIT) -> Inverse-Limit ShrinkWrap -> Exact Catmull-Clark
Bicubic NURBS Polysurface (.3dm ON_Brep with C2 multi-span regular-strip face packing).

Zero Rhino license required: builds real, closed, valid, solid degree (3, 3) openNURBS polysurface
Breps directly from our perfected watertight `Mesh (Smooth)` output, preserving all gems, layers,
materials, and millimetre units.
"""
from __future__ import annotations
import ctypes
import multiprocessing as mp
import os
import tempfile
import time
import numpy as np
import rhino3dm
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
import trimesh
import vtk
from vtk.util import numpy_support as vn

from . import brep3dm, quad_layout as ql, shading, surface_polish as sp
from .logging_setup import get_logger

log = get_logger()


class _QFMeshData(ctypes.Structure):
    _fields_ = [
        ("nn_verts", ctypes.c_int),
        ("nn_faces", ctypes.c_int),
        ("vertices", ctypes.POINTER(ctypes.c_float * 3)),
        ("faces", ctypes.POINTER(ctypes.c_int * 4)),
        ("has_error", ctypes.c_bool),
        ("str_error", ctypes.c_char_p),
    ]


def _quadriflow_worker(args):
    """Run QuadriFlow in an isolated child process so any native DLL issue can never crash the API server."""
    in_path, out_path, target_quads, adaptive_scale, seed = args
    from pyQuadriFlow.clib import load_library
    with np.load(in_path) as data:
        v32 = np.ascontiguousarray(data["v"], dtype=np.float32)
        f32 = np.ascontiguousarray(data["f"], dtype=np.int32)
    lib = load_library.load_library()
    lib.remesh_quadriflow.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float * 3), ctypes.POINTER(ctypes.c_int * 3),
        ctypes.c_bool, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool, ctypes.c_bool,
    ]
    lib.remesh_quadriflow.restype = ctypes.POINTER(_QFMeshData)
    lib.free_mem.argtypes = [ctypes.POINTER(_QFMeshData)]

    md = lib.remesh_quadriflow(
        int(target_quads), int(seed), len(v32), len(f32),
        v32.ctypes.data_as(ctypes.POINTER(ctypes.c_float * 3)),
        f32.ctypes.data_as(ctypes.POINTER(ctypes.c_int * 3)),
        False, False, bool(adaptive_scale), False, False,
    )
    if not md:
        raise RuntimeError("QuadriFlow returned null mesh pointer")
    mdc = md.contents
    if mdc.has_error:
        msg = (mdc.str_error or b"unknown error").decode("utf-8", errors="replace")
        lib.free_mem(md)
        raise RuntimeError(f"QuadriFlow error: {msg}")
    nv, nf = int(mdc.nn_verts), int(mdc.nn_faces)
    qv = np.ctypeslib.as_array(mdc.vertices, shape=(nv,)).copy().reshape(nv, 3).astype(np.float64)
    qf = np.ctypeslib.as_array(mdc.faces, shape=(nf,)).copy().reshape(nf, 4).astype(np.int64)
    lib.free_mem(md)
    np.savez(out_path, v=qv, f=qf)
    return True


def _needs_qf_proxy(m: trimesh.Trimesh) -> bool:
    """Detect heavily decimated fine-voxel meshes (many <0.02 mm micro-edges or aspect>50 slivers)
    that poison QuadriFlow's cross-field solver and trigger asymmetric hole/shoulder collapse."""
    if len(m.faces) < 100000:
        return False
    e = np.linalg.norm(m.vertices[m.edges_unique[:, 1]] - m.vertices[m.edges_unique[:, 0]], axis=1)
    if int((e < 0.02).sum()) > 1500:
        return True
    tris = m.triangles
    areas = m.area_faces
    ls = np.stack([
        np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1),
        np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1),
        np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1),
    ], axis=1)
    lmax = ls.max(1)
    asp = (lmax * lmax) / np.maximum(2.0 * areas, 1e-12)
    return int((asp > 50.0).sum()) >= 45


def _build_qf_proxy(comp: trimesh.Trimesh, voxel: float = 0.040, gauss_mm: float = 0.018,
                    max_faces: int = 360000) -> trimesh.Trimesh:
    """Rebuild a clean, uniformly triangulated exact-SDF proxy strictly for QuadriFlow topology
    extraction while keeping the untouched input mesh as the shrinkwrap & deviation target.
    The mild 0.018 mm groove-preserving Gaussian (groove_sigma=0.008 mm) clears sub-quad-scale
    micro-creases that poison QuadriFlow's cross-field solver without blurring narrow 0.15 mm
    castle divider grooves."""
    pad = max(0.25, gauss_mm * 4.0)
    lo, hi = comp.bounds[0] - pad, comp.bounds[1] + pad
    vx = sp._choose_voxel(lo, hi, voxel, max_voxels=65e6)
    dims = np.ceil((hi - lo) / vx).astype(int) + 1
    occ = sp._rasterize_occ(comp, lo, dims, vx)
    d_out = sp._vtk_edt(~occ, vx)
    d_in = sp._vtk_edt(occ, vx)
    sdf = (d_out - d_in).astype(np.float32)
    del d_out, d_in
    sp._refine_narrow_band_exact_sdf(sdf, occ, comp, lo, vx, max(0.14, 2.5 * gauss_mm))
    del occ
    if gauss_mm > 0:
        sdf = sp._groove_preserving_smooth(sdf, vx, gauss_mm, groove_sigma_mm=min(0.008, gauss_mm * 0.5))
    img = vtk.vtkImageData()
    img.SetOrigin(float(lo[0]), float(lo[1]), float(lo[2]))
    img.SetSpacing(vx, vx, vx)
    img.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    img.GetPointData().SetScalars(vn.numpy_to_vtk(sdf.ravel(order="C"), deep=True, array_type=vtk.VTK_FLOAT))
    del sdf
    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.Update()
    ws = vtk.vtkWindowedSincPolyDataFilter()
    ws.SetInputData(fe.GetOutput())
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
    m = sp._vtk_to_trimesh(poly)
    m.merge_vertices(digits_vertex=5)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    sp._ensure_outward(m)
    if not m.is_watertight:
        m, _ = sp._repair_watertight(m)
        sp._ensure_outward(m)
    m, _ = sp._unfold_triangles(m)
    sp._ensure_outward(m)
    return m


def _score_quad_mesh(qv: np.ndarray, qf: np.ndarray, ref_mesh: trimesh.Trimesh,
                     target_quads: int) -> dict | None:
    """Fast (<0.5s) topology & fidelity score for a raw QuadriFlow candidate (lower is better).
    Returns None if non-finite, open, or non-manifold."""
    if not len(qv) or not len(qf) or not np.all(np.isfinite(qv)):
        return None
    edges = np.sort(np.vstack([qf[:, [0, 1]], qf[:, [1, 2]], qf[:, [2, 3]], qf[:, [3, 0]]]), axis=1)
    _, ec = np.unique(edges, axis=0, return_counts=True)
    if (ec != 2).any():
        return None
    df = _quad_flatness(qv, qf)
    df_neg = int((df < 0.0).sum())
    df_bad = int((df < 0.35).sum())
    tris = np.vstack([qf[:, [0, 1, 2]], qf[:, [0, 2, 3]]])
    qm = trimesh.Trimesh(qv, tris, process=False)
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(sp._trimesh_to_vtk(qm))
    loc.BuildLocator()
    rv = np.asarray(ref_mesh.vertices, np.float64)
    if len(rv) > 20000:
        rv = rv[::max(1, len(rv) // 20000)]
    cl = [0.0, 0.0, 0.0]
    cid = vtk.reference(0)
    sid = vtk.reference(0)
    d2 = vtk.reference(0.0)
    ds = np.empty(len(rv), np.float64)
    for i, p in enumerate(rv):
        loc.FindClosestPoint(p.tolist(), cl, cid, sid, d2)
        ds[i] = np.sqrt(float(d2))
    m_p99 = float(np.percentile(ds, 99))
    m_max = float(ds.max())
    # Also check reverse direction (sampled Q->ref) to catch sunken dents/pinches (e.g. s1 shoulder notch, s3 strut neck)
    r_loc = vtk.vtkStaticCellLocator()
    r_loc.SetDataSet(sp._trimesh_to_vtk(ref_mesh))
    r_loc.BuildLocator()
    sv = qv[::max(1, len(qv) // 20000)]
    ns = np.empty(len(sv), np.float64)
    for i, p in enumerate(sv):
        r_loc.FindClosestPoint(p.tolist(), cl, cid, sid, d2)
        ns[i] = np.sqrt(float(d2))
    n_p99 = float(np.percentile(ns, 99))
    n_max = float(ns.max())
    q_short = max(0.0, (float(target_quads) - len(qf)) / max(float(target_quads), 1.0))
    score = (
        df_neg * 2.0
        + df_bad * 0.5
        + max(0.0, m_max - 0.15) * 300.0
        + max(0.0, n_max - 0.10) * 400.0
        + (m_p99 + n_p99) * 400.0
        + q_short * 400.0
    )
    ok = (
        (df_neg <= 60)
        and (df_bad <= 160)
        and (len(qf) >= 0.90 * target_quads)
        and (m_max <= 0.25)
        and (n_max <= 0.15)
    )
    return {
        "quads": int(len(qf)), "df_neg": df_neg, "df_bad": df_bad,
        "m_p99": round(m_p99, 4), "m_max": round(m_max, 4),
        "n_p99": round(n_p99, 4), "n_max": round(n_max, 4),
        "score": round(score, 1), "ok": bool(ok),
    }


def _run_qf_once(m: trimesh.Trimesh, target_quads: int, seed: int = 0, timeout: float = 360.0) -> tuple[np.ndarray, np.ndarray]:
    """Run one isolated QuadriFlow worker process and validate finite outward quads."""
    with tempfile.TemporaryDirectory() as tmp:
        in_p = os.path.join(tmp, "in.npz")
        out_p = os.path.join(tmp, "out.npz")
        np.savez(in_p, v=np.asarray(m.vertices, np.float32), f=np.asarray(m.faces, np.int32))
        p = mp.Process(target=_quadriflow_worker, args=((in_p, out_p, target_quads, False, int(seed)),))
        p.start()
        try:
            p.join(timeout=timeout)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
                raise TimeoutError(f"QuadriFlow timed out after {timeout:.0f}s")
            if p.exitcode != 0 or not os.path.exists(out_p):
                raise RuntimeError(f"QuadriFlow worker failed (exit={p.exitcode})")
        finally:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
            try:
                p.close()
            except ValueError:
                pass
        with np.load(out_p) as out:
            qv = out["v"].astype(np.float64)
            qf = out["f"].astype(np.int64)
    if not len(qv) or not len(qf) or not np.all(np.isfinite(qv)):
        raise RuntimeError("QuadriFlow returned empty or non-finite vertices")
    # Ensure outward quad winding matches the solid positive volume convention
    t1 = qv[qf[:, [0, 1, 2]]]
    t2 = qv[qf[:, [0, 2, 3]]]
    qvol = float((np.einsum("ij,ij->i", t1[:, 0], np.cross(t1[:, 1], t1[:, 2])).sum()
                  + np.einsum("ij,ij->i", t2[:, 0], np.cross(t2[:, 1], t2[:, 2])).sum()) / 6.0)
    if qvol < 0:
        qf = qf[:, ::-1].copy()
    return qv, qf


def _quad_remesh(tri_mesh: trimesh.Trimesh, target_quads: int, max_input_tris: int = 360000,
                 timeout: float = 360.0) -> tuple[np.ndarray, np.ndarray]:
    """Run QuadriFlow (uniform scale) with quality-gated multi-candidate selection -> (verts, quads).
    On dense meshes (>= 100k tris), runs a clean 0.040 mm exact-SDF + gentle Gaussian proxy first (clearing
    sub-quad-scale micro-creases and decimation slivers that trigger asymmetric folds/holes), validates
    topology & raw fidelity, and retries fallback seed/source only when the quality gate is not met."""
    src_m = tri_mesh.copy()
    sp._ensure_outward(src_m)
    src_m, unfolded = sp._unfold_triangles(src_m)
    if unfolded:
        sp._ensure_outward(src_m)
        log.info("[mesh-to-nurbs] unfolded inverted input triangles in %d round(s) before QuadriFlow", unfolded)
    src_open, src_nm = sp._edge_topology(src_m)
    if src_open or src_nm:
        raise ValueError(f"Input to QuadriFlow is not a closed 2-manifold (open_edges={src_open}, nonmanifold_edges={src_nm})")
    m = src_m
    if len(m.faces) > max_input_tris:
        pd = sp._trimesh_to_vtk(m)
        qd = vtk.vtkQuadricDecimation()
        qd.SetInputData(pd)
        qd.SetTargetReduction(1.0 - float(max_input_tris) / float(len(m.faces)))
        qd.VolumePreservationOn()
        qd.Update()
        dec = sp._vtk_to_trimesh(qd.GetOutput())
        dec.merge_vertices(digits_vertex=5)
        dec.update_faces(dec.nondegenerate_faces())
        dec.remove_unreferenced_vertices()
        sp._ensure_outward(dec)
        dec_open, dec_nm = sp._edge_topology(dec)
        if dec.is_watertight and dec_open == 0 and dec_nm == 0 and len(dec.faces) >= 4:
            m = dec
        else:
            log.warning("[mesh-to-nurbs] decimation broke topology (open=%d nm=%d); keeping undecimated %d tris",
                        dec_open, dec_nm, len(src_m.faces))
            m = src_m
    sp._ensure_outward(m)

    # Small meshes / synthetic unit tests: single fast pass
    if len(src_m.faces) < 100000 and not _needs_qf_proxy(src_m):
        return _run_qf_once(m, target_quads, seed=0, timeout=timeout)

    # Dense meshes: build clean exact-SDF proxy first, score every candidate, early-exit when healthy
    px_specs = [(0.040, "proxy40_s0"), (0.045, "proxy45_s0")]
    candidates: list[tuple[str, trimesh.Trimesh | None, float | None, int]] = []
    for vx_p, tag in px_specs:
        candidates.append((tag, None, vx_p, 0))
    candidates.append(("raw_s0", m, None, 0))

    best = None
    best_sc = None
    last_err = None
    for tag, cm, vx_p, seed in candidates:
        if cm is None:
            try:
                log.info("[mesh-to-nurbs] building %.3fmm exact-SDF QuadriFlow proxy (target_quads=%d)", vx_p, target_quads)
                cand_px = _build_qf_proxy(src_m, voxel=vx_p, gauss_mm=0.018, max_faces=max_input_tris)
                po, pn = sp._edge_topology(cand_px)
                if cand_px.is_watertight and po == 0 and pn == 0 and len(cand_px.faces) >= 4:
                    cm = cand_px
                else:
                    log.warning("[mesh-to-nurbs] QuadriFlow proxy %s not watertight (open=%d nm=%d); skipping", tag, po, pn)
                    continue
            except Exception as e:
                log.warning("[mesh-to-nurbs] QuadriFlow proxy %s build failed (%s); skipping", tag, e)
                continue
        try:
            qv, qf = _run_qf_once(cm, target_quads, seed=seed, timeout=timeout)
        except Exception as e:
            last_err = e
            log.warning("[mesh-to-nurbs] QuadriFlow candidate %s failed: %s", tag, e)
            continue
        sc = _score_quad_mesh(qv, qf, src_m, target_quads)
        if sc is None:
            log.warning("[mesh-to-nurbs] QuadriFlow candidate %s invalid/non-manifold; trying next", tag)
            continue
        log.info("[mesh-to-nurbs] QuadriFlow candidate %s: %s", tag, sc)
        if best_sc is None or sc["score"] < best_sc["score"]:
            best, best_sc = (qv, qf), sc
        if sc["ok"]:
            return qv, qf
    if best is not None:
        log.warning("[mesh-to-nurbs] no QuadriFlow candidate met full gate; using best %s", best_sc)
        return best
    if last_err is not None:
        raise last_err
    raise RuntimeError("All QuadriFlow candidates failed validation")


# ------------------------------------------------------------------ Exact Catmull-Clark topology & eigen-stencils
def _build_halfedge(nv: int, qf: np.ndarray):
    """Verify closed 2-manifold all-quad mesh and build cyclic outgoing 1-rings per vertex."""
    he = {}
    for fi, q in enumerate(qf):
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            if (a, b) in he:
                raise ValueError(f"Non-manifold duplicate half-edge ({a},{b})")
            he[(a, b)] = (fi, k)
    for (a, b) in he:
        if (b, a) not in he:
            raise ValueError(f"Open boundary or non-manifold half-edge ({a},{b})")
    out_start = [None] * nv
    for (a, _), fk in he.items():
        if out_start[a] is None:
            out_start[a] = fk
    v_rings, v_opp, v_faces = [], [], []
    for v in range(nv):
        if out_start[v] is None:
            v_rings.append([])
            v_opp.append([])
            v_faces.append([])
            continue
        fi0, k0 = out_start[v]
        fi, k = fi0, k0
        ring, opps, fcs = [], [], []
        while True:
            q = qf[fi]
            nxt = int(q[(k + 1) % 4])
            opp = int(q[(k + 2) % 4])
            ring.append(nxt)
            opps.append(opp)
            fcs.append(fi)
            tfi, tk = he[(nxt, v)]
            fi, k = tfi, (tk + 1) % 4
            if fi == fi0 and k == k0:
                break
            if len(ring) > 64:
                raise ValueError(f"Vertex {v} 1-ring cycle overflow")
        v_rings.append(ring)
        v_opp.append(opps)
        v_faces.append(fcs)
    return he, v_rings, v_opp, v_faces


_TAN_CACHE: dict[int, tuple] = {}


def _cc_tangent_weights(n: int):
    """Exact mirror-symmetric Catmull-Clark subdominant tangent mask (Halstead-Kass-DeRose 1993).
    For n=4 reproduces exact uniform cubic B-spline weights we=[1/9,0,-1/9,0], wc=[1/36,-1/36,-1/36,1/36]."""
    if n in _TAN_CACHE:
        return _TAN_CACHE[n]
    c1 = np.cos(np.pi / n)
    c2 = np.cos(2.0 * np.pi / n)
    M = np.array([[3.0 / 8.0 + c2 / 8.0, c1 / 8.0], [c1 / 2.0, 0.25]])
    vals, lvecs = np.linalg.eig(M.T)
    k = int(np.argmax(vals.real))
    a_e, a_c = float(lvecs[0, k].real), float(lvecs[1, k].real)
    w_e = a_e * np.cos(2.0 * np.pi * np.arange(n) / n)
    w_c = a_c * np.cos((2.0 * np.arange(n) + 1.0) * np.pi / n)
    e_x = np.cos(2.0 * np.pi * np.arange(n) / n)
    c_x = e_x + np.roll(e_x, -1)
    scale = (1.0 / 3.0) / float(w_e @ e_x + w_c @ c_x)
    w_e *= scale
    w_c *= scale
    _TAN_CACHE[n] = (w_e, w_c)
    return w_e, w_c


def _limit_positions(V: np.ndarray, v_rings, v_opp, val: np.ndarray) -> np.ndarray:
    V_lim = np.zeros_like(V)
    for v in range(len(V)):
        n = int(val[v])
        if n == 0:
            V_lim[v] = V[v]
            continue
        V_lim[v] = (n * n * V[v] + 4.0 * V[v_rings[v]].sum(0) + V[v_opp[v]].sum(0)) / (n * (n + 5.0))
    return V_lim


def _quad_flatness(V: np.ndarray, qf: np.ndarray) -> np.ndarray:
    """Minimum dot product across BOTH quad diagonals (< 0 indicates a folded, twisted, or bowtie quad)."""
    qp = V[qf]
    fn1 = np.cross(qp[:, 1] - qp[:, 0], qp[:, 2] - qp[:, 0])
    fn2 = np.cross(qp[:, 2] - qp[:, 0], qp[:, 3] - qp[:, 0])
    d02 = (fn1 * fn2).sum(1) / np.maximum(np.linalg.norm(fn1, axis=1) * np.linalg.norm(fn2, axis=1), 1e-12)
    fn3 = np.cross(qp[:, 2] - qp[:, 1], qp[:, 3] - qp[:, 1])
    fn4 = np.cross(qp[:, 3] - qp[:, 1], qp[:, 0] - qp[:, 1])
    d13 = (fn3 * fn4).sum(1) / np.maximum(np.linalg.norm(fn3, axis=1) * np.linalg.norm(fn4, axis=1), 1e-12)
    return np.minimum(d02, d13)


def _quad_vnormals(X: np.ndarray, qf: np.ndarray) -> np.ndarray:
    qp = X[qf]
    fn = np.cross(qp[:, 1] - qp[:, 0], qp[:, 2] - qp[:, 0]) + np.cross(qp[:, 2] - qp[:, 0], qp[:, 3] - qp[:, 0])
    vn_arr = np.zeros_like(X)
    for k in range(4):
        np.add.at(vn_arr, qf[:, k], fn)
    vn_arr /= np.maximum(np.linalg.norm(vn_arr, axis=1, keepdims=True), 1e-12)
    return vn_arr


def _repair_folded_quads(V: np.ndarray, qf: np.ndarray, bad: np.ndarray) -> None:
    """Open the few quads that neighbourhood smoothing leaves folded or arrow-shaped (in place): a small least-squares
    solve moves the corners of the bad quad together until every corner around them turns the right way, held close to
    where they were. If that is not enough the direct neighbours may move too. A solve that does not leave fewer folded
    quads is thrown away, so the caller's integrity check still sees whatever could not be repaired."""
    for f in bad:
        for grow, hold in ((0, 0.3), (0, 0.1), (1, 0.3), (1, 0.1)):
            free = qf[f] if not grow else np.unique(qf[np.isin(qf, qf[f]).any(1)])
            ids, loc = np.unique(qf[np.isin(qf, free).any(1)], return_inverse=True)
            loc = loc.reshape(-1, 4)
            mov = np.isin(ids, free)
            X0 = V[ids].copy()
            X = X0.copy()
            folded = int((_quad_flatness(X, loc) < 0.0).sum())
            if not folded:
                break
            size = max(float(np.linalg.norm(np.roll(X[loc], -1, axis=1) - X[loc], axis=2).mean()), 1e-9)
            for _ in range(6):
                N = _quad_vnormals(X, loc)

                def residual(x):
                    Y = X0.copy()
                    Y[mov] = x.reshape(-1, 3)
                    e = np.roll(Y[loc], -1, axis=1) - Y[loc]
                    e /= np.maximum(np.linalg.norm(e, axis=2, keepdims=True), 1e-9)
                    sine = (np.cross(np.roll(e, 1, axis=1), e) * N[loc]).sum(2)      # of each corner; < 0 = reflex
                    return np.concatenate([3.0 * np.maximum(0.35 - sine, 0.0).ravel(),
                                           (hold / size * (Y - X0)[mov]).ravel()])

                X[mov] = least_squares(residual, X[mov].ravel(), max_nfev=15).x.reshape(-1, 3)
                if (_quad_flatness(X, loc) > 0.05).all():
                    break
            if (_quad_flatness(X, loc) < 0.0).sum() < folded:
                V[ids] = X
                break


def _shrinkwrap_limit(V: np.ndarray, qf: np.ndarray, v_rings, v_opp, val: np.ndarray,
                      ref_mesh: trimesh.Trimesh, iters: int = 6, max_step_mm: float = 0.05) -> tuple[np.ndarray, dict]:
    """Untangling + fairness-regularized normal-only inverse-limit shrinkwrap:
    1) Locally untangles any folded/twisted QuadriFlow quads without rounding sharp ridges.
    2) Relaxes vertices tangentially for even quad spacing and smooth bore rims.
    3) Projects the exact Catmull-Clark limit surface onto `ref_mesh` along smooth vertex normals
       with cosine fade, damped delta smoothing (kills Nyquist ripples), and flip-guard rollback.
    4) Runs a final local untangle pass if any residual fold remains."""
    pd = sp._trimesh_to_vtk(ref_mesh)
    nr = vtk.vtkPolyDataNormals()
    nr.SetInputData(pd)
    nr.ComputeCellNormalsOn()
    nr.SplittingOff()
    nr.Update()
    ref_pd = nr.GetOutput()
    ref_cn = vn.vtk_to_numpy(ref_pd.GetCellData().GetNormals())
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(ref_pd)
    loc.BuildLocator()

    nv = len(V)
    src_e = np.concatenate([qf[:, 0], qf[:, 1], qf[:, 2], qf[:, 3]])
    dst_e = np.concatenate([qf[:, 1], qf[:, 2], qf[:, 3], qf[:, 0]])
    deg = np.maximum(np.bincount(src_e, minlength=nv), 1).astype(np.float64)[:, None]
    el_e = np.linalg.norm(V[dst_e] - V[src_e], axis=1)
    e_loc = np.maximum(np.bincount(src_e, weights=el_e, minlength=nv) / deg[:, 0], 0.04)

    Vc = V.copy()
    # Phase 1: Constrained local untangling around severely twisted quads (df < 0.25 preserves legitimate ridges;
    # re-projects every 2nd round so untangled vertices never drift far off the target surface)
    closest = [0.0, 0.0, 0.0]
    cid = vtk.reference(0)
    sid = vtk.reference(0)
    d2 = vtk.reference(0.0)
    for it_p in range(25):
        df = _quad_flatness(Vc, qf)
        bad_f = df < 0.25
        if not bad_f.any():
            break
        bad_v = np.zeros(nv, bool)
        for k in range(4):
            bad_v[qf[bad_f, k]] = True
        if (df < 0.05).any():
            sev_v = np.zeros(nv, bool)
            for k in range(4):
                sev_v[qf[df < 0.05, k]] = True
            bad_v[src_e[sev_v[dst_e]]] = True
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        Vc[bad_v] = Vc[bad_v] + 0.55 * (avg[bad_v] - Vc[bad_v])
        if it_p % 2 == 1:
            vn_arr = _quad_vnormals(Vc, qf)
            for v in np.where(bad_v)[0]:
                loc.FindClosestPoint(Vc[v].tolist(), closest, cid, sid, d2)
                ci = int(cid)
                if ci < 0 or float(d2) > 0.35 * 0.35:
                    continue
                cn = ref_cn[ci]
                if float(vn_arr[v] @ cn) < 0.20:
                    continue
                dn = max(-0.04, min(0.04, float((np.array(closest) - Vc[v]) @ cn)))
                Vc[v] = Vc[v] + 0.65 * dn * vn_arr[v]

    # Phase 2: Global tangential equalization (preserves ridges & volume while cleaning bore rims)
    for _ in range(3):
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        vn_arr = _quad_vnormals(Vc, qf)
        lap = avg - Vc
        lap_t = lap - (lap * vn_arr).sum(1, keepdims=True) * vn_arr
        Vc = Vc + 0.35 * lap_t

    # Phase 3: Flip-guarded normal-only inverse-limit projection (purely tangential fairing — zero lap_n shrinkage!)
    for it in range(iters):
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        vn_arr = _quad_vnormals(Vc, qf)
        lap = avg - Vc
        lap_t = lap - (lap * vn_arr).sum(1, keepdims=True) * vn_arr
        Vc = Vc + 0.25 * lap_t

        vn_arr = _quad_vnormals(Vc, qf)
        V_lim = _limit_positions(Vc, v_rings, v_opp, val)
        delta = np.zeros_like(Vc)
        for v in range(nv):
            if val[v] == 0:
                continue
            loc.FindClosestPoint(V_lim[v].tolist(), closest, cid, sid, d2)
            c_idx = int(cid)
            if c_idx < 0:
                continue
            d = float(np.sqrt(float(d2)))
            cap = min(max_step_mm, 0.45 * e_loc[v])
            if d > 0.35:
                continue
            cn = ref_cn[c_idx]
            c_dot = float(vn_arr[v] @ cn)
            t = max(0.0, min(1.0, (c_dot - 0.15) / 0.50))
            w = t * t * (3.0 - 2.0 * t)
            if w <= 0.0:
                continue
            dn = float((np.array(closest) - V_lim[v]) @ cn)
            dn = max(-cap, min(cap, dn))
            delta[v] = (0.82 * w * dn) * vn_arr[v]
        if it < iters - 1:
            d_avg = np.zeros_like(delta)
            np.add.at(d_avg, src_e, delta[dst_e])
            d_avg /= deg
            delta = 0.65 * delta + 0.35 * d_avg
        df_old = _quad_flatness(Vc, qf)
        df_new = _quad_flatness(Vc + delta, qf)
        flipped = np.where(((df_new < 0.15) & (df_new < df_old)) | ((df_new < 0.35) & (df_new < df_old - 0.10)))[0]
        if len(flipped):
            bad_v = np.zeros(nv, bool)
            for k in range(4):
                bad_v[qf[flipped, k]] = True
            delta[bad_v] = 0.0
        Vc = Vc + delta

    # Phase 4: Final local untangle until zero folded/bowtie quads remain (damped 1-ring relax + outward-oriented planarization)
    for it_u in range(60):
        df = _quad_flatness(Vc, qf)
        bad_f = np.where(df < 0.05)[0]
        if not len(bad_f):
            break
        bad_v = np.zeros(nv, bool)
        for k in range(4):
            bad_v[qf[bad_f, k]] = True
        bad_v[src_e[bad_v[dst_e]]] = True
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        Vc[bad_v] = Vc[bad_v] + 0.40 * (avg[bad_v] - Vc[bad_v])
        if it_u >= 15:
            df2 = _quad_flatness(Vc, qf)
            still = np.where(df2 < 0.0)[0]
            if len(still):
                vn_u = _quad_vnormals(Vc, qf)
                for fi in still:
                    ids = qf[fi]
                    P = Vc[ids]
                    c = P.mean(0)
                    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
                    n = vt[2]
                    n_ref = vn_u[ids].mean(0)
                    if np.linalg.norm(n_ref) > 1e-9 and float(n @ n_ref) < 0.0:
                        n = -n
                    P_flat = P - 0.5 * np.outer((P - c) @ n, n)
                    d = P_flat - c
                    e1 = d[0] - (d[0] @ n) * n
                    if np.linalg.norm(e1) < 1e-9:
                        e1 = vt[0]
                    e1 /= np.linalg.norm(e1)
                    e2 = np.cross(n, e1)
                    r = max(float(np.linalg.norm(d, axis=1).mean()), 1e-4)
                    # Always arrange (0,1,2,3) CCW about outward normal `n`
                    target = np.array([
                        c + r * (np.cos(k * np.pi / 2.0) * e1 + np.sin(k * np.pi / 2.0) * e2)
                        for k in range(4)
                    ])
                    Vc[ids] = 0.65 * P_flat + 0.35 * target

    left = np.where(_quad_flatness(Vc, qf) < 0.0)[0]
    if len(left):
        _repair_folded_quads(Vc, qf, left)
        log.info("[mesh-to-nurbs] repaired %d folded quad(s) that smoothing could not open, %d left",
                 len(left), int((_quad_flatness(Vc, qf) < 0.0).sum()))
    n_flip = int((_quad_flatness(Vc, qf) < 0.0).sum())
    return Vc, {"loc": loc, "closest": closest, "cid": cid, "sid": sid, "d2": d2, "flipped_quads": n_flip}


def _count_inverted_patches(patches: np.ndarray, steps: int = 5) -> int:
    """Count bicubic Bezier patches containing any inverted interior surface normal on a (steps x steps) grid."""
    if not len(patches):
        return 0
    u = np.linspace(0.0, 1.0, steps)
    Bu = np.column_stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
    dBu = np.column_stack([-3 * (1 - u) ** 2, 3 * (1 - u) * (1 - 3 * u), 3 * u * (2 - 3 * u), 3 * u ** 2])
    du = np.einsum("ai,fijk,bj->fabk", dBu, patches, Bu)
    dv = np.einsum("ai,fijk,bj->fabk", Bu, patches, dBu)
    nrm = np.cross(du, dv)
    nrm_u = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
    fn_avg = nrm.mean(axis=(1, 2))
    fn_avg /= np.maximum(np.linalg.norm(fn_avg, axis=-1, keepdims=True), 1e-12)
    return int(((nrm_u * fn_avg[:, None, None, :]).sum(-1) < 0.0).any(axis=(1, 2)).sum())


def _evaluate_patches(V: np.ndarray, q: ql.QuadMesh, v_rings, v_opp, val: np.ndarray):
    """Watertight 4x4 bicubic Bezier control nets for every quad face (exact C2 uniform B-spline on regular quads,
    exact limit position and tangent plane at every vertex, normals matched across the remaining seams)."""
    V_lim = _limit_positions(V, v_rings, v_opp, val)
    patches = ql.bezier_patches(q, V, V_lim, _cc_tangent_weights)
    ql.fair_corner_twists(q, patches)
    return V_lim, patches


# ------------------------------------------------------------------ Patch layout -> closed openNURBS Brep
def _build_closed_brep(V_lim: np.ndarray, q: ql.QuadMesh, patches: np.ndarray,
                       grids: list[np.ndarray] | None = None) -> tuple[rhino3dm.Brep, dict]:
    """Closed solid Brep with one bicubic face per patch grid and one edge per seam run between patch corners.
    Without `grids` every quad becomes its own face (the plain fallback)."""
    if grids is None:
        grids = [np.array([[4 * f]]) for f in range(len(q.F))]
    is_corner = np.zeros(q.nv, bool)
    for g in grids:
        is_corner[[q.a[side[0]] for side in ql.grid_sides(g)]] = True
    vid = np.full(q.nv, -1)
    vid[is_corner] = np.arange(int(is_corner.sum()))
    verts = [[V_lim[v].tolist(), [], 1e-6] for v in np.where(is_corner)[0]]

    edges, c3, c2, surfs, trims, loops, faces = [], [], [], [], [], [], []
    edge_of: dict[int, tuple[int, int]] = {}         # smallest quad-edge id in the run -> (Brep edge, its first half-edge)
    seam_mm, n_cv, drawn = 0.0, 0, []
    for fi, g in enumerate(grids):
        M, N = g.shape
        cv, ku, kv = ql.surface_net(ql.oriented_patches(patches, g))
        n_cv += cv.shape[0] * cv.shape[1]
        surfs.append(brep3dm._surface_record(False, (4, 4), cv.shape[:2], cv.reshape(-1, 3), ku, kv))
        tis = []
        for side, iso, at in zip(ql.grid_sides(g), (4, 5, 6, 3), (
            lambda t: (t, 0.0), lambda t: (float(M), t), lambda t: (M - t, float(N)), lambda t: (0.0, N - t),
        )):
            cuts = np.where(is_corner[q.a[side]])[0].tolist() + [len(side)]
            for i0, i1 in zip(cuts[:-1], cuts[1:]):
                run = side[i0:i1]
                va, vb = int(vid[q.a[run[0]]]), int(vid[q.b[run[-1]]])
                key = int(q.edge[run].min())
                if key not in edge_of:
                    ei = len(edges)
                    edge_of[key] = (ei, int(run[0]))
                    B = ql.oriented_patches(patches, run[:, None])[:, 0, :, 0]
                    ecv, ek = ql.curve_net(B)
                    mid = (B[:, 0] + 3 * B[:, 1] + 3 * B[:, 2] + B[:, 3]) / 8.0
                    line = np.stack([B[:, 0], mid, mid, B[:, 3]], 1).reshape(-1, 2, 3)
                    seam_mm += float(np.linalg.norm(line[:, 1] - line[:, 0], axis=-1).sum())
                    drawn.append(line)
                    c3.append(brep3dm._curve_record(3, False, 4, ecv, ek))
                    edges.append({"c3i": ei, "vi": [va, vb], "ti": [], "tol": 1e-6, "f": 0.0, "l": float(i1 - i0)})
                    verts[va][1].append(ei)
                    verts[vb][1].append(ei)
                    rev = False
                else:
                    ei, h_first = edge_of[key]
                    if int(q.twin[run[-1]]) != h_first:
                        raise ValueError("patch sides disagree about a shared seam")
                    rev = True
                ti = len(trims)
                edges[ei]["ti"].append(ti)
                tis.append(ti)
                c2.append(brep3dm._curve_record(2, False, 2, np.array([at(float(i0)), at(float(i1))]), np.array([0.0, 0.0, 1.0, 1.0])))
                trims.append({"c2i": ti, "f": 0.0, "l": 1.0, "ei": ei, "vi": [va, vb], "rev": rev, "type": 2,
                              "iso": iso, "li": fi, "tol": (1e-6, 1e-6)})
        loops.append({"ti": tis, "type": 1, "fi": fi})
        faces.append({"li": [fi], "si": fi, "rev": False})
    brep = brep3dm._assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces)
    return brep, {"faces": len(faces), "edges": len(edges), "seam_mm": seam_mm, "control_points": n_cv,
                  "seam_lines": np.concatenate(drawn)}


def _measure_surface_deviation(patches: np.ndarray, ref_mesh: trimesh.Trimesh, loc, closest, cid, sid, d2,
                               eval_mesh: trimesh.Trimesh | None = None) -> dict:
    """Bidirectional surface deviation between evaluated NURBS patches and `ref_mesh`.
    Uses full vertex sets on both sides via vtkStaticCellLocator so missing pockets/slits are caught."""
    pv_m = eval_mesh if eval_mesh is not None else _eval_patches_mesh(patches, steps=4)
    n2m = np.empty(len(pv_m.vertices), np.float64)
    for i, p in enumerate(pv_m.vertices):
        loc.FindClosestPoint(p.tolist(), closest, cid, sid, d2)
        n2m[i] = np.sqrt(float(d2))

    n_loc = vtk.vtkStaticCellLocator()
    n_loc.SetDataSet(sp._trimesh_to_vtk(pv_m))
    n_loc.BuildLocator()
    ref_v = np.asarray(ref_mesh.vertices, np.float64)
    m2n = np.empty(len(ref_v), np.float64)
    cl2 = [0.0, 0.0, 0.0]
    cid2 = vtk.reference(0)
    sid2 = vtk.reference(0)
    d2_2 = vtk.reference(0.0)
    for i, p in enumerate(ref_v):
        n_loc.FindClosestPoint(p.tolist(), cl2, cid2, sid2, d2_2)
        m2n[i] = np.sqrt(float(d2_2))

    return {
        "p50_mm": round(float(np.median(n2m)), 4),
        "p95_mm": round(float(np.percentile(n2m, 95)), 4),
        "p99_mm": round(float(np.percentile(n2m, 99)), 4),
        "max_mm": round(float(n2m.max()), 4),
        "m2n_p50_mm": round(float(np.median(m2n)), 4),
        "m2n_p95_mm": round(float(np.percentile(m2n, 95)), 4),
        "m2n_p99_mm": round(float(np.percentile(m2n, 99)), 4),
        "m2n_max_mm": round(float(m2n.max()), 4),
        "m2n_over_008_count": int((m2n > 0.08).sum()),
        "n2m_over_008_count": int((n2m > 0.08).sum()),
        "ref_verts": int(len(ref_v)),
    }


def _allocate_quads(parts: list[trimesh.Trimesh], total_quads: int) -> list[int]:
    """Distribute `total_quads` proportionally across components without exploding small multi-part budgets."""
    n = len(parts)
    if n == 1:
        return [int(total_quads)]
    areas = np.array([max(float(p.area), 1e-6) for p in parts], np.float64)
    total_area = float(areas.sum())
    min_q = max(128, min(600, int(total_quads) // max(2 * n, 1)))
    rem = max(0, int(total_quads) - n * min_q)
    return [int(min_q + round(rem * (a / total_area))) for a in areas]


def _check_shell_accounting(metal_mesh: trimesh.Trimesh) -> tuple[list[trimesh.Trimesh], list[dict]]:
    """Enumerate every connected component before filtering, attempt bounded repair on open shells, and
    refuse to silently discard any significant non-watertight component."""
    raw_parts = metal_mesh.split(only_watertight=False)
    if not raw_parts:
        raw_parts = [metal_mesh]
    raw_parts = [p for p in raw_parts if len(p.faces) >= 4 and p.area > 1e-4]
    if not raw_parts:
        raise ValueError("No non-degenerate metal components found to convert")
    manifest, usable, unrepairable = [], [], []
    tot_area = sum(float(p.area) for p in raw_parts)
    for ci, comp in enumerate(raw_parts):
        c = comp.copy()
        sp._ensure_outward(c)
        repaired = False
        if not c.is_watertight:
            c, repaired = sp._repair_watertight(c)
            sp._ensure_outward(c)
        open_e, nm_e = sp._edge_topology(c)
        vol = sp._signed_volume(c)
        info = {
            "component": ci,
            "faces": int(len(c.faces)),
            "area_mm2": round(float(c.area), 4),
            "area_share": round(float(c.area) / max(tot_area, 1e-9), 4),
            "watertight": bool(c.is_watertight),
            "repaired": bool(repaired),
            "open_edges": int(open_e),
            "nonmanifold_edges": int(nm_e),
            "signed_volume_mm3": round(float(vol), 4),
            "bounds": np.round(c.bounds, 3).tolist(),
        }
        manifest.append(info)
        if c.is_watertight and open_e == 0 and nm_e == 0 and vol > 0:
            usable.append(c)
        else:
            unrepairable.append(info)
    if unrepairable:
        bad_desc = "; ".join(
            f"comp#{u['component']} area={u['area_mm2']}mm2 ({u['area_share']*100:.1f}%) open={u['open_edges']} nm={u['nonmanifold_edges']} vol={u['signed_volume_mm3']}"
            for u in unrepairable
        )
        raise RuntimeError(f"Refusing to discard open/non-manifold metal shell(s): {bad_desc}")
    return usable, manifest


def _eval_patches_mesh(patches: np.ndarray, steps: int = 3) -> trimesh.Trimesh:
    """Evaluate exact bicubic Bezier patches on a (steps x steps) grid and weld shared seams cleanly."""
    u = np.linspace(0.0, 1.0, steps)
    Bu = np.column_stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
    grid = np.einsum("ai,fijk,bj->fabk", Bu, patches, Bu)
    nf = len(patches)
    verts = grid.reshape(-1, 3)
    k = steps - 1
    qidx = []
    for p in range(nf):
        off = p * steps * steps
        for i in range(k):
            for j in range(k):
                v00 = off + i * steps + j
                v10 = off + (i + 1) * steps + j
                v11 = off + (i + 1) * steps + j + 1
                v01 = off + i * steps + j + 1
                qidx.append((v00, v10, v11))
                qidx.append((v00, v11, v01))
    tm = trimesh.Trimesh(verts, np.array(qidx, np.int64), process=False)
    tm.merge_vertices(digits_vertex=5)
    return tm


def _quad_breps(metal_mesh: trimesh.Trimesh, total_quads: int = 60000,
                        pack_faces: bool = True, return_preview: bool = False, extras: list | None = None):
    """Convert a closed watertight triangle mesh (single or multiple disconnected shells) into real,
    closed, solid, valid degree (3, 3) openNURBS Brep polysurface(s). `extras` receives, per component, the fitted
    quad control net ("V", "qf") and the seam line segments ("seams") for the SubD export and the preview."""
    t0 = time.time()
    parts, shell_manifest = _check_shell_accounting(metal_mesh)
    quad_alloc = _allocate_quads(parts, total_quads)

    breps = []
    previews = []
    tot_quads = tot_faces = tot_flipped = tot_patch_inv = 0
    tot_m2n_over = tot_n2m_over = 0
    dev_p50, dev_p95, dev_p99, dev_max = [], [], [], []
    m2n_p50, m2n_p95, m2n_p99, m2n_max = [], [], [], []
    eval_vols = []
    all_valid = all_solid = True
    fallback_unpacked = 0
    tot_edges = tot_cv = tot_ev = 0
    tot_seam_mm = 0.0
    seam_deg = []

    for ci, (comp, tq) in enumerate(zip(parts, quad_alloc)):
        log.info("[mesh-to-nurbs] comp %d/%d: tris=%d area=%.1f target_quads=%d", ci + 1, len(parts), len(comp.faces), comp.area, tq)
        V, qf = _quad_remesh(comp, tq)
        he, v_rings, v_opp, _ = _build_halfedge(len(V), qf)
        val = np.array([len(r) for r in v_rings], int)
        V_sw, loc_info = _shrinkwrap_limit(V, qf, v_rings, v_opp, val, comp, iters=6, max_step_mm=0.05)
        n_flip = int(loc_info.get("flipped_quads", 0))
        tot_flipped += n_flip
        qm = ql.QuadMesh(len(V_sw), qf)
        V_lim, patches = _evaluate_patches(V_sw, qm, v_rings, v_opp, val)
        n_pinv = _count_inverted_patches(patches)
        tot_patch_inv += n_pinv
        if n_pinv:
            log.warning("[mesh-to-nurbs] comp %d/%d has %d patch(es) with inverted interior normal sample(s)", ci + 1, len(parts), n_pinv)
        pv_m = _eval_patches_mesh(patches, steps=3)
        eval_vol = sp._signed_volume(pv_m)
        eval_vols.append(eval_vol)
        dev = _measure_surface_deviation(patches, comp, loc_info["loc"], loc_info["closest"], loc_info["cid"], loc_info["sid"], loc_info["d2"], eval_mesh=pv_m)
        dev_p50.append(dev["p50_mm"])
        dev_p95.append(dev["p95_mm"])
        dev_p99.append(dev["p99_mm"])
        dev_max.append(dev["max_mm"])
        m2n_p50.append(dev["m2n_p50_mm"])
        m2n_p95.append(dev["m2n_p95_mm"])
        m2n_p99.append(dev["m2n_p99_mm"])
        m2n_max.append(dev["m2n_max_mm"])
        tot_m2n_over += dev["m2n_over_008_count"]
        tot_n2m_over += dev["n2m_over_008_count"]

        brep, info, grids = None, None, None
        if pack_faces:
            try:
                grids = ql.patch_layout(qm)
                brep, info = _build_closed_brep(V_lim, qm, patches, grids)
            except ValueError as exc:
                log.warning("[mesh-to-nurbs] patch layout failed: %s", exc)
        if brep is None or not brep.IsValid or not brep.IsSolid:
            if pack_faces:
                log.warning("[mesh-to-nurbs] merged Brep unusable (%s); falling back to one face per quad",
                            brep.IsValidWithLog[1][:200] if brep is not None else "not built")
                fallback_unpacked += 1
            grids = None
            brep, info = _build_closed_brep(V_lim, qm, patches)
        if brep is None:
            raise RuntimeError(f"openNURBS Brep assembly returned None on component {ci}")
        all_valid = all_valid and bool(brep.IsValid)
        all_solid = all_solid and bool(brep.IsSolid)
        tot_quads += len(qf)
        tot_faces += info["faces"]
        tot_edges += info["edges"]
        tot_seam_mm += info["seam_mm"]
        tot_cv += info["control_points"]
        tot_ev += int((val[val > 0] != 4).sum())
        on_seam = np.concatenate([np.concatenate(ql.grid_sides(g)) for g in grids]) if grids is not None else np.arange(len(qm.a))
        seam_deg.append(ql.seam_angles(qm, patches, on_seam[on_seam < qm.twin[on_seam]]).max(1))
        breps.append(brep)
        if extras is not None:
            extras.append({"V": V_sw, "qf": qf, "seams": info["seam_lines"]})
        if return_preview:
            previews.append(pv_m)

    tot_vol = float(sum(eval_vols))
    positive_vol = all(v > 0 for v in eval_vols)
    quality_warnings = []
    if float(np.max(m2n_p95)) > 0.015:
        quality_warnings.append(f"M->N p95={np.max(m2n_p95):.4f}mm > 0.015mm")
    if float(np.max(m2n_p99)) > 0.040:
        quality_warnings.append(f"M->N p99={np.max(m2n_p99):.4f}mm > 0.040mm")
    if float(np.max(m2n_max)) > 0.080:
        quality_warnings.append(f"M->N max={np.max(m2n_max):.4f}mm > 0.080mm ({tot_m2n_over} verts)")
    if fallback_unpacked:
        quality_warnings.append(f"packed Brep fell back to unpacked patches on {fallback_unpacked} component(s)")
    if tot_patch_inv:
        quality_warnings.append(f"{tot_patch_inv} patch(es) with inverted interior normals")

    deg = np.concatenate(seam_deg)
    stats = {
        "components": len(breps),
        "input_components": len(shell_manifest),
        "skipped_components": 0,
        "shell_manifest": shell_manifest,
        "quads": int(tot_quads),
        "nurbs_faces": int(tot_faces),
        "nurbs_edges": int(tot_edges),
        "seam_length_mm": round(tot_seam_mm, 1),
        "control_points": int(tot_cv),
        "extraordinary_points": int(tot_ev),
        "seam_angle_p99_deg": round(float(np.percentile(deg, 99)), 2),
        "seam_angle_max_deg": round(float(deg.max()), 2),
        "packed": bool(pack_faces and tot_faces < tot_quads),
        "fallback_unpacked": int(fallback_unpacked),
        "flipped_quads": int(tot_flipped),
        "inverted_patches": int(tot_patch_inv),
        "valid": bool(all_valid),
        "solid": bool(all_solid),
        "positive_volume": bool(positive_vol),
        "volume_mm3": round(tot_vol, 4),
        "p50_mm": round(float(np.median(dev_p50)), 4),
        "p95_mm": round(float(np.max(dev_p95)), 4),
        "p99_mm": round(float(np.max(dev_p99)), 4),
        "max_mm": round(float(np.max(dev_max)), 4),
        "m2n_p50_mm": round(float(np.median(m2n_p50)), 4),
        "m2n_p95_mm": round(float(np.max(m2n_p95)), 4),
        "m2n_p99_mm": round(float(np.max(m2n_p99)), 4),
        "m2n_max_mm": round(float(np.max(m2n_max)), 4),
        "m2n_over_008_count": int(tot_m2n_over),
        "n2m_over_008_count": int(tot_n2m_over),
        "quality_ok": len(quality_warnings) == 0,
        "quality_warnings": quality_warnings,
        "elapsed_s": round(time.time() - t0, 2),
    }
    log.info("[mesh-to-nurbs] done in %.2fs | %s", stats["elapsed_s"], {k: v for k, v in stats.items() if k != "shell_manifest"})
    # Hard integrity gate: never publish invalid, non-solid, flipped, or inside-out Breps as success
    problems = []
    if not all_valid:
        problems.append("invalid Brep")
    if not all_solid:
        problems.append("non-solid Brep")
    if not positive_vol:
        problems.append(f"negative/zero signed volume ({tot_vol:.4f} mm3)")
    if tot_flipped > 0:
        problems.append(f"{tot_flipped} flipped/bowtie quad(s)")
    if problems:
        raise RuntimeError("Mesh-to-NURBS integrity check failed: " + "; ".join(problems))
    return (breps, stats, previews) if return_preview else (breps, stats)


def _known_directions(mesh: trimesh.Trimesh, comp: trimesh.Trimesh):
    """The true surface directions kept with `mesh`, for the points of its shell `comp` (a repaired shell may have a few new
    points: they get the direction their triangles suggest). None when the mesh has none."""
    s = shading.of(mesh)
    if s is None or s.ndim != 2:
        return None
    d, j = cKDTree(mesh.vertices).query(comp.vertices)
    return np.where((d < 1e-6)[:, None], s[j] / shading.STEP, comp.vertex_normals)


def _large_face_brep(comp: trimesh.Trimesh, directions=None):
    """(Brep, stats, preview mesh, seam lines) for one closed shell, as few large trimmed faces (surface_fit)."""
    from . import surface_fit
    brep, info = surface_fit.fit_brep(comp.vertices, comp.faces, N=directions)
    if brep is None or not brep.IsValid or not brep.IsSolid:
        raise RuntimeError("large-face solid is not valid: " + (brep.IsValidWithLog[1][:200] if brep is not None else "not built"))
    pv = shading.attach(trimesh.Trimesh(info["verts"], np.asarray(comp.faces), process=False), info["normals"])
    vol, vol_in = sp._signed_volume(pv), sp._signed_volume(comp)
    if vol <= 0 or abs(vol - vol_in) > 0.02 * abs(vol_in):
        raise RuntimeError(f"large-face solid changed the volume from {vol_in:.3f} to {vol:.3f} mm3")
    m2n, n2m, ang = info["m2n"], info["n2m"], info["angles"]
    if max(m2n.max(), n2m.max()) > 0.2:
        raise RuntimeError(f"large-face surface is up to {max(m2n.max(), n2m.max()):.3f} mm off the smoothed mesh")

    def dist(d, pre):
        return {f"{pre}p50_mm": round(float(np.median(d)), 4), f"{pre}p95_mm": round(float(np.percentile(d, 95)), 4),
                f"{pre}p99_mm": round(float(np.percentile(d, 99)), 4), f"{pre}max_mm": round(float(d.max()), 4)}
    warn = []
    if max(m2n.max(), n2m.max()) > 0.08:
        warn.append(f"surface is up to {max(m2n.max(), n2m.max()):.3f} mm off the smoothed mesh in places")
    if info["corner_min_deg"] < 12:
        warn.append(f"a surface has a very thin corner ({info['corner_min_deg']:.0f} deg); some programs may not fill it")
    if info["tangled"]:
        warn.append(f"{info['tangled']} face edge(s) cross each other; later booleans may fail there")
    if info["turned"] > 20:
        warn.append(f"{info['turned']} tiny creased spots")
    stats = {
        "components": 1, "input_components": 1, "skipped_components": 0, "quads": 0,
        "nurbs_faces": info["faces"], "nurbs_edges": info["edges"], "seam_length_mm": round(info["seam_mm"], 1),
        "control_points": info["control_points"], "extraordinary_points": 0,
        "seam_angle_p99_deg": round(float(np.percentile(ang, 99)), 2), "seam_angle_max_deg": round(float(ang.max()), 2),
        "seam_gap_max_mm": round(info["gap_max_mm"], 4),
        "packed": True, "fallback_unpacked": 0, "flipped_quads": 0, "inverted_patches": 0,
        "valid": True, "solid": True, "positive_volume": True, "volume_mm3": round(float(vol), 4),
        **dist(n2m, ""), **dist(m2n, "m2n_"),
        "m2n_over_008_count": int((m2n > 0.08).sum()), "n2m_over_008_count": int((n2m > 0.08).sum()),
        "quality_ok": not warn, "quality_warnings": warn,
    }
    return brep, stats, pv, info["seam_lines"]


def mesh_to_nurbs_breps(metal_mesh: trimesh.Trimesh, total_quads: int = 60000, pack_faces: bool = True,
                        return_preview: bool = False, extras: list | None = None, layout: str = "faces"):
    """Closed watertight triangle mesh (one or more shells) -> valid, solid bicubic Brep(s).
    layout="faces": few large trimmed faces (surface_fit); a shell it cannot handle falls back to the quad grid.
    layout="quads": QuadriFlow quad grid (many four-sided faces). `extras` receives per component "seams" (line segments)
    and, for quad grids, the control net ("V", "qf")."""
    if layout != "faces":
        return _quad_breps(metal_mesh, total_quads, pack_faces, return_preview, extras)
    t0 = time.time()
    parts, shell_manifest = _check_shell_accounting(metal_mesh)
    breps, previews, all_stats = [], [], []
    for ci, (comp, tq) in enumerate(zip(parts, _allocate_quads(parts, total_quads))):
        log.info("[mesh-to-nurbs] comp %d/%d: tris=%d area=%.1f, large faces", ci + 1, len(parts), len(comp.faces), comp.area)
        try:
            brep, st, pv, seams = _large_face_brep(comp, _known_directions(metal_mesh, comp))
            net = {"seams": seams}
        except Exception as exc:                                     # any failure here has a slower, proven alternative
            log.exception("[mesh-to-nurbs] large faces failed on component %d; using the quad grid", ci + 1)
            sub = []
            bs, st, pvs = _quad_breps(comp, tq, pack_faces, True, sub)
            brep, pv, net = bs[0], pvs[0], sub[0]
            st["quality_warnings"] = st["quality_warnings"] + [f"large faces were not possible ({exc}); this part has many small faces"]
            st["quality_ok"] = False
        breps.append(brep)
        previews.append(pv)
        all_stats.append(st)
        if extras is not None:
            extras.append(net)
    stats = _combine_stats(all_stats)
    stats["shell_manifest"] = shell_manifest
    stats["elapsed_s"] = round(time.time() - t0, 2)
    log.info("[mesh-to-nurbs] done in %.2fs | %s", stats["elapsed_s"], {k: v for k, v in stats.items() if k != "shell_manifest"})
    return (breps, stats, previews) if return_preview else (breps, stats)


def _combine_stats(all_stats: list[dict]) -> dict:
    """One summary for several converted shells or objects: totals, and the worst value of every quality measure."""
    warnings = [w for s in all_stats for w in s["quality_warnings"]]
    return {
        "components": sum(s["components"] for s in all_stats),
        "input_components": sum(s["input_components"] for s in all_stats),
        "skipped_components": sum(s["skipped_components"] for s in all_stats),
        "quads": sum(s["quads"] for s in all_stats),
        "nurbs_faces": sum(s["nurbs_faces"] for s in all_stats),
        "nurbs_edges": sum(s["nurbs_edges"] for s in all_stats),
        "seam_length_mm": round(sum(s["seam_length_mm"] for s in all_stats), 1),
        "control_points": sum(s["control_points"] for s in all_stats),
        "extraordinary_points": sum(s["extraordinary_points"] for s in all_stats),
        "seam_angle_p99_deg": max(s["seam_angle_p99_deg"] for s in all_stats),
        "seam_angle_max_deg": max(s["seam_angle_max_deg"] for s in all_stats),
        "packed": any(s["packed"] for s in all_stats),
        "fallback_unpacked": sum(s["fallback_unpacked"] for s in all_stats),
        "flipped_quads": sum(s["flipped_quads"] for s in all_stats),
        "inverted_patches": sum(s["inverted_patches"] for s in all_stats),
        "valid": all(s["valid"] for s in all_stats),
        "solid": all(s["solid"] for s in all_stats),
        "positive_volume": all(s["positive_volume"] for s in all_stats),
        "volume_mm3": round(sum(s["volume_mm3"] for s in all_stats), 4),
        "p50_mm": round(float(np.median([s["p50_mm"] for s in all_stats])), 4),
        "p95_mm": round(float(max(s["p95_mm"] for s in all_stats)), 4),
        "p99_mm": round(float(max(s["p99_mm"] for s in all_stats)), 4),
        "max_mm": round(float(max(s["max_mm"] for s in all_stats)), 4),
        "m2n_p50_mm": round(float(np.median([s["m2n_p50_mm"] for s in all_stats])), 4),
        "m2n_p95_mm": round(float(max(s["m2n_p95_mm"] for s in all_stats)), 4),
        "m2n_p99_mm": round(float(max(s["m2n_p99_mm"] for s in all_stats)), 4),
        "m2n_max_mm": round(float(max(s["m2n_max_mm"] for s in all_stats)), 4),
        "m2n_over_008_count": sum(s["m2n_over_008_count"] for s in all_stats),
        "n2m_over_008_count": sum(s["n2m_over_008_count"] for s in all_stats),
        "seam_gap_max_mm": max(s.get("seam_gap_max_mm", 0.0) for s in all_stats),
        "quality_ok": not warnings,
        "quality_warnings": warnings,
    }


def _subd_nets(sources, total_quads: int, T_flat, copy_attrs) -> list:
    """Quad control nets (V, quads, attributes) for the SubD file; reuses the ones a quad-grid conversion already made."""
    nets = []
    for tm, attrs, extras in sources:
        parts, _ = _check_shell_accounting(tm)
        for i, (comp, tq) in enumerate(zip(parts, _allocate_quads(parts, total_quads))):
            if "qf" in extras[i]:
                V, qf = extras[i]["V"], extras[i]["qf"]
            else:
                V, qf = _quad_remesh(comp, tq)
                _, rings, opp, _ = _build_halfedge(len(V), qf)
                V, _ = _shrinkwrap_limit(V, qf, rings, opp, np.array([len(r) for r in rings], int), comp)
            if T_flat is not None:
                V = trimesh.transform_points(V, T_flat)
            nets.append((V, qf, copy_attrs(attrs, (attrs.Name or "MeshToNURBS metal") + (f" #{i + 1}" if len(parts) > 1 else ""))))
    return nets


def _write_subd_3dm(model: rhino3dm.File3dm, new_breps: list, nets: list, path: str, rhino_version: int) -> None:
    """Save `model` again with each converted metal Brep swapped for the equivalent single SubD object."""
    from .subd3dm import quads_to_subd
    subds = [(quads_to_subd(V, qf), at) for V, qf, at in nets]
    brep_ids = [model.Objects[i].Attributes.Id for i in range(len(model.Objects) - len(new_breps), len(model.Objects))]
    for oid in brep_ids:
        model.Objects.Delete(oid)
    for sd, at in subds:
        model.Objects.Add(sd, at)
    part = path + ".part"
    try:
        if not model.Write(part, rhino_version):
            raise IOError("could not write the file")
        back = rhino3dm.File3dm.Read(part)
        got = [o.Geometry for o in back.Objects if isinstance(o.Geometry, rhino3dm.SubD)] if back else []
        if len(got) != len(subds) or not all(g.IsValid and g.IsSolid for g in got):
            raise IOError("read-back found a missing, invalid or open SubD")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def convert_3dm(mesh_3dm_path: str, out_nurbs_3dm_path: str, total_quads: int = 60000,
                pack_faces: bool = True, rhino_version: int = 7,
                preview_cache_path: str | None = None, metal_ids: set[str] | None = None,
                lay_flat_xform: np.ndarray | None = None, subd_path: str | None = None,
                layout: str = "faces") -> dict:
    """Read a finished `Mesh (Smooth)` .3dm, replace its metal mesh object(s) in-place with real closed
    solid degree (3, 3) NURBS polysurfaces, keeping all gems, blocks, layers, and materials untouched.
    When `lay_flat_xform` is provided, QuadriFlow runs in the original axis-aligned orientation (faster,
    more uniform quads, far less distortion) and the resulting Breps + preview are transformed back to Z=0.
    `layout`: see mesh_to_nurbs_breps. `subd_path` also saves the shape as one Rhino SubD object (Rhino 7+ only; needs the
    slow quad step); a SubD problem never fails the NURBS."""
    from . import parser, exporter
    model = rhino3dm.File3dm.Read(mesh_3dm_path)
    if model is None:
        raise IOError(f"Could not read {mesh_3dm_path}")
    scale = parser.mm_per_unit(model)
    n_mats = len(model.Materials)
    T_flat = None
    T_inv = None
    if lay_flat_xform is not None:
        arr = np.asarray(lay_flat_xform, dtype=np.float64)
        if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
            T_flat = arr
            T_inv = np.linalg.inv(arr)

    def _copy_attrs(src, name_override=None):
        at = rhino3dm.ObjectAttributes()
        for attr in ("Name", "LayerIndex", "ObjectColor", "ColorSource", "MaterialIndex", "MaterialSource",
                     "PlotColor", "PlotColorSource", "PlotWeight", "PlotWeightSource",
                     "LinetypeIndex", "LinetypeSource", "Visible", "DisplayOrder", "Mode",
                     "CastsShadows", "ReceivesShadows", "WireDensity", "Url"):
            try:
                val = getattr(src, attr)
                if attr == "MaterialIndex" and not (0 <= val < n_mats):
                    continue
                setattr(at, attr, val)
            except Exception:
                pass
        try:
            for k, v in (src.GetUserStrings() or []):
                at.SetUserString(k, v)
        except Exception:
            pass
        if name_override:
            at.Name = name_override
        return at

    metal_objs = []
    manifest_set = {str(x) for x in metal_ids} if metal_ids else None
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        if ob.Attributes.IsInstanceDefinitionObject:
            continue
        if not isinstance(ob.Geometry, rhino3dm.Mesh):
            continue
        if manifest_set is not None:
            is_metal = str(ob.Attributes.Id) in manifest_set
        else:
            lyr = model.Layers[ob.Attributes.LayerIndex].Name if 0 <= ob.Attributes.LayerIndex < len(model.Layers) else ""
            label = f"{lyr} {ob.Attributes.Name or ''}"
            is_metal = parser._has(label, parser.PRONG_KW) or not parser._has(label, parser.GEM_KW)
        if is_metal:
            metal_objs.append((ob.Attributes.Id, _copy_attrs(ob.Attributes), ob.Geometry))

    if not metal_objs:
        raise ValueError("No metal mesh found in the Mesh (Smooth) output to convert")

    if abs(scale - 1.0) > 1e-6:
        t_mm = rhino3dm.Transform.Scale(rhino3dm.Point3d(0, 0, 0), scale)
        m_ids = {oid for oid, _, _ in metal_objs}
        for i in range(len(model.Objects)):
            ob = model.Objects[i]
            if ob.Attributes.IsInstanceDefinitionObject or ob.Attributes.Id in m_ids:
                continue
            if not ob.Geometry.Transform(t_mm):
                raise IOError(f"Failed to scale object {ob.Attributes.Id} into millimetres")
        model.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters

    all_stats = []
    new_breps = []
    pv_meshes = []
    subd_src = []
    seam_lines = []
    rh_flat = exporter._rh_xform(T_flat, 1.0) if T_flat is not None else None
    for oid, attrs, rm in metal_objs:
        tm, _ = parser.geometry_to_mesh(rm, scale)
        if tm is None or not len(tm.faces):
            raise ValueError(f"Metal mesh object {oid} yielded no triangles")
        if len(rm.Normals) == len(tm.vertices):                      # the smoothing step saved the true surface directions
            shading.attach(tm, [[q.X, q.Y, q.Z] for q in (rm.Normals[i] for i in range(len(rm.Normals)))])
        if T_inv is not None:
            tm = shading.moved(tm, T_inv)
        extras = []
        if preview_cache_path:
            breps, st, prevs = mesh_to_nurbs_breps(tm, total_quads=total_quads, pack_faces=pack_faces, return_preview=True, extras=extras, layout=layout)
            if T_flat is not None:
                prevs = [shading.moved(pm, T_flat) for pm in prevs]
            pv_meshes.extend(prevs)
        else:
            breps, st = mesh_to_nurbs_breps(tm, total_quads=total_quads, pack_faces=pack_faces, extras=extras, layout=layout)
        if rh_flat is not None:
            for b in breps:
                if not b.Transform(rh_flat):
                    raise IOError("Failed to transform NURBS Brep back into lay_flat pose")
        all_stats.append(st)
        for bi, b in enumerate(breps):
            nm = (attrs.Name or "MeshToNURBS metal") + (f" #{bi + 1}" if len(breps) > 1 else "")
            at = _copy_attrs(attrs, name_override=nm)
            at.WireDensity = -1                                      # no isocurves: Rhino draws only the real face edges
            new_breps.append((b, at))
            net = extras[bi]
            if T_flat is not None:
                net["seams"] = trimesh.transform_points(net["seams"].reshape(-1, 3), T_flat).reshape(-1, 2, 3)
            seam_lines.append(net["seams"])
        if subd_path:
            subd_src.append((tm, attrs, extras))

    n_before = len(model.Objects)
    for oid, _, _ in metal_objs:
        model.Objects.Delete(oid)
    if len(model.Objects) != n_before - len(metal_objs):
        raise IOError("Failed to delete original metal mesh object(s) before inserting NURBS Breps")
    for b, at in new_breps:
        model.Objects.AddBrep(b, at)

    tmp_3dm = out_nurbs_3dm_path + ".part"
    tmp_pv = (preview_cache_path + ".part.npz") if preview_cache_path else None
    readback_problems = []
    try:
        if not model.Write(tmp_3dm, int(rhino_version)):
            raise IOError("Failed to write mesh_to_nurbs .3dm")
        # Mandatory read-back verification before publishing the output file
        back = rhino3dm.File3dm.Read(tmp_3dm)
        if back is None:
            raise IOError("Read-back failed: written mesh_to_nurbs .3dm cannot be reopened")
        if back.ArchiveVersion != int(rhino_version) * 10:
            readback_problems.append(f"archive={back.ArchiveVersion // 10}, wanted={rhino_version}")
        if back.Settings.ModelUnitSystem != rhino3dm.UnitSystem.Millimeters:
            readback_problems.append(f"units={back.Settings.ModelUnitSystem.name}, expected=Millimeters")
        expected_faces = sum(s["nurbs_faces"] for s in all_stats)
        back_breps = [o.Geometry for o in back.Objects if isinstance(o.Geometry, rhino3dm.Brep) and not o.Attributes.IsInstanceDefinitionObject]
        bad_back = [idx for idx, b in enumerate(back_breps) if not (b.IsValid and b.IsSolid)]
        if len(back_breps) < len(new_breps):
            readback_problems.append(f"brep_count={len(back_breps)} < expected={len(new_breps)}")
        if bad_back:
            readback_problems.append(f"invalid_or_open_breps={bad_back}")
        # Verify the newly written metal Brep face count matches (last len(new_breps) objects)
        metal_back_faces = sum(len(o.Geometry.Faces) for o in [model_o for model_o in back.Objects if isinstance(model_o.Geometry, rhino3dm.Brep) and not model_o.Attributes.IsInstanceDefinitionObject][-len(new_breps):])
        if metal_back_faces != expected_faces:
            readback_problems.append(f"metal_faces={metal_back_faces} != expected={expected_faces}")
        if readback_problems:
            raise RuntimeError("mesh_to_nurbs .3dm read-back verification failed: " + "; ".join(readback_problems))

        os.replace(tmp_3dm, out_nurbs_3dm_path)
        if preview_cache_path and pv_meshes:
            comb = pv_meshes[0] if len(pv_meshes) == 1 else trimesh.util.concatenate(pv_meshes)
            dirs = [shading.of(pm) for pm in pv_meshes]
            np.savez(tmp_pv, v=np.asarray(comb.vertices, np.float32), f=np.asarray(comb.faces, np.uint32),
                     s=np.concatenate(seam_lines).astype(np.float32),
                     **({"n": np.concatenate(dirs)} if all(d is not None and d.ndim == 2 for d in dirs) else {}))
            os.replace(tmp_pv, preview_cache_path)
    finally:
        for tp in (tmp_3dm, tmp_pv):
            if tp and os.path.exists(tp):
                try:
                    os.remove(tp)
                except OSError:
                    pass

    all_warnings = [w for s in all_stats for w in s["quality_warnings"]]
    subd_mb = None
    if subd_path:
        try:
            nets = _subd_nets(subd_src, total_quads, T_flat, _copy_attrs)
            _write_subd_3dm(model, new_breps, nets, subd_path, max(7, int(rhino_version)))
            subd_mb = round(os.path.getsize(subd_path) / 1e6, 2)
        except Exception as exc:
            log.exception("[mesh-to-nurbs] SubD export failed")
            all_warnings.append(f"SubD file was not written: {exc}")
    combined = {
        **_combine_stats(all_stats),
        "quality_ok": len(all_warnings) == 0,
        "quality_warnings": all_warnings,
        "readback_ok": True,
        "subd_mb": subd_mb,
        "readback_problems": [],
        "elapsed_s": round(sum(s["elapsed_s"] for s in all_stats), 2),
        "file_mb": round(os.path.getsize(out_nurbs_3dm_path) / 1e6, 2),
    }
    return combined
