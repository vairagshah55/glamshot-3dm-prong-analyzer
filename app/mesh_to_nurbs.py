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
import trimesh
import vtk
from vtk.util import numpy_support as vn

from . import brep3dm, surface_polish as sp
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
    data = np.load(in_path)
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


def _quad_remesh(tri_mesh: trimesh.Trimesh, target_quads: int, max_input_tris: int | None = None,
                 timeout: float = 240.0) -> tuple[np.ndarray, np.ndarray]:
    """Run QuadriFlow (uniform scale, full detail up to 360k tris) in an isolated worker -> (verts, quads).
    QuadriFlow's time grows with its input size, so a coarse quad target gets a proportionally coarser input (8
    triangles per wanted quad, at least 60k, at most 360k) instead of timing out on a 360k-triangle mesh."""
    m = tri_mesh
    if max_input_tris is None:
        max_input_tris = int(min(360000, max(60000, 8 * int(target_quads))))
    if len(m.faces) > max_input_tris:
        pd = sp._trimesh_to_vtk(m)
        qd = vtk.vtkQuadricDecimation()
        qd.SetInputData(pd)
        qd.SetTargetReduction(1.0 - float(max_input_tris) / float(len(m.faces)))
        qd.VolumePreservationOn()
        qd.Update()
        m = sp._vtk_to_trimesh(qd.GetOutput())
        m.merge_vertices(digits_vertex=5)
        m.update_faces(m.nondegenerate_faces())
        m.remove_unreferenced_vertices()
    if not m.is_winding_consistent:
        trimesh.repair.fix_normals(m)
    elif m.is_watertight and m.volume < 0:
        m = m.copy()
        m.invert()

    with tempfile.TemporaryDirectory() as tmp:
        in_p = os.path.join(tmp, "in.npz")
        out_p = os.path.join(tmp, "out.npz")
        np.savez(in_p, v=np.asarray(m.vertices, np.float32), f=np.asarray(m.faces, np.int32))
        p = mp.Process(target=_quadriflow_worker, args=((in_p, out_p, target_quads, False, 0),))
        p.start()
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
        with np.load(out_p) as out:
            return out["v"].astype(np.float64), out["f"].astype(np.int64)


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
    """Dot product between each quad's two triangle normals (< 0 indicates a folded/twisted quad)."""
    qp = V[qf]
    fn1 = np.cross(qp[:, 1] - qp[:, 0], qp[:, 2] - qp[:, 0])
    fn2 = np.cross(qp[:, 2] - qp[:, 0], qp[:, 3] - qp[:, 0])
    return (fn1 * fn2).sum(1) / np.maximum(np.linalg.norm(fn1, axis=1) * np.linalg.norm(fn2, axis=1), 1e-12)


def _quad_vnormals(X: np.ndarray, qf: np.ndarray) -> np.ndarray:
    qp = X[qf]
    fn = np.cross(qp[:, 1] - qp[:, 0], qp[:, 2] - qp[:, 0]) + np.cross(qp[:, 2] - qp[:, 0], qp[:, 3] - qp[:, 0])
    vn_arr = np.zeros_like(X)
    for k in range(4):
        np.add.at(vn_arr, qf[:, k], fn)
    vn_arr /= np.maximum(np.linalg.norm(vn_arr, axis=1, keepdims=True), 1e-12)
    return vn_arr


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
    # Phase 1: Pure local untangling around severely twisted quads (df < 0.25 preserves legitimate ridges)
    for _ in range(25):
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
        Vc[bad_v] = Vc[bad_v] + 0.65 * (avg[bad_v] - Vc[bad_v])

    # Phase 2: Global tangential equalization (preserves ridges & volume while cleaning bore rims)
    for _ in range(3):
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        vn_arr = _quad_vnormals(Vc, qf)
        lap = avg - Vc
        lap_t = lap - (lap * vn_arr).sum(1, keepdims=True) * vn_arr
        Vc = Vc + 0.35 * lap_t

    # Phase 3: Flip-guarded normal-only inverse-limit projection with smoothstep cosine weight
    closest = [0.0, 0.0, 0.0]
    cid = vtk.reference(0)
    sid = vtk.reference(0)
    d2 = vtk.reference(0.0)
    for it in range(iters):
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        vn_arr = _quad_vnormals(Vc, qf)
        lap = avg - Vc
        lap_t = lap - (lap * vn_arr).sum(1, keepdims=True) * vn_arr
        Vc = Vc + 0.25 * lap_t + 0.05 * (lap - lap_t)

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

    # Phase 4: Final local untangle until zero folded quads remain
    for _ in range(40):
        df = _quad_flatness(Vc, qf)
        bad_f = df < 0.08
        if not bad_f.any():
            break
        bad_v = np.zeros(nv, bool)
        for k in range(4):
            bad_v[qf[bad_f, k]] = True
        bad_v[src_e[bad_v[dst_e]]] = True
        avg = np.zeros_like(Vc)
        np.add.at(avg, src_e, Vc[dst_e])
        avg /= deg
        Vc[bad_v] = Vc[bad_v] + 0.55 * (avg[bad_v] - Vc[bad_v])

    n_flip = int((_quad_flatness(Vc, qf) < 0.0).sum())
    return Vc, {"loc": loc, "closest": closest, "cid": cid, "sid": sid, "d2": d2, "flipped_quads": n_flip}


def _evaluate_patches(V: np.ndarray, qf: np.ndarray, he: dict, v_rings, v_opp, val: np.ndarray):
    """Build watertight 4x4 bicubic Bezier control nets for every quad face (exact C2 uniform B-spline
    on regular quads, bit-exact shared cubic boundaries & exact limit tangent plane at all vertices)."""
    V_lim = _limit_positions(V, v_rings, v_opp, val)
    edge_cp = {}
    for (a, b), (fi, k) in he.items():
        if val[a] == 4 and val[b] == 4:
            qL = qf[fi]
            p0, p1, p2, p3 = V[a], V[b], V[qL[(k + 2) % 4]], V[qL[(k + 3) % 4]]
            tfi, tk = he[(b, a)]
            qR = qf[tfi]
            q2, q3 = V[qR[(tk + 3) % 4]], V[qR[(tk + 2) % 4]]
            edge_cp[(a, b)] = (8 * p0 + 4 * p1 + 2 * p3 + p2 + 2 * q3 + q2) / 18.0
        else:
            ring, opps = v_rings[a], v_opp[a]
            na = int(val[a])
            j0 = ring.index(b)
            w_e, w_c = _cc_tangent_weights(na)
            tvec = np.zeros(3)
            for j in range(na):
                tvec += w_e[j] * V[ring[(j0 + j) % na]] + w_c[j] * V[opps[(j0 + j) % na]]
            edge_cp[(a, b)] = V_lim[a] + tvec

    nf = len(qf)
    patches = np.zeros((nf, 4, 4, 3), np.float64)
    for fi, q in enumerate(qf):
        a, b, c, d = (int(q[0]), int(q[1]), int(q[2]), int(q[3]))
        B = patches[fi]
        B[0, 0], B[3, 0], B[3, 3], B[0, 3] = V_lim[a], V_lim[b], V_lim[c], V_lim[d]
        B[1, 0], B[2, 0] = edge_cp[(a, b)], edge_cp[(b, a)]
        B[3, 1], B[3, 2] = edge_cp[(b, c)], edge_cp[(c, b)]
        B[2, 3], B[1, 3] = edge_cp[(c, d)], edge_cp[(d, c)]
        B[0, 2], B[0, 1] = edge_cp[(d, a)], edge_cp[(a, d)]
        B[1, 1] = (4 * V[a] + 2 * V[b] + V[c] + 2 * V[d]) / 9.0
        B[2, 1] = (2 * V[a] + 4 * V[b] + 2 * V[c] + V[d]) / 9.0
        B[2, 2] = (V[a] + 2 * V[b] + 4 * V[c] + 2 * V[d]) / 9.0
        B[1, 2] = (2 * V[a] + V[b] + 2 * V[c] + 4 * V[d]) / 9.0
    _smooth_extraordinary_twists(patches, qf, he, val, iters=6)
    return V_lim, patches


def _smooth_extraordinary_twists(patches: np.ndarray, qf: np.ndarray, he: dict, val: np.ndarray, iters: int = 6):
    """Align interior twist CVs of faces touching extraordinary vertices (val != 4) into the shared
    cross-boundary tangent plane across every spoke edge, reducing G1 normal jumps cleanly while keeping
    all C0 boundary curves bit-exact and leaving every regular C2 packed face untouched."""
    is_reg = np.array([all(val[int(v)] == 4 for v in q) for q in qf], bool)

    def _edge_slots(k: int):
        if k == 0:
            return (1, 0), (2, 0), (1, 1), (2, 1)
        if k == 1:
            return (3, 1), (3, 2), (2, 1), (2, 2)
        if k == 2:
            return (2, 3), (1, 3), (2, 2), (1, 2)
        return (0, 2), (0, 1), (1, 2), (1, 1)

    def _edge_normal(B: np.ndarray, k: int, t: float):
        if k == 0:
            c, r = B[:, 0, :], B[:, 1, :]
        elif k == 1:
            c, r = B[3, :, :], B[2, :, :]
        elif k == 2:
            c, r = B[::-1, 3, :], B[::-1, 2, :]
        else:
            c, r = B[0, ::-1, :], B[1, ::-1, :]
        b3 = np.array([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
        db = np.array([-3 * (1 - t) ** 2, 3 * (1 - t) * (1 - 3 * t), 3 * t * (2 - 3 * t), 3 * t ** 2])
        n = np.cross(db @ c, 3.0 * (b3 @ (r - c)))
        nl = float(np.linalg.norm(n))
        return n / nl if nl > 1e-12 else None

    ex_edges = [
        (fiL, kL, *he[(b, a)])
        for (a, b), (fiL, kL) in he.items()
        if a < b and (val[a] != 4 or val[b] != 4)
    ]
    if not ex_edges:
        return

    for _ in range(iters):
        acc: dict[tuple, np.ndarray] = {}
        cnt: dict[tuple, int] = {}
        for fiL, kL, fiR, kR in ex_edges:
            if is_reg[fiL] and is_reg[fiR]:
                continue
            b1L, b2L, t1L, t2L = _edge_slots(kL)
            b1R, b2R, t1R, t2R = _edge_slots(kR)
            for t_u, (biL, tiL, biR, tiR) in (
                (1.0 / 3.0, (b1L, t1L, b2R, t2R)),
                (2.0 / 3.0, (b2L, t2L, b1R, t1R)),
            ):
                nL = _edge_normal(patches[fiL], kL, t_u)
                nR = _edge_normal(patches[fiR], kR, 1.0 - t_u)
                if nL is None or nR is None:
                    continue
                n_avg = nL + nR
                nl = float(np.linalg.norm(n_avg))
                if nl < 1e-12:
                    continue
                n_avg /= nl
                for fi, bi, ti in ((fiL, biL, tiL), (fiR, biR, tiR)):
                    if is_reg[fi]:
                        continue
                    v_off = patches[fi][ti] - patches[fi][bi]
                    key = (fi, ti)
                    acc[key] = acc.get(key, np.zeros(3)) - 0.65 * float(v_off @ n_avg) * n_avg
                    cnt[key] = cnt.get(key, 0) + 1
        if not acc:
            break
        for (fi, ti), dv in acc.items():
            patches[fi][ti] += dv / cnt[(fi, ti)]


# ------------------------------------------------------------------ Exact C2 regular-strip packing (multi-span NURBS)
_CLAMP_MAT_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _uniform_clamp_matrix(M: int) -> tuple[np.ndarray, np.ndarray]:
    """(matrix A of shape (M+3, M+3), clamped knot vector of len M+7) mapping uniform cubic B-spline
    control points [p_{-1}, p_0, ..., p_M, p_{M+1}] to exact clamped C2 B-spline control points on [0, M]."""
    if M in _CLAMP_MAT_CACHE:
        return _CLAMP_MAT_CACHE[M]
    p = 3
    n_orig = M + 3
    # Full open uniform knot vector of length n_orig + p + 1 = M + 7; active domain is [knots[3], knots[n_orig]] = [0, M].
    knots = [float(x) for x in range(-3, M + 4)]
    Q = np.eye(n_orig, dtype=np.float64)

    def _insert(u_val: float, k: int):
        nonlocal knots, Q
        n_cur = Q.shape[0]
        new_Q = np.zeros((n_cur + 1, n_orig), np.float64)
        for i in range(n_cur + 1):
            if i <= k - p:
                new_Q[i] = Q[i]
            elif i >= k + 1:
                new_Q[i] = Q[i - 1]
            else:
                denom = knots[i + p] - knots[i]
                alpha = (u_val - knots[i]) / denom if denom > 0 else 0.0
                new_Q[i] = alpha * Q[i] + (1.0 - alpha) * Q[i - 1]
        knots.insert(k + 1, u_val)
        Q = new_Q

    # Clamp left endpoint 0.0 (insert into span [knots[k], knots[k+1]) with knots[k] <= 0 < knots[k+1])
    while knots.count(0.0) < p + 1:
        k_l = next(i for i in range(len(knots) - 1) if knots[i] <= 0.0 < knots[i + 1])
        _insert(0.0, k_l)
    # Clamp right endpoint M (insert into left-adjacent span [knots[k], knots[k+1]) with knots[k] < M <= knots[k+1])
    m_val = float(M)
    while knots.count(m_val) < p + 1:
        k_r = next(i for i in range(len(knots) - 1) if knots[i] < m_val <= knots[i + 1])
        _insert(m_val, k_r)

    i0 = knots.index(0.0)
    k_clamped = np.array(knots[i0:i0 + M + 7], dtype=np.float64)
    A = Q[i0:i0 + M + 3].copy()
    _CLAMP_MAT_CACHE[M] = (A, k_clamped)
    return A, k_clamped


def _pack_regular_faces(V: np.ndarray, V_lim: np.ndarray, qf: np.ndarray, he: dict, val: np.ndarray, patches: np.ndarray):
    """Merge maximal 1D/2D grids of all-valence-4 quads into single exact C2 multi-span uniform cubic
    ON_NurbsSurface faces (identical geometry to individual patches, dramatically fewer Rhino faces)."""
    nf = len(qf)
    is_reg = np.array([all(val[int(v)] == 4 for v in q) for q in qf], bool)
    used = np.zeros(nf, bool)
    packed = []

    def _right_neighbor(fi: int, south_k: int):
        east_k = (south_k + 1) % 4
        a, b = int(qf[fi, east_k]), int(qf[fi, (east_k + 1) % 4])
        nfi, n_west_k = he[(b, a)]
        n_south_k = (n_west_k + 1) % 4
        return nfi, n_south_k

    def _up_neighbor(fi: int, south_k: int):
        north_k = (south_k + 2) % 4
        a, b = int(qf[fi, north_k]), int(qf[fi, (north_k + 1) % 4])
        nfi, n_south_k = he[(b, a)]
        return nfi, n_south_k

    def _opp_vertex(va: int, vb: int):
        """Across directed boundary edge (va -> vb) of inner quad, step into outside face and return opposite vertices."""
        tfi, tk = he[(vb, va)]
        q = qf[tfi]
        return int(q[(tk + 2) % 4]), int(q[(tk + 3) % 4])

    def _diag_corner(v_mid: int, v_a: int, v_b: int) -> int:
        """Return corner vertex of the outside diagonal quad (v_mid, v_a, v_diag, v_b), or -1 if inconsistent."""
        if (v_mid, v_a) not in he:
            return -1
        tfi, tk = he[(v_mid, v_a)]
        q = qf[tfi]
        if int(q[(tk + 3) % 4]) != v_b:
            return -1
        return int(q[(tk + 2) % 4])

    # Grow clean 1D/2D rectangles where EVERY quad is regular (all 4 corners valence 4) & unused
    for fi0 in range(nf):
        if used[fi0]:
            continue
        if not is_reg[fi0]:
            used[fi0] = True
            packed.append({"fi": fi0, "single": True})
            continue
        # Grow row 0 along +u (up to 16 quads to keep editing localized & prevent wrapping loops)
        pack_max = 16
        row0 = [(fi0, 0)]
        seen_in = {fi0}
        cur_f, cur_s = fi0, 0
        for _ in range(pack_max - 1):
            nf_r, ns_r = _right_neighbor(cur_f, cur_s)
            if not is_reg[nf_r] or used[nf_r] or nf_r in seen_in:
                break
            row0.append((nf_r, ns_r))
            seen_in.add(nf_r)
            cur_f, cur_s = nf_r, ns_r
        M = len(row0)
        rows = [row0]
        # Grow upward along +v (up to 16 rows) keeping all shared edges strictly consistent
        for _ in range(pack_max - 1):
            nxt_row = []
            ok = True
            for ci, (rf, rs) in enumerate(rows[-1]):
                uf, us = _up_neighbor(rf, rs)
                if not is_reg[uf] or used[uf] or uf in seen_in:
                    ok = False
                    break
                if ci > 0:
                    pf, ps = nxt_row[-1]
                    rn_f, rn_s = _right_neighbor(pf, ps)
                    if rn_f != uf or rn_s != us:
                        ok = False
                        break
                nxt_row.append((uf, us))
                seen_in.add(uf)
            if not ok:
                for uf, _ in nxt_row:
                    seen_in.discard(uf)
                break
            rows.append(nxt_row)
        N = len(rows)
        if M == 1 and N == 1:
            used[fi0] = True
            packed.append({"fi": fi0, "single": True})
            continue

        # Gather exact (M+3, N+3) raw uniform B-spline control vertex indices!
        vg = np.full((M + 3, N + 3), -1, np.int64)
        for i in range(M):
            for j in range(N):
                ff, ss = rows[j][i]
                vg[i + 1, j + 1] = int(qf[ff, ss])
                vg[i + 2, j + 1] = int(qf[ff, (ss + 1) % 4])
                vg[i + 2, j + 2] = int(qf[ff, (ss + 2) % 4])
                vg[i + 1, j + 2] = int(qf[ff, (ss + 3) % 4])
        # Fill 1-ring halo outside all 4 sides using exact valence-4 topology
        for i in range(M):
            ff, ss = rows[0][i]
            vg[i + 1, 0], vg[i + 2, 0] = _opp_vertex(int(qf[ff, ss]), int(qf[ff, (ss + 1) % 4]))
            ff_t, ss_t = rows[N - 1][i]
            vg[i + 2, N + 2], vg[i + 1, N + 2] = _opp_vertex(int(qf[ff_t, (ss_t + 2) % 4]), int(qf[ff_t, (ss_t + 3) % 4]))
        for j in range(N):
            ff, ss = rows[j][0]
            vg[0, j + 2], vg[0, j + 1] = _opp_vertex(int(qf[ff, (ss + 3) % 4]), int(qf[ff, ss]))
            ff_r, ss_r = rows[j][M - 1]
            vg[M + 2, j + 1], vg[M + 2, j + 2] = _opp_vertex(int(qf[ff_r, (ss_r + 1) % 4]), int(qf[ff_r, (ss_r + 2) % 4]))
        # 4 outer diagonal corners
        vg[0, 0] = _diag_corner(int(vg[1, 1]), int(vg[0, 1]), int(vg[1, 0]))
        vg[M + 2, 0] = _diag_corner(int(vg[M + 1, 1]), int(vg[M + 1, 0]), int(vg[M + 2, 1]))
        vg[M + 2, N + 2] = _diag_corner(int(vg[M + 1, N + 1]), int(vg[M + 2, N + 1]), int(vg[M + 1, N + 2]))
        vg[0, N + 2] = _diag_corner(int(vg[1, N + 1]), int(vg[1, N + 2]), int(vg[0, N + 1]))
        if (vg < 0).any():
            used[fi0] = True
            packed.append({"fi": fi0, "single": True})
            continue

        # Convert (M+3, N+3) uniform CVs to exact clamped C2 B-spline CVs
        Am, ku = _uniform_clamp_matrix(M)
        An, kv = _uniform_clamp_matrix(N)
        cv = np.einsum("ai,ijk,bj->abk", Am, V[vg], An)
        s_edges = [(int(vg[i + 1, 1]), int(vg[i + 2, 1])) for i in range(M)]
        e_edges = [(int(vg[M + 1, j + 1]), int(vg[M + 1, j + 2])) for j in range(N)]
        n_edges = [(int(vg[i + 2, N + 1]), int(vg[i + 1, N + 1])) for i in range(M - 1, -1, -1)]
        w_edges = [(int(vg[1, j + 2]), int(vg[1, j + 1])) for j in range(N - 1, -1, -1)]
        # Reject if any boundary edge repeats (prevents self-touching loop on thin rings/tubes)
        all_edges = s_edges + e_edges + n_edges + w_edges
        edge_keys = {(a, b) if a < b else (b, a) for a, b in all_edges}
        if len(edge_keys) != len(all_edges):
            used[fi0] = True
            packed.append({"fi": fi0, "single": True})
            continue
        # Reject unless all 4 corners match exact valence-4 limit points to machine precision
        max_c_err = max(
            float(np.linalg.norm(cv[0, 0] - V_lim[int(vg[1, 1])])),
            float(np.linalg.norm(cv[M + 2, 0] - V_lim[int(vg[M + 1, 1])])),
            float(np.linalg.norm(cv[M + 2, N + 2] - V_lim[int(vg[M + 1, N + 1])])),
            float(np.linalg.norm(cv[0, N + 2] - V_lim[int(vg[1, N + 1])])),
        )
        if max_c_err > 1e-7:
            used[fi0] = True
            packed.append({"fi": fi0, "single": True})
            continue
        # Mark all MxN quads used and emit packed C2 multi-span face
        for j in range(N):
            for i in range(M):
                used[rows[j][i][0]] = True
        packed.append({
            "single": False, "M": M, "N": N, "cv": cv, "ku": ku, "kv": kv,
            "sides": [
                (s_edges, 4),  # S
                (e_edges, 5),  # E
                (n_edges, 6),  # N
                (w_edges, 3),  # W
            ],
        })
    return packed


def _build_closed_brep(V: np.ndarray, V_lim: np.ndarray, qf: np.ndarray, he: dict, val: np.ndarray,
                       patches: np.ndarray, pack_faces: bool = True) -> tuple[rhino3dm.Brep, int]:
    """Assemble closed solid openNURBS Brep with real degree (3, 3) smooth ON_NurbsSurfaces.
    When `pack_faces=True`, packs regular quad grids into exact C2 multi-span surfaces (fewer Rhino faces!)."""
    nv = len(V_lim)
    k4 = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    # Single-quad patch helper: exact watertight C0 edge sharing with multi-span packed faces!
    # Note: for multi-span packed faces whose boundary touches an unpacked neighbor quad,
    # openNURBS needs a 1-to-1 trim-edge pairing (1 edge per mesh edge). So we emit a multi-span
    # surface using the exact multi-span knots AND split its boundary loop into M/N exact sub-trims
    # parameterized on [i, i+1] / [j, j+1] — STILL 100% single C2 surface face with exact 1-to-1 shared edges!
    edge_map = {}
    edges = []
    c3 = []
    v_edges = [[] for _ in range(nv)]
    surfs, trims, loops, faces_out = [], [], [], []
    c2_recs = []
    c2_cache = {}

    def _get_c2(p0, p1):
        key = (round(p0[0], 6), round(p0[1], 6), round(p1[0], 6), round(p1[1], 6))
        if key not in c2_cache:
            c2_cache[key] = len(c2_recs)
            c2_recs.append(brep3dm._curve_record(2, False, 2, np.array([p0, p1], float), np.array([0.0, 0.0, 1.0, 1.0])))
        return c2_cache[key]

    def _add_shared_edge(a: int, b: int, side_cp4: np.ndarray, fi_out: int, li: int, c2i: int, iso: int):
        key = (a, b) if a < b else (b, a)
        rev = a > b
        if key not in edge_map:
            ei = len(edges)
            edge_map[key] = ei
            cp = side_cp4[::-1] if rev else side_cp4
            c3.append(brep3dm._curve_record(3, False, 4, cp, k4))
            edges.append({"c3i": len(c3) - 1, "vi": [key[0], key[1]], "ti": [], "tol": 1e-6, "f": 0.0, "l": 1.0})
            v_edges[key[0]].append(ei)
            v_edges[key[1]].append(ei)
        else:
            ei = edge_map[key]
        ti = len(trims)
        edges[ei]["ti"].append(ti)
        trims.append({
            "c2i": c2i, "f": 0.0, "l": 1.0, "ei": ei, "vi": [a, b],
            "rev": rev, "type": 2, "iso": iso, "li": li, "tol": (1e-6, 1e-6), "face": fi_out,
        })
        return ti

    if pack_faces:
        packed = _pack_regular_faces(V, V_lim, qf, he, val, patches)
    else:
        packed = [{"fi": i, "single": True} for i in range(len(qf))]

    # Map every edge (a,b) -> its exact cubic 4-CV Bezier control net from the underlying patches
    def _quad_side_cp(fi_q: int, local_k: int):
        B = patches[fi_q]
        return [B[:, 0, :], B[3, :, :], B[::-1, 3, :], B[0, ::-1, :]][local_k]

    for fi_out, pf in enumerate(packed):
        li = len(loops)
        tis = []
        if pf["single"]:
            fi = pf["fi"]
            q = qf[fi]
            B = patches[fi]
            surfs.append(brep3dm._surface_record(False, (4, 4), (4, 4), B.reshape(16, 3), k4, k4))
            uv_segs = [
                ((0.0, 0.0), (1.0, 0.0), 4),
                ((1.0, 0.0), (1.0, 1.0), 5),
                ((1.0, 1.0), (0.0, 1.0), 6),
                ((0.0, 1.0), (0.0, 0.0), 3),
            ]
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                p0, p1, iso = uv_segs[k]
                tis.append(_add_shared_edge(a, b, _quad_side_cp(fi, k), fi_out, li, _get_c2(p0, p1), iso))
        else:
            M, N, cv, ku, kv = pf["M"], pf["N"], pf["cv"], pf["ku"], pf["kv"]
            surfs.append(brep3dm._surface_record(False, (4, 4), (M + 3, N + 3), cv.reshape(-1, 3), ku, kv))
            # Split the 4 boundary sides into exact M / N sub-trims referencing the shared 3D edges!
            for edge_list, iso in pf["sides"]:
                for seg_i, (a, b) in enumerate(edge_list):
                    if iso == 4:      # S: u from seg_i -> seg_i+1, v=0
                        p0, p1 = (float(seg_i), 0.0), (float(seg_i + 1), 0.0)
                    elif iso == 5:    # E: u=M, v from seg_i -> seg_i+1
                        p0, p1 = (float(M), float(seg_i)), (float(M), float(seg_i + 1))
                    elif iso == 6:    # N: u from M-seg_i -> M-seg_i-1, v=N
                        p0, p1 = (float(M - seg_i), float(N)), (float(M - seg_i - 1), float(N))
                    else:             # W: u=0, v from N-seg_i -> N-seg_i-1
                        p0, p1 = (0.0, float(N - seg_i)), (0.0, float(N - seg_i - 1))
                    fi_q, k_q = he[(a, b)]
                    tis.append(_add_shared_edge(a, b, _quad_side_cp(fi_q, k_q), fi_out, li, _get_c2(p0, p1), iso))
        loops.append({"ti": tis, "type": 1, "fi": fi_out})
        faces_out.append({"li": [li], "si": fi_out, "rev": False})

    verts = [[V_lim[i].tolist(), v_edges[i], 1e-6] for i in range(nv)]
    brep = brep3dm._assemble_once(verts, edges, c2_recs, c3, surfs, trims, loops, faces_out)
    return brep, len(packed)


def _measure_surface_deviation(patches: np.ndarray, loc, closest, cid, sid, d2, max_samples: int = 8000) -> dict:
    u = np.linspace(0.0, 1.0, 3)
    Bu = np.column_stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
    grid = np.einsum("ai,fijk,bj->fabk", Bu, patches, Bu).reshape(-1, 3)
    if len(grid) > max_samples:
        rng = np.random.default_rng(0)
        grid = grid[rng.choice(len(grid), size=max_samples, replace=False)]
    errs = np.empty(len(grid), np.float64)
    for i, p in enumerate(grid):
        loc.FindClosestPoint(p.tolist(), closest, cid, sid, d2)
        errs[i] = np.sqrt(float(d2))
    return {
        "p50_mm": round(float(np.median(errs)), 4),
        "p95_mm": round(float(np.percentile(errs, 95)), 4),
        "max_mm": round(float(errs.max()), 4),
    }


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


def mesh_to_nurbs_breps(metal_mesh: trimesh.Trimesh, total_quads: int = 60000,
                        pack_faces: bool = True, return_preview: bool = False):
    """Convert a closed watertight triangle mesh (single or multiple disconnected shells) into real,
    closed, solid, valid degree (3, 3) openNURBS Brep polysurface(s)."""
    t0 = time.time()
    parts = metal_mesh.split(only_watertight=True)
    if not parts:
        parts = [metal_mesh]
    parts = [p for p in parts if len(p.faces) >= 4 and p.area > 1e-4]
    total_area = sum(float(p.area) for p in parts)

    breps = []
    previews = []
    tot_quads = tot_faces = tot_flipped = 0
    dev_p50, dev_p95, dev_max = [], [], []
    all_valid = all_solid = True

    for ci, comp in enumerate(parts):
        share = max(float(comp.area) / max(total_area, 1e-9), 0.05)
        tq = max(2500, int(round(total_quads * share))) if len(parts) > 1 else int(total_quads)
        log.info("[mesh-to-nurbs] comp %d/%d: tris=%d area=%.1f target_quads=%d", ci + 1, len(parts), len(comp.faces), comp.area, tq)
        V, qf = _quad_remesh(comp, tq)
        he, v_rings, v_opp, _ = _build_halfedge(len(V), qf)
        val = np.array([len(r) for r in v_rings], int)
        V_sw, loc_info = _shrinkwrap_limit(V, qf, v_rings, v_opp, val, comp, iters=6, max_step_mm=0.05)
        tot_flipped += int(loc_info.get("flipped_quads", 0))
        V_lim, patches = _evaluate_patches(V_sw, qf, he, v_rings, v_opp, val)
        dev = _measure_surface_deviation(patches, loc_info["loc"], loc_info["closest"], loc_info["cid"], loc_info["sid"], loc_info["d2"])
        dev_p50.append(dev["p50_mm"])
        dev_p95.append(dev["p95_mm"])
        dev_max.append(dev["max_mm"])

        brep, n_faces = _build_closed_brep(V_sw, V_lim, qf, he, val, patches, pack_faces=pack_faces)
        if pack_faces and (brep is None or not brep.IsValid or not brep.IsSolid):
            log.warning("[mesh-to-nurbs] packed Brep invalid; falling back to unpacked bicubic Bezier patches")
            brep, n_faces = _build_closed_brep(V_sw, V_lim, qf, he, val, patches, pack_faces=False)
        if brep is None:
            raise RuntimeError(f"openNURBS Brep assembly returned None on component {ci}")
        all_valid = all_valid and bool(brep.IsValid)
        all_solid = all_solid and bool(brep.IsSolid)
        tot_quads += len(qf)
        tot_faces += n_faces
        breps.append(brep)
        if return_preview:
            previews.append(_eval_patches_mesh(patches, steps=3))

    stats = {
        "components": len(breps),
        "quads": int(tot_quads),
        "nurbs_faces": int(tot_faces),
        "packed": bool(pack_faces and tot_faces < tot_quads),
        "flipped_quads": int(tot_flipped),
        "valid": bool(all_valid),
        "solid": bool(all_solid),
        "p50_mm": round(float(np.median(dev_p50)), 4),
        "p95_mm": round(float(np.max(dev_p95)), 4),
        "max_mm": round(float(np.max(dev_max)), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    log.info("[mesh-to-nurbs] done in %.2fs | %s", stats["elapsed_s"], stats)
    return (breps, stats, previews) if return_preview else (breps, stats)


def convert_3dm(mesh_3dm_path: str, out_nurbs_3dm_path: str, total_quads: int = 60000,
                pack_faces: bool = True, rhino_version: int = 7,
                preview_cache_path: str | None = None) -> dict:
    """Read a finished `Mesh (Smooth)` .3dm, replace its metal mesh object(s) in-place with real closed
    solid degree (3, 3) NURBS polysurfaces, keeping all gems, blocks, layers, and materials untouched."""
    from . import parser
    model = rhino3dm.File3dm.Read(mesh_3dm_path)
    scale = parser.mm_per_unit(model)
    n_mats = len(model.Materials)

    def _copy_attrs(src, name_override=None):
        at = rhino3dm.ObjectAttributes()
        for attr in ("Name", "LayerIndex", "ObjectColor", "ColorSource", "MaterialIndex", "MaterialSource"):
            try:
                val = getattr(src, attr)
                if attr == "MaterialIndex" and not (0 <= val < n_mats):
                    continue
                setattr(at, attr, val)
            except Exception:
                pass
        if name_override:
            at.Name = name_override
        return at

    metal_objs = []
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        if ob.Attributes.IsInstanceDefinitionObject:
            continue
        lyr = model.Layers[ob.Attributes.LayerIndex].Name if 0 <= ob.Attributes.LayerIndex < len(model.Layers) else ""
        if isinstance(ob.Geometry, rhino3dm.Mesh) and not any(k in lyr.lower() for k in parser.GEM_KW):
            metal_objs.append((ob.Attributes.Id, _copy_attrs(ob.Attributes), ob.Geometry))

    if not metal_objs:
        raise ValueError("No metal mesh found in the Mesh (Smooth) output to convert")

    if abs(scale - 1.0) > 1e-6:
        t_mm = rhino3dm.Transform.Scale(rhino3dm.Point3d(0, 0, 0), scale)
        metal_ids = {oid for oid, _, _ in metal_objs}
        for i in range(len(model.Objects)):
            ob = model.Objects[i]
            if ob.Attributes.IsInstanceDefinitionObject or ob.Attributes.Id in metal_ids:
                continue
            ob.Geometry.Transform(t_mm)
        model.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters

    all_stats = []
    new_breps = []
    pv_meshes = []
    for oid, attrs, rm in metal_objs:
        tm, _ = parser.geometry_to_mesh(rm, scale)
        if tm is None or not len(tm.faces):
            continue
        if preview_cache_path:
            breps, st, prevs = mesh_to_nurbs_breps(tm, total_quads=total_quads, pack_faces=pack_faces, return_preview=True)
            pv_meshes.extend(prevs)
        else:
            breps, st = mesh_to_nurbs_breps(tm, total_quads=total_quads, pack_faces=pack_faces)
        all_stats.append(st)
        for bi, b in enumerate(breps):
            nm = (attrs.Name or "MeshToNURBS metal") + (f" #{bi + 1}" if len(breps) > 1 else "")
            new_breps.append((b, _copy_attrs(attrs, name_override=nm)))

    for oid, _, _ in metal_objs:
        model.Objects.Delete(oid)
    for b, at in new_breps:
        model.Objects.AddBrep(b, at)

    if not model.Write(out_nurbs_3dm_path, int(rhino_version)):
        raise IOError("Failed to write mesh_to_nurbs .3dm")
    if preview_cache_path and pv_meshes:
        comb = pv_meshes[0] if len(pv_meshes) == 1 else trimesh.util.concatenate(pv_meshes)
        np.savez(preview_cache_path, v=np.asarray(comb.vertices, np.float32), f=np.asarray(comb.faces, np.uint32))
    combined = {
        "components": sum(s["components"] for s in all_stats),
        "quads": sum(s["quads"] for s in all_stats),
        "nurbs_faces": sum(s["nurbs_faces"] for s in all_stats),
        "packed": any(s["packed"] for s in all_stats),
        "valid": all(s["valid"] for s in all_stats),
        "solid": all(s["solid"] for s in all_stats),
        "p50_mm": round(float(np.median([s["p50_mm"] for s in all_stats])), 4),
        "p95_mm": round(float(max(s["p95_mm"] for s in all_stats)), 4),
        "max_mm": round(float(max(s["max_mm"] for s in all_stats)), 4),
        "elapsed_s": round(sum(s["elapsed_s"] for s in all_stats), 2),
        "file_mb": round(os.path.getsize(out_nurbs_3dm_path) / 1e6, 2),
    }
    return combined
