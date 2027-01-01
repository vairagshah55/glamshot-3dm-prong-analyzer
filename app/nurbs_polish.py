"""Surgical OpenCascade finishing helpers for jewelry solids.

Provides:
- Safe coplanar/tangent face unification (`unify`) before filleting.
- Resilient fillet/chamfer ladder (`fillet_edges`): Rational -> QuasiAngular -> faulty-contour skip -> Chamfer.
- Azur-bore intrusion detection & clean cylinder cut (`clean_azur_bores`).
- Gem-proximity retainer detection, mild excess trim, and per-edge/dome rounding (`trim_and_round_retainers`).
- Sharp convex edge & circular azur-rim micro-filleting (`soften_convex_edges`).
"""
from __future__ import annotations
import logging
import numpy as np

from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Pnt2d
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.ChFi3d import ChFi3d_QuasiAngular, ChFi3d_Rational
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher,
    List_TopoDS_Shape,
)

from . import castle, tessellate
from .logging_setup import get_logger

log = get_logger()


def _volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return float(g.Mass())


def _solid_count(shape) -> int:
    n, ex = 0, TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _mesh(shape, deflection: float = 0.015, angle: float = 0.3):
    BRepMesh_IncrementalMesh(shape, deflection, False, angle, True)
    return tessellate._extract(shape)


def _cut(shape, tools):
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(shape)
    for x in tools:
        t.Append(x)
    op = BRepAlgoAPI_Cut()
    op.SetArguments(a)
    op.SetTools(t)
    op.SetFuzzyValue(1e-4)
    op.SetRunParallel(True)
    op.SetUseOBB(True)
    op.Build()
    if not op.IsDone():
        raise ValueError("cut failed")
    return op.Shape()


def unify(shape, vol_tol: float = 0.005):
    """Merge adjacent coplanar faces / collinear edges before filleting. Returns original shape if invalid."""
    try:
        v0 = _volume(shape)
        if v0 <= 0:
            return shape
        u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
        u.Build()
        res = u.Shape()
        if _solid_count(res) != 1 or not BRepCheck_Analyzer(res).IsValid():
            return shape
        v1 = _volume(res)
        if abs(v1 - v0) <= vol_tol * v0 + 1e-4:
            return res
    except Exception:
        pass
    return shape


def _edge_length(edge) -> float:
    try:
        return float(GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(edge)))
    except Exception:
        return 0.0


def _edge_samples(edge, n: int = 5) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    pts = []
    for t in np.linspace(t0, t1, n):
        p = c.Value(float(t))
        pts.append([p.X(), p.Y(), p.Z()])
    return np.array(pts, float)


def _face_normal_on_edge(edge, face, t: float):
    """Outward unit normal of `face` evaluated at parameter `t` along `edge`, or None."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    try:
        pc = BRepAdaptor_Curve2d(edge, face)
        t = min(max(t, pc.FirstParameter()), pc.LastParameter())
        uv = pc.Value(t)
        surf = BRepAdaptor_Surface(face, False)
        props = BRepLProp_SLProps(surf, uv.X(), uv.Y(), 1, 1e-6)
        if not props.IsNormalDefined():
            return None
        n = props.Normal()
        vec = np.array([n.X(), n.Y(), n.Z()], float)
        ln = np.linalg.norm(vec)
        if ln < 1e-9:
            return None
        vec /= ln
        if face.Orientation() == TopAbs_REVERSED:
            vec = -vec
        return vec
    except Exception:
        return None


def _inside_point_on_face(edge, face, t: float, p3: np.ndarray):
    """Return a unit direction from edge point `p3` pointing into `face`'s interior, invariant to orientation."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from OCP.BRepClass import BRepClass_FClassifier, BRepClass_FaceExplorer
    from OCP.TopAbs import TopAbs_IN
    pc = BRepAdaptor_Curve2d(edge, face)
    t = min(max(t, pc.FirstParameter()), pc.LastParameter())
    uv = pc.Value(t)
    d1 = pc.DN(t, 1)
    du, dv = float(d1.X()), float(d1.Y())
    dl = float(np.hypot(du, dv))
    if dl < 1e-12:
        return None
    pu, pv = -dv / dl, du / dl
    surf = BRepAdaptor_Surface(face, True)
    u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
    v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
    span = min(max(u1 - u0, 1e-4), max(v1 - v0, 1e-4))
    span = min(span, 1.0)
    exp = BRepClass_FaceExplorer(face)
    for frac in (1e-2, 1e-3, 1e-4):
        step = min(max(span * frac, 1e-5), 0.05)
        for sgn in (1.0, -1.0):
            tu = float(uv.X() + sgn * pu * step)
            tv = float(uv.Y() + sgn * pv * step)
            if not (u0 - 1e-7 <= tu <= u1 + 1e-7 and v0 - 1e-7 <= tv <= v1 + 1e-7):
                continue
            clf = BRepClass_FClassifier(exp, gp_Pnt2d(tu, tv), 1e-7)
            if clf.State() == TopAbs_IN:
                q = surf.Value(tu, tv)
                vec = np.array([q.X(), q.Y(), q.Z()], float) - p3
                vl = np.linalg.norm(vec)
                if vl > 1e-9:
                    return vec / vl
    return None


def edge_dihedral(edge, f1, f2):
    """Signed dihedral angle (deg) between adjacent faces `f1` and `f2` at edge midpoint.
    Positive = convex outward corner; negative = concave inward join; None if ambiguous."""
    try:
        c = BRepAdaptor_Curve(edge)
        t = 0.5 * (c.FirstParameter() + c.LastParameter())
        p = c.Value(t)
        p3 = np.array([p.X(), p.Y(), p.Z()], float)
        n1 = _face_normal_on_edge(edge, f1, t)
        n2 = _face_normal_on_edge(edge, f2, t)
        if n1 is None or n2 is None:
            return None
        dot = float(np.clip(n1 @ n2, -1.0, 1.0))
        ang = float(np.degrees(np.arccos(dot)))
        if ang < 1e-2:
            return 0.0
        # Geometric test: a point slightly inside f2 lies behind f1's tangent plane on a convex ridge.
        d2 = _inside_point_on_face(edge, f2, t, p3)
        if d2 is None:
            d1 = _inside_point_on_face(edge, f1, t, p3)
            if d1 is None:
                return None
            sign = 1.0 if float(n2 @ d1) < 0.0 else -1.0
        else:
            sign = 1.0 if float(n1 @ d2) < 0.0 else -1.0
        return sign * ang
    except Exception:
        return None


def _edge_face_map(shape):
    """List of (edge, [face, ...]) for every unique edge in `shape`."""
    m = IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    for i in range(1, m.Extent() + 1):
        e = TopoDS.Edge(m.FindKey(i))
        if BRep_Tool.Degenerated_s(e):
            continue
        fl = list(m.FindFromIndex(i))
        faces = [TopoDS.Face(f) for f in fl]
        # Deduplicate faces
        uniq = []
        for f in faces:
            if not any(f.IsSame(u) for u in uniq):
                uniq.append(f)
        out.append((e, uniq))
    return out


def _check_op_result(f, vr: float, lo_ratio: float = 0.96, hi_ratio: float = 1.08, check_valid: bool = True) -> bool:
    if _solid_count(f) != 1:
        return False
    vf = _volume(f)
    if not (vr * lo_ratio <= vf <= vr * hi_ratio):
        return False
    if check_valid and not BRepCheck_Analyzer(f).IsValid():
        return False
    return True


def _try_make_fillet(shape, vr: float, edges: list, radius: float, ftype, allow_partial: bool,
                     lo_ratio: float = 0.96, hi_ratio: float = 1.08, check_valid: bool = True):
    mk = BRepFilletAPI_MakeFillet(shape, ftype)
    for e in edges:
        mk.Add(float(radius), e)
    mk.Build()
    if mk.IsDone():
        cand = mk.Shape()
        if _check_op_result(cand, vr, lo_ratio, hi_ratio, check_valid):
            return cand, len(edges), "fillet"
    if not allow_partial:
        return None, 0, None
    # Faulty-contour exclusion retry: drop only the contours OCCT flagged as broken.
    try:
        nf = mk.NbFaultyContours()
        if nf <= 0 or nf >= mk.NbContours():
            return None, 0, None
        bad = []
        for k in range(1, nf + 1):
            ci = mk.FaultyContour(k)
            for j in range(1, mk.NbEdges(ci) + 1):
                bad.append(mk.Edge(ci, j))
        keep = [e for e in edges if not any(e.IsSame(b) for b in bad)]
        if not keep or len(keep) == len(edges):
            return None, 0, None
        mk2 = BRepFilletAPI_MakeFillet(shape, ftype)
        for e in keep:
            mk2.Add(float(radius), e)
        mk2.Build()
        if mk2.IsDone():
            cand = mk2.Shape()
            if _check_op_result(cand, vr, lo_ratio, hi_ratio, check_valid):
                return cand, len(keep), "fillet"
    except Exception:
        pass
    return None, 0, None


def fillet_edges(shape, vr: float, edges: list, radii=(0.10, 0.07, 0.05),
                 chamfer_dists=(0.05, 0.03), allow_partial: bool = True,
                 lo_ratio: float = 0.96, hi_ratio: float = 1.08, check_valid: bool = True):
    """Apply a resilient fillet->quasi-angular->partial->chamfer ladder to `edges`.
    Returns (new_shape, count_applied, kind) or (None, 0, None)."""
    if not edges:
        return None, 0, None
    for ftype in (ChFi3d_Rational, ChFi3d_QuasiAngular):
        for r in radii:
            if r < 0.02:
                continue
            try:
                res, cnt, kind = _try_make_fillet(
                    shape, vr, edges, float(r), ftype, allow_partial, lo_ratio, hi_ratio, check_valid
                )
                if res is not None:
                    return res, cnt, kind
            except Exception:
                continue
    for d in chamfer_dists:
        if d < 0.015:
            continue
        try:
            mk = BRepFilletAPI_MakeChamfer(shape)
            for e in edges:
                mk.Add(float(d), e)
            mk.Build()
            if mk.IsDone():
                cand = mk.Shape()
                if _check_op_result(cand, vr, lo_ratio, hi_ratio, check_valid):
                    return cand, len(edges), "chamfer"
        except Exception:
            continue
    return None, 0, None


# ------------------------------------------------------------------ Azur bore intrusion cleanup
OPEN_STONE_R = 2.5           # mm: a stone this big usually sits open in its claws, with no drilled hole under it
HOLE_WALL_SHARE = 0.62       # a hole under a small stone has at least this share of its wall (the two test rings: 0.73 and more)
OPEN_WALL_SHARE = 0.9        # ... under a big one nearly all of it, or the "hole" is the space between the arms of the claws


def _wall_share(tri: np.ndarray, r_max: float, h_lo: float, h_hi: float) -> float:
    """Share of a hole's wall that is really there: what rays from its axis meet within r_max, in 36 directions at heights
    0.1 mm apart. tri: the triangles around it in the hole's own axes (n, 3, 3), z along the hole."""
    import vtk
    from vtk.util import numpy_support as ns
    pd, pts, cells = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    n = len(tri)
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(tri.reshape(-1, 3), np.float64), deep=1))
    cells.SetData(ns.numpy_to_vtkIdTypeArray(np.arange(0, 3 * n + 1, 3, dtype=np.int64), deep=1),
                  ns.numpy_to_vtkIdTypeArray(np.arange(3 * n, dtype=np.int64), deep=1))
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(pd)
    loc.BuildLocator()
    t, sub, cell, x, w = vtk.mutable(0.0), vtk.mutable(0), vtk.mutable(0), [0.0] * 3, [0.0] * 3
    k = max(int(round((h_hi - h_lo) / 0.1)), 2)
    hit = 0
    for z in h_lo + (np.arange(k) + 0.5) * (h_hi - h_lo) / k:
        for a in (np.arange(36) + 0.5) * np.pi / 18:
            hit += bool(loc.IntersectWithLine([0.0, 0.0, z], [r_max * np.cos(a), r_max * np.sin(a), z], 1e-7, t, x, w, sub, cell))
    return hit / (36.0 * k)


def detect_bores(mesh, frames) -> list[dict]:
    """Identify open circular azur bores directly beneath each gem and flag any metal intruding inside.
    Only a hole with a wall all round counts: under a big stone in open claws the arms of the claws meet, and cutting a
    round hole there would notch them."""
    if mesh is None or not len(mesh.faces) or not frames:
        return []
    cen = np.asarray(mesh.triangles_center, float)
    fn = np.asarray(mesh.face_normals, float)
    areas = np.asarray(mesh.area_faces, float)
    bores = []
    for gi, g in enumerate(frames):
        n = np.asarray(g.normal, float)
        n = n / np.linalg.norm(n)
        rel = cen - g.center
        along = rel @ n
        h = along - g.girdle_h
        radial_vec = rel - np.outer(along, n)
        rad = np.linalg.norm(radial_vec, axis=1)
        # Below the pavilion bearing seat down through the collet underside
        in_z = (h < -0.45) & (h > -2.8)
        in_r = rad < 1.15 * g.radius
        sel = in_z & in_r
        if sel.sum() < 20:
            continue
        # Ensure the center axis itself isn't solid/capped (avoid drilling a closed bezel)
        core_block = sel & (rad < 0.22 * g.radius)
        if core_block.any() and areas[core_block].sum() > 0.15 * np.pi * (0.22 * g.radius) ** 2:
            continue
        # Inward-facing triangles define the bore wall
        rdir = radial_vec[sel] / np.maximum(rad[sel, None], 1e-9)
        inward = (fn[sel] * rdir).sum(axis=1) < -0.30
        rs = rad[sel][inward]
        hs = h[sel][inward]
        if len(rs) < 16:
            continue
        # Limit to plausible bore radius band (0.30..0.85 of stone radius)
        band = (rs > 0.30 * g.radius) & (rs < 0.85 * g.radius)
        if band.sum() < 16:
            continue
        # Sector binning around stone axis: a true circular bore spans >= 20/36 sectors cleanly.
        # Compare each sector's min radius against the sector median min radius so a uniform tapered cone
        # is NOT mistaken for a poking prong wedge (only genuine sharp inward intrusions drop below median - 0.045 mm).
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        rv_in = radial_vec[sel][inward][band]
        rs_b = rs[band]
        hs_b = hs[band]
        ang = np.arctan2(rv_in @ e2, rv_in @ e1)
        sec = np.floor((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        sec_min_r, sec_med_r = [], []
        for s in range(36):
            m = sec == s
            if m.any():
                sec_min_r.append(float(np.min(rs_b[m])))
                sec_med_r.append(float(np.median(rs_b[m])))
        if len(sec_min_r) < 20:
            continue
        r_wall = float(np.median(sec_med_r))
        r_inner_med = float(np.median(sec_min_r))
        mad = float(np.median(np.abs(np.array(sec_med_r) - r_wall)))
        if mad > 0.08 * g.radius:
            continue
        # Clean cut radius follows the uniform inner bore wall; flag intrusion when metal dips > 0.020 mm inside
        # (catches shallow ~0.03 mm prong wedges along collet bores without touching clean circular walls)
        h_top = -0.45
        h_bot = float(np.min(hs_b)) - 0.15
        intr = sel & (h <= h_top) & (h >= h_bot + 0.15) & (rad < r_inner_med - 0.020)
        has_intr = bool(intr.any() and areas[intr].sum() > 0.003)
        beside = (rad < 1.3 * g.radius) & (h > h_bot - 0.5) & (h < 0.5)
        box = (np.asarray(mesh.vertices, float)[np.asarray(mesh.faces)[beside]] - g.center) @ np.c_[e1, e2, n] - [0.0, 0.0, g.girdle_h]
        if _wall_share(box, 0.85 * g.radius, h_bot + 0.15, h_top) < (OPEN_WALL_SHARE if g.radius >= OPEN_STONE_R else HOLE_WALL_SHARE):
            continue
        min_r = float(rad[intr].min()) if has_intr else r_inner_med
        bores.append({
            "gem_idx": gi,
            "center": np.asarray(g.center, float),
            "normal": n,
            "girdle_h": float(g.girdle_h),
            "r_bore": r_inner_med if has_intr else r_wall,
            "h_top": h_top,
            "h_bot": h_bot,
            "has_intrusion": has_intr,
            "min_r": min_r,
        })
    return bores


def clean_azur_bores(shape, frames) -> tuple:
    """Cut clean cylindrical bores where prong metal pokes through an open azur hole.
    Returns (shape, stats_dict, detected_bores)."""
    mesh = _mesh(shape)
    bores = detect_bores(mesh, frames)
    stats = {"detected": len(bores), "cleaned": 0, "skipped": 0}
    cur = shape
    for b in bores:
        if not b["has_intrusion"]:
            continue
        v0 = _volume(cur)
        r_cut = max(b["r_bore"] - 0.005, 0.15)
        length = float(b["h_top"] - b["h_bot"])
        if length <= 0.1:
            stats["skipped"] += 1
            continue
        n = b["normal"]
        origin = b["center"] + n * (b["girdle_h"] + b["h_bot"])
        cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*origin), gp_Dir(*n)), float(r_cut), float(length)).Shape()
        try:
            cand = _cut(cur, [cyl])
            v1 = _volume(cand)
            dv = v0 - v1
            max_dv = 0.35 * np.pi * (r_cut ** 2) * length
            if _solid_count(cand) == 1 and 1e-4 < dv <= max_dv and BRepCheck_Analyzer(cand).IsValid():
                cur = cand
                stats["cleaned"] += 1
            else:
                stats["skipped"] += 1
        except Exception:
            stats["skipped"] += 1
    return cur, stats, bores


# ------------------------------------------------------------------ GEM_RETAINER trim & round
def _retainer_zones(mesh, frames, heights=None) -> list[dict]:
    """Find stones surrounded by sharp flat-topped boxy retaining walls (e.g., scalloped/castle diamond rows).
    heights: per stone, the tip height asked for by the user (mm above the girdle) or None."""
    if mesh is None or not len(mesh.faces) or not frames:
        return []
    cen = np.asarray(mesh.triangles_center, float)
    fn = np.asarray(mesh.face_normals, float)
    areas = np.asarray(mesh.area_faces, float)
    zones = []
    for gi, g in enumerate(frames):
        n = np.asarray(g.normal, float)
        n = n / np.linalg.norm(n)
        rel = cen - g.center
        along = rel @ n
        h = along - g.girdle_h
        rad = np.linalg.norm(rel - np.outer(along, n), axis=1)
        crown_h = float(g.table_h - g.girdle_h)
        # Boxy flat-topped metal standing beside the girdle/crown (strict 0.96 threshold avoids rounded dome tips)
        ring = (rad > 0.85 * g.radius) & (rad < 1.55 * g.radius)
        up_flat = ring & (h > 0.05) & (h < crown_h + 0.9) & ((fn @ n) > 0.96)
        if not up_flat.any() or areas[up_flat].sum() < 0.01:
            continue
        cur_top = float(h[up_flat].max())
        # Ignore already-tall standalone prongs (> crown_h + 0.55) handled by the main prong trimmer
        if cur_top > crown_h + 0.55:
            continue
        # Finished height of the tips. Small stones: castle_height(), or the height asked for this stone. Larger stones
        # keep their walls proud of the table (only genuinely excess walls > crown_h + 0.08 come down).
        small = g.radius < castle.SMALL_STONE_R
        want = None if heights is None else heights[gi]
        if small:
            apex = min(castle.castle_height(crown_h) if want is None else max(float(want), 0.05),
                       cur_top + castle.MAX_RAISE_MM)
        else:
            apex = min(cur_top, crown_h + 0.08)
        target_h = min(cur_top, apex)
        zones.append({
            "gem_idx": gi,
            "center": np.asarray(g.center, float),
            "normal": n,
            "girdle_h": float(g.girdle_h),
            "radius": float(g.radius),
            "crown_h": crown_h,
            "cur_top": cur_top,
            "target_h": target_h,
            "apex": float(apex),
            "small": bool(small),
            "trim": bool(cur_top - target_h > 0.02),
        })
    return zones


def trim_and_round_retainers(shape, frames, roundness: float = 0.7) -> tuple:
    """Mildly trim excess boxy flat tops around gem retainers and round their sharp convex edges."""
    mesh = _mesh(shape)
    zones = _retainer_zones(mesh, frames)
    stats = {"zones": len(zones), "trimmed": 0, "rounded_edges": 0, "chamfered_edges": 0}
    if not zones:
        return shape, stats
    cur = shape
    # 1) Mildly trim excess flat-topped walls using a local annular cutter around each qualifying stone
    trim_tools = []
    for z in zones:
        if not z["trim"]:
            continue
        n = z["normal"]
        base = z["center"] + n * (z["girdle_h"] + z["target_h"])
        outer = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*base), gp_Dir(*n)), float(1.50 * z["radius"]), 0.9).Shape()
        # Use 0.76 * R (raw castle inner face sits at ~0.80 * R) so trimming leaves no paper-thin inner flange
        inner = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*base), gp_Dir(*n)), float(0.76 * z["radius"]), 0.95).Shape()
        try:
            ring_tool = _cut(outer, [inner])
            trim_tools.append(ring_tool)
        except Exception:
            continue
    if trim_tools:
        v0 = _volume(cur)
        try:
            cand = _cut(cur, trim_tools)
            v1 = _volume(cand)
            if _solid_count(cand) == 1 and v1 < v0 and v1 > 0.90 * v0 and BRepCheck_Analyzer(cand).IsValid():
                cur = cand
                stats["trimmed"] = len(trim_tools)
        except Exception:
            pass
    cur = unify(cur)
    # 2) Round sharp convex edges inside the gem-retainer zones (single edge scan + bisect/per-edge fallback)
    import time
    deadline = time.time() + 25.0
    targets = []
    for e, faces in _edge_face_map(cur):
        if len(faces) != 2:
            continue
        L = _edge_length(e)
        if L < 0.08:
            continue
        mid = _edge_samples(e, 3).mean(0)
        matched = False
        for z in zones:
            rel = mid - z["center"]
            along = float(rel @ z["normal"])
            h = along - z["girdle_h"]
            r = float(np.linalg.norm(rel - along * z["normal"]))
            if 0.80 * z["radius"] < r < 1.65 * z["radius"] and -0.15 < h < z["crown_h"] + 0.55:
                matched = True
                break
        if not matched:
            continue
        ang = edge_dihedral(e, faces[0], faces[1])
        if ang is not None and ang > 42.0:
            targets.append((L, mid))
    targets.sort(key=lambda x: -x[0])
    scale = min(1.0, max(0.5, roundness / 0.7))
    # Use smaller radii first so fillets fit cleanly on low ~0.15 mm trimmed castle walls instead of timing out
    radii = (0.04 * scale, 0.025 * scale)
    chamfers = (0.025 * scale,)
    cur, nf, nc = _apply_by_midpoints(cur, [m for _, m in targets[:60]], radii, chamfers, deadline)
    stats["rounded_edges"] += nf
    stats["chamfered_edges"] += nc
    return cur, stats


def _find_edge_by_midpoint(shape, target_mid: np.ndarray, tol: float = 0.03):
    best_e, best_d = None, tol
    for e, faces in _edge_face_map(shape):
        if len(faces) != 2:
            continue
        mid = _edge_samples(e, 3).mean(0)
        d = float(np.linalg.norm(mid - target_mid))
        if d < best_d:
            best_d, best_e = d, e
    return best_e


def _apply_by_midpoints(shape, midpoints: list[np.ndarray], radii, chamfers, deadline: float,
                        lo_ratio: float = 0.96, hi_ratio: float = 1.04) -> tuple:
    """Apply fillet/chamfer to edges identified by midpoint: tries batches first, then bisects down to single edges
    so one colliding corner never cancels the rest. Respects `deadline`."""
    import time
    cur = shape
    n_fil, n_ch = 0, 0
    if not midpoints:
        return cur, 0, 0

    def _run_group(mids):
        nonlocal cur, n_fil, n_ch
        if not mids or time.time() > deadline:
            return
        # Resolve live edge handles once for this group
        ef = _edge_face_map(cur)
        mids_live = [(e, _edge_samples(e, 3).mean(0)) for e, fs in ef if len(fs) == 2]
        live = []
        for q in mids:
            best_e, best_d = None, 0.03
            for e, m in mids_live:
                d = float(np.linalg.norm(m - q))
                if d < best_d and not any(e.IsSame(x) for x in live):
                    best_d, best_e = d, e
            if best_e is not None:
                live.append(best_e)
        if not live:
            return
        vr = _volume(cur)
        res, cnt, kind = fillet_edges(
            cur, vr, live, radii=radii, chamfer_dists=chamfers,
            allow_partial=(len(live) > 1), lo_ratio=lo_ratio, hi_ratio=hi_ratio,
        )
        if res is not None:
            cur = res
            if kind == "fillet":
                n_fil += cnt
            else:
                n_ch += cnt
            return
        # Batch failed: bisect down to individual edges so clean edges still succeed!
        if len(mids) > 1 and time.time() <= deadline:
            half = len(mids) // 2
            _run_group(mids[:half])
            _run_group(mids[half:])

    chunk = 8
    for i in range(0, len(midpoints), chunk):
        if time.time() > deadline:
            log.warning("[nurbs-polish] _apply_by_midpoints hit deadline (applied fil=%d ch=%d)", n_fil, n_ch)
            break
        _run_group(midpoints[i:i + chunk])
    return cur, n_fil, n_ch


# ------------------------------------------------------------------ Azur rim & convex outer edge softening
def _is_gem_seat(mid: np.ndarray, frames) -> bool:
    """True if point sits right on a gem's girdle seat (protect crisp seat geometry)."""
    for g in frames:
        rel = mid - g.center
        along = float(rel @ g.normal)
        h = along - g.girdle_h
        r = float(np.linalg.norm(rel - along * g.normal))
        if abs(h) < 0.07 and 0.88 * g.radius < r < 1.03 * g.radius:
            return True
    return False


def soften_convex_edges(shape, frames, bores=None, radius: float = 0.045, max_edges: int = 80) -> tuple:
    """Micro-fillet (with bisect/per-edge & chamfer fallback) circular azur bore rims and sharp outer convex ridges."""
    import time
    bores = bores or []
    cur = unify(shape)
    deadline = time.time() + 45.0
    stats = {"rim_filleted": 0, "rim_chamfered": 0, "outer_filleted": 0, "outer_chamfered": 0}
    # Single edge scan upfront to classify both azur bore rims and sharp outer convex ridges quickly
    rim_mids: list[np.ndarray] = []
    outer_cands: list[tuple[float, np.ndarray]] = []
    for e, faces in _edge_face_map(cur):
        if len(faces) != 2:
            continue
        L = _edge_length(e)
        if L < 0.12:
            continue
        pts = _edge_samples(e, 5)
        mid = pts.mean(0)
        is_rim = False
        for b in bores:
            n = b["normal"]
            rel = pts - b["center"]
            along = rel @ n
            h = along - b["girdle_h"]
            r = np.linalg.norm(rel - np.outer(along, n), axis=1)
            if np.all(np.abs(r - b["r_bore"]) < 0.12) and h.min() > b["h_bot"] - 0.15 and h.max() < -0.25:
                ang = edge_dihedral(e, faces[0], faces[1])
                if ang is not None and ang > 35.0:
                    rim_mids.append(mid)
                    is_rim = True
                    break
        if not is_rim and L >= 0.25 and not _is_gem_seat(mid, frames):
            ang = edge_dihedral(e, faces[0], faces[1])
            if ang is not None and ang > 40.0:
                outer_cands.append((L, mid))
    if rim_mids:
        cur, rf, rc = _apply_by_midpoints(
            cur, rim_mids, radii=(min(0.055, radius * 1.2), 0.035, 0.025),
            chamfers=(0.03, 0.02), deadline=deadline, lo_ratio=0.97, hi_ratio=1.03,
        )
        stats["rim_filleted"] += rf
        stats["rim_chamfered"] += rc
    if outer_cands and time.time() <= deadline:
        outer_cands.sort(key=lambda x: -x[0])
        cur, of, oc = _apply_by_midpoints(
            cur, [m for _, m in outer_cands[:max_edges]],
            radii=(radius, 0.03, 0.025), chamfers=(0.03, 0.02),
            deadline=deadline, lo_ratio=0.97, hi_ratio=1.03,
        )
        stats["outer_filleted"] += of
        stats["outer_chamfered"] += oc
    return cur, stats
