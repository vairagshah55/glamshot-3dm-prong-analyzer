"""Exact NURBS output: the prongs are cut and domed on the file's own surfaces (OpenCascade) and everything is
written as a STEP file, which Rhino / MatrixGold open as closed polysurfaces.

The .3dm writer (rhino3dm) can store existing polysurfaces but cannot build new trimmed ones, so the modelled result
cannot go back into the .3dm as NURBS. STEP carries the same surfaces without that limit."""
from __future__ import annotations
import time
import numpy as np
import rhino3dm
import trimesh

from OCP.gp import gp_Pnt, gp_Trsf, gp_GTrsf, gp_Mat, gp_XYZ, gp_Ax2, gp_Dir, gp_Vec
from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID, TopAbs_FACE, TopAbs_EDGE
from OCP.GeomAbs import GeomAbs_Plane
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.BRep import BRep_Tool, BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Transform, BRepBuilderAPI_GTransform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakePrism, BRepPrimAPI_MakeCylinder
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Solid

from . import tessellate
from .logging_setup import get_logger

log = get_logger()


def _volume(shape) -> float:
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return float(g.Mass())


def to_solid(brep: rhino3dm.Brep):
    """(shape, is closed valid solid). An open or broken polysurface comes back as the sewn surfaces it has.
    Runs ShapeFix_Shape when a closed Rhino solid fails OpenCascade's initial BRepCheck."""
    shape = tessellate.brep_to_shape(brep)
    shells = _shells(shape)
    if not shells or not all(BRep_Tool.IsClosed_s(s) for s in shells):
        shells = _resew(shape)                                 # small gaps between surfaces: sew a little wider
        if not shells:
            return shape, False
    solids = [_solid_from_shell(s) for s in shells]
    if any(s is None for s in solids):
        return shape, False
    if len(solids) == 1:
        return solids[0], True
    comp = TopoDS_Compound()                                   # several closed shells in one object: a solid each
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    for s in solids:
        bb.Add(comp, s)
    return comp, True


def _shells(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_SHELL)
    while ex.More():
        out.append(TopoDS.Shell(ex.Current()))
        ex.Next()
    return out


def _face_count(shape) -> int:
    n, ex = 0, TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _resew(shape, tol: float = 1e-2):
    """Closed shells of an open polysurface sewn with a wider tolerance, or None. Only gaps are closed: every surface
    must end up in a closed shell and the overall size must not change, so a part with a missing face stays open."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    try:
        n0 = _face_count(shape)
        if n0 < 2:
            return None
        sew = BRepBuilderAPI_Sewing(tol)
        ex = TopExp_Explorer(shape, TopAbs_FACE)
        while ex.More():
            sew.Add(ex.Current())
            ex.Next()
        sew.Perform()
        r = sew.SewedShape()
        shells = _shells(r)
        if not shells or not all(BRep_Tool.IsClosed_s(s) for s in shells):
            return None
        if sum(_face_count(s) for s in shells) != n0:
            return None
        a, b = _corners(shape), _corners(r)
        if max(abs(x - y) for x, y in zip(a, b)) > tol:
            return None
        return shells
    except Exception:
        return None


def _corners(shape):
    b = _bbox(shape)
    lo, hi = b.CornerMin(), b.CornerMax()
    return lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()


def _solid_from_shell(shell):
    """A valid closed solid from one closed shell, or None."""
    from OCP.ShapeFix import ShapeFix_Shape
    raw_solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    if _volume(raw_solid) < 0:
        raw_solid = TopoDS.Solid(raw_solid.Reversed())
    solid = raw_solid
    fix = ShapeFix_Solid(solid)
    fix.Perform()
    if fix.Solid().ShapeType() == TopAbs_SOLID:
        solid = TopoDS.Solid(fix.Solid())
    if _volume(solid) < 0:
        solid = TopoDS.Solid(solid.Reversed())
    if BRepCheck_Analyzer(solid).IsValid():
        return solid
    # Try ShapeFix_Shape directly on both the raw solid and the ShapeFix_Solid result (the former rescues
    # cases where ShapeFix_Solid slightly disturbs tolerances — e.g. [36] and [47] on real rings).
    for cand in (raw_solid, solid):
        try:
            fx = ShapeFix_Shape(cand)
            fx.SetPrecision(1e-3)
            fx.SetMaxTolerance(1e-2)
            fx.Perform()
            fixed = fx.Shape()
            if _solid_count(fixed) == 1:
                if _volume(fixed) < 0:
                    fixed = fixed.Reversed()
                if BRepCheck_Analyzer(fixed).IsValid():
                    return fixed
        except Exception:
            pass
    return None


def _trsf(M) -> gp_Trsf:
    """4x4 rigid / uniformly scaled matrix -> gp_Trsf."""
    M = np.asarray(M, float)
    t = gp_Trsf()
    t.SetValues(*[float(x) for x in M[:3].ravel()])
    return t


def transformed(shape, M):
    return BRepBuilderAPI_Transform(shape, _trsf(M), True).Shape()


def _half_space(origin, normal, size=200.0):
    """Big box whose top face lies on the plane, on the side opposite `normal`."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    x = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    c = np.asarray(origin, float) - n * size - x * size / 2 - np.cross(n, x) * size / 2
    return BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*c), gp_Dir(*n), gp_Dir(*x)), size, size, size).Shape()


def cut_section(mesh: trimesh.Trimesh, origin, normal):
    """(points of the mesh's cut section, depth of the part below the plane): what trim_dome needs from the mesh."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    sec = mesh.section(plane_origin=o, plane_normal=n)
    cap = np.asarray(sec.vertices, float) if sec is not None else np.zeros((0, 3))
    return cap, float(-((np.asarray(mesh.vertices) - o) @ n).min())


def _axes(n, cap, ctr):
    """In-plane principal axes and half extents of a set of points around ctr."""
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    q = np.c_[(cap - ctr) @ e1, (cap - ctr) @ e2]
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    ax0 = vt[0, 0] * e1 + vt[0, 1] * e2
    ax1 = np.cross(n, ax0)
    sa = max(float(np.abs((cap - ctr) @ ax0).max()), 1e-3)
    sb = max(float(np.abs((cap - ctr) @ ax1).max()), 1e-3)
    return ax0, ax1, sa, sb


def dome_tool(ctr, n, ax0, ax1, sa, sb, d: float, margin: float = 1.2):
    """Solid that, cut away from a part, leaves a dome: the volume above an ellipsoid cap whose apex is at `ctr`
    and which has dropped by `d` over the footprint (semi-axes sa, sb) around it."""
    r = 0.5 * (sa + sb)
    R = (r * r + d * d) / (2 * d)
    g = gp_GTrsf()
    A = np.c_[ax0 * (sa / r), ax1 * (sb / r), n]
    g.SetVectorialPart(gp_Mat(*[float(x) for x in A.ravel()]))
    g.SetTranslationPart(gp_XYZ(*[float(x) for x in ctr - n * R]))
    ell = BRepBuilderAPI_GTransform(BRepPrimAPI_MakeSphere(R).Shape(), g, True).Shape()
    half = margin * max(sa, sb) + 0.05
    corner = ctr - n * d - ax0 * half - ax1 * half
    box = BRepPrimAPI_MakeBox(gp_Ax2(gp_Pnt(*corner), gp_Dir(*n), gp_Dir(*ax0)), 2 * half, 2 * half, d + 1.0).Shape()
    return BRepAlgoAPI_Cut(box, ell).Shape()


def _cut(shape, tools):
    """Cut a list of tool solids from a shape in one pass."""
    from OCP.collections import List_TopoDS_Shape
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(shape)
    for x in tools:
        t.Append(x)
    op = BRepAlgoAPI_Cut()
    op.SetArguments(a)
    op.SetTools(t)
    op.SetRunParallel(True)                    # OpenCascade's own threads: no extra process memory
    op.SetUseOBB(True)                        # oriented boxes reject far-apart faces faster
    op.Build()
    if not op.IsDone():
        raise ValueError("cut failed")
    return op.Shape()


def trim_dome(solid, cap, depth: float, origin, normal, roundness: float):
    """Cut `solid` at the plane and round the tip into a dome whose top touches the plane: the same construction as
    the mesh trimmer, done with exact surfaces. `cap`, `depth` come from cut_section. Returns (shape, note)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    flat = BRepAlgoAPI_Common(solid, _half_space(o, n))
    if not flat.IsDone() or _volume(flat.Shape()) <= 0:
        raise ValueError("cut failed")
    flat = flat.Shape()
    try:
        if len(cap) < 3 or roundness <= 0:
            return flat, "flat"
        ctr = cap.mean(0)
        ax0, ax1, sa, sb = _axes(n, cap, ctr)
        r = 0.5 * (sa + sb)
        d = min(roundness * r, 0.6 * depth)
        if d <= 0.01:
            return flat, "flat"
        for k in (1.0, 0.93, 0.85):
            try:
                out = _cut(flat, [dome_tool(ctr, n, ax0, ax1, sa, sb, d * k, margin=1.0)])
            except Exception:
                continue
            if _volume(out) > 0 and BRepCheck_Analyzer(out).IsValid():
                return out, "domed"
    except Exception as e:
        log.warning("NURBS dome failed, flat cut kept: %s", e)
    return flat, "flat"


def _ring_section(mesh, origin, axis, near=None, tol=0.6):
    """(centre, radius, roundness 0..1) of one closed section of `mesh` by a plane: the only one, or (when `near`
    is given) the one whose centre is nearest `near`; None when there is none."""
    sec = mesh.section(plane_origin=origin, plane_normal=axis)
    if sec is None:
        return None
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    o = np.asarray(origin, float)
    found = []
    for P in (np.asarray(l) for l in sec.discrete):
        if len(P) < 8 or np.linalg.norm(P[0] - P[-1]) > 1e-6:
            continue
        x, y = (P - o) @ e1, (P - o) @ e2
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        area = 0.5 * cr.sum()
        if abs(area) < 1e-9:
            continue
        cx, cy = ((x + x1) * cr).sum() / (6 * area), ((y + y1) * cr).sum() / (6 * area)
        per = np.hypot(x1 - x, y1 - y).sum()
        A = abs(area)
        found.append((o + cx * e1 + cy * e2, float(np.sqrt(A / np.pi)), float(4 * np.pi * A / (per * per))))
    if near is None:
        return found[0] if len(found) == 1 else None
    found = [f for f in found if np.linalg.norm(f[0] - near) <= tol]
    return min(found, key=lambda f: np.linalg.norm(f[0] - near)) if found else None


def _tip_centres(mesh, o, n, depth=0.35):
    """Centres of every prong top that crosses the plane region (a head may hold several prongs)."""
    sec = mesh.section(plane_origin=o - n * depth, plane_normal=n)
    out = []
    if sec is None:
        return out
    for P in (np.asarray(l) for l in sec.discrete):
        if len(P) >= 8 and np.linalg.norm(P[0] - P[-1]) <= 1e-6:
            r = _ring_section_loop(P, o - n * depth, n)
            if r is not None and r[1] < 0.9:
                out.append(r[0])
    return out


def _ring_section_loop(P, origin, axis):
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    e1 = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    x, y = (P - origin) @ e1, (P - origin) @ e2
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = 0.5 * cr.sum()
    if abs(area) < 1e-9:
        return None
    cx, cy = ((x + x1) * cr).sum() / (6 * area), ((y + y1) * cr).sum() / (6 * area)
    return origin + cx * e1 + cy * e2, float(np.sqrt(abs(area) / np.pi))


WHY = []
CYL_FACTORS = (1.0, 0.99, 0.97)          # stem-radius factors tried for the new tip cylinder, first that fuses cleanly wins


def _smooth_one(solid, mesh, o, n, ct, bead):
    """Rebuild one prong top whose section centre at 0.35 below the plane is `ct`. Returns the new solid or None."""
    ds = np.arange(0.2, 2.0, 0.1)
    ca = _ring_section(mesh, o - n * 0.35, n, near=ct)
    cb = _ring_section(mesh, o - n * 1.0, n, near=ct - n * 0.65)
    a = n
    if ca is not None and cb is not None:
        v = ca[0] - cb[0]
        if np.linalg.norm(v) > 0.2:
            v = v / np.linalg.norm(v)
            if float(v @ n) > 0.9:                              # lean up to ~25 degrees
                a = v
    ok, near = [], ct
    for d in ds:
        r = _ring_section(mesh, o - n * d, a, near=near)
        if r is not None:
            ok.append((d, r))
            near = r[0]
    if len(ok) < 6:
        WHY.append("sections")
        return None
    rs = float(np.median([r[1] for d, r in ok if 0.7 <= d <= 1.3] or [r[1] for d, r in ok][-4:]))
    H = None
    for d, r in ok:
        if d < bead * rs + 0.1:                                   # the ball must fit above the join
            continue
        win = [(dd, rr) for dd, rr in ok if d <= dd <= d + 0.2 + 1e-9]
        if len(win) >= 3 and all(abs(rr[1] - rs) / rs < 0.02 and rr[2] > 0.97 for _, rr in win):
            H = d
            break
    if H is None or H > 1.9:
        WHY.append("no clean stem")
        return None
    c0 = np.mean([r[0] for d, r in ok if H <= d <= H + 0.2], axis=0)
    r0 = float(np.mean([r[1] for d, r in ok if H <= d <= H + 0.2]))
    t = float((o - c0) @ n) / float(a @ n)
    apex = c0 + a * t
    # The ball has the same radius as the stem it sits on, so the sphere leaves the cylinder tangent at its equator:
    # the tip flows out of the prong with no step or seam (a hand-finished look). The cylinder first tries the full
    # stem radius; if the boolean cannot handle edges that coincide with the old stem, a hair thinner ones follow.
    for cf in CYL_FACTORS:
        rc = cf * r0
        rb = bead * rc
        centre = apex - a * rb
        base = c0
        L = float((centre - base) @ a)
        if L <= 0.05:
            WHY.append("short")
            return None
        A = gp_Ax2(gp_Pnt(*[float(x) for x in c0]), gp_Dir(*[float(x) for x in a]))
        col = BRepPrimAPI_MakeCylinder(A, float(1.35 * r0), float(t + 2 * rb + 0.5)).Shape()   # the column the old top sits in
        cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*[float(x) for x in base]), gp_Dir(*[float(x) for x in a])), float(rc), L).Shape()
        ball = BRepPrimAPI_MakeSphere(gp_Ax2(gp_Pnt(*[float(x) for x in centre]), gp_Dir(*[float(x) for x in a])), float(rb)).Shape()
        cut = BRepAlgoAPI_Cut(solid, col)
        if not cut.IsDone():
            continue
        out = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cut.Shape(), cyl).Shape(), ball)
        if not out.IsDone():
            continue
        r = out.Shape()
        v0, v1 = _volume(solid), _volume(r)
        if _solid_count(r) != 1 or not BRepCheck_Analyzer(r).IsValid() or abs(v1 - v0) > 0.12 * v0 + 0.1:
            WHY.append(f"invalid cf={cf} n={_solid_count(r)} ok={BRepCheck_Analyzer(r).IsValid()} v0={v0:.3f} v1={v1:.3f}")
            continue
        try:                                                     # it must also convert to a valid polysurface
            from . import brep3dm
            bl = brep3dm.shape_to_breps(r)
            if not all(b.IsValid for b in bl):
                WHY.append("not writable: " + " | ".join(b.IsValidWithLog[1][:120] for b in bl if not b.IsValid))
                continue
        except Exception:
            WHY.append("not writable")
            continue
        return r
    return None


def smooth_tip(solid, origin, normal, bead: float = 1.0):
    """Rebuild every prong top of a trimmed object as a clean round stem ending in a smooth ball, like a hand-finished
    prong: from the first height below the tip where the stem is a true circle of steady radius, the old top is cut
    away and replaced by a cylinder of that radius and a sphere (bead x the radius, 1.0 = same radius so it is tangent
    to the stem and blends in) whose top touches the plane.
    A prong that is not a plain round stem is left as it is. Returns (shape, number of prongs rebuilt)."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    BRepMesh_IncrementalMesh(solid, 0.01, False, 0.3, True)
    mesh = tessellate._extract(solid)
    if mesh is None or not len(mesh.faces):
        return solid, 0
    done, cur = 0, solid
    for ct in _tip_centres(mesh, o, n):
        r = _smooth_one(cur, mesh, o, n, ct, bead)
        if r is not None:
            cur, done = r, done + 1
    return cur, done


def extend_to_plane(solid, origin, normal, top: float, lead: float = 0.08):
    """Grow a prong whose top ends `-top` (mm, top < 0) below the plane up to the plane: the cross-section a little
    below its tip is extruded upwards and fused on. Returns the longer solid; the caller cuts / domes it at the plane."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    o = np.asarray(origin, float)
    lo = o + n * (top - lead)                                  # section plane, `lead` below the tip
    hi = o + n * (top - 0.4 * lead)
    slab = BRepAlgoAPI_Common(solid, _half_space(hi, n))
    slab = BRepAlgoAPI_Cut(slab.Shape(), _half_space(lo, n)).Shape()
    best, best_a = None, 0.0
    ex = TopExp_Explorer(slab, TopAbs_FACE)
    while ex.More():                                           # the flat face the slab got at `hi`
        f = TopoDS.Face(ex.Current())
        sf = BRepAdaptor_Surface(f)
        if sf.GetType() == GeomAbs_Plane:
            g = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, g)
            c = g.CentreOfMass()
            if abs((np.array([c.X(), c.Y(), c.Z()]) - hi) @ n) < 1e-4 and g.Mass() > best_a:
                best, best_a = f, g.Mass()
        ex.Next()
    if best is None:
        raise ValueError("no section face")
    prism = BRepPrimAPI_MakePrism(best, gp_Vec(*(n * (-top + 0.4 * lead + 0.05)))).Shape()
    out = BRepAlgoAPI_Fuse(solid, prism)
    if not out.IsDone():
        raise ValueError("fuse failed")
    return out.Shape()


def find_beads(mesh: trimesh.Trimesh, frames, idxs, max_top_mm: float = 0.45, min_area: float = 4e-4):
    """Top faces of the bead-like metal over each stone, from the part's mesh: one dict per bead (centre, normal,
    in-plane axes and half extents) under "beads", plus "rims": the stones whose low metal is a rim or plate rather
    than separate round beads (their top edges are filleted instead)."""
    from . import extend as ext
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    stones, tops = ext.bead_stones(v, frames, idxs, max_top_mm)
    cen = v[f].mean(1)
    fn = np.asarray(mesh.face_normals)
    adj = mesh.face_adjacency
    taken = np.zeros(len(f), bool)
    out, rims = [], []
    for i in stones:
        fr = frames[i]
        n = fr.normal
        rel = cen - fr.center
        along = rel @ n
        h = along - fr.girdle_h
        rad = np.linalg.norm(rel - np.outer(along, n), axis=1)
        sel = (fn @ n > 0.97) & (h > tops[i] - 0.2) & (h < tops[i] + 0.02) & (rad < 1.45 * fr.radius) & ~taken
        idx = np.where(sel)[0]
        if not len(idx):
            continue
        taken[idx] = True
        keep = sel[adj[:, 0]] & sel[adj[:, 1]]
        for comp in trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1):
            if mesh.area_faces[comp].sum() < min_area:
                continue
            pts = v[np.unique(f[comp])]
            ctr = pts.mean(0)
            ax0, ax1, sa, sb = _axes(n, pts, ctr)
            if max(sa, sb) > 0.45 * fr.radius:                    # a plate or a ring, not a bead
                rims.append({"center": fr.center, "normal": np.asarray(n, float), "girdle_h": float(fr.girdle_h),
                             "radius": float(fr.radius), "top": float(tops[i])})
                continue
            top = float(((pts - fr.center) @ n).max())
            ctr = ctr + n * (top - (ctr - fr.center) @ n)          # apex on the highest point of the flat top
            out.append({"center": ctr, "normal": np.asarray(n, float), "ax0": ax0, "ax1": ax1, "sa": sa, "sb": sb})
    return {"beads": out, "rims": rims}


def _rim_edges(solid, rims, beads):
    """Edges that bound the top of rim-like metal over a stone (not those of the round beads, which get a dome)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    found, ex = [], TopExp_Explorer(solid, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        ex.Next()
        if any(e.IsSame(x) for x in found):
            continue
        c = BRepAdaptor_Curve(e)
        pts = np.array([[c.Value(t).X(), c.Value(t).Y(), c.Value(t).Z()]
                        for t in np.linspace(c.FirstParameter(), c.LastParameter(), 5)])
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 0.02:
            continue
        if any(np.linalg.norm(pts.mean(0) - b["center"]) < 1.4 * max(b["sa"], b["sb"]) + 0.08 for b in beads):
            continue
        for r in rims:
            rel = pts - r["center"]
            along = rel @ r["normal"]
            h = along - r["girdle_h"]
            rad = np.linalg.norm(rel - np.outer(along, r["normal"]), axis=1)
            if h.min() > 0.03 and h.max() >= r["top"] - 0.01 and rad.max() < 1.45 * r["radius"]:
                found.append(e)
                break
    return found


def dome_beads(solid, spec, roundness: float):
    """Round the beads of a body, apex height unchanged: small round beads get a dome, rims get their top edges
    filleted. Returns (shape, beads domed, edges filleted)."""
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    beads, rims = spec.get("beads", []), spec.get("rims", [])
    tools = []
    for b in beads:
        r = 0.5 * (b["sa"] + b["sb"])
        d = min(0.6 * roundness * r, 0.12)
        if d <= 0.01:
            continue
        tools.append(dome_tool(b["center"], b["normal"], b["ax0"], b["ax1"], b["sa"], b["sb"], d, margin=1.15))
    out, edges = solid, 0
    if tools:
        out = _cut(solid, tools)
        if _volume(out) <= 0 or not BRepCheck_Analyzer(out).IsValid():
            raise ValueError("bead dome gave an invalid solid")
    es = _rim_edges(out, rims, beads) if rims else []
    for rad in (0.05, 0.035, 0.02):
        if not es:
            break
        try:
            mk = BRepFilletAPI_MakeFillet(out)
            for e in es:
                mk.Add(rad * min(1.0, roundness / 0.5), e)
            mk.Build()
            if mk.IsDone() and _volume(mk.Shape()) > 0 and BRepCheck_Analyzer(mk.Shape()).IsValid():
                out, edges = mk.Shape(), len(es)
                break
        except Exception:
            continue
    return out, len(tools), edges


def _instance_shapes(model, ref, depth=0, cache=None):
    """Shapes of a block instance (stones are usually instances of one stone definition), in model units."""
    idef = model.InstanceDefinitions.FindId(ref.ParentIdefId)
    if idef is None or depth > 4:
        return []
    cache = {} if cache is None else cache
    key = str(ref.ParentIdefId)
    if key not in cache:                              # every stone of a size shares one definition: convert it once
        out = []
        for oid in idef.GetObjectIds():
            ob = model.Objects.FindId(oid)
            if ob is None:
                continue
            g = ob.Geometry
            if isinstance(g, rhino3dm.InstanceReference):
                out += _instance_shapes(model, g, depth + 1, cache)
            else:
                b = _as_brep(g)
                if b is not None:
                    out.append(to_solid(b)[0])
        cache[key] = out
    out = cache[key]
    M = np.array(ref.Xform.ToFloatArray(True), float).reshape(4, 4)
    return [transformed(s, M) for s in out]


def _as_brep(g):
    if isinstance(g, rhino3dm.Brep):
        return g
    if isinstance(g, rhino3dm.Extrusion):
        return g.ToBrep(True)
    return None


_W = {}                                               # per worker process: the open model


def _work_job(job):
    """Worker: rebuild one object of the file as an exact solid in mm, then trim / extend / dome it.
    Shapes cannot cross processes, so the result goes through a .brep file."""
    from OCP.BRepTools import BRepTools
    from .logging_setup import configure_logging
    wlog = configure_logging()
    path, index, scale, spec, roundness, finish, out = job
    t0 = time.time()
    try:
        if _W.get("path") != path:
            _W["path"], _W["model"] = path, rhino3dm.File3dm.Read(path)
        b = _as_brep(_W["model"].Objects[index].Geometry)
        s, closed = to_solid(b)
        if not closed or _solid_count(s) != 1:
            wlog.warning("[nurbs-work] obj=%s not a closed solid; skipped", index)
            return index, None
        s = transformed(s, np.diag([scale, scale, scale, 1.0]))
        notes = []
        if spec.get("extend") is not None:                  # a short prong: grow it to the plane first
            o, n, top = spec["extend"]
            s = extend_to_plane(s, o, n, top)
            notes.append("extended")
        if spec.get("plane") is not None:
            o, n, cap, depth = spec["plane"]
            s, note = trim_dome(s, cap, depth, o, n, roundness)
            notes.append(note)
            # Only rebuild into a full tangent ball when user asked for a domed (not flush/low-roundness) finish
            if note == "domed" and finish != "flush" and roundness >= 0.45:
                try:
                    WHY.clear()
                    s, did = smooth_tip(s, o, n)
                    notes += ["smooth"] * did or ["kept"]
                    notes += ["why:" + w[:70] for w in WHY if not w.startswith(("cut", "fuse"))]
                except Exception as e:
                    wlog.warning("[nurbs-work] smooth tip failed on obj=%s: %s", index, e)
        if spec.get("beads"):
            s, k, m = dome_beads(s, spec["beads"], roundness)
            notes.append(f"beads:{k}")
            notes.append(f"rims:{m}")
        BRepTools.Write_s(s, out)
        wlog.info("[nurbs-work] obj=%s done in %.2fs notes=%s", index, time.time() - t0, notes)
        return index, notes
    except Exception as e:
        wlog.warning("[nurbs-work] obj=%s FAILED after %.2fs: %s", index, time.time() - t0, e)
        return index, None


def _run_work(input_path, scale, specs, roundness, tmp, finish="dome"):
    """{object index -> (shape, notes)}. Cut in parallel when memory allows (an exact dome takes 5-25 s per part)."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    from .resources import worker_count
    jobs = [(input_path, i, scale, sp, roundness, finish, os.path.join(tmp, f"{i}.brep")) for i, sp in specs.items()]
    if not jobs:
        return {}
    w = max(1, min(worker_count(), len(jobs)))
    if w > 1:
        with ProcessPoolExecutor(w) as ex:
            res = list(ex.map(_work_job, jobs))
    else:
        res = [_work_job(j) for j in jobs]
    out = {}
    for (i, notes), job in zip(res, jobs):
        if notes is None:
            continue
        s = TopoDS_Shape()
        if BRepTools.Read_s(s, job[-1], BRep_Builder()):
            out[i] = (s, notes)
    return out


def _bbox(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    return b


def _solid_count(shape) -> int:
    n, ex = 0, TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        n += 1
        ex.Next()
    return n


def _writable(shape) -> bool:
    """True when the shape converts to valid closed polysurface(s): the test that counts for the .3dm."""
    try:
        from . import brep3dm
        bl = brep3dm.shape_to_breps(shape)
        return bool(bl) and all(b.IsValid and b.IsSolid for b in bl)
    except Exception:
        return False


def _sound(shape) -> bool:
    return _solid_count(shape) == 1 and (BRepCheck_Analyzer(shape).IsValid() or _writable(shape))


def _fillet_join(op, r, vr, radius, check_writable: bool = False):
    """Round the seam where two fused parts meet using the resilient fillet->quasi-angular->partial->chamfer ladder.
    Caps retries on high-edge-count seams so messy rings stay fast. Returns (new_solid, kind) or (None, None)."""
    from . import nurbs_polish as npol
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    try:
        edges = [TopoDS.Edge(e) for e in op.SectionEdges()]
        if not edges:
            return None, None
        lens = [GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(e)) for e in edges]
    except Exception:
        return None, None
    heavy = len(edges) > 60
    min_lens = (0.08, 0.25) if heavy else (0.0, 0.12)
    radii = (radius, radius * 0.6)
    chamfers = (min(0.04, radius * 0.5),) if heavy else (min(0.05, radius * 0.5), 0.03)
    tried = set()
    for min_len in min_lens:
        sel = [e for e, L in zip(edges, lens) if L >= min_len]
        if not sel or len(sel) in tried:
            continue
        tried.add(len(sel))
        cand, cnt, kind = npol.fillet_edges(
            r, vr, sel, radii=radii, chamfer_dists=chamfers,
            allow_partial=not heavy, lo_ratio=0.985, hi_ratio=1.08, check_valid=True,
        )
        if cand is not None:
            if check_writable and not _writable(cand):
                continue
            return cand, kind
    return None, None


def _save_state(out_dir, groups, merged, stats, skipped_fillets, skipped_fuse=()):
    import json
    import os
    from OCP.BRepTools import BRepTools
    meta = {"members": [], "merged": merged, "stats": stats,
            "skipped": sorted(skipped_fillets), "skipped_fuse": sorted(skipped_fuse)}
    for n, (sh, members) in enumerate(groups):
        p = os.path.join(out_dir, f"grp_{n}.brep")
        BRepTools.Write_s(sh, p + ".tmp")
        os.replace(p + ".tmp", p)
        meta["members"].append(members)
    with open(os.path.join(out_dir, "state.json.tmp"), "w") as fh:
        json.dump(meta, fh)
    os.replace(os.path.join(out_dir, "state.json.tmp"), os.path.join(out_dir, "state.json"))


def _blend_job(args):
    """Runs in its own process with per-step checkpointing so a single OCCT crash or hang never wipes out prior work
    and never retries the exact same hanging pair twice."""
    import json
    import os
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    from . import nurbs_polish as npol
    from .logging_setup import configure_logging
    blog = configure_logging()
    paths, seed_flags, fillet, out, resume = args
    shapes = []
    for f in paths:
        sh = TopoDS_Shape()
        BRepTools.Read_s(sh, f, BRep_Builder())
        shapes.append(sh)
    vols = [_volume(s) for s in shapes]
    blog.info("[nurbs-blend] worker start parts=%d resume=%s fillet=%.3f", len(shapes), resume, fillet)
    # Resume from last checkpoint if a previous worker crashed or timed out on a specific join/fillet
    if resume and os.path.exists(os.path.join(out, "state.json")):
        with open(os.path.join(out, "state.json")) as fh:
            meta = json.load(fh)
        groups = []
        for n, m_ids in enumerate(meta["members"]):
            sh = TopoDS_Shape()
            BRepTools.Read_s(sh, os.path.join(out, f"grp_{n}.brep"), BRep_Builder())
            groups.append([sh, _volume(sh), _bbox(sh), list(m_ids)])
        placed = {i for _, _, _, ms in groups for i in ms}
        merged = meta["merged"]
        stats = meta["stats"]
        skipped = set(meta.get("skipped", []))
        skipped_fuse = set(meta.get("skipped_fuse", []))
        pending = [i for i in range(len(shapes)) if i not in placed]
        blog.info("[nurbs-blend] resumed groups=%d merged=%d pending=%d skipped_fuse=%d skipped_fillet=%d",
                  len(groups), merged, len(pending), len(skipped_fuse), len(skipped))
    else:
        groups, merged, stats, skipped, skipped_fuse = [], 0, {}, set(), set()
        seed_set = None if not any(seed_flags) else {i for i, k in enumerate(seed_flags) if k}
        pending = sorted(range(len(shapes)), key=lambda i: (0 if seed_set is None or i not in seed_set else 1, vols[i]))
    # Multi-pass greedy merge: fuse smaller overlapping solids first (faster in OCCT), and repeat until no more
    # overlapping groups/parts merge.
    def _try_fuse(a_sh, a_v, a_ids, b_sh, b_v, b_idx, b_ids):
        pair_key = f"{min(a_ids[0], b_idx)}-{max(a_ids[0], b_idx)}"
        if pair_key in skipped_fuse:
            return None
        # Checkpoint before BRepAlgoAPI_Fuse too so a hanging boolean is skipped on resume instead of retried forever
        _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse | {pair_key})
        t_f = time.time()
        blog.info("[nurbs-blend] fusing grp(%d parts, v=%.2f) + part[%s] (v=%.2f) ...", len(a_ids), a_v, b_idx, b_v)
        op = BRepAlgoAPI_Fuse(a_sh, b_sh)
        op.SetFuzzyValue(1e-4)
        op.SetRunParallel(True)
        op.SetUseOBB(True)
        op.Build()
        dt_f = time.time() - t_f
        if not op.IsDone():
            skipped_fuse.add(pair_key)
            _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
            blog.info("[nurbs-blend]   fuse FAILED in %.2fs (pair=%s)", dt_f, pair_key)
            return None
        r = op.Shape()
        vr = _volume(r)
        # Allow modest BRepGProp quadrature drift on fused curved B-splines (+2% + 0.05 mm³);
        # the old `a_v + b_v + 1e-4` rejected valid fusions that drifted by 0.003–0.01 mm³.
        if vr <= 0 or vr < max(a_v, b_v) * 0.99 or vr > (a_v + b_v) * 1.02 + 0.05:
            skipped_fuse.add(pair_key)
            _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
            blog.info("[nurbs-blend]   fuse rejected (vol=%.2f, expect [%.2f..%.2f]) in %.2fs", vr, max(a_v, b_v) * 0.99, (a_v + b_v) * 1.02 + 0.05, dt_f)
            return None
        sc = _solid_count(r)
        if sc != 1 or not BRepCheck_Analyzer(r).IsValid():
            skipped_fuse.add(pair_key)
            _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
            blog.info("[nurbs-blend]   fuse rejected (solids=%d, pair=%s) in %.2fs", sc, pair_key, dt_f)
            return None
        blog.info("[nurbs-blend]   fuse OK in %.2fs (vol=%.2f)", dt_f, vr)
        if fillet > 0 and pair_key not in skipped:
            _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped | {pair_key}, skipped_fuse)
            t_fl = time.time()
            f_res, f_kind = _fillet_join(op, r, vr, fillet)
            if f_res is not None:
                r, vr = f_res, _volume(f_res)
                kname = "filleted" if f_kind == "fillet" else "chamfered"
                stats[kname] = stats.get(kname, 0) + 1
                blog.info("[nurbs-blend]   join %s in %.2fs (pair=%s)", kname, time.time() - t_fl, pair_key)
            else:
                stats["sharp"] = stats.get("sharp", 0) + 1
                blog.info("[nurbs-blend]   join stayed SHARP in %.2fs (pair=%s)", time.time() - t_fl, pair_key)
        elif fillet > 0:
            stats["sharp"] = stats.get("sharp", 0) + 1
        return r, vr, a_ids + b_ids

    changed = True
    while pending and changed:
        changed = False
        still = []
        for idx in pending:
            s, v, bs = shapes[idx], vols[idx], _bbox(shapes[idx])
            bs.SetGap(0.015)
            done = False
            for g in groups:
                if g[2].IsOut(bs):
                    continue
                try:
                    res = _try_fuse(g[0], g[1], g[3], s, v, idx, [idx])
                    if res is None:
                        continue
                    g[0], g[1], g[3] = res[0], res[1], res[2]
                    g[2] = _bbox(g[0])
                    merged += 1
                    done = changed = True
                    _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
                    break
                except Exception as e:
                    log.warning("NURBS join step failed on part %s: %s", idx, e)
            if not done:
                still.append(idx)
        pending = still
        if not changed and pending:
            first = pending.pop(0)
            groups.append([shapes[first], vols[first], _bbox(shapes[first]), [first]])
            _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
            changed = True
    # Merge overlapping groups created when bridge pieces arrived later (smallest pairs first)
    g_changed = True
    while len(groups) > 1 and g_changed:
        g_changed = False
        groups.sort(key=lambda x: x[1])
        for i in range(len(groups)):
            bi = groups[i][2]; bi.SetGap(0.015)
            for j in range(i + 1, len(groups)):
                if bi.IsOut(groups[j][2]):
                    continue
                try:
                    res = _try_fuse(groups[j][0], groups[j][1], groups[j][3],
                                    groups[i][0], groups[i][1], groups[i][3][0], groups[i][3])
                    if res is None:
                        continue
                    groups[j][0], groups[j][1], groups[j][3] = res[0], res[1], res[2]
                    groups[j][2] = _bbox(groups[j][0])
                    groups.pop(i)
                    merged += 1
                    g_changed = True
                    _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
                    break
                except Exception as e:
                    log.warning("NURBS group merge failed: %s", e)
            if g_changed:
                break
    # Final unify on each merged component for cleaner faces before finishing passes
    for g in groups:
        g[0] = npol.unify(g[0])
    _save_state(out, [(x[0], x[3]) for x in groups], merged, stats, skipped, skipped_fuse)
    blog.info("[nurbs-blend] worker finished: groups=%d merged=%d stats=%s", len(groups), merged, stats)
    return True


def _blend_isolated(shapes, seed_flags, fillet, timeout: float = 120.0, max_total_s: float = 360.0):
    """_fuse_all in a checkpointed child process: survives OCCT crashes and hard-terminates hangs."""
    import json
    import multiprocessing as mp
    import os
    import shutil
    import tempfile
    import time
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    tmp = tempfile.mkdtemp()
    try:
        paths = []
        for n, sh in enumerate(shapes):
            paths.append(os.path.join(tmp, f"in_{n}.brep"))
            BRepTools.Write_s(sh, paths[-1])
        crashes = 0
        resume = False
        deadline = time.time() + max_total_s
        for _ in range(len(shapes) + 2):
            left = deadline - time.time()
            if left <= 5:
                break
            p = mp.Process(target=_blend_job, args=((paths, seed_flags, fillet, tmp, resume),))
            p.start()
            p.join(timeout=min(timeout, left))
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=5)
                crashes += 1
                resume = True
                log.warning("blend worker timed out after %.0fs; resuming from checkpoint (%d)", timeout, crashes)
            elif p.exitcode != 0:
                crashes += 1
                resume = True
                log.warning("blend worker crashed (exit=%s); resuming from checkpoint (%d)", p.exitcode, crashes)
            else:
                break
            if crashes >= 5 or not os.path.exists(os.path.join(tmp, "state.json")):
                if os.path.exists(os.path.join(tmp, "state.json")):
                    break
                raise RuntimeError(f"blend worker failed after {crashes} attempts")
        with open(os.path.join(tmp, "state.json")) as fh:
            res = json.load(fh)
        if crashes:
            res["stats"]["worker_crashes_recovered"] = crashes
        fused = []
        for n in range(len(res["members"])):
            sh = TopoDS_Shape()
            BRepTools.Read_s(sh, os.path.join(tmp, f"grp_{n}.brep"), BRep_Builder())
            fused.append(sh)
        # Include any solids not yet placed into groups (if worker stopped early after repeated hangs)
        placed = {k for ms in res["members"] for k in ms}
        for k in range(len(shapes)):
            if k not in placed:
                fused.append(shapes[k])
                res["members"].append([k])
        return fused, res["merged"], res["members"], res["stats"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _polish_job(args):
    """Isolated worker for bore cleanup, gem-retainer trim/round, and convex edge/rim softening."""
    import json
    import os
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    from . import geometry_engine as ge, nurbs_polish as npol
    from .logging_setup import configure_logging
    plog = configure_logging()
    in_path, out_path, meta_path, frames_raw, opts = args
    t0 = time.time()
    sh = TopoDS_Shape()
    BRepTools.Read_s(sh, in_path, BRep_Builder())
    frames = [ge.GemFrame(np.array(f["c"]), np.array(f["n"]), f["th"], f["gh"], f["r"], 0.0, f.get("cd", 30.0)) for f in frames_raw]
    cur = sh
    stats = {}
    bores = []
    if opts.get("clean_bores"):
        ts = time.time()
        plog.info("[nurbs-polish] clean_azur_bores start (gems=%d)", len(frames))
        cur, bs, bores = npol.clean_azur_bores(cur, frames)
        stats["bores"] = bs
        BRepTools.Write_s(cur, out_path)
        plog.info("[nurbs-polish] clean_azur_bores done in %.2fs: %s", time.time() - ts, bs)
    if opts.get("trim_retainers"):
        ts = time.time()
        plog.info("[nurbs-polish] trim_and_round_retainers start")
        cur, rs = npol.trim_and_round_retainers(cur, frames, roundness=opts.get("roundness", 0.7))
        stats["retainers"] = rs
        BRepTools.Write_s(cur, out_path)
        plog.info("[nurbs-polish] trim_and_round_retainers done in %.2fs: %s", time.time() - ts, rs)
    if opts.get("soften_edges"):
        ts = time.time()
        plog.info("[nurbs-polish] soften_convex_edges start")
        if not bores and frames:
            bores = npol.detect_bores(npol._mesh(cur), frames)
        cur, es = npol.soften_convex_edges(cur, frames, bores)
        stats["rims"] = es
        plog.info("[nurbs-polish] soften_convex_edges done in %.2fs: %s", time.time() - ts, es)
    BRepTools.Write_s(cur, out_path)
    with open(meta_path, "w") as fh:
        json.dump(stats, fh)
    plog.info("[nurbs-polish] worker done in %.2fs", time.time() - t0)
    return True


def _polish_isolated(shape, frames, opts: dict, timeout: float = 180.0):
    """Run post-merge surgical polish in a child process; hard-terminates hangs and falls back cleanly."""
    import json
    import multiprocessing as mp
    import os
    import shutil
    import tempfile
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape
    if not frames or not any(opts.get(k) for k in ("clean_bores", "trim_retainers", "soften_edges")):
        return shape, {}
    tmp = tempfile.mkdtemp()
    try:
        in_p, out_p, meta_p = (os.path.join(tmp, n) for n in ("in.brep", "out.brep", "stats.json"))
        BRepTools.Write_s(shape, in_p)
        fr_raw = [{"c": f.center.tolist(), "n": f.normal.tolist(), "th": float(f.table_h),
                   "gh": float(f.girdle_h), "r": float(f.radius), "cd": float(f.crown_deg)} for f in frames]
        p = mp.Process(target=_polish_job, args=((in_p, out_p, meta_p, fr_raw, opts),))
        p.start()
        p.join(timeout=timeout)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
            log.warning("NURBS surgical polish timed out after %.0fs; keeping last checkpoint", timeout)
            if os.path.exists(out_p):
                res = TopoDS_Shape()
                if BRepTools.Read_s(res, out_p, BRep_Builder()):
                    return res, {"timeout": True}
            return shape, {"timeout": True}
        res = TopoDS_Shape()
        if p.exitcode == 0 and BRepTools.Read_s(res, out_p, BRep_Builder()) and os.path.exists(meta_p):
            with open(meta_p) as fh:
                return res, json.load(fh)
        return shape, {"error": f"polish worker exit={p.exitcode}"}
    except Exception as e:
        log.warning("NURBS surgical polish failed (%s); keeping merged solid", e)
        return shape, {"error": str(e)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fuse_all(shapes, seeds=None, fillet: float = 0.0, stats=None):
    """Union of closed solids, two at a time. Every step is checked (the union cannot be smaller than the bigger part
    or larger than both together); a step that fails the check is skipped, so metal is never lost.
    seeds: when given, only these shapes are fused into others (prongs into the bodies they stand on); the rest
    never merge with each other. fillet: radius (mm) rounded into each new join; a join that cannot be rounded
    stays sharp. Returns (resulting solids, number of parts merged into another, members of each result)."""
    seed_ids = None if seeds is None else {id(x) for x in seeds}
    order = sorted(shapes, key=lambda s: (0 if seed_ids is None or id(s) not in seed_ids else 1, -_volume(s)))
    groups = []                                                # [shape, volume, bbox, members]
    merged = 0
    for s in order:
        v = _volume(s)
        bs = _bbox(s)
        done = False
        for g in (groups if seed_ids is None or id(s) in seed_ids else []):
            bs.SetGap(0.01)
            if g[2].IsOut(bs):
                continue
            try:
                op = BRepAlgoAPI_Fuse(g[0], s)
                if not op.IsDone():
                    continue
                r = op.Shape()
                vr = _volume(r)
                if vr < max(g[1], v) * 0.999 or vr > g[1] + v + 1e-6 or not _sound(r):
                    continue                                   # disjoint, implausible or invalid: keep apart
                if fillet > 0:
                    f = _fillet_join(op, r, vr, fillet)
                    if stats is not None:
                        stats["filleted" if f is not None else "sharp"] = stats.get("filleted" if f is not None else "sharp", 0) + 1
                    if f is not None:
                        r, vr = f, _volume(f)
                g[0], g[1], g[2] = r, vr, _bbox(r)
                g[3].append(s)
                merged += 1
                done = True
                break
            except Exception as e:
                log.warning("NURBS join step failed: %s", e)
        if not done:
            groups.append([s, v, _bbox(s), [s]])
    return [g[0] for g in groups], merged,  [g[3] for g in groups]


def _write_3dm(model, final, path) -> dict:
    """The NURBS result as a .3dm: every shape becomes real polysurface(s), in mm, on the original layers / names."""
    from . import brep3dm
    nf = rhino3dm.File3dm()
    nf.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    for k in range(len(model.Layers)):
        nf.Layers.Add(model.Layers[k])
    for k in range(len(model.Materials)):
        nf.Materials.Add(model.Materials[k])
    n_mats = len(nf.Materials)
    res = {"objects": 0, "faces": 0, "solid": 0, "open": [], "invalid": [], "failed": []}
    def add(i, s, strict=False):
        breps = brep3dm.shape_to_breps(s)
        if _solid_count(s) and any(not (b.IsValid and b.IsSolid) for b in breps):
            for ts in (2.0, 4.0):                                  # a closed solid that came out open: looser joins
                try:
                    alt = brep3dm.shape_to_breps(s, tol_scale=ts)
                except Exception:
                    continue
                if alt and all(b.IsValid and b.IsSolid for b in alt):
                    breps = alt
                    break
        if strict and any(not b.IsValid for b in breps):
            raise ValueError("invalid polysurface")
        src = model.Objects[i].Attributes
        for b in breps:
            at = rhino3dm.ObjectAttributes()
            for name in ("Name", "LayerIndex", "ObjectColor", "ColorSource", "MaterialIndex", "MaterialSource"):
                try:
                    val = getattr(src, name)
                    if name == "MaterialIndex" and not (0 <= val < n_mats):
                        continue
                    setattr(at, name, val)
                except Exception:
                    pass
            try:
                at.WireDensity = -1                                # no isocurve wires in Rhino: only real edges are drawn
            except Exception:
                pass
            nf.Objects.AddBrep(b, at)
            res["objects"] += 1
            res["faces"] += len(b.Faces)
            if b.IsSolid:
                res["solid"] += 1
            else:
                li = src.LayerIndex
                res["open"].append({"index": int(i), "name": src.Name or "",
                                    "layer": model.Layers[li].Name if 0 <= li < len(model.Layers) else ""})
            if not b.IsValid:
                res["invalid"].append(i)

    for i, s, spare in final:
        try:
            add(i, s, strict=bool(spare))
        except Exception as e:
            if spare:                                              # the joined solid cannot be written: keep its parts
                log.warning("joined solid of object %s not written (%s); writing its %d parts", i, e, len(spare))
                res["unjoined"] = res.get("unjoined", 0) + 1
                for j, m in spare:
                    try:
                        add(j, m)
                    except Exception as e2:
                        log.warning("3dm polysurface failed on object %s: %s", j, e2)
                        res["failed"].append(j)
            else:
                log.warning("3dm polysurface failed on object %s: %s", i, e)
                res["failed"].append(i)
    if not nf.Write(path, 7):
        raise IOError("failed to write the NURBS .3dm")
    return res


def export_step(model, scale: float, parts, planes: dict, roundness: float, out_path: str | None, removed=(), gem_xforms=None,
                xform=None, mesh_only=(), input_path=None, extend_planes=None, bead_specs=None, join=None,
                brep_path=None, blend=None, fillet: float = 0.1, finish: str = "dome",
                gem_frames=None, clean_bores: bool = False, trim_retainers: bool = False,
                soften_edges: bool = False, merge_all: bool = False) -> dict:
    """Write every object as exact geometry.
    planes: {object index -> (origin, normal)} prongs to trim; extend_planes: {index -> (origin, normal)} prongs that
    end below their plane and are grown to it; bead_specs: {index -> beads from find_beads}; join: indices of the
    metal parts to fuse into one body. gem_xforms / xform: 4x4 matrices in mm (stone resizing, final placement).
    mesh_only: indices that were changed in the mesh file in a way the NURBS file does not repeat."""
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.Interface import Interface_Static
    by_index = {p.index: p for p in parts}
    extend_planes, bead_specs = extend_planes or {}, bead_specs or {}
    rep = {"solids": 0, "open": 0, "trimmed": 0, "domed": 0, "flat": 0, "extended": 0, "beads": 0, "rim_edges": 0, "failed": [],
           "skipped": [], "invalid": [], "mesh_only": sorted(int(i) for i in mesh_only), "joined": None}
    specs = {}
    for i, (o, n) in planes.items():
        p = by_index.get(i)
        if p is not None and p.mesh is not None:
            cap, depth = cut_section(p.mesh, o, n)
            specs.setdefault(i, {})["plane"] = (np.asarray(o, float), np.asarray(n, float), cap, depth)
    for i, (o, n) in extend_planes.items():
        p = by_index.get(i)
        if p is None or p.mesh is None:
            continue
        o, n = np.asarray(o, float), np.asarray(n, float) / np.linalg.norm(n)
        top = float(((np.asarray(p.mesh.vertices) - o) @ n).max())        # < 0: how far the tip ends below the plane
        cap, _ = cut_section(p.mesh, o + n * (top - 0.08), n)
        cap = cap + n * (0.08 - top)                                      # lift the footprint onto the plane
        sp = specs.setdefault(i, {})
        sp["extend"] = (o, n, top)
        sp["plane"] = (o, n, cap, -top + 0.08)
    for i, spec in bead_specs.items():
        if spec and (spec["beads"] or spec["rims"]):
            specs.setdefault(i, {})["beads"] = spec
    import tempfile, shutil
    tmp = tempfile.mkdtemp()
    t_ex = time.time()
    log.info("[nurbs] running %d exact prong/bead job(s)", len(specs))
    try:
        cut = _run_work(input_path, scale, specs, roundness, tmp, finish=finish) if input_path else {}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log.info("[nurbs] exact prong/bead jobs done in %.2fs (%d/%d succeeded)", time.time() - t_ex, len(cut), len(specs))
    log.info("[nurbs] converting remaining %d objects to OCCT solids", len(model.Objects))
    to_mm = np.diag([scale, scale, scale, 1.0])
    idefs = {}
    comp = TopoDS_Compound()
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    items = []                                                 # (object index, shape, closed)
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        g = ob.Geometry
        if i in removed or ob.Attributes.IsInstanceDefinitionObject or isinstance(g, rhino3dm.Curve):
            continue
        try:
            if isinstance(g, rhino3dm.InstanceReference):
                shapes = [(transformed(s, to_mm), True) for s in _instance_shapes(model, g, cache=idefs)]
            else:
                if _as_brep(g) is None:
                    rep["skipped"].append(i)                   # a mesh or point object: nothing exact to write
                    continue
                if i in cut:
                    s, notes = cut[i]
                    shapes = [(s, True)]
                    for note in notes:
                        if note in ("domed", "flat"):
                            rep["trimmed"] += 1
                            rep[note] += 1
                        elif note == "extended":
                            rep["extended"] += 1
                        elif note in ("smooth", "kept"):
                            rep["smooth_prongs" if note == "smooth" else "prongs_kept"] = rep.get("smooth_prongs" if note == "smooth" else "prongs_kept", 0) + 1
                        elif note.startswith("why:"):
                            rep.setdefault("smooth_why", []).append(note[4:])
                        elif note.startswith("beads:"):
                            rep["beads"] += int(note[6:])
                        elif note.startswith("rims:"):
                            rep["rim_edges"] += int(note[5:])
                else:
                    s, closed = to_solid(_as_brep(g))
                    s = transformed(s, to_mm)
                    if closed and _solid_count(s) > 1:         # several closed shells: each its own solid
                        shapes, ex = [], TopExp_Explorer(s, TopAbs_SOLID)
                        while ex.More():
                            shapes.append((ex.Current(), True))
                            ex.Next()
                    else:
                        shapes = [(s, closed)]
                    if i in specs:
                        rep["failed"].append(i)                # written with its original surfaces
            if not shapes:
                rep["skipped"].append(i)
                continue
            for s, closed in shapes:
                items.append((i, s, closed))
        except Exception as e:
            rep["skipped"].append(i)
            log.warning("NURBS export skipped object %s: %s", i, e)
    joined = set()
    alts = {}
    if join:
        want = [(i, s) for i, s, closed in items if i in set(join) and closed]
        seeds = None
        if blend and not merge_all:                            # legacy prong-only blend mode
            pr = set(blend)
            boxes = {i: _bbox(s) for i, s in want}
            for b in boxes.values():
                b.SetGap(0.02)
            near = {i for i, _ in want if i not in pr and any(not boxes[i].IsOut(boxes[j]) for j in pr if j in boxes)}
            want = [(i, s) for i, s in want if i in pr or i in near]
            seeds = [s for i, s in want if i in pr]
        if len(want) > 1:
            t_b = time.time()
            log.info("[nurbs] merging %d closed metal solids (blend=%s merge_all=%s fillet=%.3f)", len(want), bool(blend), bool(merge_all), fillet)
            try:
                st = {}
                if blend or merge_all:                         # checkpointed child process; merges ALL metal when merge_all=True
                    flags = [False] * len(want) if merge_all else [i in set(blend or ()) for i, _ in want]
                    try:
                        fused, merged, mpos, st = _blend_isolated([s for _, s in want], flags, fillet)
                    except Exception as e:
                        log.warning("[nurbs] blend with fillet failed (%s); fusing without it", e)
                        fused, merged, mpos, st = _blend_isolated([s for _, s in want], flags, 0.0)
                        st["fillet_crashed"] = True
                    members = [[want[k][1] for k in ms] for ms in mpos]
                else:
                    fused, merged, members = _fuse_all([s for _, s in want], seeds=seeds, fillet=0.0, stats=st)
                joined = {i for i, _ in want}
                owner = {id(s): i for i, s in want}
                items = [t for t in items if t[0] not in joined] + [(owner[id(ms[0])], f, True) for f, ms in zip(fused, members)]
                alts = {id(f): [(owner[id(m)], m) for m in ms] for f, ms in zip(fused, members) if len(ms) > 1}
                rep["joined"] = {"parts": len(want), "solids": len(fused), "merged": merged, **st}
                log.info("[nurbs] merge done in %.2fs: %s", time.time() - t_b, rep["joined"])
            except Exception as e:
                log.exception("[nurbs] merge FAILED after %.2fs: %s", time.time() - t_b, e)
                rep["joined"] = {"error": str(e)}
    # Surgical post-merge finishing (bores, gem retainers, azur rims & sharp convex edges) on closed metal solids
    polish_opts = {"clean_bores": clean_bores, "trim_retainers": trim_retainers,
                   "soften_edges": soften_edges, "roundness": roundness}
    polished = set()
    if gem_frames and any((clean_bores, trim_retainers, soften_edges)):
        gem_ids = {p.index for p in parts if p.kind == "GEM"}
        # Only polish substantial metal bodies or merged groups (skip tiny standalone prongs already smooth_tip'd)
        metal_targets = [i for i, s, cl in items if cl and i not in gem_ids and (id(s) in alts or _volume(s) >= 2.0)]
        target_set = set(metal_targets)
        log.info("[nurbs] surgical polish on %d closed metal solid(s) (opts=%s)", len(metal_targets), polish_opts)
        p_stats = []
        new_items = []
        for idx_pos, (i, s, closed) in enumerate(items):
            if closed and i in target_set:
                t_p = time.time()
                log.info("[nurbs] polish solid obj=%s (%d/%d) ...", i, len(p_stats) + 1, len(metal_targets))
                ns, ps = _polish_isolated(s, gem_frames, polish_opts)
                log.info("[nurbs] polish solid obj=%s done in %.2fs: %s", i, time.time() - t_p, ps)
                if ps:
                    p_stats.append({"index": i, **ps})
                    polished.add(i)
                if ns is not s:
                    if id(s) in alts:
                        alts[id(ns)] = alts.pop(id(s))
                    s = ns
            new_items.append((i, s, closed))
        items = new_items
        if p_stats:
            rep["polish"] = p_stats
    final = []
    shown = {}                                                 # what the page's Result view draws: the exact result itself
    for i, s, closed in items:
        s0 = s
        if (i in cut and i not in joined) or id(s0) in alts or i in polished:   # a blended/polished group is drawn as-is
            try:
                BRepMesh_IncrementalMesh(s0, 0.004, False, 0.15, True)
                m = tessellate._extract(s0)
                if m is not None and len(m.faces):
                    shown[i] = m
                    for j, _ in alts.get(id(s0), []):
                        if j != i:
                            shown[j] = trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), int), process=False)
            except Exception as e:
                log.warning("preview mesh of object %s failed: %s", i, e)
        if gem_xforms and i in gem_xforms:
            s = transformed(s, gem_xforms[i])
        if xform is not None:
            s = transformed(s, xform)
        spare = [(j, transformed(m, gem_xforms[j]) if gem_xforms and j in gem_xforms else m) for j, m in alts.get(id(s0), [])]
        if xform is not None:
            spare = [(j, transformed(m, xform)) for j, m in spare]
        final.append((i, s, spare))
        bb.Add(comp, s)
        rep["solids" if closed else "open"] += 1
        if closed and not BRepCheck_Analyzer(s).IsValid():
            rep["invalid"].append(i)
    rep["_preview"] = shown
    rep["separate"] = not bool(join)                           # True: every part is its own object, nothing fused
    log.info("[nurbs] %s", "parts kept as separate solids" if rep["separate"] else "metal parts fused on request")
    if brep_path:
        t_w = time.time()
        log.info("[nurbs] writing polysurface .3dm (%d objects) -> %s", len(final), brep_path)
        rep["brep3dm"] = _write_3dm(model, final, brep_path)
        log.info("[nurbs] wrote .3dm in %.2fs: %s", time.time() - t_w, rep["brep3dm"])
    if out_path:
        t_s = time.time()
        log.info("[nurbs] writing STEP -> %s", out_path)
        Interface_Static.SetCVal_s("write.step.unit", "MM")
        Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
        w = STEPControl_Writer()
        w.Transfer(comp, STEPControl_AsIs)
        if int(w.Write(out_path)) != 1:                        # IFSelect_RetDone
            raise IOError("failed to write STEP")
        log.info("[nurbs] wrote STEP in %.2fs", time.time() - t_s)
    return rep

