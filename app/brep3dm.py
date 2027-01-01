"""OpenCascade solids -> real openNURBS polysurfaces (NURBS surfaces with trimmed faces), as rhino3dm.Brep objects.

rhino3dm cannot build a trimmed polysurface, but it can Decode one from the openNURBS binary archive. This module
writes that archive straight from an OpenCascade shape: the NURBS surface of every face, the 3-D curve of every edge,
and for every face boundary the 2-D trimming curves, with the vertex / edge / trim / loop / face topology between
them. The layout follows what rhino3dm's own Brep.Encode() produces (checked byte for byte on its primitives)."""
from __future__ import annotations
import base64
import struct
import zlib
import numpy as np
import rhino3dm

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.Geom import Geom_TrimmedCurve
from OCP.Geom2d import Geom2d_TrimmedCurve
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomConvert import GeomConvert
from OCP.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Vertex

_UUID_BREP = bytes.fromhex("c5dbb56060e6d311bfe40010830122f0")
_UUID_CURVE = bytes.fromhex("dd d4 d7 4e 47 e9 d3 11 bf e5 00 10 83 01 22 f0".replace(" ", ""))
_UUID_SURFACE = bytes.fromhex("de d4 d7 4e 47 e9 d3 11 bf e5 00 10 83 01 22 f0".replace(" ", ""))
_EMPTY_BBOX = struct.pack("<6d", 1.0, 0, 0, -1.0, 0, 0)          # openNURBS' "not computed" bounding box
_TC_ANON, _TC_CLASS, _TC_UUID, _TC_DATA, _TC_END = 0x40008000, 0x00027FFA, 0x0002FFFB, 0x0002FFFC, 0x80027FFF
_ENVELOPE = {"version": 10000, "archive3dm": 60, "opennurbs": -1869833980}


def _crc(b: bytes) -> bytes:
    return struct.pack("<I", zlib.crc32(b) & 0xFFFFFFFF)


def _chunk(tc: int, body: bytes, direct: bytes | None = None) -> bytes:
    """A chunk with a CRC. The CRC covers only the bytes written at this level (`direct`), not nested chunks."""
    direct = body if direct is None else direct
    return struct.pack("<Iq", tc, len(body) + 4) + body + _crc(direct)


def _object(uuid: bytes, data: bytes) -> bytes:
    inner = _chunk(_TC_UUID, uuid) + _chunk(_TC_DATA, data) + struct.pack("<Iq", _TC_END, 0)
    return struct.pack("<Iq", _TC_CLASS, len(inner)) + inner


def _array(tc_version: int, count: int, items: list[bytes], direct: bytes = b"") -> bytes:
    """An anonymous chunk: version byte, count, then the item bytes. `direct` = bytes at this level (for the CRC)."""
    head = bytes([tc_version]) + struct.pack("<i", count)
    return _chunk(_TC_ANON, head + b"".join(items), head + direct)


# ------------------------------------------------------------------ geometry records
def _curve_record(dim: int, rational: bool, order: int, cvs: np.ndarray, knots: np.ndarray) -> bytes:
    """cvs: (n, dim) points or (n, dim + 1) homogeneous when rational. knots: full clamped vector (order + n values)."""
    n = len(cvs)
    k = np.asarray(knots, float)[1:-1]                         # openNURBS drops the two outer knots
    d = bytes([0x11]) + struct.pack("<6i", dim, int(rational), order, n, 0, 0) + _EMPTY_BBOX
    d += struct.pack("<i", len(k)) + k.astype("<f8").tobytes() + struct.pack("<i", n)
    d += np.asarray(cvs, "<f8").tobytes() + b"\x00"
    return _object(_UUID_CURVE, d)


def _surface_record(rational: bool, orders, counts, cvs: np.ndarray, ku: np.ndarray, kv: np.ndarray) -> bytes:
    """cvs: (nu * nv, 3 or 4) in u-major order."""
    d = bytes([0x10]) + struct.pack("<8i", 3, int(rational), orders[0], orders[1], counts[0], counts[1], 0, 0) + _EMPTY_BBOX
    for k in (ku, kv):
        k = np.asarray(k, float)[1:-1]
        d += struct.pack("<i", len(k)) + k.astype("<f8").tobytes()
    d += struct.pack("<i", len(cvs)) + np.asarray(cvs, "<f8").tobytes()
    return _object(_UUID_SURFACE, d)


def _full_knots(knots, mults) -> np.ndarray:
    return np.repeat([knots.Value(i) for i in range(knots.Lower(), knots.Upper() + 1)],
                     [mults.Value(i) for i in range(mults.Lower(), mults.Upper() + 1)])


def _poles1(bs, dim, plain=False):
    """(control points, rational?). plain=True writes a rational curve without its weights (exact for a straight
    iso trim, where the weights only change the speed, and it keeps the iso coordinate bit-exact)."""
    n = bs.NbPoles()
    pts = []
    rat = bs.IsRational() and not plain
    for i in range(1, n + 1):
        p = bs.Pole(i)
        w = bs.Weight(i) if rat else 1.0
        xyz = [p.X(), p.Y(), p.Z()][:dim] if dim == 3 else [p.X(), p.Y()]
        pts.append([c * w for c in xyz] + [w] if rat else xyz)
    return np.array(pts, float), rat


def _as_bspline_curve(curve, first, last, planar=False):
    """Clamped, non-periodic B-spline copy of `curve` that spans exactly [first, last]."""
    if not curve.IsPeriodic():
        cf, cl = curve.FirstParameter(), curve.LastParameter()
        if first >= cf - 1e-9 and last <= cl + 1e-9:            # normal: the edge uses a part of the curve
            first, last = max(first, cf), min(last, cl)
        else:                                                   # the conversion re-parametrised it: take it whole
            first, last = cf, cl
    tc = Geom2d_TrimmedCurve(curve, first, last) if planar else Geom_TrimmedCurve(curve, first, last)
    bs = (Geom2dConvert.CurveToBSplineCurve_s if planar else GeomConvert.CurveToBSplineCurve_s)(tc)
    if bs.IsPeriodic():
        bs.SetNotPeriodic()
    return bs


def _curve3(curve, first, last):
    bs = _as_bspline_curve(curve, first, last)
    cv, rat = _poles1(bs, 3)
    return _curve_record(3, rat, bs.Degree() + 1, cv, _full_knots(bs.Knots(), bs.Multiplicities())), bs


def _curve2(curve, first, last, reverse=False, shift=(0.0, 0.0)):
    from OCP.gp import gp_Vec2d
    bs = _as_bspline_curve(curve, first, last, planar=True)
    if reverse:
        bs.Reverse()                                            # same parameter range, opposite direction
    if shift[0] or shift[1]:
        bs.Translate(gp_Vec2d(*shift))
    cv, rat = _poles1(bs, 2)
    return _curve_record(2, rat, bs.Degree() + 1, cv, _full_knots(bs.Knots(), bs.Multiplicities())), bs


def _surface(face):
    """NURBS copy of a face's surface. B-spline surfaces are used as they are; planes and other analytic surfaces
    are trimmed to the face's parameter box first, which keeps (u, v) identical so the face's trims stay valid."""
    from OCP.Geom import Geom_RectangularTrimmedSurface
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    s = BRep_Tool.Surface_s(face)
    if hasattr(s, "NbUPoles"):
        bs = s.Copy() if hasattr(s, "Copy") else s
    else:
        a = BRepAdaptor_Surface(face, True)
        pad = 1e-3
        u0, u1, v0, v1 = a.FirstUParameter(), a.LastUParameter(), a.FirstVParameter(), a.LastVParameter()
        nu0, nu1, nv0, nv1 = s.Bounds()                              # natural limits (infinite for a plane)
        if not s.IsUPeriodic():
            u0, u1 = max(u0 - pad, nu0), min(u1 + pad, nu1)
        if not s.IsVPeriodic():
            v0, v1 = max(v0 - pad, nv0), min(v1 + pad, nv1)
        ts = Geom_RectangularTrimmedSurface(s, u0, u1, v0, v1)
        bs = None
        if not hasattr(s, "Pln"):
            # A sphere / cylinder / cone / torus converted exactly becomes a rational surface whose (u, v) no longer
            # equal the analytic ones between knots, so the face's trims would land beside their 3-D edges. A tight
            # polynomial approximation keeps the parametrisation (well under a micron off the true surface).
            try:
                from OCP.GeomConvert import GeomConvert_ApproxSurface
                from OCP.GeomAbs import GeomAbs_C2
                for tol_a, max_seg in ((1e-7, 60), (1e-6, 100)):
                    ap = GeomConvert_ApproxSurface(ts, tol_a, GeomAbs_C2, GeomAbs_C2, 9, 9, max_seg, 1)
                    if ap.HasResult() and ap.MaxError() < max(2e-6, tol_a * 10):
                        bs = ap.Surface()
                        _collapse_poles(bs)
                        break
            except Exception:
                bs = None
        if bs is None:
            bs = GeomConvert.SurfaceToBSplineSurface_s(ts)
    if bs.IsUPeriodic():
        bs.SetUNotPeriodic()
    if bs.IsVPeriodic():
        bs.SetVNotPeriodic()
    return _surf_record(bs), bs


def _collapse_poles(bs, tol=1e-5):
    """A side of the surface that shrinks to a point (the pole of a sphere, the tip of a cone) gets one exact point."""
    from OCP.gp import gp_Pnt
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    for fixed, idx in (("v", 1), ("v", nv), ("u", 1), ("u", nu)):
        pts = [bs.Pole(i, idx) if fixed == "v" else bs.Pole(idx, i) for i in range(1, (nu if fixed == "v" else nv) + 1)]
        P = np.array([[q.X(), q.Y(), q.Z()] for q in pts])
        if np.ptp(P, axis=0).max() <= tol and np.ptp(P, axis=0).max() > 0:
            m = gp_Pnt(*[float(x) for x in P.mean(0)])
            for i in range(1, len(pts) + 1):
                bs.SetPole(*((i, idx) if fixed == "v" else (idx, i)), m)


def _surf_record(bs):
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    rat = bs.IsURational() or bs.IsVRational()
    cv = []
    for i in range(1, nu + 1):
        for j in range(1, nv + 1):
            p = bs.Pole(i, j)
            w = bs.Weight(i, j) if rat else 1.0
            cv.append([p.X() * w, p.Y() * w, p.Z() * w, w] if rat else [p.X(), p.Y(), p.Z()])
    ku = _full_knots(bs.UKnots(), bs.UMultiplicities())
    kv = _full_knots(bs.VKnots(), bs.VMultiplicities())
    return _surface_record(rat, (bs.UDegree() + 1, bs.VDegree() + 1), (nu, nv), np.array(cv, float), ku, kv)


def _clamp(bs2, bounds, limit=2e-2):
    """Pull control points that stick out of the surface's parameter box back onto it (a few microns on this kind of
    boolean result), since openNURBS requires every trim inside the surface domain."""
    from OCP.gp import gp_Pnt2d
    u0, u1, v0, v1 = bounds
    for i in range(1, bs2.NbPoles() + 1):
        p = bs2.Pole(i)
        x, y = min(max(p.X(), u0), u1), min(max(p.Y(), v0), v1)
        if (x != p.X() or y != p.Y()) and abs(x - p.X()) < limit and abs(y - p.Y()) < limit:
            bs2.SetPole(i, gp_Pnt2d(x, y))


def _cover(bs, pts, du, dv):
    """Extend a B-spline surface just enough that every trim sample lies inside its parameter domain.
    Returns True when the surface changed."""
    from OCP.GeomLib import GeomLib
    changed = False
    for _ in range(2):
        step_changed = False
        u0, u1, v0, v1 = bs.Bounds()
        x, y = pts[:, 0] + du, pts[:, 1] + dv
        for need, in_u, after in ((u0 - x.min(), True, False), (x.max() - u1, True, True),
                                  (v0 - y.min(), False, False), (y.max() - v1, False, True)):
            if need > 1e-7:
                try:
                    GeomLib.ExtendSurfByLength_s(bs, need * 1.5 + 1e-6, 1, in_u, after)
                    changed = step_changed = True
                except Exception:
                    pass
        if not step_changed:
            break
    return changed


def _nearest_bnd_iso(bs2, bnd):
    """Pick the closest surface boundary iso flag (3=W, 4=S, 5=E, 6=N) for a seam trim."""
    pts = np.array([[bs2.Value(t).X(), bs2.Value(t).Y()]
                    for t in np.linspace(bs2.FirstParameter(), bs2.LastParameter(), 11)])
    u0, u1, v0, v1 = bnd
    dists = {
        3: float(np.abs(pts[:, 0] - u0).max()),
        5: float(np.abs(pts[:, 0] - u1).max()),
        4: float(np.abs(pts[:, 1] - v0).max()),
        6: float(np.abs(pts[:, 1] - v1).max()),
    }
    iso = min(dists, key=dists.get)
    axis = "u" if iso in (3, 5) else "v"
    val = {3: u0, 5: u1, 4: v0, 6: v1}[iso]
    return iso, axis, val, dists[iso]


class _Registry:
    """Index of unique OpenCascade sub-shapes (compared with IsSame)."""
    def __init__(self):
        self.buckets, self.items = {}, []

    def get(self, shape, create=True):
        h = hash(shape)
        for s, i in self.buckets.get(h, ()):
            if s.IsSame(shape):
                return i, False
        if not create:
            return None, False
        i = len(self.items)
        self.items.append(shape)
        self.buckets.setdefault(h, []).append((shape, i))
        return i, True


def _iso_axis(bs2, tol=1e-5):
    """('u', c) / ('v', c) when the trim runs along a line of constant u / v, else None."""
    pts = np.array([[bs2.Value(t).X(), bs2.Value(t).Y()]
                    for t in np.linspace(bs2.FirstParameter(), bs2.LastParameter(), 11)])
    if max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) <= 1e-5:
        return None
    if np.ptp(pts[:, 0]) <= tol:
        return "u", float(pts[:, 0].mean())
    if np.ptp(pts[:, 1]) <= tol:
        return "v", float(pts[:, 1].mean())
    return None


def _flatten(bs2, axis, value):
    """Make every pole of an (almost) iso trim lie exactly on its iso line."""
    from OCP.gp import gp_Pnt2d
    for i in range(1, bs2.NbPoles() + 1):
        p = bs2.Pole(i)
        bs2.SetPole(i, gp_Pnt2d(value, p.Y()) if axis == "u" else gp_Pnt2d(p.X(), value))


def _iso(bs2, ubounds, vbounds) -> int:
    """openNURBS iso flag of a trim: 0 not iso, 1 / 2 interior u / v line, 3 W, 4 S, 5 E, 6 N."""
    t0, t1 = bs2.FirstParameter(), bs2.LastParameter()
    pts = np.array([[bs2.Value(t).X(), bs2.Value(t).Y()] for t in np.linspace(t0, t1, 11)])
    tol = 1e-9
    if max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) <= 1e-5:             # a point-sized trim has no direction
        return 0
    if np.ptp(pts[:, 0]) <= tol:                                    # u constant
        u = pts[0, 0]
        return 3 if abs(u - ubounds[0]) <= tol else 5 if abs(u - ubounds[1]) <= tol else 1
    if np.ptp(pts[:, 1]) <= tol:                                    # v constant
        v = pts[0, 1]
        return 4 if abs(v - vbounds[0]) <= tol else 6 if abs(v - vbounds[1]) <= tol else 2
    return 0


def _face_shift(face, bs, trims_2d):
    """Whole-period shift in u / v that moves every trim of a periodic face into the surface's base domain."""
    u0, u1, v0, v1 = bs.Bounds()
    shift = [0.0, 0.0]
    pts = np.concatenate([np.array(t) for t in trims_2d]) if trims_2d else np.zeros((0, 2))
    if not len(pts):
        return shift
    for k, (lo, hi) in enumerate(((u0, u1), (v0, v1))):
        period = hi - lo
        c = pts[:, k]
        mid = 0.5 * (c.min() + c.max())
        shift[k] = -np.floor((mid - lo) / period) * period if (c.min() < lo - 1e-7 or c.max() > hi + 1e-7) else 0.0
    return shift


def brep_from_faces(faces, tol_scale=1.0):
    """Build one rhino3dm.Brep from OpenCascade faces that share edges (a closed shell, or a lone face)."""
    V, E, F = _Registry(), _Registry(), []
    verts = []            # [point, [edge indices], tolerance]
    edges = []            # dict(c3i, vi, ti, f, l)
    edge_cbs = {}         # edge index -> 3D B-spline curve object (for trim-vs-edge check)
    c3, c2, surfs, trims, loops, faces_out = [], [], [], [], [], []
    for face in faces:
        fF = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
        srec, sbs = _surface(fF)
        si = len(surfs)
        surfs.append(srec)
        loop_ids = []
        raw_loops = []
        outer = BRepTools.OuterWire_s(fF)
        wires = []
        ex = TopExp_Explorer(fF, TopAbs_WIRE)
        while ex.More():
            wires.append(TopoDS.Wire(ex.Current()))
            ex.Next()
        wires.sort(key=lambda w: 0 if w.IsSame(outer) else 1)       # openNURBS wants the outer loop first
        # gather trims of the whole face first (their 2-D curves decide the periodic shift)
        gathered = []
        for w in wires:
            seq = []
            we = BRepTools_WireExplorer(w, fF)
            while we.More():
                e = we.Current()
                seq.append(e)
                we.Next()
            if seq:
                gathered.append((w, seq))
        samples = []
        for w, seq in gathered:
            for e in seq:
                if BRep_Tool.CurveOnSurface_s(e, fF, 0.0, 0.0) is None:
                    continue
                a = BRepAdaptor_Curve2d(e, fF)
                samples.append([[a.Value(t).X(), a.Value(t).Y()] for t in np.linspace(a.FirstParameter(), a.LastParameter(), 9)])
        du, dv = _face_shift(fF, sbs, samples)
        if samples:
            all_uv = np.concatenate([np.array(s, float) for s in samples])
            u0, u1, v0, v1 = sbs.Bounds()
            x, y = all_uv[:, 0] + du, all_uv[:, 1] + dv
            # If trims lie noticeably outside the surface box (beyond clamping noise), extend the surface cleanly.
            if x.min() < u0 - 1e-3 or x.max() > u1 + 1e-3 or y.min() < v0 - 1e-3 or y.max() > v1 + 1e-3:
                if _cover(sbs, all_uv, du, dv):
                    surfs[si] = _surf_record(sbs)
        for w, seq in gathered:
            tis = []
            for e in seq:
                rev = e.Orientation() == TopAbs_REVERSED
                deg = BRep_Tool.Degenerated_s(e)
                vf, vl = TopoDS_Vertex(), TopoDS_Vertex()
                TopExp.Vertices_s(e, vf, vl, True)                         # first / last in the trim's own direction
                vis = []
                for vv in (vf, vl):
                    i, new = V.get(vv)
                    if new:
                        p = BRep_Tool.Pnt_s(vv)
                        verts.append([[p.X(), p.Y(), p.Z()], [], BRep_Tool.Tolerance_s(vv)])
                    vis.append(i)
                a2 = BRepAdaptor_Curve2d(e, fF)
                f2, l2 = a2.FirstParameter(), a2.LastParameter()
                pc = BRep_Tool.CurveOnSurface_s(e, fF, 0.0, 0.0)
                prec, pbs = _curve2(pc, f2, l2, reverse=rev, shift=(du, dv))
                _clamp(pbs, sbs.Bounds())
                f2, l2 = pbs.FirstParameter(), pbs.LastParameter()
                q0, q1 = pbs.Value(f2), pbs.Value(l2)
                ci2 = len(c2)
                c2.append(None)                                              # filled in once the loop is snapped shut
                if deg:
                    ei, vtx_e = -1, None
                else:
                    ei, new = E.get(e)
                    if new:
                        cur = BRep_Tool.Curve_s(e, 0.0, 0.0)
                        a3 = BRepAdaptor_Curve(e)
                        crec, cbs = _curve3(cur, a3.FirstParameter(), a3.LastParameter())
                        ecf, ecl = cbs.FirstParameter(), cbs.LastParameter()
                        ef = TopoDS.Edge(e.Oriented(TopAbs_FORWARD))
                        ea, eb = TopoDS_Vertex(), TopoDS_Vertex()
                        TopExp.Vertices_s(ef, ea, eb, True)
                        evi = [V.get(ea)[0], V.get(eb)[0]]
                        for vv, k in ((ea, evi[0]), (eb, evi[1])):
                            if k == len(verts):                              # vertex only seen through the edge
                                p = BRep_Tool.Pnt_s(vv)
                                verts.append([[p.X(), p.Y(), p.Z()], [], BRep_Tool.Tolerance_s(vv)])
                        edges.append({"c3i": len(c3), "vi": evi, "ti": [], "f": ecf, "l": ecl,
                                      "tol": BRep_Tool.Tolerance_s(e)})
                        edge_cbs[len(edges) - 1] = cbs
                        c3.append(crec)
                        for k in evi:
                            verts[k][1].append(len(edges) - 1)
                ti = len(trims)
                trims.append({"c2i": ci2, "ei": ei, "vi": vis, "rev": bool(rev and not deg), "type": 5 if False else 2,
                              "iso": 0, "li": len(loops), "f": f2, "l": l2, "deg": bool(deg), "face": len(F),
                              "p0": (q0.X(), q0.Y()), "p1": (q1.X(), q1.Y()), "tol": (0.0, 0.0),
                              "bs": pbs, "sbs": sbs, "cbs": None if deg else edge_cbs[ei]})
                if ei >= 0:
                    edges[ei]["ti"].append(ti)
                tis.append(ti)
            from OCP.gp import gp_Pnt2d
            n = len(tis)
            sb_ = trims[tis[0]]["sbs"]
            ub, vb = sb_.Bounds()[:2], sb_.Bounds()[2:]
            for ti_ in tis:                                          # straight iso trims become exactly straight
                t = trims[ti_]
                ax = _iso_axis(t["bs"])
                t["axis"] = ax
                if ax is not None:
                    c = ax[1]
                    for edge in (ub if ax[0] == "u" else vb):         # ... and exactly on the surface edge when they touch it
                        if abs(c - edge) <= (2e-2 if t["deg"] else 1e-6):   # a singular trim must lie on the boundary
                            c = edge
                    _flatten(t["bs"], ax[0], c)
                    t["axis"] = (ax[0], c)
                    q0, q1 = t["bs"].Value(t["bs"].FirstParameter()), t["bs"].Value(t["bs"].LastParameter())
                    t["p0"], t["p1"] = (q0.X(), q0.Y()), (q1.X(), q1.Y())
            runs, cur = [], []                                       # collinear neighbours share one constant coordinate
            for ti_ in tis:
                ax = trims[ti_]["axis"]
                if ax is not None and cur and trims[cur[-1]]["axis"][0] == ax[0] \
                        and abs(trims[cur[-1]]["axis"][1] - ax[1]) <= 1e-5:
                    cur.append(ti_)
                else:
                    if cur:
                        runs.append(cur)
                    cur = [ti_] if ax is not None else []
            if cur:
                runs.append(cur)
            for run in runs:
                if len(run) < 2:
                    continue
                kind = trims[run[0]]["axis"][0]
                c = float(np.mean([trims[q]["axis"][1] for q in run]))
                for e_ in (ub if kind == "u" else vb):
                    if abs(c - e_) <= 1e-6:
                        c = e_
                for q in run:
                    _flatten(trims[q]["bs"], kind, c)
                    trims[q]["axis"] = (kind, c)
            for ti_ in tis:
                t = trims[ti_]
                if t["axis"] is not None:
                    q0, q1 = t["bs"].Value(t["bs"].FirstParameter()), t["bs"].Value(t["bs"].LastParameter())
                    t["p0"], t["p1"] = (q0.X(), q0.Y()), (q1.X(), q1.Y())
            for k, ti_ in enumerate(tis):                            # snap each junction of the loop shut (gaps are ~1e-6)
                a, b = trims[ti_], trims[tis[(k + 1) % n]]
                mx, my = 0.5 * (a["p1"][0] + b["p0"][0]), 0.5 * (a["p1"][1] + b["p0"][1])
                for t_ in (a, b):                                    # an iso trim keeps its own constant coordinate
                    if t_["axis"] is not None:
                        if t_["axis"][0] == "u":
                            mx = t_["axis"][1]
                        else:
                            my = t_["axis"][1]
                mid = gp_Pnt2d(mx, my)
                a["bs"].SetPole(a["bs"].NbPoles(), mid)
                b["bs"].SetPole(1, mid)
                a["p1"] = b["p0"] = (mid.X(), mid.Y())
            for ti_ in tis:
                t = trims[ti_]
                bs_ = t["bs"]
                u0, u1, v0, v1 = t["sbs"].Bounds()
                t["iso"] = _iso(bs_, (u0, u1), (v0, v1))
                t["bnd"] = (u0, u1, v0, v1)
                t["seam_guess"] = _nearest_bnd_iso(bs_, (u0, u1, v0, v1))
                # Measure actual 3D-edge vs surface(trim2d) discrepancy so openNURBS sees honest tolerances
                if not t["deg"] and t["cbs"] is not None:
                    try:
                        c3b = t["cbs"]
                        sbs_ = t["sbs"]
                        ef_, el_ = c3b.FirstParameter(), c3b.LastParameter()
                        tf_, tl_ = bs_.FirstParameter(), bs_.LastParameter()
                        if t["rev"]:
                            ts3 = np.linspace(el_, ef_, 7)
                        else:
                            ts3 = np.linspace(ef_, el_, 7)
                        ts2 = np.linspace(tf_, tl_, 7)
                        max_d = 0.0
                        for a3t, a2t in zip(ts3, ts2):
                            p3 = c3b.Value(float(a3t))
                            uv = bs_.Value(float(a2t))
                            ps = sbs_.Value(uv.X(), uv.Y())
                            d = float(p3.Distance(ps))
                            if d > max_d:
                                max_d = d
                        if max_d > 0.0 and max_d <= 0.05:
                            t["tol"] = (max_d, max_d)
                            if t["ei"] >= 0:
                                edges[t["ei"]]["tol"] = max(edges[t["ei"]]["tol"], max_d)
                    except Exception:
                        pass
                cvs, rat = _poles1(bs_, 2, plain=t["axis"] is not None)
                c2[t["c2i"]] = _curve_record(2, rat, bs_.Degree() + 1, cvs, _full_knots(bs_.Knots(), bs_.Multiplicities()))
                t["bs_rec_info"] = (t["axis"] is not None)
                del t["cbs"], t["sbs"]
            loops.append({"ti": tis, "type": 1 if w.IsSame(outer) else 2, "fi": len(F)})
            loop_ids.append(len(loops) - 1)
        F.append(True)
        faces_out.append({"li": loop_ids, "si": si, "rev": face.Orientation() == TopAbs_REVERSED})
    # trim types: singular / seam / mated / boundary
    for t in trims:
        if t["deg"]:
            t["type"] = 4
            if t["iso"] not in (3, 4, 5, 6) and t.get("seam_guess") is not None:
                g_iso, g_ax, g_val, g_dist = t["seam_guess"]
                if g_dist <= 0.05 and t.get("bs") is not None:
                    _flatten(t["bs"], g_ax, g_val)
                    cvs, _ = _poles1(t["bs"], 2, plain=True)
                    c2[t["c2i"]] = _curve_record(2, False, t["bs"].Degree() + 1, cvs,
                                                 _full_knots(t["bs"].Knots(), t["bs"].Multiplicities()))
                t["iso"] = g_iso
            continue
        e = edges[t["ei"]]
        if len(e["ti"]) == 1:
            t["type"] = 1
        elif len(e["ti"]) >= 2 and all(trims[k]["face"] == t["face"] for k in e["ti"]):
            t["type"] = 3
            if t["iso"] not in (3, 4, 5, 6):
                if t.get("axis") is not None:                            # a seam lies on a surface edge
                    kind, c = t["axis"]
                    lo, hi = t["bnd"][:2] if kind == "u" else t["bnd"][2:]
                    t["iso"] = (3 if abs(c - lo) <= abs(c - hi) else 5) if kind == "u" else (4 if abs(c - lo) <= abs(c - hi) else 6)
                elif t.get("seam_guess") is not None:
                    g_iso, g_ax, g_val, g_dist = t["seam_guess"]
                    if g_dist <= 0.05 and t.get("bs") is not None:
                        _flatten(t["bs"], g_ax, g_val)
                        cvs, _ = _poles1(t["bs"], 2, plain=True)
                        c2[t["c2i"]] = _curve_record(2, False, t["bs"].Degree() + 1, cvs,
                                                     _full_knots(t["bs"].Knots(), t["bs"].Multiplicities()))
                        # Keep adjacent trims in the same loop snapped shut after flattening the seam pole
                        from OCP.gp import gp_Pnt2d
                        ltis = loops[t["li"]]["ti"]
                        pos = ltis.index(trims.index(t))
                        prev_t = trims[ltis[(pos - 1) % len(ltis)]]
                        next_t = trims[ltis[(pos + 1) % len(ltis)]]
                        q0 = t["bs"].Value(t["bs"].FirstParameter())
                        q1 = t["bs"].Value(t["bs"].LastParameter())
                        if prev_t.get("bs") is not None:
                            prev_t["bs"].SetPole(prev_t["bs"].NbPoles(), gp_Pnt2d(q0.X(), q0.Y()))
                            pv, prat = _poles1(prev_t["bs"], 2, plain=prev_t.get("axis") is not None)
                            c2[prev_t["c2i"]] = _curve_record(2, prat, prev_t["bs"].Degree() + 1, pv,
                                                              _full_knots(prev_t["bs"].Knots(), prev_t["bs"].Multiplicities()))
                        if next_t.get("bs") is not None:
                            next_t["bs"].SetPole(1, gp_Pnt2d(q1.X(), q1.Y()))
                            nv, nrat = _poles1(next_t["bs"], 2, plain=next_t.get("axis") is not None)
                            c2[next_t["c2i"]] = _curve_record(2, nrat, next_t["bs"].Degree() + 1, nv,
                                                              _full_knots(next_t["bs"].Knots(), next_t["bs"].Multiplicities()))
                    t["iso"] = g_iso
        else:
            t["type"] = 2
    for t in trims:
        t.pop("bs", None)
        t.pop("seam_guess", None)
        t.pop("bs_rec_info", None)
    # vertex tolerances: propagate edge tolerances so openNURBS sees consistent end-point tolerance
    for e in edges:
        et = min(float(e["tol"]), 0.05)
        e["tol"] = et
        for vi in e["vi"]:
            verts[vi][2] = max(verts[vi][2], et)
    return _assemble(verts, edges, c2, c3, surfs, trims, loops, faces_out)


def _i(*v): return struct.pack("<%di" % len(v), *v)


def _assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces):
    sec_c2 = _array(0x10, len(c2), [struct.pack("<i", 1) + o for o in c2], struct.pack("<i", 1) * len(c2))
    sec_c3 = _array(0x10, len(c3), [struct.pack("<i", 1) + o for o in c3], struct.pack("<i", 1) * len(c3))
    sec_s = _array(0x10, len(surfs), [struct.pack("<i", 1) + o for o in surfs], struct.pack("<i", 1) * len(surfs))
    vb = [_i(i) + struct.pack("<3d", *v[0]) + _i(len(v[1]), *v[1]) + struct.pack("<d", float(v[2])) for i, v in enumerate(verts)]
    eb = []
    for i, e in enumerate(edges):
        iv = struct.pack("<2d", e["f"], e["l"])
        eb.append(_i(i, e["c3i"], 0) + iv + _i(*e["vi"]) + _i(len(e["ti"]), *e["ti"]) + struct.pack("<d", float(e["tol"])) + iv)
    tb = []
    for i, t in enumerate(trims):
        iv = struct.pack("<2d", t["f"], t["l"])
        tb.append(_i(i, t["c2i"]) + iv + _i(t["ei"], *t["vi"], int(t["rev"]), t["type"], t["iso"], t["li"])
                  + struct.pack("<2d", *t["tol"]) + iv + b"\x00" * 48)
    lb = [_i(i, len(l["ti"]), *l["ti"], l["type"], l["fi"]) for i, l in enumerate(loops)]
    fb = [_i(i, len(f["li"]), *f["li"], f["si"], int(f["rev"]), 0) for i, f in enumerate(faces)]
    nf = len(faces)
    secs = [sec_c2, sec_c3, sec_s, _array(0x10, len(verts), vb), _array(0x10, len(edges), eb),
            _array(0x10, len(trims), tb), _array(0x10, len(loops), lb), _array(0x11, nf, fb) if False else None]
    face_sec = bytes([0x11]) + struct.pack("<i", nf) + b"".join(fb) + b"\x00" * (16 * nf)
    secs[-1] = _chunk(_TC_ANON, face_sec)
    meshes = _chunk(_TC_ANON, b"\x00" * nf) * 2
    tail = struct.pack("<i", 0)
    direct = bytes([0x33]) + _EMPTY_BBOX + tail
    last = _chunk(_TC_ANON, bytes.fromhex("010000000100000000"))
    body = bytes([0x33]) + b"".join(secs) + _EMPTY_BBOX + meshes + tail + last
    data = struct.pack("<Iq", _TC_DATA, len(body) + 4) + body + _crc(direct)
    inner = _chunk(_TC_UUID, _UUID_BREP) + data + struct.pack("<Iq", _TC_END, 0)
    blob = struct.pack("<Iq", _TC_CLASS, len(inner)) + inner
    return rhino3dm.CommonObject.Decode({**_ENVELOPE, "data": base64.b64encode(blob).decode("ascii")})


def shape_to_breps(shape, tol_scale: float = 1.0) -> list:
    """rhino3dm.Brep for every solid of an OpenCascade shape (faces of loose shells / faces too)."""
    out = []
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        faces = []
        fx = TopExp_Explorer(ex.Current(), TopAbs_FACE)
        while fx.More():
            faces.append(TopoDS.Face(fx.Current()))
            fx.Next()
        out.append(brep_from_faces(faces, tol_scale))
        ex.Next()
    if not out:                                                   # an open shell or loose faces: one polysurface
        faces = []
        fx = TopExp_Explorer(shape, TopAbs_FACE)
        while fx.More():
            faces.append(TopoDS.Face(fx.Current()))
            fx.Next()
        if faces:
            out.append(brep_from_faces(faces, tol_scale))
    return out


def _assemble(verts, edges, c2, c3, surfs, trims, loops, faces):
    """Build the Brep; where openNURBS disagrees about an iso flag, take its answer (its message names the right one)."""
    import re
    brep = _assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces)
    for _ in range(120):
        if brep is None or brep.IsValid:
            break
        log_txt = brep.IsValidWithLog[1]
        m = re.search(r"m_T\[(\d+)\]\.m_iso = (\d+) and it should be (\d+)", log_txt)
        if m:
            trims[int(m.group(1))]["iso"] = int(m.group(3))
            brep = _assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces)
            continue
        m_seam = re.search(r"m_T\[(\d+)\]\.m_type = ON_BrepTrim::seam but m_iso is not N/E/W/S_iso", log_txt)
        if not m_seam:
            m_seam = re.search(r"brep\.m_T\[(\d+)\] trim is not valid\.\s*trim\.m_type = singular but trim\.m_iso != N/S/E/W_iso", log_txt)
        if m_seam:
            ti = int(m_seam.group(1))
            t = trims[ti]
            if t["iso"] in (3, 4, 5, 6):
                break
            t["iso"] = 3
            brep = _assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces)
            continue
        m_dist = re.search(r"Distance from (?:start|end) of ON_Brep\.m_T\[(\d+)\] to 3d edge is ([0-9.eE+-]+)", log_txt)
        if m_dist:
            ti, d = int(m_dist.group(1)), float(m_dist.group(2))
            t = trims[ti]
            if 0 < d <= 0.05 and max(t["tol"]) < d * 1.1:
                nt = d * 1.15
                t["tol"] = (nt, nt)
                if t["ei"] >= 0:
                    edges[t["ei"]]["tol"] = max(edges[t["ei"]]["tol"], nt)
                    for vi in edges[t["ei"]]["vi"]:
                        verts[vi][2] = max(verts[vi][2], nt)
                brep = _assemble_once(verts, edges, c2, c3, surfs, trims, loops, faces)
                continue
        break
    return brep
