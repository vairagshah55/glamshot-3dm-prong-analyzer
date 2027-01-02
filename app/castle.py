"""Small prongs cut from the band itself (castle / scalloped walls beside small stones): give each one its own dome.

They used to be sliced with one flat ring-shaped cutter per stone, which left every tip dead flat. Here each prong's
own outline is taken from the metal just above the girdle, and the top is rebuilt from that outline shrinking inwards
along a quarter ellipse: highest over the middle of the prong, sloping down to its sides."""
from __future__ import annotations
import numpy as np
import manifold3d as m3d
from . import trimmer

SMALL_STONE_R = 1.1      # mm: up to this stone radius, prongs cut from the band follow castle_height()
CROWN_SHARE = 1.10       # finished height of these prongs as a share of the crown (girdle to table)
MAX_RAISE_MM = 0.18      # never build a tip more than this above the metal in the file
STEP_MM = 0.014          # size of one dome layer along the curve; the smoothing that follows removes the steps
MAX_HALF_WIDTH_MM = 0.30 # wider metal keeps a level middle and only rounds over its rim
WALL_OUTSIDE = 0.05      # share of a piece lying beyond the stones' own area from which it is the band, not a prong
WALL_SPAN_DEG = 100.0    # a piece that wraps this far round its stone is a wall behind it (prongs: 50 to 60 degrees)
_ROUND = m3d.JoinType.Round


def castle_height(crown_h: float) -> float:
    """Finished tip height above the girdle: a little above the table, 0.32 to 0.36 mm on 1.65-1.85 mm stones. The
    hand-finished reference ring has 0.85 x crown (0.26 mm); the customer asked for higher ones (2026-12-30)."""
    return max(0.14, CROWN_SHARE * float(crown_h))


def _half_width(cs) -> float:
    lo, hi = 0.0, MAX_HALF_WIDTH_MM
    if not cs.offset(-hi, _ROUND).is_empty():
        return hi
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if cs.offset(-mid, _ROUND).is_empty():
            hi = mid
        else:
            lo = mid
    return lo


def _span_deg(cs) -> float:
    """How far round the stone (its centre is the origin) an outline reaches, in degrees."""
    pts = [np.asarray(p, float) for p in cs.to_polygons()]
    if not pts:
        return 0.0
    a = np.sort(np.degrees(np.arctan2(*np.vstack(pts).T[::-1])))
    return 360.0 - float(np.diff(np.r_[a, a[0] + 360.0]).max())


def _is_wall(comp, around) -> bool:
    """True for metal that runs on into the band (the wall behind the last stone of a row). Both tests are needed: the
    stones' own area grows with the stone, so on an enlarged stone such a wall lies almost wholly inside it (0.22 of
    it outside at the size in the file, 0.19 on a stone 6 % larger; a prong has none), while its reach round the stone
    stays the same."""
    return (comp - around).area() > WALL_OUTSIDE * comp.area() or _span_deg(comp) > WALL_SPAN_DEG


def _own_side(zone, frames, to_local):
    """Two outlines in this stone's plane: the area nearer to it than to any neighbour (a prong is worked on once),
    and the area around it and its neighbours together (metal that runs on beyond that is the band, not a prong)."""
    r = float(zone["radius"])
    out = around = m3d.CrossSection.circle(1.6 * r, 64)
    for j, f in enumerate(frames):
        if j == zone["gem_idx"]:
            continue
        d = (to_local[:, :3] @ (np.asarray(f.center, float) - zone["center"]))[:2]
        dist = float(np.linalg.norm(d))
        if not 1e-6 < dist < 1.6 * r + 2.0 * f.radius:
            continue
        around = around + m3d.CrossSection.circle(1.6 * float(f.radius), 64).translate(d.tolist())
        a = np.degrees(np.arctan2(d[1], d[0]))
        edge = dist * r / (r + f.radius)                              # the line between the stones, split by their sizes
        out = out ^ m3d.CrossSection.square([20.0, 40.0]).translate([edge - 20.0, -20.0]).rotate(a)
    return out, around


def _top_height(zone, sigma_mm: float, half_width: float, rise: float) -> float:
    """Smoothing lowers a dome by about sigma^2 / radius of curvature: build it that much taller."""
    return zone["apex"] + min(0.05, 2.0 * rise * (sigma_mm / max(half_width, 1e-3)) ** 2 * 0.5)


def dome_tools(static: m3d.Manifold, zones: list[dict], frames: list, sigma_mm: float = 0.078):
    """(cut, add, prongs): solids to take off and to put on so that every castle prong in `zones` ends in a dome.
    cut / add are None when there is nothing to do. Metal that runs on into the band (the wall behind the last stone of
    a row) is not domed: that would leave a lump. It is only lowered when it stands above the wanted height.
    static: the metal the prongs belong to (separate prong parts are finished elsewhere and must not be in it)."""
    cuts, adds, prongs = [], [], 0
    for z in zones:
        n = np.asarray(z["normal"], float)
        R = trimmer._rotation_z_to(n)
        base = np.asarray(z["center"], float) + n * float(z["girdle_h"])      # local z = height above the girdle
        inv = np.hstack([R.T, (-R.T @ base)[:, None]])
        fwd = np.hstack([R, base[:, None]])
        local = static.transform(inv)
        side, around = _own_side(z, frames, inv)
        above = local.slice(float(z["cur_top"]) + 0.06)
        tall = above.offset(0.03, _ROUND)                                     # stems that carry on upwards are never cut
        h_probe = 0.4 * min(z["apex"], z["cur_top"])
        for comp in local.slice(h_probe).decompose():
            own = comp ^ side
            area = own.area()
            if area < 0.01 or (own ^ above).area() > 0.3 * area:              # a sliver, or a wall that carries on upwards
                continue
            if _is_wall(comp, around):
                if z["cur_top"] > z["apex"] + 0.02:
                    rim = own - m3d.CrossSection.circle(0.76 * float(z["radius"]), 64) - tall
                    if not rim.is_empty():
                        cuts.append((rim.offset(0.02, _ROUND) - tall).extrude(float(z["cur_top"]) + 0.1 - z["apex"])
                                    .translate([0, 0, z["apex"]]).transform(fwd))
                continue
            w = _half_width(comp)
            if w < 0.03:
                continue
            rise = min(0.95 * w, 0.65 * z["apex"])                                # nearly a quarter circle
            top = _top_height(z, sigma_mm, w, rise)
            # the dome stands on a straight piece of the prong's own outline: stretching the dome itself makes a slanted fin
            h1 = top - rise
            h0 = min(h1, float(z["cur_top"]) - 0.03)                              # start on metal that is really there
            # the flat top of such a prong follows the band and falls away from the stone: go down to where it is still whole
            while h0 > h_probe and (local.slice(h0) ^ own).area() < 0.95 * area:
                h0 = max(h0 - 0.01, h_probe)
            foot = local.slice(h0).simplify(0.002) ^ comp.offset(0.02, _ROUND)   # outline where the dome starts
            if foot.is_empty():
                continue
            foot = foot.offset(0.004, _ROUND)
            k = max(6, int(np.ceil(0.5 * np.pi * max(w, rise) / STEP_MM)))
            if h1 > h0 + 1e-3:
                adds.append((foot ^ side).extrude(h1 - h0 + 0.02).translate([0, 0, h0 - 0.02]).transform(fwd))
            built = False
            for i in range(k):
                a0, a1 = 0.5 * np.pi * i / k, 0.5 * np.pi * (i + 1) / k        # equal steps along the ellipse: no wide terraces on top
                ring = foot.offset(-w * (1.0 - np.cos(0.5 * (a0 + a1))), _ROUND) ^ side
                if ring.is_empty():
                    break
                adds.append(ring.extrude(rise * np.sin(a1) + 0.02).translate([0, 0, h1 - 0.02]).transform(fwd))
                built = True
            if built:
                prongs += 1
                gone = ((comp.offset(0.02, _ROUND) ^ side) - tall).extrude(float(z["cur_top"]) + 0.1 - h0)
                cuts.append(gone.translate([0, 0, h0]).transform(fwd))
    join = lambda s: m3d.Manifold.batch_boolean(s, m3d.OpType.Add) if s else None
    return join(cuts), join(adds), prongs
