"""Compact mesh payload for the browser 3D preview."""
import base64
import numpy as np
from . import parser, shading, geometry_engine as ge


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def from_parts(parts, replacements=None, only_changed: bool = False) -> dict:
    """replacements: {part index -> processed trimesh} overrides the original mesh (result preview).
    only_changed: send just the replaced objects (the page already holds the originals, keyed by "i")."""
    replacements = replacements or {}
    out, skipped, seen = [], 0, set()
    for p in parts:
        if p.kind == "HIDDEN":
            continue
        if p.mesh is not None:
            # Files often hold the same part twice (e.g. a Metal 01 and a Metal 02 copy). Drawn together they fight over
            # the same pixels and flicker, so the viewer shows each physical part once. The .3dm output is unaffected.
            sig = tuple(int(round(x / 0.1)) for x in p.mesh.bounds.ravel())
            if sig in seen:
                continue
            seen.add(sig)
        if only_changed and p.index not in replacements:
            continue
        m = replacements.get(p.index, p.mesh)
        if m is None:
            skipped += 1
            continue
        drawn = shading.per_point(m) if p.kind != "GEM" else None        # facets of a stone are flat anyway
        v, n, f = drawn if drawn is not None else (m.vertices, None, m.faces)
        out.append({"i": p.index, "name": p.name, "layer": p.layer, "kind": p.kind, "color": p.color,
                    "v": _b64(v.astype(np.float32)), "f": _b64(f.astype(np.uint32)), "nv": len(v), "nf": len(f),
                    **({} if n is None else {"n": _b64(n)})})
    vis = [p for p in parts if p.kind != "HIDDEN"]
    return {"objects": out, "skipped": skipped,
            "counts": {k: sum(1 for p in vis if p.kind == k) for k in ("GEM", "PRONG", "STATIC")}}


def _suggest(model, parts, ana) -> dict:
    """What to tick and type for this file, with the reason for each (the page applies it when the file is opened)."""
    from . import extend as ext
    curves = sum(1 for o in model.Objects if "Curve" in type(o.Geometry).__name__)
    metal = [p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)]
    prongs = [p for p in parts if p.kind == "PRONG" and p.mesh is not None]
    gems = [p for p in parts if p.kind == "GEM" and p.mesh is not None]
    why, boxes = {}, {}
    boxes["drop_curves"] = curves > 0
    why["drop_curves"] = f"{curves} loose curve(s) in the file show up as thin lines through the ring" if curves else "no loose curves"
    try:
        loose = ext.loose_parts(metal) if len(metal) < 400 else []
    except Exception:
        loose = []
    boxes["drop_loose"] = bool(loose)
    why["drop_loose"] = f"{len(loose)} metal piece(s) not attached to the ring" if loose else "no loose metal pieces"
    radii = {}
    for p in gems:
        try:
            radii.setdefault(p.layer or "", []).append(float(ge.analyze_gem(p.mesh).radius))
        except Exception:
            pass
    med = {k: float(np.median(v)) for k, v in radii.items()}
    micro = [k for k, r in med.items() if r < 0.8]
    boxes["round_beads"] = bool(micro)
    why["round_beads"] = ("micro stones (under 1.6 mm) in: " + ", ".join(micro)) if micro else "no micro stones"
    short = [i for i in (ana or {}).get("items", []) if i.get("h_table", 0) < (ana or {}).get("rec_height", 0) - 0.02]
    boxes["extend"] = bool(short) or bool(micro)
    why["extend"] = f"{len(short)} prong(s) end below the recommended height" if short else ("micro beads may be short" if micro else "all prongs reach the height")
    boxes["blend"] = len(metal) > 1
    why["blend"] = "merges all metal and smooths seams, bores, retainers, and rims" if len(metal) > 1 else "single metal body"
    boxes["cut_seats"] = bool(gems) and len(metal) > 1
    why["cut_seats"] = "cuts a seat in the metal for every stone" if gems else "no stones found"
    boxes["join_metal"] = len(metal) > 1
    why["join_metal"] = f"{len(metal)} metal parts"
    boxes["keep_prongs"] = bool(prongs) and len(metal) > 1
    why["keep_prongs"] = "keeps prongs as separate objects" if prongs else "no prongs found"
    boxes["lay_flat"] = True
    why["lay_flat"] = "rests the ring on Z = 0"
    stones = {}
    rec_lh = (ana or {}).get("rec_layer_heights") or {}
    order = sorted(med, key=lambda k: -med[k])
    for rank, k in enumerate(order):                 # default to 100% (no silent stone resizing on arbitrary rings)
        info = {"scale": 100, "anchor": "culet" if rank == 0 else "table",
                "diameter_mm": round(2 * med[k], 2), "count": len(radii[k])}
        if k in rec_lh:
            info["height_mm"] = rec_lh[k]
        stones[k] = info
    return {"boxes": boxes, "why": why, "stones": stones, "curves": curves}


def preview(path: str) -> dict:
    from . import analysis
    model, parts, _ = parser.load(path)
    out = from_parts(parts)
    out["analysis"] = analysis.analyze(parts)
    stones = []                                   # each stone's centre and table normal, for the Top / Side view buttons
    for p in parts:
        if p.kind == "GEM" and p.mesh is not None:
            try:
                f = ge.analyze_gem(p.mesh)
                stones.append({"c": [float(x) for x in f.center], "n": [float(x) for x in f.normal], "r": float(f.radius)})
            except Exception:
                pass
    out["stones"] = stones
    try:
        out["suggest"] = _suggest(model, parts, out["analysis"])
    except Exception:
        out["suggest"] = None
    return out
