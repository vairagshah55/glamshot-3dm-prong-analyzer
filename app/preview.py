"""Compact mesh payload for the browser 3D preview."""
import base64
import numpy as np
from . import parser, shading, geometry_engine as ge


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def _describe(model, g, depth=0) -> dict:
    """What Rhino's object description says about a geometry: its type, and whether it is a closed solid."""
    import rhino3dm
    if isinstance(g, rhino3dm.Brep):
        n, solid = len(g.Faces), bool(g.IsSolid)
        if n == 1:
            t = "closed surface" if solid else "surface"
        else:
            t = ("closed solid polysurface" if solid else "open polysurface") + f" ({n} surfaces)"
        return {"t": t, "type": "brep", "solid": solid, "valid": bool(g.IsValid), "faces": n}
    if isinstance(g, rhino3dm.Extrusion):
        b = g.ToBrep(False)
        solid = bool(b is not None and b.IsSolid)
        return {"t": "closed extrusion" if solid else "open extrusion", "type": "brep", "solid": solid, "valid": True, "faces": 0}
    if isinstance(g, rhino3dm.SubD):
        solid = bool(getattr(g, "IsSolid", False))
        return {"t": "closed SubD" if solid else "open SubD", "type": "subd", "solid": solid, "valid": True, "faces": 0}
    if isinstance(g, rhino3dm.Mesh):
        solid = bool(getattr(g, "IsClosed", False))
        return {"t": ("closed mesh" if solid else "open mesh") + f" ({g.Faces.Count} faces) - not NURBS", "type": "mesh",
                "solid": solid, "valid": True, "faces": int(g.Faces.Count)}
    if isinstance(g, rhino3dm.InstanceReference):
        d = model.InstanceDefinitions.FindId(g.ParentIdefId)
        name, inner = (d.Name if d is not None else ""), []
        if d is not None and depth < 4:
            ids = {str(i) for i in d.GetObjectIds()}
            inner = [_describe(model, o.Geometry, depth + 1) for o in model.Objects if str(o.Attributes.Id) in ids]
        solid = bool(inner) and all(x["solid"] for x in inner)
        what = inner[0]["t"] if len(inner) == 1 else f"{len(inner)} objects"
        return {"t": f"block instance '{name}' ({what})", "type": "block", "solid": solid, "valid": True, "faces": 0}
    return {"t": type(g).__name__.lower(), "type": "other", "solid": False, "valid": True, "faces": 0}


def file_check(model, parts) -> tuple[dict, dict]:
    """({object index -> description}, summary of the file as Rhino would list it). multi_solid: the metal is two or
    more separate closed NURBS solids and nothing of it is open or a mesh."""
    info = {}
    for p in parts:
        if p.kind == "HIDDEN" or p.index >= len(model.Objects):
            continue
        try:
            info[p.index] = _describe(model, model.Objects[p.index].Geometry)
        except Exception:
            info[p.index] = {"t": "unknown", "type": "other", "solid": False, "valid": False, "faces": 0}
    return info, _summary(info, {p.index: p.kind for p in parts})


def quick_check(path: str) -> dict:
    """The same summary straight from the file, without meshing anything (seconds even for a file that takes minutes
    to draw). Stones are told from metal by layer / object / block name only."""
    import rhino3dm
    model = rhino3dm.File3dm.Read(path)
    if model is None:
        raise ValueError("not a readable .3dm file")
    info, kind = {}, {}
    for i in range(len(model.Objects)):
        ob = model.Objects[i]
        g, a = ob.Geometry, ob.Attributes
        if a.IsInstanceDefinitionObject:
            continue
        try:
            d = _describe(model, g)
        except Exception:
            d = {"t": "unknown", "type": "other", "solid": False, "valid": False, "faces": 0}
        info[i] = d
        text = f"{parser._layer_name(model, a)} {a.Name or ''} {d['t'] if d['type'] == 'block' else ''}"
        kind[i] = "GEM" if parser._has(text, parser.GEM_KW) and not parser._has(text, parser.NOT_GEM_KW) else "STATIC"
    chk = _summary(info, kind)
    chk["quick"] = True
    return chk


def _summary(info: dict, kind: dict) -> dict:
    # Loose curves, points and text are drawing help, not metal: many CAD files carry some, and they do not make a
    # multi-solid file anything else. An object that could not be read at all still counts as a problem.
    loose = sum(1 for d in info.values() if d["type"] == "other" and d["valid"])
    info = {i: d for i, d in info.items() if not (d["type"] == "other" and d["valid"])}
    metal = [d for i, d in info.items() if kind.get(i) != "GEM"]
    gems = [d for i, d in info.items() if kind.get(i) == "GEM"]
    nurbs = lambda d: d["type"] in ("brep", "block")
    chk = {"objects": len(info),
           "solids": sum(1 for d in info.values() if d["solid"] and nurbs(d)),
           "open": sum(1 for d in info.values() if not d["solid"] and d["type"] == "brep"),
           "meshes": sum(1 for d in info.values() if d["type"] == "mesh"),
           "blocks": sum(1 for d in info.values() if d["type"] == "block"),
           "invalid": sum(1 for d in info.values() if not d["valid"]),
           "metal_solids": sum(1 for d in metal if d["solid"] and nurbs(d)),
           "metal_other": sum(1 for d in metal if not (d["solid"] and nurbs(d))),
           "gem_solids": sum(1 for d in gems if d["solid"] and nurbs(d)), "gems": len(gems), "loose": loose}
    chk["multi_solid"] = chk["metal_solids"] >= 2 and chk["metal_other"] == 0
    return chk


def from_parts(parts, replacements=None, only_changed: bool = False, info=None) -> dict:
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
                    **({} if n is None else {"n": _b64(n)}),
                    **({"g": info[p.index]} if info and p.index in info else {})})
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
    try:
        info, chk = file_check(model, parts)
    except Exception:
        info, chk = None, None
    out = from_parts(parts, info=info)
    out["check"] = chk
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
