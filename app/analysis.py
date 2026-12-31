"""Measure the ORIGINAL file: how tall the prongs stand over their stones and how round their tips are.

Heights are measured along each stone's own table normal (same rule the trimmer uses), so the numbers
shown after upload match what the trim will actually do.
"""
from __future__ import annotations
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from . import castle, geometry_engine as ge


LARGE_STONE_R = 2.5        # mm: from this stone radius up, claws end on the crown, well below the table
LARGE_CROWN_SHARE = 0.56   # their finished height as a share of the crown; hand-finished AJLRG-212: 0.70 mm on a 1.25 mm crown


def _tip_shape(mesh: trimesh.Trimesh, n: np.ndarray):
    """(roundness 0..1, tip radius mm) of the prong's top end along `n`. roundness 0 = flat cut, 1 = domed."""
    top = float((mesh.vertices @ n).max())
    pts, _ = trimesh.sample.sample_surface(mesh, 2500, seed=1)
    band = pts[(pts @ n) > top - 0.25]
    if len(band) < 8:
        return None, None
    a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    xy = np.c_[band @ a, band @ b]
    try:
        area = ConvexHull(xy).volume
    except Exception:
        return None, None
    if area < 1e-6:
        return None, None
    near_top = (mesh.triangles_center @ n) > top - 0.08
    flat = near_top & ((mesh.face_normals @ n) > 0.97)
    flat_area = float(mesh.area_faces[flat].sum())
    return float(1.0 - np.clip(flat_area / area, 0, 1)), float(np.sqrt(area / np.pi))


def analyze(parts) -> dict:
    gems = [p for p in parts if p.kind == "GEM" and p.mesh is not None]
    prongs = [p for p in parts if p.kind == "PRONG" and p.mesh is not None]
    frames, frame_layers = [], []
    for g in gems:
        try:
            frames.append(ge.analyze_gem(g.mesh))
            frame_layers.append(g.layer or "")
        except Exception:
            pass
    items = []
    for p in prongs:
        if not frames:
            break
        idxs = ge.associate(p.mesh, frames, n_samples=1000)
        if not idxs:
            continue
        og, n = ge.choose_plane(frames, idxs, 0.0, "above_girdle", prong=p.mesh)
        ot, n2 = ge.choose_plane(frames, idxs, 0.0, "above_table", prong=p.mesh)
        rnd, rad = _tip_shape(p.mesh, n)
        items.append({"i": p.index, "h_girdle": round(float(((p.mesh.vertices - og) @ n).max()), 3),
                      "h_table": round(float(((p.mesh.vertices - ot) @ n2).max()), 3),
                      "roundness": None if rnd is None else round(rnd, 2),
                      "tip_radius": None if rad is None else round(rad, 3)})
    out = {"prongs_total": len(prongs), "prongs_matched": len(items), "gems": len(frames), "items": items}
    if not items:
        out["message"] = ("No prongs could be matched to a stone, so nothing can be measured. "
                          "Name stone layers 'gem'/'diamond' and prong layers 'prong'/'claw'.")
        return out

    hg = np.array([i["h_girdle"] for i in items])
    ht = np.array([i["h_table"] for i in items])
    rd = np.array([i["roundness"] for i in items if i["roundness"] is not None])
    tr = np.array([i["tip_radius"] for i in items if i["tip_radius"] is not None])
    stone_r = float(np.median([f.radius for f in frames]))
    rec_h = 0.30 if stone_r < 1.0 else (0.35 if stone_r < 2.5 else 0.40)
    # Per-layer recommendations using geometric prong ownership:
    # - Stone layers with standalone PRONG tips sitting directly over their crowns get ~1.02 * crown_h
    #   (+2% above table — holds stones cleanly with full rounded domes without looking overly tall).
    # - Small stones held only by prongs cut from the band (STATIC castle walls) get castle.castle_height():
    #   just under the table, each prong domed.
    by_layer = {}
    for f, lyr in zip(frames, frame_layers):
        by_layer.setdefault(lyr, []).append((f, len(by_layer.get(lyr, []))))
    prong_verts = [np.asarray(p.mesh.vertices) for p in prongs if p.mesh is not None and len(p.mesh.vertices)]
    def _gem_has_standalone_prong(fr) -> bool:
        for v in prong_verts:
            rel = v - fr.center
            along = rel @ fr.normal
            top_a = float(along.max())
            if top_a - fr.girdle_h <= 0.20:
                continue
            top_rel = rel[along >= top_a - 0.10].mean(0)
            top_along = float(top_rel @ fr.normal)
            r_top = float(np.linalg.norm(top_rel - top_along * fr.normal))
            if r_top <= 1.25 * fr.radius:
                return True
        return False
    rec_layer_heights = {}
    if len(by_layer) > 1 or stone_r < 1.1:
        for k in by_layer:
            fl = [f for f, lyr in zip(frames, frame_layers) if lyr == k]
            mc = float(np.median([x.table_h - x.girdle_h for x in fl]))
            has_pr = sum(1 for x in fl if _gem_has_standalone_prong(x)) >= max(1, len(fl) // 2)
            if len(by_layer) > 1 or (has_pr and float(np.median([x.radius for x in fl])) < 1.1):
                if has_pr and float(np.median([x.radius for x in fl])) >= LARGE_STONE_R:
                    rec_layer_heights[k] = round(mc * LARGE_CROWN_SHARE, 2)
                else:
                    rec_layer_heights[k] = round(mc * 1.02, 2) if has_pr else round(castle.castle_height(mc), 2)
    avg_round = float(rd.mean()) if len(rd) else None
    # Keep trimmed domes plump and rounded even when the input prongs were already rounded.
    rec_round = 0.8 if (avg_round is not None and avg_round >= 0.6) else 0.75

    def st(a):
        return {"min": round(float(a.min()), 2), "median": round(float(np.median(a)), 2), "max": round(float(a.max()), 2)}

    out.update(girdle=st(hg), table=st(ht),
               avg_roundness=None if avg_round is None else round(avg_round, 2),
               median_tip_radius=round(float(np.median(tr)), 3) if len(tr) else None,
               stone_radius=round(stone_r, 2),
               rec_height=rec_h, rec_height_range=[round(rec_h - 0.1, 2), round(rec_h + 0.1, 2)],
               rec_roundness=rec_round,
               rec_layer_heights=rec_layer_heights)
    tip = "flat-cut" if (avg_round is not None and avg_round < 0.3) else \
        ("slightly rounded" if (avg_round or 0) < 0.6 else "already rounded")
    above = int((hg > rec_h + 0.05).sum())
    out["message"] = (
        f"{len(items)} of {len(prongs)} prong parts sit against one of {len(frames)} stones. "
        f"Today they stand {out['girdle']['min']} to {out['girdle']['max']} mm above the girdle "
        f"(median {out['girdle']['median']} mm); {above} are taller than the {rec_h} mm target. "
        f"Tips are {tip}. For a clean finish use {out['rec_height_range'][0]} to {out['rec_height_range'][1]} mm "
        f"above the girdle (stones here average {stone_r:.1f} mm radius) and roundness about {rec_round}.")
    return out
