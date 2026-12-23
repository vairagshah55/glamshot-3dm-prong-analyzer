"""Measure the ORIGINAL file: how tall the prongs stand over their stones and how round their tips are.

Heights are measured along each stone's own table normal (same rule the trimmer uses), so the numbers
shown after upload match what the trim will actually do.
"""
from __future__ import annotations
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from . import geometry_engine as ge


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
        og, n = ge.choose_plane(frames, idxs, 0.0, "above_girdle")
        ot, _ = ge.choose_plane(frames, idxs, 0.0, "above_table")
        top = float((p.mesh.vertices @ n).max())
        rnd, rad = _tip_shape(p.mesh, n)
        items.append({"i": p.index, "h_girdle": round(top - float(og @ n), 3),
                      "h_table": round(top - float(ot @ n), 3),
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
    # Per-layer recommendations so mixed-size rings (e.g. big sapphires + small white-diamond castle row)
    # keep big prongs slightly proud of the table without stretching small retainer walls upward.
    by_layer = {}
    for f, lyr in zip(frames, frame_layers):
        by_layer.setdefault(lyr, []).append(f)
    rec_layer_heights = {}
    if len(by_layer) > 1:
        med_r = {k: float(np.median([x.radius for x in fl])) for k, fl in by_layer.items()}
        if max(med_r.values()) / max(min(med_r.values()), 1e-6) > 1.15:
            for k, fl in by_layer.items():
                mr = med_r[k]
                mc = float(np.median([x.table_h - x.girdle_h for x in fl]))
                rec_layer_heights[k] = round(mc + 0.05, 2) if mr >= 1.1 else round(max(0.14, 0.52 * mc), 2)
    avg_round = float(rd.mean()) if len(rd) else None
    rec_round = 0.7 if (avg_round is None or avg_round < 0.5) else 0.5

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
