"""End-to-end orchestration: parse -> gem frames -> trim/polish prongs -> export."""
from __future__ import annotations
import time
import numpy as np
import rhino3dm
import trimesh
from . import castle, parser, geometry_engine as ge, trimmer, exporter, extend as ext
from .logging_setup import get_logger
from .resources import worker_count

log = get_logger()
PARALLEL_MIN_JOBS = 8
QUALITY = {"fast": (0.10, 6), "standard": (0.06, 8), "high": (0.035, 14)}   # tip mesh edge (mm), smoothing passes
FLUSH_DEG = 15.0      # "flush" head finish: the cut follows the crown slope, this many degrees off the table plane


def _flush_plane(mesh, frames, origin, normal, deg=None):
    """Tilt the trim plane so it slopes down towards the outside of the stone (like the crown), keeping the highest
    point of the cut exactly at the requested height. Falls back to the flat plane if the direction is unclear."""
    fr = min(frames, key=lambda f: float(np.linalg.norm(f.normal - normal)))
    if deg is None:                                            # follow this stone's own crown slope
        deg = float(np.clip(fr.crown_deg, 8.0, 30.0))
    v = np.asarray(mesh.vertices)
    h = v @ normal
    top = v[h > h.max() - 0.3]
    c = top.mean(0)
    r = float(np.linalg.norm((top - c) - np.outer((top - c) @ normal, normal), axis=1).mean())
    u = (c - fr.center) - normal * float((c - fr.center) @ normal)
    if np.linalg.norm(u) < 1e-6 or r <= 0:
        return origin, normal
    u /= np.linalg.norm(u)
    t = np.radians(deg)
    n2 = normal * np.cos(t) + u * np.sin(t)
    c_plane = c - normal * float((c - origin) @ normal)          # point of the flat plane above the prong centre
    return c_plane - normal * (r * np.tan(t)), n2 / np.linalg.norm(n2)


def _run_jobs(jobs):
    """Trim jobs in worker processes when the machine has the memory for it, else serially."""
    n = worker_count() if len(jobs) >= PARALLEL_MIN_JOBS else 0
    if n >= 2:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=n) as ex:
                res = list(ex.map(trimmer.trim_job, jobs, chunksize=max(1, len(jobs) // (n * 4))))
            # a worker can fail where the main process does not (seen when memory is tight): give those one more go here
            for i, r in enumerate(res):
                if r[1].get("status") == "untouched":
                    again = trimmer.trim_job(jobs[i])
                    if again[1].get("status") != "untouched":
                        log.warning("object %s failed in a worker (%s) but succeeded on retry", r[0], r[1].get("reason"))
                        res[i] = again
            return res
        except Exception as e:                  # e.g. cannot spawn / out of memory -> fall back, never fail
            log.warning("parallel trim failed (%s); running serially", e)
    return [trimmer.trim_job(j) for j in jobs]


def _heights(mesh, frames, idxs):
    """Tip height above the girdle and above the table, along the stone's own normal."""
    og, n = ge.choose_plane(frames, idxs, 0.0, "above_girdle", prong=mesh)
    ot, n2 = ge.choose_plane(frames, idxs, 0.0, "above_table", prong=mesh)
    top = lambda o, d: round(float(((np.asarray(mesh.vertices) - o) @ d).max()), 3)
    return {"hg": top(og, n), "ht": top(ot, n2), "idxs": idxs}


class _GemFit:
    """Lazy per-stone data for fit checks: a solid for overlap volume and surface points for gap distance."""
    def __init__(self, part):
        self.part, self._m, self._tree = part, None, None

    def solid(self):
        if self._m is None:
            try:
                self._m = trimmer._to_manifold(self.part.mesh)
            except Exception:
                self._m = False
        return self._m or None

    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            pts, _ = trimesh.sample.sample_surface(self.part.mesh, 8000, seed=3)
            self._tree = cKDTree(pts)
        return self._tree


def _keep_out(frame_parts, idxs, cache):
    """Surface points of the stones this prong touches (used to keep the polish from moving metal into a stone)."""
    out = []
    for i in idxs:
        if i not in cache:
            pts, _ = trimesh.sample.sample_surface(frame_parts[i].mesh, 4000, seed=11)
            cache[i] = np.asarray(pts)
        out.append(cache[i])
    return np.vstack(out) if out else None


def _domed_later(parts, frames) -> set:
    """Stones whose small prongs get their height and dome from app/castle.py in the smoothing step. Rounding those prongs
    here as well would first melt them into thin, pointed ones and leave the dome too little to stand on."""
    from . import nurbs_polish
    body = [p.mesh for p in parts if p.kind == "STATIC" and p.mesh is not None and len(p.mesh.faces)]
    if not body or not frames:
        return set()
    return {z["gem_idx"] for z in nurbs_polish._retainer_zones(trimesh.util.concatenate(body), frames) if z["small"]}


def _fit(mesh, gems):
    """How the prong sits against its stone(s): volume shared with the stone (mm3, the setting 'bite') and the
    closest distance between the two surfaces (mm)."""
    overlap, closest = 0.0, float("inf")
    pts, _ = trimesh.sample.sample_surface(mesh, 400, seed=5)
    pm = None
    for g in gems:
        closest = min(closest, float(g.tree().query(pts)[0].min()))
        gs = g.solid()
        if gs is not None:
            try:
                pm = pm or trimmer._to_manifold(mesh)
                overlap += float((pm ^ gs).volume())
            except Exception:
                pass
    return {"overlap_mm3": round(overlap, 4), "closest_mm": round(closest, 3)}


def process(input_path: str, output_path: str, prong_height_mm: float,
            tip_roundness: float = 0.7, mode: str = "above_girdle", with_parts: bool = False,
            finish: str = "dome", quality: str = "high", extend: bool = False, join_metal: bool = False,
            lay_flat: bool = False, drop_curves: bool = False, layer_heights: dict | None = None,
            drop_loose: bool = False, remove=None, layer_scales: dict | None = None, keep_prongs: bool = False, round_beads: bool = False,
            nurbs_path: str | None = None, nurbs3dm_path: str | None = None, blend: bool = False,
            clean_bores: bool | None = None, trim_retainers: bool | None = None,
            soften_edges: bool | None = None, smooth_metal: bool | None = None,
            smooth_sigma_mm: float = 0.078, drop_thin_strands: bool = False, smooth_voxel_mm: float | None = 0.036,
            cut_seats: bool = False, multi_solid: bool = False):
    """extend: raise prong / bead tips that end below the requested height up to it.
    join_metal: write all metal as one fused mesh. lay_flat: turn the ring so it rests on Z = 0, finger axis up.
    drop_curves: leave construction curves out of the output.
    layer_heights: {stone layer name -> height in mm} for stone groups that need their own height.
    drop_loose: leave out small metal pieces that are not attached to the ring. remove: object indices to leave out.
    layer_scales: {stone layer name -> {"scale": 1.06, "anchor": "culet" | "table"}} resizes the stones of a group
    before anything is measured, so prong heights follow the resized stones.
    keep_prongs: with join_metal, fuse only the body and leave the prongs as separate objects.
    round_beads: dome the bead tips of a micro setting (beads modelled as blocks inside a larger body).
    smooth_voxel_mm: voxel size of the metal-smoothing field (blend / smooth_metal). Default 0.036 uses the fast exact
    narrow-band single-grid SDF (much cleaner decimation for Mesh -> NURBS); values < 0.032 use the tiled fine-voxel path.
    built in tiles (a few minutes on a full ring); 0 / None uses one coarser grid (~0.04 mm, about a minute) with serrated thin rims.
    cut_seats: with blend / smooth_metal, take each stone's shape out of the metal so it sits in its own seat.
    nurbs_path: also write the result as exact NURBS solids to this STEP file (see app/nurbs.py);
    nurbs3dm_path: and / or as a .3dm of real polysurfaces (see app/brep3dm.py)."""
    t_all = time.time()
    log.info("[pipeline] 1/7 loading & parsing %s", input_path)
    model, parts, scale = parser.load(input_path)
    is_metal = lambda p: p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)
    gone = {int(i) for i in (remove or [])} & {p.index for p in parts if p.kind in ("PRONG", "STATIC")}
    if drop_loose:
        try:
            gone |= set(ext.loose_parts([p for p in parts if is_metal(p) and p.index not in gone]))
            log.info("[pipeline] loose-part check: removing %d part(s): %s", len(gone), sorted(gone))
        except Exception as e:
            log.warning("loose-part search failed: %s", e)
    thin_removed = []
    if drop_thin_strands:
        try:
            thin_removed = ext.thin_strands([p for p in parts if is_metal(p) and p.index not in gone])
            gone |= set(thin_removed)
            log.info("[pipeline] thin-strand check: removing %d part(s): %s", len(thin_removed), sorted(thin_removed))
        except Exception as e:
            log.warning("thin-strand search failed: %s", e)
    kept_parts = parts
    gem_x = {}
    for p in parts:                              # resize stones first: every height below is measured on the new stone
        cfg = (layer_scales or {}).get(p.layer) if p.kind == "GEM" and p.mesh is not None else None
        if not cfg or abs(float(cfg.get("scale", 1.0)) - 1.0) < 1e-6:
            continue
        try:
            T = ext.resize_matrix(ge.analyze_gem(p.mesh), p.mesh.vertices, float(cfg["scale"]), cfg.get("anchor", "culet"))
            m = p.mesh.copy()                    # the loaded mesh is cached between requests: never change it in place
            m.apply_transform(T)
            p.mesh, gem_x[p.index] = m, T
        except Exception as e:
            log.warning("could not resize stone %s: %s", p.index, e)
    parts = [p for p in parts if p.index not in gone]
    do_smooth = blend if smooth_metal is None else bool(smooth_metal)
    if do_smooth:
        t_stage = time.time()
        fine = parser.fine_meshes(input_path, model, parts, scale)
        for p in parts:                                        # new Part objects per load: the cached meshes stay as they are
            p.mesh = fine.get(p.index, p.mesh)
        log.info("[pipeline] fine meshes of %d original part(s) in %.2fs", len(fine), time.time() - t_stage)
    gem_parts = [p for p in parts if p.kind == "GEM"]
    prong_parts = [p for p in parts if p.kind == "PRONG"]
    frames, frame_parts = [], []
    for g in gem_parts:
        try:
            frames.append(ge.analyze_gem(g.mesh))
            frame_parts.append(g)
        except Exception as e:
            log.warning("gem %s analysis failed: %s", g.name, e)
    if layer_heights:                            # per stone group; a prong between two groups takes the higher plane
        prong_height_mm = np.array([float(layer_heights.get(g.layer, prong_height_mm)) for g in frame_parts])
    if mode == "above_table" and np.min(prong_height_mm) < 0 and frames:
        # below the table is fine, but a tip must still end above the girdle or it holds nothing
        floor = np.array([ge.MIN_ABOVE_GIRDLE_MM - (f.table_h - f.girdle_h) for f in frames])
        prong_height_mm = np.maximum(np.broadcast_to(np.asarray(prong_height_mm, float), floor.shape), floor)
    removed = sorted(gone)
    report = {"removed": removed, "thin_strands_removed": sorted(thin_removed), "stones_resized": len(gem_x), "gems": len(frames), "prongs": len(prong_parts), "trimmed": 0, "untouched": 0, "details": [], "heights": {}}

    gem_pts = {}
    # 1) plan: match each prong to its stone(s) and pick the trim plane; drop the ones that need no work
    entries, jobs = [], []
    for p in prong_parts:
        entry = {"object": p.name or str(p.obj_id), "layer": p.layer, "index": p.index}
        entries.append(entry)
        try:
            idxs = ge.associate(p.mesh, frames)
            if not idxs:
                raise trimmer.TrimError("no matching gem")
            # a flush cut follows the crown of one stone, so it starts from that stone's own plane
            origin, normal = ge.choose_plane(frames, idxs, prong_height_mm, mode, prong=None if finish == "flush" else p.mesh)
            if finish == "flush":
                origin, normal = _flush_plane(p.mesh, frames, origin, normal)
            entry["_idx"], entry["_h"] = p.index, _heights(p.mesh, frames, idxs)
            entry["_p"] = p
            entry["_plane"] = (origin, normal)
            if float(((p.mesh.vertices - origin) @ normal).max()) <= 1e-4:
                entry.update(status="skipped", reason="already at or below trim plane")
                continue
            entry["_job"] = len(jobs)
            jobs.append((p.index, np.asarray(p.mesh.vertices), np.asarray(p.mesh.faces),
                         origin, normal, tip_roundness, *QUALITY[quality], _keep_out(frame_parts, idxs, gem_pts)))
        except Exception as e:                   # failsafe: original geometry stays in the file
            entry.update(status="untouched", reason=str(e))

    # 2) trim + polish (parallel if memory allows)
    t_stage = time.time()
    log.info("[pipeline] 2/7 mesh trimming %d prong job(s) (quality=%s, finish=%s)", len(jobs), quality, finish)
    results = _run_jobs(jobs)
    log.info("[pipeline] mesh trim done in %.2fs", time.time() - t_stage)

    # 3) assemble
    replacements, gem_fit, planes = {}, {}, {}
    for entry in entries:
        j = entry.pop("_job", None)
        pi, h0, pp = entry.pop("_idx", None), entry.pop("_h", None), entry.pop("_p", None)
        plane = entry.pop("_plane", None)
        if plane is not None and j is not None and results[j][2] is not None:
            planes[pp.index] = plane
        if j is not None:
            key, info, v, f = results[j]
            entry.update(info)
            if v is not None:
                replacements[key] = trimesh.Trimesh(v, f, process=False)
                if getattr(pp, "claw", False) and finish == "dome" and h0 is not None:
                    try:                           # a long claw cut short stands beside its stone: bend the tip in over it
                        si = max(h0["idxs"], key=lambda i: frames[i].radius)
                        if float(plane[1] @ frames[si].normal) > 0.999:
                            gf, stone = gem_fit.setdefault(si, _GemFit(frame_parts[si])), frame_parts[si].mesh
                            high = float((plane[0] - frames[si].center) @ frames[si].normal) - frames[si].girdle_h
                            worn = trimmer.CLAW_POINT_WORN if do_smooth else 0.0
                            bent, lean = trimmer.curl_claw(pp.mesh, frames[si], stone, high + worn, gf.solid())      # keeps its own point
                            entry["claw_point_kept"] = bent is not None
                            if bent is None:
                                bent, lean = trimmer.lean_claw(replacements[key], frames[si], stone, gf.solid())
                            if bent is not None:
                                replacements[key] = bent
                                entry["claw_lean_mm"] = round(lean, 3)
                    except Exception as e:
                        log.warning("claw lean failed on object %s: %s", key, e)
        if pi is not None and h0 is not None:
            m1 = replacements.get(pi)
            h1 = _heights(m1, frames, h0["idxs"]) if m1 is not None else h0
            report["heights"][str(pi)] = {"hg0": h0["hg"], "ht0": h0["ht"], "hg1": h1["hg"], "ht1": h1["ht"]}
        if entry["status"] == "trimmed" and pp is not None and pi in replacements:
            try:                                   # stone fit before / after the trim
                gl = [gem_fit.setdefault(i, _GemFit(frame_parts[i])) for i in h0["idxs"]]
                b, a = _fit(trimmer._prepare(pp.mesh), gl), _fit(replacements[pi], gl)
                touched = lambda m: m["overlap_mm3"] > 1e-5 or m["closest_mm"] < 0.03
                entry["fit"] = {"overlap_before": b["overlap_mm3"], "overlap_after": a["overlap_mm3"],
                                "closest_after_mm": a["closest_mm"],
                                "touches_stone": bool(touched(a)),
                                "lost_contact": bool(touched(b) and not touched(a)),
                                "cuts_into_stone_more": bool(a["overlap_mm3"] > b["overlap_mm3"] + 1e-3)}
            except Exception as e:
                entry["fit"] = {"error": str(e)}
        if entry["status"] == "trimmed":
            report["trimmed"] += 1
        else:
            report["untouched"] += 1
        report["details"].append(entry)
    fits = [d["fit"] for d in report["details"] if "fit" in d and "error" not in d["fit"]]
    report["fit"] = {"checked": len(fits), "touching_stone": sum(f["touches_stone"] for f in fits),
                     "lost_contact": sum(f["lost_contact"] for f in fits),
                     "cutting_into_stone_more": sum(f["cuts_into_stone_more"] for f in fits)}
    report["extended"] = report["beads_rounded"] = 0
    ext_planes, bead_specs, mesh_extended = {}, {}, set()      # what the NURBS file repeats on the exact surfaces
    # Smoothed metal gives the small prongs cut from the band their final height and dome later (app/castle.py).
    shaped_later = (blend if smooth_metal is None else bool(smooth_metal)) and (blend if trim_retainers is None else bool(trim_retainers))
    if round_beads:                              # micro setting: block-shaped beads become domed beads
        t_stage = time.time()
        domed_later = _domed_later(parts, frames) if shaped_later else set()
        log.info("[pipeline] 3/7 rounding micro-setting beads")
        for p in parts:
            if p.kind != "STATIC" or p.mesh is None or not len(p.mesh.faces):
                continue
            try:
                lo, hi = p.mesh.bounds
                near = [i for i, g in enumerate(frames)
                        if np.linalg.norm(np.maximum(np.maximum(lo - g.center, g.center - hi), 0.0)) <= 1.7 * g.radius]
                todo = [i for i in near if i not in domed_later]
                gp = _keep_out(frame_parts, todo, gem_pts) if todo else None
                new, n = ext.round_beads(p.mesh, frames, todo, edge=max(QUALITY[quality][0], 0.05), gem_pts=gp) if todo else (None, 0)
            except Exception as e:
                log.warning("bead rounding failed on object %s: %s", p.index, e)
                continue
            if nurbs_path and near and ext.bead_stones(np.asarray(p.mesh.vertices, float), frames, near)[0]:
                try:
                    from . import nurbs
                    bead_specs[p.index] = nurbs.find_beads(p.mesh, frames, near)
                except Exception as e:
                    log.warning("bead search failed on object %s: %s", p.index, e)
            if new is not None:
                replacements[p.index] = new
                report["beads_rounded"] += n
                report["details"].append({"object": p.name or str(p.obj_id), "layer": p.layer, "index": p.index,
                                          "kind": p.kind, "status": "rounded", "stones": n})
    if round_beads:
        log.info("[pipeline] bead rounding done in %.2fs (stones=%d)", time.time() - t_stage, report["beads_rounded"])
    if extend:                                   # 4) grow tips that are too short (prongs and beads inside larger bodies)
        t_stage = time.time()
        log.info("[pipeline] 4/7 extending short tips")
        base_hs = np.broadcast_to(np.asarray(prong_height_mm, float), (len(frames),))
        # Cap STATIC castle/retainer walls around small stones so extending short prongs never stretches boxy diamond
        # walls upward into chunky blocks (while genuinely short beads < 0.14 mm still get lifted). When the metal is
        # smoothed, those walls get their final height and dome later (app/castle.py), so only a low cap is used here.
        static_hs = np.array([
            min(ext.target_height(g, float(base_hs[i]), mode),
                max(0.14, 0.52 * (g.table_h - g.girdle_h)) if shaped_later else castle.castle_height(g.table_h - g.girdle_h))
            if g.radius < castle.SMALL_STONE_R else ext.target_height(g, float(base_hs[i]), mode)
            for i, g in enumerate(frames)
        ], float)
        for p in parts:
            if p.kind not in ("PRONG", "STATIC") or p.mesh is None or not len(p.mesh.faces):
                continue
            try:
                cur = replacements.get(p.index, p.mesh)
                lo, hi = cur.bounds
                near = [i for i, g in enumerate(frames)
                        if np.linalg.norm(np.maximum(np.maximum(lo - g.center, g.center - hi), 0.0)) <= 1.7 * g.radius]
                used = {}
                if p.kind == "STATIC":
                    new, gain = ext.extend_tips(cur, frames, near, static_hs, "above_girdle", used=used) if near else (None, 0.0)
                else:
                    new, gain = ext.extend_tips(cur, frames, near, prong_height_mm, mode, used=used) if near else (None, 0.0)
            except Exception as e:
                log.warning("extend failed on object %s: %s", p.index, e)
                continue
            if new is None:
                continue
            replacements[p.index] = new
            if p.kind == "PRONG" and len(used) == 1:           # exact version: one stone, one plane
                (si, (tgt, _)), = used.items()
                g = frames[si]
                ext_planes[p.index] = (g.center + g.normal * (g.girdle_h + tgt), g.normal)
            else:
                mesh_extended.add(p.index)                    # beads inside a body: stretched in the mesh only
            report["extended"] += 1
            d = next((x for x in report["details"] if x.get("index") == p.index), None)
            if d is None:
                d = {"object": p.name or str(p.obj_id), "layer": p.layer, "index": p.index, "kind": p.kind}
                report["details"].append(d)
            elif d["status"] not in ("trimmed", "rounded"):
                report["untouched"] -= 1
            d.pop("reason", None)
            d.update(status="extended", raised_mm=round(float(gain), 3))
            if p.kind == "PRONG" and str(p.index) in report["heights"]:
                h0 = report["heights"][str(p.index)]
                h1 = _heights(new, frames, ge.associate(p.mesh, frames) or near)
                h0.update(hg1=h1["hg"], ht1=h1["ht"])

    metal = [p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)]
    joined = None
    if do_smooth and metal:
        t_stage = time.time()
        log.info("[pipeline] 5/7 unifying & smoothing %d metal part(s) (SDF sigma=%.3fmm)", len(metal), smooth_sigma_mm)
        try:
            from . import surface_polish
            sm_mesh, sm_stats = surface_polish.unify_and_smooth(
                [replacements.get(p.index, p.mesh) for p in metal],
                frames,
                gem_meshes=[g.mesh for g in frame_parts],
                sigma_mm=float(smooth_sigma_mm),
                trim_retainers=bool(blend if trim_retainers is None else trim_retainers),
                static_meshes=[replacements.get(p.index, p.mesh) for p in metal if p.kind == "STATIC"],
                protect_meshes=[replacements.get(p.index, p.mesh) for p in metal if p.kind == "PRONG"],
                drop_thin_strands=bool(drop_thin_strands),
                cut_seats=bool(cut_seats),
                original_surfaces=[(model.Objects[p.index].Geometry, p.mesh, scale) for p in metal
                                   if isinstance(model.Objects[p.index].Geometry, (rhino3dm.Brep, rhino3dm.Extrusion))],
                # a height typed for a stone group also sets the small prongs cut from the band around those stones
                retainer_heights=[ext.target_height(f, float(layer_heights[g.layer]), mode) if g.layer in layer_heights else None
                                  for f, g in zip(frames, frame_parts)] if layer_heights else None,
                **({"voxel": float(smooth_voxel_mm), **({"tile_mm": 4.0} if float(smooth_voxel_mm) < 0.032 else {})} if smooth_voxel_mm else {}),
            )
            layer = max(metal, key=lambda p: float(p.mesh.area)).index
            members = [p.index for p in metal]
            joined = (sm_mesh, members, layer)
            replacements[layer] = sm_mesh
            report["smooth_metal"] = sm_stats
            report["merged_into_preview"] = [i for i in members if i != layer]
            report["joined"] = {"parts": len(metal), "prongs_kept": 0, "fused": sm_stats["fused"],
                                "appended": sm_stats["loose"], "watertight": sm_stats["watertight"]}
            log.info("[pipeline] unified smooth metal done in %.2fs | %s", time.time() - t_stage, sm_stats)
        except Exception as e:
            log.exception("[pipeline] unified smooth metal failed after %.2fs: %s", time.time() - t_stage, e)
            report["smooth_metal"] = {"error": str(e)}
            report["smooth_metal_failed"] = True
            report["degraded"] = True
    if joined is None and join_metal and metal:
        t_stage = time.time()
        log.info("[pipeline] 5/7 joining %d mesh metal part(s) (keep_prongs=%s)", len(metal), keep_prongs)
        try:
            body = [p for p in metal if not (keep_prongs and p.kind == "PRONG")]
            mesh, fused, loose = ext.join([replacements.get(p.index, p.mesh) for p in body])
            layer = max(body, key=lambda p: float(p.mesh.area)).index
            members = [p.index for p in body]
            joined = (mesh, members, layer)
            replacements[layer] = mesh
            report["merged_into_preview"] = [i for i in members if i != layer]
            report["joined"] = {"parts": len(body), "prongs_kept": len(metal) - len(body), "fused": fused, "appended": loose, "watertight": bool(mesh.is_watertight)}
            log.info("[pipeline] mesh join done in %.2fs | fused=%d appended=%d watertight=%s", time.time() - t_stage, fused, loose, bool(mesh.is_watertight))
        except Exception as e:                   # failsafe: keep the separate parts
            log.warning("[pipeline] mesh join failed after %.2fs: %s", time.time() - t_stage, e)
            report["joined"] = {"error": str(e)}
    xform = None
    if lay_flat and metal:
        t_stage = time.time()
        # Use final geometry ONLY (do not double-count merged metal together with its original constituent parts)
        if joined is not None:
            merged_ids = set(joined[1])
            now = [joined[0]] + [replacements.get(p.index, p.mesh) for p in metal if p.index not in merged_ids]
        else:
            now = [replacements.get(p.index, p.mesh) for p in metal]
        solid = [(float(m.volume), m.center_mass) for m in now if m.is_watertight and m.volume > 0]
        cm = sum(v * c for v, c in solid) / sum(v for v, _ in solid) if solid else None
        pts = [np.asarray(m.vertices) for m in now] + [np.asarray(g.mesh.vertices) for g in frame_parts]
        xform = ext.lay_flat_matrix(np.vstack(pts), cm)
        report["lay_flat"] = True
        log.info("[pipeline] lay_flat computed in %.2fs", time.time() - t_stage)
    # Authoritative object-ID manifest for downstream Mesh -> NURBS metal identification
    if joined is not None:
        merged_ids = set(joined[1])
        exported_metal_ids = [str(model.Objects[joined[2]].Attributes.Id)] + [
            str(p.obj_id) for p in metal if p.index not in merged_ids
        ]
    else:
        exported_metal_ids = [str(p.obj_id) for p in metal]
    report["_metal_ids"] = exported_metal_ids
    report["_lay_flat_xform"] = xform.tolist() if xform is not None else None
    run_nurbs = bool(nurbs_path or nurbs3dm_path)
    model_nurbs = rhino3dm.File3dm.Read(input_path) if run_nurbs else None   # export() below edits `model` in place
    t_stage = time.time()
    log.info("[pipeline] 6/7 exporting mesh .3dm -> %s", output_path)
    report["curves_removed"] = exporter.export(model, replacements, scale, output_path, joined=joined,
                                               xform=xform, drop_curves=drop_curves, remove=removed,
                                               gem_xforms=gem_x)
    log.info("[pipeline] mesh .3dm exported in %.2fs (curves_removed=%d)", time.time() - t_stage, report["curves_removed"])
    if run_nurbs:
        t_stage = time.time()
        try:
            from . import nurbs
            only_mesh = sorted(mesh_extended)
            nb_blend = blend and not multi_solid             # multi_solid: every part stays its own closed solid
            do_bores = nb_blend if clean_bores is None else bool(clean_bores)
            do_retainers = nb_blend if trim_retainers is None else bool(trim_retainers)
            do_soften = nb_blend if soften_edges is None else bool(soften_edges)
            log.info("[pipeline] 7/7 starting NURBS pipeline (blend=%s merge_all=%s bores=%s retainers=%s soften=%s step=%s)",
                     nb_blend, bool(nb_blend), do_bores, do_retainers, do_soften, bool(nurbs_path))
            own = None
            if multi_solid and nurbs3dm_path and mode == "above_girdle" and finish == "dome" and not gem_x:
                try:                             # every part finished by itself: edges, seats and small prongs too, not only cut prongs
                    from . import multisolid
                    own = multisolid.for_main_page(input_path, nurbs3dm_path, prong_height_mm, layer_heights, cut_seats, drop_curves, removed, xform)
                except Exception as e:
                    log.exception("[pipeline] multi-solid finishing failed, the prongs are only cut: %s", e)
            report["nurbs"] = own or nurbs.export_step(model_nurbs, scale, parts, planes, tip_roundness, nurbs_path,
                                                removed=set(removed), gem_xforms=gem_x, xform=xform, mesh_only=only_mesh,
                                                input_path=input_path, extend_planes=ext_planes, bead_specs=bead_specs,
                                                # blend merges ALL closed metal (prongs + collets + struts + shanks) with
                                                # resilient fillet/chamfer joins, bore cleanup, retainer trim & rim softening
                                                join=[p.index for p in metal] if nb_blend else None,
                                                blend=[p.index for p in metal if p.kind == "PRONG"] if nb_blend else None,
                                                brep_path=nurbs3dm_path, finish=finish,
                                                gem_frames=frames, clean_bores=do_bores,
                                                trim_retainers=do_retainers, soften_edges=do_soften,
                                                merge_all=bool(nb_blend))
            log.info("[pipeline] NURBS done in %.2fs | solids=%s open=%s joined=%s",
                     time.time() - t_stage, report["nurbs"].get("solids"), report["nurbs"].get("open"), report["nurbs"].get("joined"))
        except Exception as e:                   # the mesh result is still good: report, do not fail
            log.exception("[pipeline] NURBS failed after %.2fs: %s", time.time() - t_stage, e)
            report["nurbs"] = {"error": str(e)}
    shown = report["nurbs"].pop("_preview", {}) if run_nurbs and isinstance(report.get("nurbs"), dict) else {}
    # Keep the unified smooth metal mesh intact in the Mesh tab preview (don't clobber it with OCCT partial previews)
    if with_parts and shown and "smooth_metal" not in report:
        replacements = {**replacements, **shown}
    parts = kept_parts                           # the caller's preview still knows every object
    if with_parts and gem_x:                     # the preview shows the resized stones too
        replacements = {**replacements, **{p.index: p.mesh for p in parts if p.index in gem_x}}
    log.info("[pipeline] ALL DONE in %.2fs | trimmed=%d untouched=%d extended=%d beads=%d",
             time.time() - t_all, report["trimmed"], report["untouched"], report["extended"], report["beads_rounded"])
    return (report, parts, replacements) if with_parts else report
