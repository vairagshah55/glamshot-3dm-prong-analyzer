import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.background import BackgroundTask

from . import parser
from .compare import compare
from .logging_setup import configure_logging
from .pipeline import process
from .preview import preview, from_parts
from .rhino_version import SUPPORTED as RHINO_VERSIONS, resave

log = configure_logging()
app = FastAPI(title="GlamShot Prong Trimmer")
_JOBS: "OrderedDict[str, str]" = OrderedDict()   # job id -> temp dir (kept for download, oldest evicted)
_M2N_STATE: dict[str, dict] = {}
CURRENT_RHINO = 7                                # what the pipeline writes; other versions are converted afterwards


def _check_rhino_version(v: int):
    if v not in RHINO_VERSIONS:
        raise HTTPException(422, f"rhino_version must be one of {', '.join(map(str, RHINO_VERSIONS))}")


def _to_rhino_version(paths, version: int):
    """Re-save the finished .3dm file(s) as an older Rhino version. Returns what the read-back check found changed."""
    problems = []
    if version == CURRENT_RHINO:
        return problems
    for p in paths:
        if os.path.exists(p):
            try:
                problems += [f"{os.path.basename(p)}: {x}" for x in resave(p, version)]
            except Exception as e:
                raise HTTPException(400, f"could not save as Rhino {version}: {e}")
    return problems


def _suffix(tmp: str) -> str:
    """'' for the current Rhino version, '_rhino5' etc. for a file saved as an older one (so the downloads are told apart)."""
    try:
        with open(os.path.join(tmp, "rhino_version.txt")) as f:
            v = int(f.read().strip())
        return "" if v == CURRENT_RHINO else f"_rhino{v}"
    except Exception:
        return ""


def _layer_heights(raw: str):
    """'{"Gem 01": 0.08}' -> dict; empty means every stone group uses the main height."""
    if not raw or not raw.strip():
        return None
    try:
        d = json.loads(raw)
        out = {str(k): float(v) for k, v in d.items()}
    except Exception:
        raise HTTPException(422, "layer_heights must be a JSON object of layer name -> height in mm")
    if any(not -2 <= v <= 5 for v in out.values()):
        raise HTTPException(422, "each layer height must be between -2 and 5")
    return out or None


def _layer_scales(raw: str):
    """'{"Gem 01": {"scale": 1.06, "anchor": "culet"}}' -> dict; empty means no stone is resized."""
    if not raw or not raw.strip():
        return None
    try:
        out = {str(k): {"scale": float(v["scale"]), "anchor": str(v.get("anchor", "culet"))} for k, v in json.loads(raw).items()}
    except Exception:
        raise HTTPException(422, "layer_scales must be a JSON object of layer name -> {scale, anchor}")
    for v in out.values():
        if not 0.5 <= v["scale"] <= 2 or v["anchor"] not in ("culet", "table"):
            raise HTTPException(422, "stone scale must be between 0.5 and 2 and anchor culet or table")
    return out or None


def _indices(raw: str):
    try:
        return [int(x) for x in raw.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise HTTPException(422, "remove must be a comma-separated list of object numbers")


def _save_upload(file: UploadFile, tmp: str) -> str:
    src = os.path.join(tmp, "in.3dm")
    with open(src, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return src


def _check_voxel(v: float):
    """0 = single coarser grid; otherwise 0.015 - 0.08 mm (finer would need far more memory and time than it is worth)."""
    if v != 0 and not 0.015 <= v <= 0.08:
        raise HTTPException(422, "smooth_voxel_mm must be 0 (coarse single grid) or between 0.015 and 0.08 mm")


def _validate(prong_height_mm, tip_roundness, mode, finish="dome", quality="high"):
    if not -2 <= prong_height_mm <= 5:          # negative: below the table (only meaningful when measuring from it)
        raise HTTPException(422, "prong_height_mm must be between -2 and 5")
    if prong_height_mm < 0 and mode != "above_table":
        raise HTTPException(422, "a negative height is only allowed when measuring from the table")
    if not 0 <= tip_roundness <= 1:
        raise HTTPException(422, "tip_roundness must be between 0 and 1")
    if mode not in ("above_girdle", "above_table"):
        raise HTTPException(422, "mode must be above_girdle or above_table")
    if quality not in ("fast", "standard", "high"):
        raise HTTPException(422, "quality must be fast, standard or high")
    if finish not in ("dome", "flush"):
        raise HTTPException(422, "finish must be dome or flush")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/preview")
def api_preview(file: UploadFile = File(...)):
    tmp = tempfile.mkdtemp()
    t0 = time.time()
    try:
        src = _save_upload(file, tmp)
        log.info("[api/preview] start file=%s size=%.2f MB", file.filename, os.path.getsize(src) / 1e6)
        out = preview(src)
        log.info("[api/preview] done in %.2fs counts=%s", time.time() - t0, out.get("counts"))
        return out
    except Exception as e:
        log.exception("[api/preview] failed after %.2fs: %s", time.time() - t0, e)
        raise HTTPException(400, f"could not read file: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/process")
def api_process(file: UploadFile = File(...), prong_height_mm: float = Form(...),
                tip_roundness: float = Form(0.7), mode: str = Form("above_girdle"),
                finish: str = Form("dome"), quality: str = Form("high"),
                extend: bool = Form(False), join_metal: bool = Form(False), lay_flat: bool = Form(False),
                drop_curves: bool = Form(False), layer_heights: str = Form(""),
                drop_loose: bool = Form(False), drop_thin_strands: bool = Form(False), remove: str = Form(""),
                layer_scales: str = Form(""), keep_prongs: bool = Form(False), round_beads: bool = Form(False),
                nurbs: bool = Form(False), blend: bool = Form(False),
                clean_bores: bool | None = Form(None), trim_retainers: bool | None = Form(None),
                soften_edges: bool | None = Form(None), smooth_metal: bool | None = Form(None),
                smooth_sigma_mm: float = Form(0.078), smooth_voxel_mm: float = Form(0.02), rhino_version: int = Form(CURRENT_RHINO)):
    _validate(prong_height_mm, tip_roundness, mode, finish, quality)
    _check_voxel(smooth_voxel_mm)
    _check_rhino_version(rhino_version)
    lh = _layer_heights(layer_heights)
    ls = _layer_scales(layer_scales)
    tmp = tempfile.mkdtemp()
    dst = os.path.join(tmp, "out.3dm")
    t0 = time.time()
    job = uuid.uuid4().hex
    try:
        src = _save_upload(file, tmp)
        log.info(
            "[api/process:%s] start file=%s (%.2f MB) h=%s mode=%s finish=%s round=%.2f q=%s "
            "extend=%s join_metal=%s keep_prongs=%s round_beads=%s lay_flat=%s drop_curves=%s drop_loose=%s drop_thin=%s "
            "nurbs=%s blend=%s clean_bores=%s trim_retainers=%s soften_edges=%s rhino=%d",
            job[:8], file.filename, os.path.getsize(src) / 1e6, prong_height_mm, mode, finish, tip_roundness, quality,
            extend, join_metal, keep_prongs, round_beads, lay_flat, drop_curves, drop_loose, drop_thin_strands,
            nurbs, blend, clean_bores, trim_retainers, soften_edges, rhino_version,
        )
        report, parts, repl = process(src, dst, prong_height_mm, tip_roundness, mode, with_parts=True, finish=finish, quality=quality, extend=extend,
                         join_metal=join_metal, lay_flat=lay_flat, drop_curves=drop_curves, layer_heights=lh,
                         drop_loose=drop_loose, drop_thin_strands=drop_thin_strands, remove=_indices(remove),
                         layer_scales=ls, keep_prongs=keep_prongs, round_beads=round_beads,
                         nurbs_path=os.path.join(tmp, "out.step") if nurbs else None,
                         nurbs3dm_path=os.path.join(tmp, "out_nurbs.3dm") if nurbs else None, blend=blend,
                         clean_bores=clean_bores, trim_retainers=trim_retainers, soften_edges=soften_edges,
                         smooth_metal=smooth_metal, smooth_sigma_mm=smooth_sigma_mm,
                         smooth_voxel_mm=smooth_voxel_mm)
        pv = from_parts(parts, repl, only_changed=True)     # the page already has the originals
    except Exception as e:
        log.exception("[api/process:%s] failed after %.2fs: %s", job[:8], time.time() - t0, e)
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"could not process file: {e}")
    try:
        if rhino_version != CURRENT_RHINO:
            log.info("[api/process:%s] re-saving output as Rhino %d", job[:8], rhino_version)
        vprob = _to_rhino_version([dst, os.path.join(tmp, "out_nurbs.3dm")], rhino_version)
        if vprob:
            log.warning("[api/process:%s] Rhino %d check warnings: %s", job[:8], rhino_version, vprob)
    except HTTPException as e:
        log.warning("[api/process:%s] Rhino %d resave failed: %s", job[:8], rhino_version, e.detail)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    report["rhino_version"] = {"version": rhino_version, "problems": vprob}
    with open(os.path.join(tmp, "rhino_version.txt"), "w") as f:
        f.write(str(rhino_version))
    _JOBS[job] = tmp
    while len(_JOBS) > 10:
        old_job, old_dir = _JOBS.popitem(last=False)
        _M2N_STATE.pop(old_job, None)
        shutil.rmtree(old_dir, ignore_errors=True)
    log.info("[api/process:%s] DONE in %.2fs trimmed=%d untouched=%d", job[:8], time.time() - t0, report.get("trimmed", 0), report.get("untouched", 0))
    return {"job": job, "report": report, "preview": pv}


def _nurbs_path(job: str) -> str:
    tmp = _JOBS.get(job)
    path = os.path.join(tmp, "out_nurbs.3dm") if tmp else ""
    if not os.path.exists(path):
        raise HTTPException(404, "unknown or expired job, or no NURBS file was written")
    return path


@app.get("/api/preview-nurbs/{job}")
def api_preview_nurbs(job: str):
    """The NURBS result, meshed finely enough to judge fillets and rounded rims smoothly."""
    import rhino3dm
    from . import tessellate
    path = _nurbs_path(job)
    t0 = time.time()
    log.info("[api/preview-nurbs:%s] meshing NURBS result %s", job[:8], os.path.basename(path))
    try:
        model, parts, scale = parser.load(path)
        remeshed = 0
        for p in parts:
            if p.kind in ("PRONG", "STATIC") and p.index < len(model.Objects):
                g = model.Objects[p.index].Geometry
                if isinstance(g, rhino3dm.Brep):
                    try:
                        m = tessellate.tessellate(g, 0.004 / scale, 0.14)
                        if m is not None and len(m.faces):
                            m.vertices *= scale
                            p.mesh = m
                            remeshed += 1
                    except Exception as e:
                        log.warning("[api/preview-nurbs:%s] fine mesh failed on obj %s: %s", job[:8], p.index, e)
        out = from_parts(parts)
        log.info("[api/preview-nurbs:%s] done in %.2fs remeshed=%d objects=%d", job[:8], time.time() - t0, remeshed, len(out["objects"]))
        return out
    except Exception as e:
        log.exception("[api/preview-nurbs:%s] failed after %.2fs: %s", job[:8], time.time() - t0, e)
        raise HTTPException(400, f"could not read the NURBS result: {e}")


@app.post("/api/compare/{job}")
def api_compare(job: str, reference: UploadFile = File(...)):
    """Colour data for 'compare with a reference': distance of every vertex of the NURBS result to the reference file."""
    path = _nurbs_path(job)
    tmp = tempfile.mkdtemp()
    try:
        ref = os.path.join(tmp, "ref.3dm")
        with open(ref, "wb") as f:
            shutil.copyfileobj(reference.file, f)
        return compare(path, ref)
    except Exception as e:
        raise HTTPException(400, f"could not compare: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/api/download/{job}")
def api_download(job: str):
    tmp = _JOBS.get(job)
    if not tmp:
        raise HTTPException(404, "unknown or expired job")
    return FileResponse(os.path.join(tmp, "out.3dm"), filename=f"trimmed{_suffix(tmp)}.3dm",
                        media_type="application/octet-stream")


@app.get("/api/download-nurbs/{job}")
def api_download_nurbs(job: str):
    tmp = _JOBS.get(job)
    path = os.path.join(tmp, "out_nurbs.3dm") if tmp else ""
    if not os.path.exists(path):
        raise HTTPException(404, "unknown or expired job, or no NURBS file was written")
    return FileResponse(path, filename=f"trimmed_nurbs{_suffix(tmp)}.3dm", media_type="application/octet-stream")


@app.get("/api/download-step/{job}")
def api_download_step(job: str):
    tmp = _JOBS.get(job)
    path = os.path.join(tmp, "out.step") if tmp else ""
    if not os.path.exists(path):
        raise HTTPException(404, "unknown or expired job, or no NURBS file was written")
    return FileResponse(path, filename="trimmed.step", media_type="application/step")


def _run_m2n_job(job: str, tmp: str, target_quads: int):
    from . import mesh_to_nurbs as m2n
    src = os.path.join(tmp, "out.3dm")
    dst = os.path.join(tmp, "out_mesh_nurbs.3dm")
    pv_cache = os.path.join(tmp, "m2n_preview.npz")
    try:
        try:
            with open(os.path.join(tmp, "rhino_version.txt")) as f:
                rver = int(f.read().strip())
        except Exception:
            rver = CURRENT_RHINO
        log.info("[api/mesh-to-nurbs:%s] start target_quads=%d rhino=%d", job[:8], target_quads, rver)
        stats = m2n.convert_3dm(src, dst, total_quads=target_quads, pack_faces=True,
                                rhino_version=rver, preview_cache_path=pv_cache)
        _M2N_STATE[job] = {"status": "done", "stats": stats}
        log.info("[api/mesh-to-nurbs:%s] done: %s", job[:8], stats)
    except Exception as e:
        log.exception("[api/mesh-to-nurbs:%s] failed: %s", job[:8], e)
        _M2N_STATE[job] = {"status": "error", "error": str(e)}


@app.post("/api/mesh-to-nurbs/{job}")
def api_start_mesh_to_nurbs(job: str, target_quads: int = Form(60000)):
    """Start open-source QuadriFlow -> SubD -> bicubic NURBS conversion asynchronously on a finished Mesh job."""
    tmp = _JOBS.get(job)
    if not tmp or not os.path.exists(os.path.join(tmp, "out.3dm")):
        raise HTTPException(404, "unknown or expired job")
    cur = _M2N_STATE.get(job)
    if cur and cur.get("status") in ("running", "done"):
        return {"job": job, **cur}
    tq = max(4000, min(90000, int(target_quads)))
    _M2N_STATE[job] = {"status": "running", "target_quads": tq}
    t = threading.Thread(target=_run_m2n_job, args=(job, tmp, tq), daemon=True)
    t.start()
    return {"job": job, "status": "running", "target_quads": tq}


@app.get("/api/mesh-to-nurbs-status/{job}")
def api_mesh_to_nurbs_status(job: str):
    if job not in _JOBS:
        raise HTTPException(404, "unknown or expired job")
    return {"job": job, **_M2N_STATE.get(job, {"status": "idle"})}


@app.get("/api/preview-mesh-nurbs/{job}")
def api_preview_mesh_nurbs(job: str):
    """Return the welded evaluated surface mesh of the generated Mesh->NURBS Brep alongside the gems."""
    import numpy as np
    import trimesh
    tmp = _JOBS.get(job)
    dst = os.path.join(tmp, "out_mesh_nurbs.3dm") if tmp else ""
    pv_cache = os.path.join(tmp, "m2n_preview.npz")
    if not tmp or not os.path.exists(dst):
        raise HTTPException(404, "Mesh-to-NURBS result not ready")
    src = os.path.join(tmp, "out.3dm")
    _, parts, _ = parser.load(src)
    # Keep gems from out.3dm and replace metal with the exact evaluated NURBS surface cache
    if os.path.exists(pv_cache):
        with np.load(pv_cache) as d:
            m_nurbs = trimesh.Trimesh(d["v"].astype(np.float64), d["f"].astype(np.int64), process=False)
        repl = {}
        metal = [p for p in parts if p.kind in ("PRONG", "STATIC") and p.mesh is not None and len(p.mesh.faces)]
        if metal:
            keep = max(metal, key=lambda p: float(p.mesh.area)).index
            repl[keep] = m_nurbs
            keep_parts = [p for p in parts if p.kind == "GEM" or p.index == keep]
            return from_parts(keep_parts, repl)
    return from_parts(parts)


@app.get("/api/download-mesh-nurbs/{job}")
def api_download_mesh_nurbs(job: str):
    tmp = _JOBS.get(job)
    path = os.path.join(tmp, "out_mesh_nurbs.3dm") if tmp else ""
    if not os.path.exists(path):
        raise HTTPException(404, "unknown or expired job, or Mesh-to-NURBS file not ready")
    return FileResponse(path, filename=f"trimmed_mesh_to_nurbs{_suffix(tmp)}.3dm",
                        media_type="application/octet-stream")


@app.post("/process-3dm")
def process_3dm(file: UploadFile = File(...), prong_height_mm: float = Form(...),
                tip_roundness: float = Form(0.7), mode: str = Form("above_girdle"),
                finish: str = Form("dome"), quality: str = Form("high"),
                extend: bool = Form(False), join_metal: bool = Form(False), lay_flat: bool = Form(False),
                drop_curves: bool = Form(False), layer_heights: str = Form(""),
                drop_loose: bool = Form(False), drop_thin_strands: bool = Form(False), remove: str = Form(""),
                layer_scales: str = Form(""), keep_prongs: bool = Form(False), round_beads: bool = Form(False),
                nurbs: bool = Form(False), blend: bool = Form(False),
                clean_bores: bool | None = Form(None), trim_retainers: bool | None = Form(None),
                soften_edges: bool | None = Form(None), smooth_metal: bool | None = Form(None),
                smooth_sigma_mm: float = Form(0.078), smooth_voxel_mm: float = Form(0.02), rhino_version: int = Form(CURRENT_RHINO)):
    """Plain API: upload .3dm, get the trimmed .3dm back (nurbs=true returns editable NURBS polysurfaces)."""
    _validate(prong_height_mm, tip_roundness, mode, finish, quality)
    _check_voxel(smooth_voxel_mm)
    _check_rhino_version(rhino_version)
    lh = _layer_heights(layer_heights)
    ls = _layer_scales(layer_scales)
    tmp = tempfile.mkdtemp()
    dst = os.path.join(tmp, "out.3dm")
    nurbs_dst = os.path.join(tmp, "out_nurbs.3dm") if nurbs else None
    t0 = time.time()
    try:
        src = _save_upload(file, tmp)
        log.info("[process-3dm] start file=%s (%.2f MB) h=%s mode=%s nurbs=%s blend=%s drop_thin=%s rhino=%d",
                 file.filename, os.path.getsize(src) / 1e6, prong_height_mm, mode, nurbs, blend, drop_thin_strands, rhino_version)
        report = process(src, dst, prong_height_mm, tip_roundness, mode, finish=finish, quality=quality, extend=extend,
                         join_metal=join_metal, lay_flat=lay_flat, drop_curves=drop_curves, layer_heights=lh,
                         drop_loose=drop_loose, drop_thin_strands=drop_thin_strands, remove=_indices(remove),
                         layer_scales=ls, keep_prongs=keep_prongs, round_beads=round_beads,
                         nurbs_path=None, nurbs3dm_path=nurbs_dst, blend=blend,
                         clean_bores=clean_bores, trim_retainers=trim_retainers, soften_edges=soften_edges,
                         smooth_metal=smooth_metal, smooth_sigma_mm=smooth_sigma_mm,
                         smooth_voxel_mm=smooth_voxel_mm)
    except Exception as e:
        log.exception("[process-3dm] failed after %.2fs: %s", time.time() - t0, e)
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"could not process file: {e}")
    send = nurbs_dst if (nurbs_dst and os.path.exists(nurbs_dst)) else dst
    if nurbs and send == dst:
        err = (report.get("nurbs") or {}).get("error", "NURBS export produced no file")
        log.error("[process-3dm] NURBS export produced no file: %s", err)
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"could not build NURBS .3dm: {err}")
    try:
        vprob = _to_rhino_version([send], rhino_version)
        if vprob:
            log.warning("[process-3dm] Rhino %d check warnings: %s", rhino_version, vprob)
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log.info("[process-3dm] DONE in %.2fs file=%s (%.2f MB)", time.time() - t0, os.path.basename(send), os.path.getsize(send) / 1e6)
    headers = {"Access-Control-Expose-Headers": "X-Trim-Report, X-Rhino-Version-Warning",
               "X-Trim-Report": f"trimmed={report['trimmed']};untouched={report['untouched']}"}
    if vprob:                                                  # the older format could not keep everything
        headers["X-Rhino-Version-Warning"] = "; ".join(vprob)[:500]
    base = "trimmed_nurbs" if nurbs else "trimmed"
    fname = f"{base}.3dm" if rhino_version == CURRENT_RHINO else f"{base}_rhino{rhino_version}.3dm"
    return FileResponse(send, filename=fname,
                        media_type="application/octet-stream", headers=headers,
                        background=BackgroundTask(shutil.rmtree, tmp, True))
