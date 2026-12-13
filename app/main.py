import json
import os
import shutil
import tempfile
import uuid
from collections import OrderedDict
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.background import BackgroundTask

from . import parser
from .compare import compare
from .pipeline import process
from .preview import preview, from_parts
from .rhino_version import SUPPORTED as RHINO_VERSIONS, resave

app = FastAPI(title="GlamShot Prong Trimmer")
_JOBS: "OrderedDict[str, str]" = OrderedDict()   # job id -> temp dir (kept for download, oldest evicted)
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
    try:
        return preview(_save_upload(file, tmp))
    except Exception as e:
        raise HTTPException(400, f"could not read file: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/api/process")
def api_process(file: UploadFile = File(...), prong_height_mm: float = Form(...),
                tip_roundness: float = Form(0.7), mode: str = Form("above_girdle"),
                finish: str = Form("dome"), quality: str = Form("high"),
                extend: bool = Form(False), join_metal: bool = Form(False), lay_flat: bool = Form(False),
                drop_curves: bool = Form(False), layer_heights: str = Form(""),
                drop_loose: bool = Form(False), remove: str = Form(""),
                layer_scales: str = Form(""), keep_prongs: bool = Form(False), round_beads: bool = Form(False),
                nurbs: bool = Form(False), blend: bool = Form(False), rhino_version: int = Form(CURRENT_RHINO)):
    _validate(prong_height_mm, tip_roundness, mode, finish, quality)
    _check_rhino_version(rhino_version)
    lh = _layer_heights(layer_heights)
    ls = _layer_scales(layer_scales)
    tmp = tempfile.mkdtemp()
    dst = os.path.join(tmp, "out.3dm")
    try:
        report, parts, repl = process(_save_upload(file, tmp), dst, prong_height_mm, tip_roundness, mode, with_parts=True, finish=finish, quality=quality, extend=extend,
                         join_metal=join_metal, lay_flat=lay_flat, drop_curves=drop_curves, layer_heights=lh,
                         drop_loose=drop_loose, remove=_indices(remove),
                         layer_scales=ls, keep_prongs=keep_prongs, round_beads=round_beads,
                         nurbs_path=os.path.join(tmp, "out.step") if nurbs else None,
                         nurbs3dm_path=os.path.join(tmp, "out_nurbs.3dm") if nurbs else None, blend=blend)
        pv = from_parts(parts, repl, only_changed=True)     # the page already has the originals
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"could not process file: {e}")
    try:
        vprob = _to_rhino_version([dst, os.path.join(tmp, "out_nurbs.3dm")], rhino_version)
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    report["rhino_version"] = {"version": rhino_version, "problems": vprob}
    with open(os.path.join(tmp, "rhino_version.txt"), "w") as f:
        f.write(str(rhino_version))
    job = uuid.uuid4().hex
    _JOBS[job] = tmp
    while len(_JOBS) > 10:
        shutil.rmtree(_JOBS.popitem(last=False)[1], ignore_errors=True)
    return {"job": job, "report": report, "preview": pv}


def _nurbs_path(job: str) -> str:
    tmp = _JOBS.get(job)
    path = os.path.join(tmp, "out_nurbs.3dm") if tmp else ""
    if not os.path.exists(path):
        raise HTTPException(404, "unknown or expired job, or no NURBS file was written")
    return path


@app.get("/api/preview-nurbs/{job}")
def api_preview_nurbs(job: str):
    """The NURBS result, meshed finely enough to judge fillets (the Result pane normally shows the mesh result)."""
    path = _nurbs_path(job)
    try:
        _, parts, _ = parser.load(path)
    except Exception as e:
        raise HTTPException(400, f"could not read the NURBS result: {e}")
    return from_parts(parts)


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


@app.post("/process-3dm")
def process_3dm(file: UploadFile = File(...), prong_height_mm: float = Form(...),
                tip_roundness: float = Form(0.7), mode: str = Form("above_girdle"),
                finish: str = Form("dome"), quality: str = Form("high"),
                extend: bool = Form(False), join_metal: bool = Form(False), lay_flat: bool = Form(False),
                drop_curves: bool = Form(False), layer_heights: str = Form(""),
                drop_loose: bool = Form(False), remove: str = Form(""),
                layer_scales: str = Form(""), keep_prongs: bool = Form(False), round_beads: bool = Form(False),
                rhino_version: int = Form(CURRENT_RHINO)):
    """Plain API: upload .3dm, get the trimmed .3dm back (rhino_version 5, 6 or 7: the Rhino file version to save as)."""
    _validate(prong_height_mm, tip_roundness, mode, finish, quality)
    _check_rhino_version(rhino_version)
    lh = _layer_heights(layer_heights)
    ls = _layer_scales(layer_scales)
    tmp = tempfile.mkdtemp()
    dst = os.path.join(tmp, "out.3dm")
    try:
        report = process(_save_upload(file, tmp), dst, prong_height_mm, tip_roundness, mode, finish=finish, quality=quality, extend=extend,
                         join_metal=join_metal, lay_flat=lay_flat, drop_curves=drop_curves, layer_heights=lh,
                         drop_loose=drop_loose, remove=_indices(remove),
                         layer_scales=ls, keep_prongs=keep_prongs, round_beads=round_beads)
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"could not process file: {e}")
    try:
        vprob = _to_rhino_version([dst], rhino_version)
    except HTTPException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    headers = {"Access-Control-Expose-Headers": "X-Trim-Report, X-Rhino-Version-Warning",
               "X-Trim-Report": f"trimmed={report['trimmed']};untouched={report['untouched']}"}
    if vprob:                                                  # the older format could not keep everything
        headers["X-Rhino-Version-Warning"] = "; ".join(vprob)[:500]
    return FileResponse(dst, filename="trimmed.3dm" if rhino_version == CURRENT_RHINO else f"trimmed_rhino{rhino_version}.3dm",
                        media_type="application/octet-stream", headers=headers,
                        background=BackgroundTask(shutil.rmtree, tmp, True))
