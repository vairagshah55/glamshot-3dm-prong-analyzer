"""Web API of the multi-solid route (app/multisolid.py): plan first, let a person correct it, then make the file."""
from __future__ import annotations
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
from fastapi import APIRouter, Body, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from . import multisolid, parser, planner, shading
from .logging_setup import get_logger
from .preview import _b64, from_parts

log = get_logger()
router = APIRouter()
_LOCK, _RUN = threading.Lock(), threading.Lock()          # _RUN: one ring at a time, each already uses all processors
_JOBS: "OrderedDict[str, dict]" = OrderedDict()
KEEP = 6


def _job(job: str) -> dict:
    with _LOCK:
        j = _JOBS.get(job)
    if j is None:
        raise HTTPException(404, "unknown or expired job")
    return j


@router.get("/multi", response_class=HTMLResponse)
def page():
    with open(os.path.join(os.path.dirname(__file__), "static", "multisolid.html"), encoding="utf-8") as f:
        return f.read()


@router.post("/api/multi/plan")
def api_plan(file: UploadFile = File(...)):
    """Read a ring and suggest what to do with each part. Nothing is changed yet."""
    tmp = tempfile.mkdtemp(prefix="multi_")
    try:
        src = os.path.join(tmp, "in.3dm")
        with open(src, "wb") as f:
            shutil.copyfileobj(file.file, f)
        model, parts, scale = parser.load(src)
        plan = multisolid.suggest_plan(model, parts)
        facts = {}
        for p in parts:
            if p.mesh is not None and len(p.mesh.faces) and p.kind in ("PRONG", "STATIC"):
                facts[p.index] = {"size": " x ".join(f"{x:.1f}" for x in sorted(parser._pca_extents(p.mesh), reverse=True)),
                                  "volume": round(abs(float(p.mesh.volume)), 2),
                                  "faces": len(getattr(multisolid._brep(model.Objects[p.index].Geometry), "Faces", []) or [])}
        if not plan["parts"]:
            raise ValueError("no metal parts were found in this file")
        out = from_parts(parts)
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        log.warning("[multi] could not read the file: %s", e)
        raise HTTPException(400, f"could not read file: {e}")
    job = uuid.uuid4().hex
    with _LOCK:
        _JOBS[job] = {"dir": tmp, "base": plan, "facts": facts, "state": "planned", "progress": 0.0, "text": "", "report": None}
        old = [k for k, v in list(_JOBS.items())[:max(0, len(_JOBS) - KEEP)] if v["state"] not in ("running", "waiting")]
        gone = [_JOBS.pop(k)["dir"] for k in old]
    for d in gone:
        shutil.rmtree(d, ignore_errors=True)
    return {"job": job, "plan": plan, "preview": out, "ai": planner.available(), "facts": facts}


@router.post("/api/multi/ai/{job}")
def api_ai(job: str, data: dict = Body(...)):
    """Ask the optional AI helper to check the plan. The answer is only a suggestion the page shows."""
    j = _job(job)
    plan = multisolid.clean_plan(data.get("plan") or {}, j["base"])
    try:
        a = planner.ask(plan, j["facts"], str(data.get("wish") or ""), data.get("pictures") or [], key=str(data.get("key") or "") or None)
    except planner.PlannerError as e:
        raise HTTPException(400, str(e))
    new = multisolid.clean_plan(a["changes"], plan)
    was = {p["i"]: p for p in plan["parts"]}
    changed = [p["i"] for p in new["parts"] if any(p.get(k) != was[p["i"]].get(k) for k in ("role", "edge_mm", "height_mm"))]
    return {"plan": new, "changed": changed, "summary": a["summary"], "model": a["model"]}


def _work(job: str, j: dict, plan: dict, opt: dict):
    with _RUN:
        with _LOCK:
            j.update(state="running", text="starting", started=time.time())

        def tell(q, text):
            with _LOCK:
                j.update(progress=round(float(q), 3), text=text)

        try:
            dst = os.path.join(j["dir"], "out.3dm")
            rep = multisolid.make(os.path.join(j["dir"], "in.3dm"), dst, plan=plan, progress=tell, **opt)
            view = rep.pop("view")
            rep.pop("shapes")
            with open(os.path.join(j["dir"], "view.json"), "w") as fh:
                json.dump(_view(view), fh)
            with _LOCK:
                j.update(state="done", progress=1.0, text="finished", report=rep, version=opt["version"])
        except Exception as e:
            log.exception("[multi:%s] failed: %s", job[:8], e)
            with _LOCK:
                j.update(state="error", text=str(e))


def _view(view: dict) -> dict:
    """Before / after meshes with the surfaces' own normals, packed as in app/preview.py: the page reads both the same way."""
    pack = lambda m: None if m is None else {"v": _b64(np.asarray(m[0], np.float32)), "f": _b64(np.asarray(m[1], np.uint32)), "n": _b64(shading.pack(np.asarray(m[2])))}
    return {str(i): {"before": pack(a), "after": pack(b)} for i, (a, b) in view.items() if a is not None or b is not None}


@router.post("/api/multi/run/{job}")
def api_run(job: str, data: dict = Body(default={})):
    """Start the work with the plan as the person left it."""
    j = _job(job)
    plan = multisolid.clean_plan(data.get("plan") or {}, j["base"])
    version = data.get("rhino_version", 5)
    if version not in (5, 6, 7, 8):
        raise HTTPException(422, "rhino_version must be 5, 6, 7 or 8")
    opt = {"lay_flat": bool(data.get("lay_flat")), "drop_curves": bool(data.get("drop_curves")), "cut_seats": data.get("cut_seats") is not False, "version": int(version)}
    with _LOCK:
        if j["state"] in ("running", "waiting"):
            raise HTTPException(409, "this ring is already being worked on")
        j.update(state="waiting", progress=0.0, text="waiting for another ring to finish", report=None)
    threading.Thread(target=_work, args=(job, j, plan, opt), daemon=True).start()
    return {"job": job, "state": "waiting"}


@router.get("/api/multi/status/{job}")
def api_status(job: str):
    j = _job(job)
    with _LOCK:
        return {k: j.get(k) for k in ("state", "progress", "text", "report")} | {"seconds": round(time.time() - j["started"]) if j.get("started") else 0}


@router.get("/api/multi/view/{job}")
def api_view(job: str):
    p = os.path.join(_job(job)["dir"], "view.json")
    if _job(job)["state"] != "done" or not os.path.exists(p):
        raise HTTPException(404, "not finished yet")
    with open(p, "rb") as fh:
        return Response(fh.read(), media_type="application/json")


@router.get("/api/multi/download/{job}")
def api_download(job: str):
    j = _job(job)
    p = os.path.join(j["dir"], "out.3dm")
    if j["state"] != "done" or not os.path.exists(p):
        raise HTTPException(404, "not finished yet")
    return FileResponse(p, filename=f"multi_solid_rhino{j.get('version', 5)}.3dm", media_type="application/octet-stream")
