import base64
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from tests.test_pipeline import _brep_prongs_file


def _job(tmp_path):
    src = str(tmp_path / "in.3dm")
    _brep_prongs_file(src, top=0.2)
    with open(src, "rb") as f:
        r = TestClient(app).post("/api/process", files={"file": ("in.3dm", f)},
                                 data={"prong_height_mm": "0.35", "nurbs": "true", "extend": "true"})
    assert r.status_code == 200, r.text
    return r.json()["job"], src


def test_nurbs_preview_has_every_object(tmp_path):
    job, _ = _job(tmp_path)
    r = TestClient(app).get(f"/api/preview-nurbs/{job}")
    assert r.status_code == 200
    objs = r.json()["objects"]
    assert objs and all(o["nv"] > 0 and o["nf"] > 0 for o in objs)
    assert TestClient(app).get("/api/preview-nurbs/nope").status_code == 404


def test_compare_with_itself_is_zero(tmp_path):
    job, _ = _job(tmp_path)
    c = TestClient(app)
    nurbs = c.get(f"/api/download-nurbs/{job}").content
    r = c.post(f"/api/compare/{job}", files={"reference": ("ref.3dm", nurbs)})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["within_pct"]["0.1"] > 99
    dev = np.frombuffer(base64.b64decode(next(iter(j["dev"].values()))), np.float32)
    assert np.abs(dev).max() < 0.05
