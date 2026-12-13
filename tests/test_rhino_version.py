import pytest
import rhino3dm
from fastapi.testclient import TestClient

from app.main import app
from app.rhino_version import resave
from tests.test_pipeline import build_file


def _version(path) -> int:
    return rhino3dm.File3dm.Read(str(path)).ArchiveVersion // 10


@pytest.mark.parametrize("version", [5, 6, 7])
def test_resave_keeps_everything(tmp_path, version):
    src, dst = str(tmp_path / "in.3dm"), str(tmp_path / "out.3dm")
    build_file(src)
    assert resave(src, version, dst) == []                      # read-back check: nothing lost
    assert _version(dst) == version
    a, b = rhino3dm.File3dm.Read(src), rhino3dm.File3dm.Read(dst)
    assert len(a.Objects) == len(b.Objects)
    assert [a.Layers[i].Name for i in range(len(a.Layers))] == [b.Layers[i].Name for i in range(len(b.Layers))]


def test_resave_in_place_and_bad_version(tmp_path):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    assert resave(src, 5) == [] and _version(src) == 5          # no destination: the file itself is rewritten
    with pytest.raises(ValueError):
        resave(src, 4)
    assert _version(src) == 5                                   # a refused request leaves the file alone


@pytest.mark.parametrize("version", [5, 6, 7])
def test_plain_api_saves_in_the_chosen_version(tmp_path, version):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    with open(src, "rb") as f:
        r = TestClient(app).post("/process-3dm", files={"file": ("in.3dm", f)},
                                 data={"prong_height_mm": "0.35", "rhino_version": str(version)})
    assert r.status_code == 200
    assert "X-Rhino-Version-Warning" not in r.headers
    out = tmp_path / "out.3dm"
    out.write_bytes(r.content)
    assert _version(out) == version


def test_api_default_is_rhino_7_and_rejects_other_versions(tmp_path):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    client = TestClient(app)
    with open(src, "rb") as f:
        r = client.post("/process-3dm", files={"file": ("in.3dm", f)}, data={"prong_height_mm": "0.35"})
    out = tmp_path / "out.3dm"
    out.write_bytes(r.content)
    assert r.status_code == 200 and _version(out) == 7
    with open(src, "rb") as f:
        r = client.post("/process-3dm", files={"file": ("in.3dm", f)}, data={"prong_height_mm": "0.35", "rhino_version": "4"})
    assert r.status_code == 422


@pytest.mark.parametrize("version,suffix", [(5, "_rhino5"), (6, "_rhino6"), (7, "")])
def test_page_api_reports_and_names_the_download(tmp_path, version, suffix):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    client = TestClient(app)
    with open(src, "rb") as f:
        r = client.post("/api/process", files={"file": ("in.3dm", f)},
                        data={"prong_height_mm": "0.35", "rhino_version": str(version)})
    assert r.status_code == 200
    j = r.json()
    assert j["report"]["rhino_version"] == {"version": version, "problems": []}
    d = client.get("/api/download/" + j["job"])
    assert f'filename="trimmed{suffix}.3dm"' in d.headers["content-disposition"]
    out = tmp_path / "dl.3dm"
    out.write_bytes(d.content)
    assert _version(out) == version


def test_nurbs_polysurface_file_is_converted_too(tmp_path):
    from tests.test_pipeline import _brep_prongs_file
    src = str(tmp_path / "in.3dm")
    _brep_prongs_file(src, top=2.6)
    client = TestClient(app)
    with open(src, "rb") as f:
        r = client.post("/api/process", files={"file": ("in.3dm", f)},
                        data={"prong_height_mm": "0.35", "nurbs": "true", "rhino_version": "5"})
    assert r.status_code == 200
    j = r.json()
    assert j["report"]["rhino_version"]["problems"] == []
    d = client.get("/api/download-nurbs/" + j["job"])
    assert 'filename="trimmed_nurbs_rhino5.3dm"' in d.headers["content-disposition"]
    out = tmp_path / "nurbs.3dm"
    out.write_bytes(d.content)
    f = rhino3dm.File3dm.Read(str(out))
    assert f.ArchiveVersion == 50
    breps = [o.Geometry for o in f.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 4 and all(b.IsValid and b.IsSolid for b in breps)
