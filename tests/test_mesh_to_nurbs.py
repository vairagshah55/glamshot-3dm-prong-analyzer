import io
import time
import numpy as np
import rhino3dm
import trimesh
from fastapi.testclient import TestClient

from app import mesh_to_nurbs as m2n
from app.main import app
from tests.test_pipeline import build_file


def test_cc_tangent_weights_exact_at_valence_4():
    we, wc = m2n._cc_tangent_weights(4)
    assert np.allclose(we, [1 / 9, 0.0, -1 / 9, 0.0], atol=1e-12)
    assert np.allclose(wc, [1 / 36, -1 / 36, -1 / 36, 1 / 36], atol=1e-12)
    # Odd valences stay strictly symmetric around edge 0
    for n in (3, 5, 6):
        we_n, wc_n = m2n._cc_tangent_weights(n)
        assert np.allclose(we_n[1:], we_n[1:][::-1], atol=1e-12)
        assert np.allclose(wc_n, wc_n[::-1], atol=1e-12)


def test_uniform_clamp_matrix_preserves_cubic_bspline():
    for M in (2, 3, 5):
        A, k_clamped = m2n._uniform_clamp_matrix(M)
        assert A.shape == (M + 3, M + 3)
        assert len(k_clamped) == M + 7
        assert np.allclose(A.sum(axis=1), 1.0, atol=1e-12)
        assert k_clamped[0] == 0.0 and k_clamped[3] == 0.0 and k_clamped[-1] == float(M) and k_clamped[-4] == float(M)
        # Check linear reproduction on clamped end points: P_raw = [-1, 0, 1, ..., M+1] -> ends evaluate to 0 and M
        p_lin = np.arange(-1, M + 2, dtype=float)
        c_lin = A @ p_lin
        assert abs(c_lin[0] - 0.0) < 1e-12 and abs(c_lin[-1] - float(M)) < 1e-12


def test_mesh_to_nurbs_breps_torus_is_valid_solid_and_packed():
    torus = trimesh.creation.torus(major_radius=4.0, minor_radius=1.0, major_sections=64, minor_sections=32)
    breps, stats = m2n.mesh_to_nurbs_breps(torus, total_quads=2000, pack_faces=True)
    assert len(breps) == 1
    b = breps[0]
    assert b.IsValid and b.IsSolid, (b.IsValidWithLog[1][:300], stats)
    assert stats["valid"] and stats["solid"]
    assert stats["p95_mm"] < 0.05, stats
    # Verify real degree (3, 3) NURBS surfaces (not flat triangles!)
    sf = b.Faces[0].UnderlyingSurface()
    assert sf.Degree(0) == 3 and sf.Degree(1) == 3


def test_async_mesh_to_nurbs_api_flow(tmp_path):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    client = TestClient(app)
    with open(src, "rb") as fh:
        r = client.post("/api/process", files={"file": ("in.3dm", fh, "application/octet-stream")},
                        data={"prong_height_mm": "0.35", "blend": "true", "nurbs": "false", "smooth_voxel_mm": "0"})
    assert r.status_code == 200, r.text
    job = r.json()["job"]

    # Launch Mesh -> NURBS asynchronously
    r2 = client.post(f"/api/mesh-to-nurbs/{job}", data={"target_quads": "4000"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["status"] in ("running", "done")

    # Poll until finished (up to 90s)
    st = None
    for _ in range(90):
        st = client.get(f"/api/mesh-to-nurbs-status/{job}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(1.0)
    assert st and st["status"] == "done", st
    assert st["stats"]["valid"] and st["stats"]["solid"], st["stats"]

    # Preview endpoint works
    pv = client.get(f"/api/preview-mesh-nurbs/{job}")
    assert pv.status_code == 200 and len(pv.json()["objects"]) >= 2

    # Downloaded .3dm contains real valid solid degree (3,3) NURBS metal + gem
    dl = client.get(f"/api/download-mesh-nurbs/{job}")
    assert dl.status_code == 200
    out_p = tmp_path / "m2n.3dm"
    out_p.write_bytes(dl.content)
    doc = rhino3dm.File3dm.Read(str(out_p))
    breps = [o.Geometry for o in doc.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert breps and all(b.IsValid and b.IsSolid for b in breps)
    assert any(b.Faces[0].UnderlyingSurface().Degree(0) == 3 for b in breps)
