import threading
import time
import numpy as np
import pytest
import rhino3dm
import trimesh
from fastapi.testclient import TestClient

from app import mesh_to_nurbs as m2n, parser, rhino_version, surface_polish as sp
from app.exporter import to_rhino_mesh
from app.main import app, _JOBS, _M2N_STATE
from tests.test_pipeline import build_file, _brep_prongs_file


def test_tiled_isosurface_serial_threads_do_not_corrupt_each_other():
    """Concurrent serial tiled runs must not overwrite a shared global context."""
    box = trimesh.creation.box(extents=(2.0, 2.0, 0.8))
    cyl = trimesh.creation.cylinder(radius=0.8, height=2.2, sections=32)
    out, errs = {}, []

    def run(name, mesh):
        try:
            lo, hi = mesh.bounds[0] - 0.3, mesh.bounds[1] + 0.3
            poly, _ = sp._tiled_isosurface(mesh, lo, hi, vx=0.05, sigma_mm=0.06, groove_sigma_mm=0.06,
                                           bores=[], gem_meshes=None, tile_mm=1.0, workers=1)
            m = sp._vtk_to_trimesh(poly)
            out[name] = (m.is_watertight, float(m.volume), float(m.area))
        except Exception as e:
            errs.append((name, e))

    t1 = threading.Thread(target=run, args=("box", box))
    t2 = threading.Thread(target=run, args=("cyl", cyl))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errs, errs
    assert out["box"][0] and out["cyl"][0]
    assert abs(abs(out["box"][1]) - box.volume) < 0.35
    assert abs(abs(out["cyl"][1]) - cyl.volume) < 0.5


def test_shell_accounting_refuses_to_discard_open_main_shell():
    big = trimesh.creation.icosphere(subdivisions=3, radius=7.5)
    big.update_faces(np.arange(len(big.faces) - 10))
    big.remove_unreferenced_vertices()
    small = trimesh.creation.icosphere(subdivisions=2, radius=0.25)
    small.apply_translation([12.0, 0.0, 0.0])
    combo = trimesh.util.concatenate([big, small])
    with pytest.raises(RuntimeError, match="Refusing to discard open/non-manifold"):
        m2n._check_shell_accounting(combo)


def test_quad_flatness_catches_both_diagonals():
    # Flat square (0,0), (1,0), (1,1), (0,1): move vertex 1 across diagonal (0,2)? No, make concave dart at vertex 0/2
    # Diagonal (0,2) stays positive while diagonal (1,3) folds!
    # Put vertices: 0=(0,0,0), 1=(2,0,0), 2=(0.4,0.4,0), 3=(0,2,0)
    V = np.array([[0, 0, 0], [2, 0, 0], [0.4, 0.4, 0], [0, 2, 0]], float)
    qf = np.array([[0, 1, 2, 3]], np.int64)
    # diag 0-2: (0,1,2) CCW (+z) and (0,2,3) CCW (+z) -> dot = +1
    # diag 1-3: (1,2,3) CW (-z) and (1,3,0) CCW (+z) -> dot = -1
    assert float(m2n._quad_flatness(V, qf)[0]) < -0.9


def test_allocate_quads_respects_budget_across_many_components():
    parts = [trimesh.creation.box([10, 2, 2])] + [trimesh.creation.cylinder(radius=0.3, height=3.0) for _ in range(5)]
    alloc = m2n._allocate_quads(parts, 4000)
    assert len(alloc) == 6
    assert abs(sum(alloc) - 4000) <= 6
    assert alloc[0] > alloc[1]


def test_parser_rejects_unknown_units_and_retessellates_partial_brep():
    from types import SimpleNamespace
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.CustomUnits
    with pytest.raises(ValueError, match="Unsupported .3dm unit system"):
        parser.mm_per_unit(f)

    # Simulate a 6-face Brep where only face 0 has a cached render mesh (must reject partial cache)
    rm = rhino3dm.Mesh()
    for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0)):
        rm.Vertices.Add(*p)
    rm.Faces.AddFace(0, 1, 2)
    fake_faces = [SimpleNamespace(GetMesh=lambda mt: rm)] + [SimpleNamespace(GetMesh=lambda mt: None) for _ in range(5)]
    fake_brep = SimpleNamespace(Faces=fake_faces)
    m, got, total = parser._extract_cached_brep_mesh(fake_brep, 1.0)
    assert m is None and got == 1 and total == 6


def test_sigma_validation_and_rhino8_export(tmp_path):
    src = str(tmp_path / "in.3dm")
    build_file(src)
    c = TestClient(app)
    with open(src, "rb") as fh:
        r_bad = c.post("/api/process", files={"file": ("in.3dm", fh)},
                       data={"prong_height_mm": "0.35", "smooth_sigma_mm": "50.0"})
    assert r_bad.status_code == 422
    with open(src, "rb") as fh:
        r_nan = c.post("/api/process", files={"file": ("in.3dm", fh)},
                       data={"prong_height_mm": "0.35", "smooth_sigma_mm": "-0.1"})
    assert r_nan.status_code == 422

    assert 8 in rhino_version.SUPPORTED
    dst8 = str(tmp_path / "out8.3dm")
    assert rhino_version.resave(src, 8, dst8) == []
    assert rhino3dm.File3dm.Read(dst8).ArchiveVersion == 80


def test_convert_3dm_manifest_handles_cutout_layer_and_atomic_readback(tmp_path):
    src = str(tmp_path / "cutout_in.3dm")
    dst = str(tmp_path / "cutout_out.3dm")
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    lyr = rhino3dm.Layer()
    lyr.Name = "Cutout Gallery"  # contains 'cut' which used to fool bare GEM_KW substring check
    li = f.Layers.Add(lyr)
    at = rhino3dm.ObjectAttributes()
    at.LayerIndex = li
    at.Name = "gallery"
    at.SetUserString("sku", "TEST-123")
    torus = trimesh.creation.torus(major_radius=3.0, minor_radius=0.8, major_sections=48, minor_sections=24)
    f.Objects.AddMesh(to_rhino_mesh(torus, 1.0), at)
    assert f.Write(src, 7)

    doc = rhino3dm.File3dm.Read(src)
    mid = str(doc.Objects[0].Attributes.Id)
    stats = m2n.convert_3dm(src, dst, total_quads=1500, pack_faces=True, rhino_version=7, metal_ids={mid})
    assert stats["valid"] and stats["solid"] and stats["readback_ok"]
    assert stats["flipped_quads"] == 0 and stats["positive_volume"]
    assert "m2n_p95_mm" in stats and "m2n_max_mm" in stats
    back = rhino3dm.File3dm.Read(dst)
    breps = [o for o in back.Objects if isinstance(o.Geometry, rhino3dm.Brep)]
    assert len(breps) == 1 and breps[0].Geometry.IsValid and breps[0].Geometry.IsSolid
    assert dict(breps[0].Attributes.GetUserStrings()).get("sku") == "TEST-123"


def test_lay_flat_nurbs_preview_aligns_with_original_and_missing_cache_fails(tmp_path):
    """Downloaded .3dm stays laid flat on Z=0, while preview-nurbs / preview-mesh-nurbs undo lay_flat so
    Original, Mesh, and NURBS tabs (and every diamond) align identically."""
    src = str(tmp_path / "in.3dm")
    _brep_prongs_file(src, top=2.6)
    _, orig_parts, _ = parser.load(src)
    orig_prong_bounds = {p.index: p.mesh.bounds for p in orig_parts if p.kind == "PRONG"}

    c = TestClient(app)
    with open(src, "rb") as fh:
        r = c.post("/api/process", files={"file": ("in.3dm", fh)},
                   data={"prong_height_mm": "0.35", "nurbs": "true", "lay_flat": "true", "smooth_voxel_mm": "0"})
    assert r.status_code == 200, r.text
    job = r.json()["job"]
    assert r.json()["report"]["lay_flat"] is True

    # Download stays laid flat on Z = 0
    dl = c.get(f"/api/download-nurbs/{job}")
    assert dl.status_code == 200
    dl_p = tmp_path / "dl_nurbs.3dm"
    dl_p.write_bytes(dl.content)
    _, dl_parts, _ = parser.load(str(dl_p))
    dl_min_z = min(p.mesh.bounds[0][2] for p in dl_parts if p.mesh is not None)
    assert abs(dl_min_z) < 0.05, dl_min_z

    # Preview undoes lay_flat so prongs share Original's XY positions and base Z (trimmed height is 0.35)
    pv = c.get(f"/api/preview-nurbs/{job}")
    assert pv.status_code == 200, pv.text
    objs = pv.json()["objects"]
    assert len(objs) == 4
    import base64
    pv_mins = []
    for o in objs:
        vv = np.frombuffer(base64.b64decode(o["v"]), np.float32).reshape(-1, 3)
        pv_mins.append(vv.min(0))
        assert abs(float(vv[:, 2].min()) - (-1.0)) < 0.08, vv[:, 2].min()
        assert abs(float(vv[:, 2].max()) - 0.35) < 0.08, vv[:, 2].max()
    orig_mins = sorted(b[0].tolist() for b in orig_prong_bounds.values())
    pv_mins.sort(key=lambda x: x.tolist())
    for a, b in zip(orig_mins, pv_mins):
        assert np.allclose(a, b, atol=0.1), (a, b)

    # Missing m2n_preview.npz must return 409 instead of silently showing the input smooth mesh
    tmp = _JOBS[job]
    import os
    open(os.path.join(tmp, "out_mesh_nurbs.3dm"), "wb").close()
    _M2N_STATE[job] = {"status": "done", "stats": {}}
    assert c.get(f"/api/preview-mesh-nurbs/{job}").status_code == 409


def test_unfold_triangles_removes_inverted_cap():
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    v = m.vertices.copy()
    # Reflect vertex 0 across the opposite edge of an incident face -> guaranteed inverted fold (> 150 deg)
    f0 = [int(x) for x in m.faces[np.where((m.faces == 0).any(1))[0][0]] if int(x) != 0]
    mid = 0.5 * (v[f0[0]] + v[f0[1]])
    v[0] = mid + 1.2 * (mid - v[0])
    bad = trimesh.Trimesh(v, m.faces, process=False)
    assert np.degrees(bad.face_adjacency_angles.max()) > 120.0
    fixed, rounds = sp._unfold_triangles(bad)
    assert rounds >= 1 and fixed.is_watertight
    assert np.degrees(fixed.face_adjacency_angles.max()) <= 110.5


def test_quad_remesh_rejects_nonfinite_and_detects_fine_proxy(monkeypatch):
    # 1) _needs_qf_proxy ignores normal small/clean meshes
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    assert not m2n._needs_qf_proxy(sphere)

    # 2) _count_inverted_patches returns 0 for a flat bilinear patch and >0 for a folded patch
    u = np.linspace(0, 1, 4)
    flat = np.zeros((1, 4, 4, 3))
    for i in range(4):
        for j in range(4):
            flat[0, i, j] = [u[i], u[j], 0.0]
    assert m2n._count_inverted_patches(flat) == 0
    folded = flat.copy()
    folded[0, 1, 0, 0] = 1.6
    folded[0, 2, 0, 0] = -0.6
    folded[0, 1, 1, 0] = 1.6
    folded[0, 2, 1, 0] = -0.6
    assert m2n._count_inverted_patches(folded) == 1

    # 3) _quad_remesh rejects NaN vertices instead of letting df<0 silently pass as 0
    class _FakeProc:
        def __init__(self, target, args):
            self._out = args[0][1]
            self.exitcode = 0
        def start(self):
            np.savez(self._out, v=np.full((4, 3), np.nan), f=np.array([[0, 1, 2, 3]]))
        def join(self, timeout=None): pass
        def is_alive(self): return False
        def close(self): pass

    monkeypatch.setattr(m2n.mp, "Process", _FakeProc)
    with pytest.raises(RuntimeError, match="non-finite"):
        m2n._quad_remesh(sphere, 100)


def test_default_smooth_voxel_uses_single_grid():
    import inspect
    from app import pipeline
    assert inspect.signature(pipeline.process).parameters["smooth_voxel_mm"].default == 0.036
    # Verify _build_qf_proxy produces a closed watertight manifold mesh on a synthetic solid
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    px = m2n._build_qf_proxy(box, voxel=0.1, gauss_mm=0.025, max_faces=20000)
    oe, nm = sp._edge_topology(px)
    assert px.is_watertight and oe == 0 and nm == 0 and sp._signed_volume(px) > 0


def test_score_quad_mesh_flags_nonfinite_and_shortfall():
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    bv = np.asarray(box.vertices, np.float64)
    # 6 outward quad faces of the unit cube
    qf = np.array([
        [0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4],
        [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5],
    ], dtype=np.int64)
    # Normalize winding outward
    t1 = bv[qf[:, [0, 1, 2]]]; t2 = bv[qf[:, [0, 2, 3]]]
    vol = (np.einsum("ij,ij->i", t1[:, 0], np.cross(t1[:, 1], t1[:, 2])).sum()
           + np.einsum("ij,ij->i", t2[:, 0], np.cross(t2[:, 1], t2[:, 2])).sum()) / 6.0
    if vol < 0:
        qf = qf[:, ::-1].copy()
    sc = m2n._score_quad_mesh(bv, qf, box, target_quads=6)
    assert sc is not None and sc["df_neg"] == 0 and sc["ok"] is True
    sc_short = m2n._score_quad_mesh(bv, qf, box, target_quads=100)
    assert sc_short is not None and sc_short["ok"] is False
    bad_v = bv.copy(); bad_v[0, 0] = np.nan
    assert m2n._score_quad_mesh(bad_v, qf, box, target_quads=6) is None
