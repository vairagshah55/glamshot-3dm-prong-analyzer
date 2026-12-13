import numpy as np
import pytest
import trimesh

from app.trimmer import refine_local


def test_local_refinement_is_conformal_and_local():
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    zone = m.vertices[:, 2] > 0.3                      # only the cap near +z
    v, f = refine_local(m.vertices, m.faces, 0.12, zone)
    r = trimesh.Trimesh(v, f, process=False)
    assert r.is_watertight and r.is_winding_consistent  # no cracks / T-junctions, orientation kept
    assert r.volume == pytest.approx(m.volume, rel=1e-9)  # splitting edges does not move the surface
    assert len(f) > len(m.faces)
    # faces fully outside the zone are unchanged in count
    far = (m.vertices[m.faces][:, :, 2] < 0.0).all(axis=1).sum()
    far_after = (v[f][:, :, 2] < 0.0).all(axis=1).sum()
    assert far_after == far


def test_no_zone_no_change():
    m = trimesh.creation.box()
    v, f = refine_local(m.vertices, m.faces, 0.01, np.zeros(len(m.vertices), bool))
    assert len(f) == len(m.faces)
