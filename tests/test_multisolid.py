"""Multi-solid route: exact reading, edge softening, small prongs, job runner, the whole ring, the AI helper and the web API."""
import base64
import json
import os
import shutil
import time

import httpx
import numpy as np
import pytest
import rhino3dm
import trimesh
from fastapi.testclient import TestClient
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from app import brep3dm, brepread, geometry_engine as ge, jobs, multisolid, planner, solids, trimmer
from app.exporter import to_rhino_mesh
from app.main import app
from tests.test_pipeline import GIRDLE_R, make_gem

HOLE_R = 1.5


def box(a, b):
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, a)), gp_Pnt(*map(float, b))).Solid()


def cylinder(at, r, h, axis=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, at)), gp_Dir(*map(float, axis))), float(r), float(h)).Solid()


def field(shape):
    return solids.Field(solids.closed_mesh(shape))


# ------------------------------------------------------------------ a small ring with one stone, every part its own solid
def ring_shapes():
    outer = cylinder((0, 0, -2.2), 2.75, 2.1)
    holder = solids.solids_of(BRepAlgoAPI_Cut(outer, cylinder((0, 0, -2.4), HOLE_R, 2.6)).Shape())[0]
    s = {"holder": holder}
    for k in range(4):
        a = k * np.pi / 2 + np.pi / 4
        s[f"prong{k}"] = cylinder((2.65 * np.cos(a), 2.65 * np.sin(a), -1.6), 0.35, 3.6)
    s["band"] = box((-6, -1, -5), (6, 1, -2.1))
    s["band2"] = box((6, -1, -5), (9, 1, -2.1))                 # continues the first one, level on all four sides
    return s


def ring_file(path, extra_curve=True):
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Millimeters
    ids = {}
    for n in ("Gems", "Prongs", "Metal"):
        la = rhino3dm.Layer()
        la.Name = n
        ids[n] = f.Layers.Add(la)

    def at(layer, name):
        a = rhino3dm.ObjectAttributes()
        a.LayerIndex, a.Name = ids[layer], name
        return a
    f.Objects.AddMesh(to_rhino_mesh(make_gem(), 1.0), at("Gems", "stone"))
    for n, s in ring_shapes().items():
        b, = brep3dm.shape_to_breps(s)
        assert b.IsValid and b.IsSolid, n
        f.Objects.AddBrep(b, at("Prongs" if n.startswith("prong") else "Metal", n))
    if extra_curve:
        f.Objects.AddCurve(rhino3dm.LineCurve(rhino3dm.Point3d(0, 0, 0), rhino3dm.Point3d(0, 0, 5)), at("Metal", "helper line"))
    assert f.Write(str(path), 7)
    return path


def objects(path):
    m = rhino3dm.File3dm.Read(str(path))
    return {m.Objects[k].Attributes.Name: m.Objects[k].Geometry for k in range(len(m.Objects))}


# ------------------------------------------------------------------ reading
@pytest.mark.parametrize("make,volume", [
    (lambda: rhino3dm.Brep.CreateFromBox(rhino3dm.Box(rhino3dm.BoundingBox(rhino3dm.Point3d(0, 0, 0), rhino3dm.Point3d(1, 2, 3)))), 6.0),
    (lambda: rhino3dm.Brep.CreateFromSphere(rhino3dm.Sphere(rhino3dm.Point3d(1, 2, 3), 1.5)), 4 / 3 * np.pi * 1.5 ** 3),
    (lambda: rhino3dm.Brep.CreateFromCylinder(rhino3dm.Cylinder(rhino3dm.Circle(rhino3dm.Point3d(0, 0, 0), 0.7), 2.0), True, True), np.pi * 0.49 * 2),
])
def test_brep_is_read_as_an_exact_closed_solid(make, volume):
    s, ok = brepread.to_solid(make())
    assert ok and solids.is_good(s)
    assert solids.volume(s) == pytest.approx(volume, rel=0.01)


def test_holder_survives_writing_and_reading_again():
    s = ring_shapes()["holder"]
    b, = brep3dm.shape_to_breps(s)
    t, ok = brepread.to_solid(b)
    assert ok and solids.is_good(t) and solids.writable(t)
    v = solids.closed_mesh(t).vertices                            # mesh points lie on the surfaces: they must be exact
    r, z = np.linalg.norm(v[:, :2], axis=1), v[:, 2]
    off = np.min([np.abs(r - 2.75), np.abs(r - HOLE_R), np.abs(z + 2.2), np.abs(z + 0.1)], axis=0)
    assert len(v) > 100 and off.max() < 1e-6


# ------------------------------------------------------------------ edges
def test_soften_rounds_every_edge_of_a_free_box():
    b = box((0, 0, 0), (4, 3, 2))
    s, rep = solids.soften(b, [], 0.12, budget_s=30)
    assert solids.is_good(s) and solids.writable(s)
    assert rep["sharp_mm"] == pytest.approx(36, rel=0.02) and rep["rounded_mm"] > 0.97 * rep["sharp_mm"]
    assert not [e for e in solids.edges(s) if e.angle > 25]
    assert abs(field(s)([[2, 1.5, 2.0]])[0]) < 0.003             # the faces themselves stay where they were
    assert field(s)([[0.0, 0.0, 0.0]])[0] > 0.05                  # the corner is gone


def test_edges_level_with_a_neighbour_stay_so_that_no_groove_appears():
    a, b = box((0, 0, 0), (4, 2, 2)), box((4, 0, 0), (8, 2, 2))
    s, rep = solids.soften(a, [field(b)], 0.12, budget_s=30)
    assert solids.is_good(s)
    assert rep["flush_mm"] == pytest.approx(8, rel=0.1)            # the four edges of the face where the two meet
    f = field(s)
    assert abs(f([[3.99, 1.0, 2.0]])[0]) < 0.004                  # level right up to the neighbour
    assert f([[0.0, 1.0, 2.0]])[0] > 0.03                         # the far end is rounded


def test_a_tiny_step_beside_a_neighbour_counts_as_level():
    a, b = box((0, 0, 0), (4, 2, 2)), box((4, -1, -1), (8, 3, 1.95))
    e = next(e for e in solids.edges(a) if np.allclose(e.pts[:, 0], 4) and np.allclose(e.pts[:, 2], 2))
    assert (solids.around(e, [field(b)]) == solids.FREE).all()
    assert (solids.around(e, [field(b)], reach=0.084) == solids.FLUSH).all()


def test_shorten_gives_a_round_tip_at_the_wanted_height():
    p = cylinder((0, 0, 0), 0.4, 4.0)
    s, kind = solids.shorten(p, solids.closed_mesh(p, 0.01, 0.2), np.array([0, 0, 2.5]), np.array([0, 0, 1.0]))
    v = solids.closed_mesh(s).vertices
    assert kind == "ball" and solids.is_good(s)
    assert v[:, 2].max() == pytest.approx(2.5, abs=0.01) and v[:, 2].min() == pytest.approx(0, abs=1e-6)
    assert np.linalg.norm(v[v[:, 2] > 2.49][:, :2], axis=1).max() < 0.12


# ------------------------------------------------------------------ small prongs cut from a bar
@pytest.mark.parametrize("rise", [0.0, 0.07, -0.05])
def test_flat_small_prongs_become_pillows_of_the_wanted_height(rise):
    s = box((-2, -1, -1), (2, 1, 0))
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon

    def frustum(x):                                                # a small prong: flat top, walls that lean outwards
        t = BRepOffsetAPI_ThruSections(True, True)
        for h, w in ((-0.05, 0.42), (0.45, 0.30)):
            p = BRepBuilderAPI_MakePolygon()
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p.Add(gp_Pnt(x + a * w, b * w, h))
            p.Close()
            t.AddWire(p.Wire())
        t.Build()
        return solids.solids_of(t.Shape())[0]
    s, _ = solids.fuse([s, frustum(-0.46), frustum(0.46)])
    up = np.array([0, 0, 1.0])
    tops = solids.flat_tops(s, up, lambda p: p[:, 2] - 0.2)
    assert len(tops) == 2
    t, done = solids.pillow(s, tops, np.array([1.0, 0, 0]), rise)
    assert len(done) == 2 and solids.is_good(t) and solids.writable(t)
    f = field(t)
    assert np.abs(f([[-0.46, 0, 0.45 + rise], [0.46, 0, 0.45 + rise]])).max() < 0.01        # wanted height in the middle
    assert (f([[-0.46 + 0.28, 0.28, 0.45], [0.46 - 0.28, -0.28, 0.45]]) > 0.08).all()    # the corners are gone
    assert not [e for e in solids.edges(t) if e.angle > 60 and e.pts[:, 2].max() > 0.2 and np.ptp(e.pts[:, 2]) < 0.1]


def test_a_cut_bar_can_be_stitched_together_again():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    b = box((0, 0, 0), (6, 1, 1))
    pieces = [solids.solids_of(BRepAlgoAPI_Common(b, box((x, -1, -1), (x + 2, 2, 2))).Shape())[0] for x in (0, 2, 4)]
    planes = [((2, 0.5, 0.5), (1, 0, 0)), ((4, 0.5, 0.5), (1, 0, 0))]
    s = solids.stitch(pieces, planes)
    assert s is not None and solids.is_good(s) and solids.volume(s) == pytest.approx(6, rel=1e-3)
    assert solids.stitch([pieces[0], pieces[2]], planes) is None      # a piece is missing: not one closed solid


# ------------------------------------------------------------------ the job runner
def _good_job(r, best):
    best(box((0, 0, 0), (r, 1, 1)), {"r": r}, final=True)


def _bad_job(best):
    raise ValueError("no such luck")


def _stuck_job(best):
    b = box((0, 0, 0), (1, 1, 1))
    best(b, {"step": 1})
    slept = solids.steps(("sleep", 1), lambda: time.sleep(60) or "slept")
    best(b, {"step": 2, "slept": slept}, final=True)


def test_jobs_deliver_fail_and_get_past_a_hanging_step():
    t0 = time.time()
    r = jobs.run([("a", _good_job, (2.0,)), ("b", _bad_job, ()), ("c", _stuck_job, ()), ("d", _good_job, (3.0,), ("a",))], workers=3, step_s=3.0, total_s=40.0)
    assert r["a"]["ok"] and r["a"]["finished"] and solids.volume(r["a"]["shape"]) == pytest.approx(2)
    assert r["d"]["ok"] and r["d"]["notes"]["r"] == 3.0
    assert not r["b"]["ok"] and "no such luck" in r["b"]["error"]
    assert r["c"]["ok"] and r["c"]["finished"] and r["c"]["restarts"] == 1 and r["c"]["notes"]["slept"] is None
    assert time.time() - t0 < 38


def test_time_limits_count_work_and_not_seconds(monkeypatch):
    c = jobs._Clock()
    t = c()
    time.sleep(0.5)
    assert c() - t < 0.2                                          # waiting is no work
    j = jobs._Job("x", None, (), 5.0, 10.0)
    try:
        open(j.file("now"), "w").close()
        me, cpu, now = type("P", (), {"pid": os.getpid()}), [0.0], [1000.0]
        import psutil
        monkeypatch.setattr(psutil, "Process", lambda pid: type("Q", (), {"cpu_times": lambda self: type("T", (), {"user": cpu[0], "system": 0.0})()})())
        monkeypatch.setattr(jobs.time, "time", lambda: now[0])
        monkeypatch.setattr(jobs.work_time, "slowness", lambda: 2.0)

        def go(seconds, share):
            for _ in range(int(seconds * 2)):
                now[0] += 0.5
                cpu[0] += 0.5 * share
                j.look(me)
        j.look(me)
        go(9, 1.0)
        assert not j.stuck()                                      # 9 seconds on a processor at half speed: 4.5 of work
        go(2, 1.0)
        assert j.stuck() and not j.over()
        go(5, 0.0)
        assert j.over()                                           # hanging without doing anything
    finally:
        shutil.rmtree(j.folder, ignore_errors=True)


# ------------------------------------------------------------------ stone seats
UP = np.array([0, 0, 1.0])


def test_a_seat_has_the_shape_of_its_stone_and_a_little_play():
    gem = make_gem()
    c = np.zeros(3)
    prof = solids.stone_profile(gem, c, UP)
    assert prof[:, 0].max() == pytest.approx(GIRDLE_R, abs=0.02) and prof[0][0] == pytest.approx(0, abs=0.02)
    block = box((-4, -4, -0.6), (4, 4, 0.1))                      # metal all round the girdle
    t, done, left = solids.cut_seats(block, [(gem, c, UP)], 0.02)
    assert (done, left) == (1, 0) and solids.is_good(t) and solids.writable(t)
    f = field(t)
    k = prof[int(np.argmax(prof[:, 0]))]
    w = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    at = lambda r, z: np.c_[r * np.cos(w), r * np.sin(w), np.full(40, z)]
    assert (f(at(k[0] + 0.005, k[1])) > 0).all() and (f(at(k[0] + 0.05, k[1])) < 0).all()      # 0.02 mm of play, no more
    assert f([[3.5, 3.5, 0.1]])[0] == pytest.approx(0, abs=1e-3)                            # the rest is as it was

    # half a stone at the end of a slice: the other half of the block is cut by its neighbour with the very same outline
    halves = [solids.cut_seats(b, [(gem, c, UP, d)], 0.02)[0] for b, d in ((box((-4, -4, -0.6), (0, 4, 0.1)), (-1, 0, 0)), (box((0, -4, -0.6), (4, 4, 0.1)), (1, 0, 0)))]
    s = solids.stitch(halves, [((0, 0, 0), (1, 0, 0))])
    assert s is not None and solids.volume(s) == pytest.approx(solids.volume(t), rel=2e-3)


def test_a_shape_with_a_loose_corner_is_refused():
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    s = box((0, 0, 0), (1, 1, 1))
    assert solids.loosest(s) < 1e-3 and solids.writable(s)
    BRep_Builder().UpdateVertex(TopoDS.Vertex(TopExp_Explorer(s, TopAbs_VERTEX).Current()), 0.06)
    assert solids.is_good(s) and solids.loosest(s) == pytest.approx(0.06) and not solids.writable(s)


def test_no_seat_where_none_is_needed_or_none_would_fit():
    gem = make_gem()
    away = box((GIRDLE_R + 0.1, -1, -1), (6, 1, 1))
    t, done, left = solids.cut_seats(away, [(gem, np.zeros(3), UP)])
    assert (done, left) == (0, 0) and t is away
    grazing = box((GIRDLE_R - 0.02, -1, -1), (6, 1, 1))          # its seat is modelled already
    assert solids.cut_seats(grazing, [(gem, np.zeros(3), UP)])[1:] == (0, 0)
    square = trimesh.creation.box((3, 3, 1))
    assert solids.stone_profile(square, np.zeros(3), UP) is None
    b = box((-4, -4, -0.3), (4, 4, 0.3))
    t, done, left = solids.cut_seats(b, [(square, np.zeros(3), UP)])
    assert (done, left) == (0, 1) and t is b


# ------------------------------------------------------------------ the plan
def test_plan_names_every_part_and_takes_only_sensible_changes(tmp_path):
    from app import parser
    src = ring_file(tmp_path / "in.3dm")
    model, parts, _ = parser.load(str(src))
    plan = multisolid.suggest_plan(model, parts)
    name = {p["name"]: p for p in plan["parts"]}
    assert name["holder"]["role"] == "holder" and name["band"]["role"] == "band"
    assert [name[f"prong{k}"]["role"] for k in range(4)] == ["prong"] * 4
    i = name["band"]["i"]
    new = multisolid.clean_plan({"edge_mm": 99, "stones": {"Gems": {"height": 0.5}, "nope": {"height": 1}},
                                 "parts": [{"i": i, "role": "keep"}, {"i": name["holder"]["i"], "role": "castle", "edge_mm": -1}, {"i": 999, "role": "keep"},
                                           {"i": name["band2"]["i"], "role": "row"}]}, plan)
    got = {p["name"]: p for p in new["parts"]}
    assert got["band"]["role"] == "keep" and got["holder"]["role"] == "holder" and got["holder"]["edge_mm"] == plan["edge_mm"]
    assert got["band2"]["role"] == "band"                          # holds no stones, so it cannot be a stone row
    assert new["edge_mm"] == plan["edge_mm"] and new["stones"]["Gems"]["height"] == 0.5 and "nope" not in new["stones"]
    assert len(new["parts"]) == len(plan["parts"])


# ------------------------------------------------------------------ the whole ring
def _check_ring(src, dst, rep):
    before, after = objects(src), objects(dst)
    assert rep["rhino"] == {"version": 5, "problems": []} and rep["kept"] == []
    m = rhino3dm.File3dm.Read(str(dst))
    for k in range(len(m.Objects)):
        g = m.Objects[k].Geometry
        if isinstance(g, rhino3dm.Brep):
            assert g.IsValid and g.IsSolid
    assert "stone" in after and "helper line" in after
    return before, after


def test_whole_ring_stays_separate_solids(tmp_path):
    src, dst = ring_file(tmp_path / "in.3dm"), tmp_path / "out.3dm"
    seen = []
    rep = multisolid.make(str(src), str(dst), {"stones": {"Gems": {"height": 0.4}}}, progress=lambda q, t: seen.append(q))
    before, after = _check_ring(src, dst, rep)
    assert set(before) == set(after)                              # nothing lost, nothing added, names kept
    assert rep["solids"] == 7 and rep["finished"] == 7 and rep["prongs_lowered"] == 4
    assert rep["rounded_mm"] > 0.85 * rep["sharp_mm"]
    assert seen == sorted(seen) and seen[-1] <= 1
    for k in range(4):
        s, ok = brepread.to_solid(after[f"prong{k}"])
        v = solids.closed_mesh(s).vertices
        assert ok and v[:, 2].max() == pytest.approx(0.4, abs=0.01)       # girdle of the stone is at 0
        r = np.linalg.norm(v[:, :2], axis=1)
        assert not ((r < HOLE_R - 0.01) & (v[:, 2] < -0.1)).any()           # nothing of it in the hole under the stone
    assert rep["seats"] >= 4 and rep["seats_left"] == 0           # the prongs reached into the stone
    stone = np.asarray(make_gem().vertices)
    for n in ("holder", "prong0", "prong3"):
        assert field(brepread.to_solid(after[n])[0])(stone).min() > -0.03
    # untouched faces are still the original surfaces: flat tops of the band stay exactly flat and in place
    s, _ = brepread.to_solid(after["band"])
    f = field(s)
    assert np.abs(f([[0, 0, -5], [-3, 1, -3.5], [-6, 0, -3.5]])).max() < 0.003
    assert abs(f([[5.99, 0, -5]])[0]) < 0.004                       # level with band2 right up to the join
    v = rep["view"][next(p["i"] for p in rep["parts"] if p["role"] == "holder")]
    n = v[1][2]
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)     # real surface normals for the 3D view


def test_names_given_to_parts_are_not_taken_for_stones_when_the_file_is_opened_again():
    from app import parser
    for n in set(multisolid.FILE_NAMES.values()) | set(multisolid.NAMES.values()):          # the second set is in files made before
        size = (20.0, 20.0, 1.0) if n in ("Band", "Connector") else (2.0, 1.0, 1.0)         # the small one would pass for a prong by its shape
        parts = [parser.Part(0, "a", "", "Gem 01", make_gem(32), "STATIC"), parser.Part(1, "b", f"{n} 3", "Metal 01", trimesh.creation.box(size), "STATIC")]
        parser.classify(parts)
        assert parts[0].kind == "GEM" and parts[1].kind == ("PRONG" if n == "Prong" else "STATIC"), n


def test_parts_marked_keep_are_not_touched(tmp_path):
    from app import parser
    src, dst = ring_file(tmp_path / "in.3dm"), tmp_path / "out.3dm"
    model, parts, _ = parser.load(str(src))
    ids = [p.index for p in parts if p.kind != "GEM" and p.mesh is not None]
    rep = multisolid.make(str(src), str(dst), {"parts": [{"i": i, "role": "keep"} for i in ids]}, drop_curves=True)
    a, b = objects(src), objects(dst)
    assert rep["finished"] == 0 and set(a) - set(b) == {"helper line"}
    for n in b:
        x, y = a[n].GetBoundingBox(), b[n].GetBoundingBox()
        assert np.allclose([x.Min.X, x.Min.Z, x.Max.Y, x.Max.Z], [y.Min.X, y.Min.Z, y.Max.Y, y.Max.Z], atol=1e-5)


# ------------------------------------------------------------------ the AI helper, without the network
PLAN = {"parts": [{"i": 4, "name": "secret client ring", "layer": "Client X", "role": "band", "edge_mm": 0.12, "stones": [], "why": "body of the ring"},
                  {"i": 7, "name": "", "layer": "", "role": "prong", "edge_mm": 0.12, "stones": [0], "why": "stands 1 mm too tall"}],
        "stones": {"Gem 01": {"count": 3, "diameter": 2.5, "height": 0.45}}, "edge_mm": 0.12}
PICTURE = "data:image/png;base64," + base64.b64encode(b"\x89PNG not a real picture").decode()


def _client(answer, seen, status=200, missing=()):
    def handle(req):
        seen.append(req)
        if req.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "models/gemini-9.1-flash", "supportedGenerationMethods": ["generateContent"]},
                                                        {"name": "models/gemini-9.9-flash-image", "supportedGenerationMethods": ["generateContent"]}]})
        if any(m in str(req.url) for m in missing):
            return httpx.Response(404, json={})
        return httpx.Response(status, json={"candidates": [{"content": {"parts": [{"text": answer if isinstance(answer, str) else json.dumps(answer)}]}}]})
    return httpx.Client(transport=httpx.MockTransport(handle))


def test_ai_helper_changes_the_plan_only_within_limits():
    seen = []
    ans = {"summary": "Part 4 is a size tag.", "edge_mm": None, "stones": [{"group": 0, "height_mm": 0.3}, {"group": 5, "height_mm": 1}],
           "parts": [{"i": 4, "role": "keep", "why": "size tag"}, {"i": 7, "role": "prong", "edge_mm": 7, "height_mm": 0.2, "why": "lower"}, {"i": 99, "role": "keep", "why": ""}]}
    a = planner.ask(PLAN, {4: {"size": "1 x 1 x 1", "volume": 1, "faces": 6}}, "keep the tag", [PICTURE], key="KEY123", client=_client(ans, seen))
    new = multisolid.clean_plan(a["changes"], PLAN)
    p = {q["i"]: q for q in new["parts"]}
    assert p[4]["role"] == "keep" and "size tag" in p[4]["why"]
    assert p[7]["edge_mm"] == 0.12 and p[7]["height_mm"] == 0.2 and len(new["parts"]) == 2
    assert new["stones"]["Gem 01"]["height"] == 0.3
    req = seen[0]
    sent = req.content.decode()
    assert "KEY123" not in str(req.url) and "KEY123" not in sent and req.headers["x-goog-api-key"] == "KEY123"
    assert "secret client" not in sent and "Client X" not in sent and "Gem 01" not in sent and "keep the tag" in sent


def test_ai_helper_finds_another_model_and_reports_plain_errors(monkeypatch):
    seen = []
    a = planner.ask(PLAN, {}, "", [], key="K", client=_client({"summary": "ok", "parts": []}, seen, missing=(planner.MODEL + ":",)))
    assert a["model"] == "gemini-9.1-flash" and a["changes"]["parts"] == []
    with pytest.raises(planner.PlannerError, match="could not be read"):
        planner.ask(PLAN, {}, "", [], key="K", client=_client("not json", []))
    with pytest.raises(planner.PlannerError, match="used up"):
        planner.ask(PLAN, {}, "", [], key="K", client=_client({}, [], status=429))
    with pytest.raises(planner.PlannerError, match="PNG or JPEG"):
        planner.ask(PLAN, {}, "", ["data:text/html;base64,AAAA"], key="K", client=_client({}, []))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(planner.PlannerError, match="No Gemini API key"):
        planner.ask(PLAN, {}, "", [])


# ------------------------------------------------------------------ the web API
def test_web_api_from_upload_to_download(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    src = ring_file(tmp_path / "in.3dm")
    c = TestClient(app)
    assert "Multi-solid" in c.get("/multi").text
    with open(src, "rb") as f:
        j = c.post("/api/multi/plan", files={"file": ("in.3dm", f)}).json()
    job, plan = j["job"], j["plan"]
    assert len(plan["parts"]) == 7 and j["ai"] is False and len(j["preview"]["objects"]) >= 8
    assert c.post(f"/api/multi/ai/{job}", json={"plan": plan}).status_code == 400      # no key: a plain message, no crash
    assert c.get(f"/api/multi/download/{job}").status_code == 404
    for p in plan["parts"]:                                                      # quick: only one prong is worked on
        if p["name"] != "prong0":
            p["role"] = "keep"
    assert c.post(f"/api/multi/run/{job}", json={"plan": plan, "rhino_version": 4}).status_code == 422
    assert c.post(f"/api/multi/run/{job}", json={"plan": plan}).status_code == 200
    for _ in range(600):
        s = c.get(f"/api/multi/status/{job}").json()
        if s["state"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert s["state"] == "done", s
    assert s["report"]["finished"] == 1 and s["report"]["prongs_lowered"] == 1
    v = c.get(f"/api/multi/view/{job}").json()
    i = next(str(p["i"]) for p in plan["parts"] if p["name"] == "prong0")
    assert v[i]["after"]["n"] and v[i]["before"]["v"] != v[i]["after"]["v"]
    size = lambda t: len(base64.b64decode(t))                                    # directions: three 16-bit steps for each point, everywhere
    drawn = [o for o in j["preview"]["objects"] if o.get("n")] + [v[i]["before"], v[i]["after"]]
    assert len(drawn) > 2 and all(2 * size(o["n"]) == size(o["v"]) for o in drawn) and "decode(o.n, Int16Array)" in c.get("/multi").text
    r = c.get(f"/api/multi/download/{job}")
    assert r.status_code == 200 and rhino3dm.File3dm.FromByteArray(r.content).ArchiveVersion in (5, 50)
    assert c.get("/api/multi/status/nope").status_code == 404
    assert c.post("/api/multi/plan", files={"file": ("x.3dm", b"not a ring")}).status_code == 400


# ------------------------------------------------------------------ long claws
def _claw_and_stone():
    """A pointed claw of one surface and a flat base, as a file holds it, standing beside a 8 mm stone."""
    gem = make_gem(32)
    gem.apply_scale(2.0)
    f = ge.analyze_gem(gem)
    z0 = float((f.center + f.normal * f.girdle_h)[2])
    cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(2 * GIRDLE_R + 0.35, 0, z0 - 5), gp_Dir(0, 0, 1)), 0.9, 0.0, 8.0).Solid()
    s, ok = brepread.to_solid(brep3dm.shape_to_breps(cone)[0])
    assert ok
    return s, gem, f, z0


def test_a_claw_is_bent_by_its_control_points_and_stays_one_surface():
    s, gem, f, z0 = _claw_and_stone()
    high = 1.3
    law, lean = trimmer.claw_law(solids.closed_mesh(s, 0.004, 0.1), f, gem, high)
    bent, off = solids.bend(s, law)
    assert off <= solids.BEND_TOL_MM and lean > 0.5
    a, b = solids.closed_mesh(s, 0.004, 0.1), solids.closed_mesh(bent, 0.004, 0.1)
    assert abs(b.vertices[:, 2].max() - z0 - high) < 1e-3                       # exactly as high as asked
    tip = b.vertices[b.vertices[:, 2] > z0 + high - 0.01].mean(0)
    assert tip[0] < 2 * GIRDLE_R - 0.2                                          # its point is over the stone
    low = lambda m: m.vertices[m.vertices[:, 2] < z0 - high - 0.3]
    assert np.allclose(low(a).min(0), low(b).min(0), atol=0.01) and np.allclose(low(a).max(0)[:2], low(b).max(0)[:2], atol=0.01)
    r = brep3dm.shape_to_breps(bent)
    assert len(r) == 1 and r[0].IsValid and r[0].IsSolid and len(r[0].Faces) == 2
    assert abs(solids.closed_mesh(s, 0.004, 0.1).vertices[:, 2].max() - z0 - 3.0) < 1e-3      # the original is not touched


def test_a_post_with_edges_in_the_bend_is_not_torn():
    s, gem, f, z0 = _claw_and_stone()
    law, _ = trimmer.claw_law(solids.closed_mesh(s, 0.004, 0.1), f, gem, 1.3)
    post, ok = brepread.to_solid(brep3dm.shape_to_breps(box((8.0, -0.4, z0 - 5), (8.8, 0.4, z0 + 3)))[0])
    assert ok
    with pytest.raises(ValueError):
        solids.bend(post, law)


def test_claws_found_by_the_parser_get_the_bend_in_the_plan_of_work(tmp_path):
    s, gem, f, z0 = _claw_and_stone()
    from app.parser import Part
    m = solids.closed_mesh(s, 0.01, 0.2)
    parts = [Part(0, "stone", "", "Gem", gem, "GEM"), Part(1, "claw", "", "Metal", m, "PRONG", claw=True), Part(2, "post", "", "Metal", m, "PRONG")]
    plan = {"parts": [{"i": i, "role": "prong", "stones": [0], "edge_mm": 0.12} for i in (1, 2)], "stones": {"Gem": {"height": 1.3}}}
    info = multisolid._prepare("x.3dm", parts, 1.0, plan, str(tmp_path))
    d = {t[2][1]["i"]: t[2][1] for t in multisolid._tasks(str(tmp_path), plan, parts, info)}
    assert d[1]["claw"] == [0, 1.3] and "claw" not in d[2]
    bent, how = multisolid._bend_claw(multisolid._Work(str(tmp_path)), s, *d[1]["claw"])
    assert how == "bent" and bent is not s
