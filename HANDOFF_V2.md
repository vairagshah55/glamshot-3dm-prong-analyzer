# `glamshot-3dm-prong-analyzer` — Complete Engineering Handoff (`HANDOFF_V2.md`)

> **Updated:** 2026-12-30 (`IST`, `+05:30`)
> **Branch:** this file covers both routes: one blended solid (Section 0) and multi-solid, every part its own solid (Section 00).
> **Python / Tests:** All 114 tests pass (run in groups; the async Mesh-to-NURBS API test needs about 2 min on its own). Earlier: Python `3.13.7` in `.venv/`, **`77 passed, 443 warnings` (`191.56s`)** at `3acc41f`; after the `Meshtonurb3` fixes (`3bdd03b`), `tests/test_audit_fixes.py` + `tests/test_mesh_to_nurbs.py` passed (**`16 passed, 221 warnings`, `137.94s`**) and `node --check` passed on the `app/static/index.html` module script (`exit=0`) *(note: `numpy 2.6.0rc1` causes VTK `result.shape = shape` deprecation warnings)*.
> **Current User Priority (2026-12-28):** Visually the ring is acceptable overall (smaller items like prong rounding/heights can wait). **The #1 blocker is now real CAD-designer feedback from Rhino: far too many rectangular NURBS Brep face seam lines across the ring body** (see **Section 7** below for exact measured numbers, verification of an independent agent's brief, and **potential** — not yet finalized — fixes).
> **Start with `HANDOFF_V3.md`** (overview of both branches, open problems). Known fault in the work of Section 0: prongs shared by two stones lean to one side, see V3 Section 2.3.
> **Companion docs:**
> - `AGENTS.md` — auto-loaded workspace context & original `Current/` vs `Expected/` defect list.
> - `CONVERSATION_HANDOFF.md` — verbatim transcript from the previous laptop (up through `5a10188`).
> - **This file (`HANDOFF_V2.md`)** — complete engineering state, chronology, root causes, test results, rejected experiments, and next steps for seamless handoff.

---

## 00. READ FIRST — Multi-solid route: every part its own solid, original surfaces kept (2026-12-30)

**Why.** The user asked for a file like the designer's own: cup, prongs, rails and stones as separate solids, each finished by itself, most original surfaces untouched, only sharp edges softened and prongs trimmed, without the trip through a mesh. Page: `/multi` (linked at the top right of the old page). Everything old still works as before.

**How.** Each Rhino solid is read exactly, finished with real CAD operations, and written back into the original file in place of the old one. Stones, layers, curves and parts with nothing to do stay the original objects. Output: Rhino 5 by default.

| File | What it does |
|---|---|
| `app/brepread.py` | Rhino Brep -> OpenCascade solid, exact: same surfaces, same trims |
| `app/solids.py` | the tools: which edges show (`around`), rounding (`soften`), small-prong domes (`pillow`), stone seats (`cut_seats`), prong shortening (`shorten`), `stitch` |
| `app/multisolid.py` | the plan (role, radius, height for each part), one job per part, writing the file |
| `app/jobs.py` | worker processes; a step that hangs or crashes is skipped and the part goes on without it |
| `app/planner.py` | optional Gemini helper: corrects the plan, never supplies geometry |
| `app/multisolid_api.py`, `app/static/multisolid.html` | web API and page |
| `tests/test_multisolid.py` | 23 tests |

**What each part gets**
- **Prong:** cut to the wanted height with a ball tip; what pokes into the hole under the stone is removed.
- **Holder (cup), band, connector:** visible sharp edges rounded (0.12 mm, smaller where 0.12 does not fit). Where a part runs on level with its neighbour, the edge is left sharp: rounding it would open a groove between the two.
- **Stone row:** cut into slices between the stones, finished in parallel, joined again. Each small flat prong becomes one smooth dome at the wanted height.
- **Every part that reaches into a round stone:** the stone's seat is cut out of it with 0.02 mm play. Stones that are not round get no seat; the page says so.
- **Keep:** size tag and lettering are left exactly as they are.

**Human and AI help at the start.** The page shows the plan in colours before anything is computed: click a part, change its role, softness, or the prong height per stone group. The Gemini helper takes a wish in plain words and suggests changes to that plan (marked blue). It gets four pictures with part numbers and a table of sizes; no file, file name, layer or object name. Its answer is checked against known roles and safe limits. Needs `GEMINI_API_KEY` in the environment, or a key typed into the page.

**Measured on the real ring** (`DR100180SB-DCRG0366-LJ-R01084.3dm`, about 5.5 min on 12 cores with the charger in, 16 min on battery)

| | |
|---|---|
| Metal solids | 63, all separate and closed; 56 finished, 7 left as the original object (4 size tag, 3 with nothing to do) |
| Surface still on its original place (within 0.006 mm) | 91% |
| Sharp edge that shows, rounded | 360 of 378 mm outside the stone row; 84 of 256 mm in the row (the rest are slits and grooves) |
| Ring V2's surface within 0.1 mm of ours | 99.4% (raw file: 94.9%) |
| Largest distance for 99% of Ring V2's surface | 0.094 mm (single-solid route: 0.109, raw: 0.204) |
| Metal inside the white stones | 0% (raw: 13 to 15%) |
| Faces of the finished parts | 1,451 |
| File read again: Rhino's check and a strict exact check | all solids valid and closed |

**Not done yet, or not known**
- **Nothing has been opened in real Rhino 5.** Checked with rhino3dm and OpenCascade only.
- **The Gemini helper has not been tried with a real key.** Its code is tested with recorded answers.
- Tested on one real ring. Stone rows with more than one line of stones, and stones that are not round, are untested: such a row is treated like a band.
- The parts are not melted together: where a prong meets a cup there is a clean crease, not a smooth blend as in Ring V2. That is what "multi solid" means; use the single-solid route for a blended ring.
- The slits between twin prongs and the grooves under the white stones keep their sharp sides. Connectors #53 and #54 are plates with a 0.1 mm wide side; most of their edge (5 mm) stays sharp.

**Lessons, so nobody has to find them again**
- OpenCascade changes the shapes it is given: a failed boolean widens corner tolerances in its input and every later try on that part fails. All booleans are now `SetNonDestructive(True)`, fillets work on copies.
- Time limits must count work, not seconds. On battery the laptop runs at half speed and the same ring lost 26 mm of rounding and two seats, because steps ran out of time. Limits now use processor time, corrected for the processor's present speed (`jobs._Clock`): a slow computer takes longer, the result should stay the same.
- "Valid" is not enough. OpenCascade accepts a corner where surfaces miss each other by 0.06 mm. `loosest()` measures it; more than 0.012 mm is refused.
- To round only a stretch of an edge, round all of it and put the rest back (`_restore`): cut both shapes along the same tools and glue. Joining them directly takes ten times as long or never ends.
- The seam line of a turned seat tool must lie outside the metal: 0.5 s against 10 to 29 s per cut.
- **Tried and dropped:** melting prongs into the cups (a round prong meets the rounded rim nearly level; only about a quarter of the joins could be filleted, some crashed OpenCascade); ball caps on the small prongs followed by fillets (the corners rarely close); one fillet chain round each small prong top (same).

---

## 0. READ FIRST — Smooth faces stay as they were in the CAD file (2026-12-30)

**User's complaint:** most of the surface needs no change, yet our pipeline breaks it up, rebuilds it and leaves it rough. Correct. Measured on faces that only had to stay as they were (NURBS result against the exact CAD surface):

| | Before | Now |
|---|---|---|
| Direction off, median / 90% | 0.75 / 2.57 deg | 0.14 / 1.40 deg |
| Distance off, median / 90% | 9.2 / 14.7 um (always inside) | 0.0 / 0.4 um |
| NURBS faces / edges / edge length | 221 / 830 / 992 mm | 192 / 746 / 945 mm |
| Metal volume | 231.7 mm3 | 234.4 mm3 (about 1% was being lost) |

What still differs from the CAD is the strip up to 0.24 mm beside an edge: that is the softening itself. On this ring about two thirds of the metal lies in such a strip, about 31% is back exactly on its original surface and 59% at least partly. (The two "before" and "now" columns are fits of the saved mesh; the full run through the server is below.)

**Where the roughness came from:** coarse facets of the input (0.01 mm), shrinking by the Gaussian filter, and mostly the thinning-out of the voxel mesh. **What was done:**
1. `parser.fine_meshes`: metal about to be smoothed is meshed again from its surfaces at 0.002 mm / 0.08 rad, in worker processes. A part whose fine mesh is not closed or not the same size keeps its ordinary one.
2. `surface_polish._settle`: after thinning out, the points are pulled back onto the smoothed field; directions come from the field.
3. `app/originals.py` (new): every point that belongs to an original surface goes back onto exactly that surface (closest point on the NURBS), with its direction. Within 0.10 mm of an edge the softened shape stays, from 0.24 mm on it is all original, in between it fades; near stones likewise (0.02 to 0.12 mm). Softened zones move along smoothly. New cuts, domes and seats are never "restored". If this step fails the smoothed metal is used as before and the log says so.
4. `app/shading.py` (new): the true direction of the surface is kept with the mesh. The page used to guess shading from triangles; this alone made the ORIGINAL pane look like stretched cloth although the file is perfect. All three panes and the exported mesh file now use the true directions. Add `?guess` to the page address to see the old way. Mesh cache version is 2.

**Tried and dropped**
- Merging nearly equal overlapping surfaces and tiny CAD steps into one smooth curve: 231 faces and 1,024 mm of edges instead of 192 and 945, further from the original, and no visible gain. The small notch at the bottom of the band is in the CAD file (parts ending on each other, 0.02 mm step) and stays.
- A stricter NURBS fit (0.0015 instead of 0.004 mm): three times the control points, no better.
- Threads for the closest-point search: no faster (many small batches).

**Full run through the page (Rhino 5 file, 2026-12-30):** 182 faces / 699 edges / 958 mm of edges (197 / 741 / 983 before), one valid closed solid, 20.7 MB, no quality notes, no page errors; largest distance to the smooth mesh 0.018 mm. On untouched faces: direction off 0.24 deg median, distance 0.0 um median and 0.5 um for 90%. Distance to Ring V2 practically the same as before: 98.0% within 0.1 mm (98.3% before), 99.4% within 0.2 mm. Run time: smooth mesh about 3.5 min (was 2 to 3), NURBS about 3.5 min. The distance step is now shared by worker processes, which pays for part of the added work.
- **Edits checked with OpenCascade on this file:** two cuts in half and nine drilled holes / ball cuts at random places: all valid, volumes add up to 0.02 mm3. OpenCascade's `VolumeProperties` without a tolerance is about 1% off on these faces and makes good cuts look wrong; measure with a fine mesh instead.

**Limits:** NURBS faces are still new faces laid over the originals, not the original Rhino faces themselves. For a file that keeps those literally, one solid per part, see the branch `version2.0-multisolid`. Metal that comes as a mesh or SubD has no exact surface to go back to. **Not yet opened in real Rhino 5.** Tested on one real ring.

### 0.a Compared with `Ring V2`: small prongs and stone seats (2026-12-29)

`Ring V2.3dm` (designer's hand-finished meshes) was aligned to the raw file by its 25 stones and compared with our output everywhere, not only by eye.

**Small prongs beside the white stones (user's complaint: "very flat").** They are cut from the band (`STATIC`), not separate prong parts. A flat ring cutter sliced them at `0.52 x crown` = 0.15 mm above the girdle, below even the raw file (0.20). Ring V2: peak 0.26-0.27 mm, sloping to 0.15-0.18 at the sides.
- `app/castle.py` (new): takes each prong's own outline and rebuilds its top as a dome, `castle_height()` = `0.85 x crown`. Result: 0.25 mm, within about 0.02 mm of Ring V2 along the profile.
- Metal that runs on into the band (the wall behind the last stone) is not domed: it left a lump. Metal that carries on upwards is never cut.
- A height typed for a stone group now also drives these prongs. Before, it was ignored for them.
- The page stored *suggested* heights in the browser as if typed, so an old 0.15 would have survived the fix, and a second file inherited the first one's heights. Suggested values are now marked `data-auto` and not stored.

**Stone seats.** Metal filled about 12% of every white stone in our output (14% in the raw file) and 0% in Ring V2: the designer cuts seats by hand. `app/seats.py` (new, option `cut_seats`, ticked by default on the page, off by default in the API) takes each stone's shape out of the smoothed distance field, with 0.02 mm play where a seat is needed (Ring V2: 0.02-0.04) and none where the seat was already modelled.
- **Cut after smoothing, not before.** Cutting first wore the prong tips off the stone: at 0.9 of the stone's radius they covered 11% of the edge, against 51% in Ring V2. Cutting afterwards gives 41-45%.
- Seats follow stones resized on the page. The OpenCascade NURBS route does not cut seats.

**Distance to Ring V2 (99% of the surface within):** 0.205 mm before, 0.109 mm now. What is left:
- The size tag inside the band and the engraved logo: left alone on the user's instruction.
- Ring V2's stones are about 6% larger (white 1.75 against 1.65 mm, sapphire 2.65 against 2.5). Not changed automatically; use Size (%) per stone group.
- Sapphire prongs: median 0.47 mm above the girdle against 0.49 mm.

**NURBS file of the new shape (real ring, full run through the server, Rhino 5).** 197 faces / 741 edges / 983 mm of edges (152 / 621 / 902 before: the domes and seats add detail), 485,917 control points, one valid closed solid, volume 231.56 mm3, largest distance to the smooth mesh 0.029 mm, largest seam gap 0.011 mm (one spot, 0.015 mm long), 19.1 MB. Mesh about 2 min, NURBS 3 to 5 min. Face counts differ a little from run to run (189 to 207 seen).
- **Sharp corners:** two seams leaving a corner almost side by side (down to 5 deg) left a sliver that OpenCascade could not fill. `open_corners` slides such a corner until the seams part; `corner_min_deg` is reported, with a quality note under 12 deg.
- **Folds beside a border:** guide points outside a border were dropped once an early, coarse fit missed them; with nothing to hold on to, the surface folded right beside its corner. They now keep a small weight. About a quarter of the surfaces still have a tiny fold within 0.05 mm outside their border: trimmed away, but a suspect if an edit in Rhino fails.
- **Preview showed a hole in the band while the file was fine:** `tessellate.brep_to_shape` finds the borders again by closest points, and beside a fold one landed on the wrong side, so the mesher dropped the largest surface. `_untangle` finds such points again from their neighbours; `_fill_lost` retries a surface on its own; a surface still missing is logged.
- **Edits checked with OpenCascade on this file:** cut in half and drilled hole right; 35 of 36 random balls/posts/cuts right. One post at the side of the band (-9.1, -1.6, -0.6) gave an invalid solid, and one ball at the bottom of the band gave a valid solid 0.23 mm3 off. **Not yet opened in real Rhino 5.**
- **Tried and dropped:** forcing the surface straight on past its border (cost up to 0.09 mm of accuracy on the metal); more rounds of seam refinement (tangles the seams; two is right).

### 0.0 Large-face NURBS, Rhino 5 by default (2026-12-28)

**The designer uses Rhino 5.** Files are Rhino 5 unless another version is picked (`DEFAULT_RHINO` in `app/main.py`). Rhino 5 has no SubD, so SubD is an opt-in checkbox shown only for Rhino 7/8. Sprues are out of scope: the designer removes them.

**"No lines at all" is not possible in Rhino 5 with any tool, paid or free.** A closed solid with 33 holes needs face edges, and Rhino stores and draws them. We make few, long ones, and hide the isocurves (`WireDensity = -1`).

**Method (`app/surface_fit.py`, the default; `layout="quads"` is the old route in 0.1):** split the smooth mesh into large regions -> unroll each one flat -> fit one trimmed bicubic B-spline per region -> join along shared seam curves -> closed Brep. No QuadriFlow, no new dependency. If it fails on a body, that body falls back to the quad grid with a quality note.

**Real ring, end to end (Rhino 5 file)**

| | Quad grid (0.1) | Large faces |
|---|---|---|
| Faces / edges | 2,653 / 6,657 | 152 / 621 |
| Total edge length | 3,029 mm | 902 mm |
| Largest distance to the smooth mesh | 0.31 mm | 0.020 mm |
| Largest seam gap, measured along the whole edge | not measured | 0.021 mm (99% of edges under 0.003 mm in a trial at the same settings) |
| Run time | about 20 min | about 3 min |
| File | 19.1 MB | 17.9 MB |

Checked with OpenCascade on the exact surfaces and trims in the file: one valid closed solid. Edits: cut in half, slab, two drilled holes, and 36 random balls/posts/cut posts over the ring all gave a valid solid with the right volume. One ball union at the bottom of the shank gave two solids (wrong) and is unexplained. **Not yet opened in real Rhino 5.**

**What made seams fail, and the rule each one led to**
- **Measure the gap between points, not at them.** Edges matched to 0.003 mm at their points and were up to 1.7 mm off between them. `_Seams.true_gap` samples the whole edge; `gap_max_mm` and edge tolerances use it.
- A flat picture whose border nearly touches itself makes the surface buckle: `_too_close` refuses it and the region is split.
- Smoothing pulled seams across small grooves or out of the area a surface covers: `_seam_line` and the checks in `Chart.set_trims`.
- Surfaces ran unsupported up to the seam: seam points are now fit data (`Chart.border`).
- Trims come from the flat picture, not closest-point search, which folds and tangles. `refine` adds points only where the gap is over 0.003 mm.
- Tried without benefit: rounding sharp mesh edges first, stiffer fitting, refitting neighbours to each other's slope.

**`tessellate.brep_to_shape` is not a fair check of these files.** rhino3dm does not expose 2D trims, so it re-projects edges and reports self-intersections that are not in the file. It is good enough for the viewer (up to about 0.3 mm off in small spots, not watertight).

**Also fixed:** SubD files now show their metal in the viewer (`parser._subd_mesh`).

**Open**
- Designer to open and edit the file in real Rhino 5.
- A few creased spots remain on seams (angle p99 16 deg, max 150 deg at tiny sharp features).
- Coarse input meshes give far more control points than needed (a 64x32 torus: 175,000).

### 0.1 Earlier the same day: quad-grid seam work (now `layout="quads"` and the fallback)

Section 7 below is the investigation that led here; where it disagrees with this section, this section is current.

**What changed**
- **`app/quad_layout.py` (new):** patch layout. Seams run only from extraordinary vertices (EVs) straight on until they meet another seam (motorcycle graph), so EVs sit at patch corners and every region is one multi-span bicubic face. Replaces the greedy `16x16` packer (`_pack_regular_faces`, `_uniform_clamp_matrix`: removed). Tubes that wrap onto themselves are cut automatically, so the torus fallback problem is gone.
- **One Brep edge per seam run** instead of one per quad (`_build_closed_brep`).
- **Tangent bug fixed:** `_build_halfedge` stores diagonal `opps[j]` between `ring[j-1]` and `ring[j]`, but the Catmull-Clark tangent mask assumed `ring[j]` and `ring[j+1]`. Every EV had a skewed tangent plane. `_smooth_extraordinary_twists` was masking this and is replaced by a least-squares solve (`fair_corner_twists`).
- **`app/subd3dm.py` (new):** writes the same surface as a single Rhino SubD (Rhino 7+), pure Python, no new dependency. Route `/api/download-mesh-subd/{job}`. Its limit surface is the fitted surface, because the shrinkwrap already solves for control points. Rhino draws SubD control edges as thin lines unless hidden per display mode.
- **Viewer:** on the Mesh -> NURBS tab, "Edges" draws the true face boundaries.
- **New stats:** `nurbs_edges`, `seam_length_mm`, `control_points`, `extraordinary_points`, `seam_angle_p99_deg`, `seam_angle_max_deg`, `subd_mb`.

**Measured on the same cached quad mesh (`qf_vf_px40_g40.npz`)**

| | Before | After |
|---|---|---|
| Brep faces | 9,280 | 2,424 |
| Brep edges | 46,864 | 6,060 |
| Quad edges with normals > 5 deg apart | 2,317 | 9 |
| File size | 43.3 MB | 12.7 MB |

**Real ring, end to end (`convert_3dm` on the current smoothed output, Rhino 7 files)**
- NURBS file: one valid, solid Brep, 2,653 faces, 6,657 edges, 3,029 mm of seams, seam angle p99 2.15 deg, max 13.6 deg. SubD file: one valid, solid SubD object. 25 stones kept in both.
- **Folded-quad failure fixed.** On this mesh none of the three QuadriFlow candidates met the quality gate; the best (`proxy40_s0`) had 154 folded quads, and shrinkwrap phase 4 left one, which aborted the job. `_repair_folded_quads` now solves for the corners of such a quad together (4 points moved, at most 0.07 mm). The integrity check was not loosened.
- **Surface accuracy (not fixed):** smoothed mesh -> NURBS p95 0.013 mm, p99 0.052 mm, max 0.277 mm; 59 spots exceed 0.05 mm. The two worst (about 1 mm wide) are near (-3.30, -3.38, 7.61) and (-1.76, -0.23, 8.63), before lay-flat. Most of the worst spots are beside folded QuadriFlow input quads, so the quad mesh is the place to look. 4 patches have inverted normal samples. The job reports these as quality notes.
- **Run time:** 1,207 s from scratch, of which about 18 min is QuadriFlow (three candidates, all below the gate). With the quads cached, the rest takes about 2 min.

**Tested and ruled out (do not repeat without a new reason)**
- **QuadWild-BiMDF (GPL-3):** built and run with 12 settings. 1,756-2,149 patches and 767-893 EVs, against 2,424 and 956 for QuadriFlow on the same ring; at equal density 19% fewer patches but about twice the p95 distance. "A few hundred faces" is not reachable: genus 33 alone forces about 256 valence-5 points.
- **Keeping original CAD faces where nothing changed:** 89% of the finished surface is within 0.02 mm of the raw CAD (805 faces), but with the new layout the estimated saving no longer justifies the trimming and blending work.
- **Exact OpenCascade union of all metal:** one-shot fuse returns a null shape; many touching pairs time out or give invalid results. Object 7 does not convert to a valid OCCT solid.
- **Running the QuadriFlow retry candidates in parallel:** each peaks at about 3.5 GB RAM.

**Open**
- Have the CAD designer open both files in real Rhino; only `rhino3dm` read-back has been verified.
- Remaining seams are concentrated in the castle row and heads.
- `mesh_to_nurbs` warnings do not yet gate on NURBS->mesh distance (the dent direction).
- Next for surface quality: untangle or re-mesh locally where QuadriFlow returns folded quads (see the spots above).

---

## 1. Quick-Start (Windows PowerShell 5.1 — no `&&` or `||`)

```powershell
# Setup (only if .venv is missing)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run full automated test suite (114 tests; several minutes, faster split over 3-4 terminals)
.\.venv\Scripts\python.exe -m pytest -v

# Run targeted audit + Mesh-to-NURBS tests (~2m18s, 16 tests)
.\.venv\Scripts\python.exe -m pytest tests/test_audit_fixes.py tests/test_mesh_to_nurbs.py -v

# Start local FastAPI server + Three.js viewer UI
# Use --reload-dir app so uvicorn does not burn CPU watching .venv/
.\.venv\Scripts\uvicorn.exe app.main:app --reload --reload-dir app --port 8000

# Standalone CLI Rhino version converter (Rhino 5 / 6 / 7 / 8)
.\.venv\Scripts\python.exe convert_3dm.py <file.3dm> --rhino 5 6
```

- **Browser note:** Always **hard-refresh (`Ctrl+F5`)** after editing `app/static/index.html` or restarting `uvicorn`.
- **Docker:** `Dockerfile` uses `python:3.11-slim` with `libgl1 libglib2.0-0 libgomp1`. (`pyQuadriFlow` bundles a Linux x86-64 ELF `ctypes_QuadriFlow.so`, not yet smoke-tested inside Docker.)
- **Dependencies (`requirements.txt`):** `rhino3dm>=8.0,<9` *(pinned `<9` because v9 broke `NurbsSurfacePointList` subscripting)*, `trimesh>=4.0`, `manifold3d>=2.5`, `cadquery-ocp` (OpenCascade / `OCP` + `vtk` 9.6), `numpy`, `scipy`, `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `pytest`, `httpx`, `psutil`, `networkx`, `pyQuadriFlow>=0.0.4` *(MIT; import name is capital `pyQuadriFlow`)*.
- **Tracked reference `.3dm` files (pushed in `3acc41f` per explicit user request):**
  - `DR100180SB-DCRG0366-LJ-R01084.3dm` — raw client ring (Rhino 5, `Millimeters`, 95 active + 1 hidden object, 63 Breps, 25 `InstanceReference`, 7 curves; 10 `Gem 01` blue sapphires `r=1.25 mm`, 15 `Gem 03` white diamonds `r=0.825–0.925 mm`).
  - `Ring V2.3dm` — expected visual reference (Rhino 5, `Millimeters`, 79 active objects: **54 triangle `Mesh`** metal parts + 10 `Gem 02` Breps + 15 block instances; **not** editable CAD).

---

## 2. Hard Product Requirements & Decisions

| Topic | Decision / Requirement |
|---|---|
| **Input format** | `.3dm` (Rhino 5/6/7, including "Save Small" files without cached render meshes). |
| **Output format (hard rule)** | Final file **MUST** be editable **`.3dm` NURBS polysurface** (`rhino3dm.Brep` with curved degree `(3, 3)` `ON_NurbsSurface` faces, valid, closed, solid, positive outward volume — **NOT** baked triangle meshes and **NOT** flat triangles from `Brep.CreateFromMesh`). |
| **Cached render meshes** | Not required in output `.3dm`. |
| **Metal merging** | Merge all metal into one closed solid, preserving gems, block instances, layers, materials, attributes, and `mm` units. |
| **Heights & grooves** | Big sapphire prongs (`Gem 01`): **`+2%` above crown** (`round(crown_h * 1.02, 2)` ≈ `0.45 mm` above girdle). White-diamond castle prongs (`Gem 03`): one dome each, `0.85 * crown_h` ≈ `0.25 mm` above girdle (see Section 0), **keeping narrow divider grooves deep and unfilled**. |
| **External APIs / cost** | Stay **100% open-source** right now (no Rhino.Compute, no Gemini API calls). `Rhino.Compute` (~`\$0.10`/vCPU-hr) remains the top commercial upgrade if approved later; Gemini Vision API key exists for optional semantic/QA/natural-language planning only (never raw 3D geometry/coordinates). |
| **Logging** | Keep `app/logging_setup.py` and backend progress logs intact. |
| **Latency** | Low-volume, on-demand; a few minutes per ring is acceptable. Note: ~16m 41s on `tmp_o3ofje5` happened because all 3 `QuadriFlow` retry candidates ran (not a hang/crash). |
| **Git hygiene** | Never commit `.venv/`, `.cache/`, `__pycache__/`, `.pytest_cache/`, or duplicate `.zip` archives. Always ask before committing/pushing. Note: `Tests_all/`, `Expected/Screenshot*.png`, and both sample `.3dm` files were explicitly requested and pushed (`3acc41f`, and `Tests_all/Meshtonurb3/` in this commit). |

---

## 3. Workflow Options & Licensing Summary

| Option | Status | Editable `.3dm` NURBS? | Cost / License | Notes |
|---|---|---|---|---|
| **Option 1: Surgical OpenCascade (`NURBS (OCCT)` tab)** | Built, opt-in unchecked checkbox (`app/nurbs.py`, `app/nurbs_polish.py`) | Yes — exact analytic OCCT `Brep` | Free (LGPL) | ~14 min on 62-part ring; merged only `10/62` parts, `rounded_edges=0` on vertical castle corners. Kept as fallback/comparison. |
| **Option 2: Unified SDF Mesh → `QuadriFlow` → Catmull-Clark → Packed Bicubic `ON_Brep`** (`Mesh (Smooth)` + `Mesh → NURBS` tabs) | **ACTIVE & CHOSEN** (`app/surface_polish.py`, `app/mesh_to_nurbs.py`) | **Yes** — closed solid degree `(3, 3)` `ON_Brep`, up to `16×16` `C²` multi-span faces | Free (MIT `pyQuadriFlow`, Apache 2.0 `manifold3d`, BSD `vtk`/`scipy`) | `Mesh (Smooth)` ~`80 s` at `0.036 mm` default; `Mesh → NURBS` `~1.8–5.5 min` (1 candidate) up to `~16 min` (3-candidate retry ladder). Visually acceptable with minor improvements remaining. |
| **Option 3: `Rhino.Compute` (Headless Rhino 8)** | Future commercial upgrade (not implemented) | **Yes** — native McNeel `Brep` / `SubD` / `.3dm` 5–8 | ~`\$0.10`/vCPU-hr + EC2 VM | Replaces both `mesh_to_nurbs.py` and `brep3dm.py`. Linux Docker Rhino.Compute is currently Rhino 9 Beta; Windows Server `m6i.large` (2 vCPU) requires Core-Hour Billing or AWS Marketplace AMI (on-demand ~`\$5.30–\$18/mo` at 1–500 rings/mo with `--idlespan` 5 min). |
| **Option 4: `Instant Meshes` (`wjakob/instant-meshes`)** | Top open-source remesher replacement candidate | Feeds same `mesh_to_nurbs.py` CC → Brep pipeline | Free (BSD-3-Clause) | Deterministic, faster, supports crease alignment + adaptive density — worth benchmarking directly against `pyQuadriFlow`. |
| **Option 5: Gemini Vision QA + Recipe Layer** | Future add-on | Semantic/planning/QA only | ~`\$0.01–\$0.02`/ring | Zone classification, macro before/after QA critic, retry logic, natural-language finishing controls. |

**Rejected alternatives:**
- **`AutoRemesher 1.2.0` (MIT):** `96` non-quads + `32` non-manifold edges on `metal_v4.obj`.
- **`vtkSurfaceNets3D` (`vtk 9.6.2`) pure-quad mode:** `51–57` non-manifold edges, `~44%` extraordinary verts (`val 3–9`), `84k–122k` quads at `0.10–0.12 mm`.
- **`OpenVDB` (`pyopenvdb`):** unreliable Windows / Python 3.13 pip wheels (replaced by `vtk` + `scipy`).
- **`MeshLib`** (paid commercial license) and **`PyMeshLab`** (GPL v3) — avoided.
- **`QuadriFlow` flags:** `minimum_cost_flow=True` hung `>300 s`; `preserve_sharp=True` worsened folds & max error (`0.8025 mm`); `adaptive_scale` and `aggresive_sat` are **ignored** by bundled `ctypes_QuadriFlow.dll`.
- **Direct `ON_SubD` binary encoding in `brep3dm.py`:** undocumented complex format; degree `(3, 3)` `ON_Brep` already opens cleanly in Rhino 5/6/7/8.
- **Note on `rhino3dm 8.35.0`:** has no `QuadRemesh`, `ToSubD`, `SubD.ToBrep`, or `Brep.CreateFromSubD`.

---

## 4. Current Codebase Architecture Map

| File | Key Role & Current Behavior |
|---|---|
| `app/main.py` | FastAPI server, thread-safe `_JOBS` (`_JOBS_LOCK` + `_ACTIVE_REFS` eviction protection), `_M2N_STATE`, atomic `api_start_mesh_to_nurbs`, persisted `lay_flat_xform.json` & `metal_ids.json`, `inv(lay_flat_xform)` applied to **preview copies only** so Original / Mesh / NURBS tabs & diamonds align while downloads remain flat on `Z=0`. Default **`smooth_voxel_mm=0.036`** (`_check_voxel`: `0` or `0.015–0.08`, `_check_sigma`: `0.01–0.5`), default `target_quads=60000` (`[4000, 90000]`). |
| `app/pipeline.py` | Orchestrator: loads `.3dm`, analyzes stone frames, trims/domes/extends/rounds beads, optional `drop_thin_strands`, calls `surface_polish.unify_and_smooth()` (passing `protect_meshes=[...PRONG]`). Routes `smooth_voxel_mm >= 0.032` (default `0.036`) to fast exact narrow-band **single-grid SDF** (`~80 s` vs `~466 s` tiled!), and `< 0.032` to canonical tiled SDF (`tile_mm=4.0`). Exports `_metal_ids` and `_lay_flat_xform`. |
| `app/surface_polish.py` | `Mesh (Smooth)` engine (visually approved in `Latest_5` and `sm1`–`sm9`). Canonical global `OutputOrigin` + integer `OutputWholeExtent` + `float64` polydata/bore/gem coords (fixed tile-seam opening to `0` diffs), `_SERIAL_VTK_LOCK` (fixes concurrent serial-tile corruption), `_ensure_outward`, `_unfold_triangles` (`>110°` decimation-inverted cap cleanup), `unprotected_prongs` reporting, `_groove_preserving_smooth()` (`sigma_mm=0.078`, `groove_sigma_mm=0.022`, gradient gate `|∇G_0.052| < 0.74`), `WindowedSinc(30, 0.04)`, `max_faces=360000`, `_repair_watertight()`. |
| `app/originals.py`, `app/shading.py` | Put untouched metal back onto its original CAD surfaces after smoothing; keep the true surface directions for the viewer and the mesh file (Section 0). |
| `app/mesh_to_nurbs.py` | `Mesh → NURBS` engine: isolated `pyQuadriFlow` worker (`ctypes_QuadriFlow.dll`/`.so`, fixed `free_mem(md)`, `timeout=360s`, `np.isfinite` guard, `with np.load`, `p.close()`), `_needs_qf_proxy`, `_build_qf_proxy` (`0.040 mm` exact-SDF + **groove-preserving `gauss_mm=0.018`, `groove_sigma=0.008`**), `_score_quad_mesh` (**bidirectional** `M→N` + `N→M` dent check, `df_neg`, `df_bad`, `q_short`, finite, closed 2-manifold, gate `n_max <= 0.15`), 3-candidate ladder (`proxy40_s0 → proxy45_s0 → raw_s0`), `lay_flat_xform` un-rotation before `QuadriFlow`, Phase 1 constrained untangle/re-projection, Phase 2 tangential equalization, Phase 3 tangential-only inverse-limit shrinkwrap (no `0.05 * lap_n` shrinkage), Phase 4 outward-planarizing untangle, Jacobian-guarded `_smooth_extraordinary_twists`, `_count_inverted_patches`, exact mirror-symmetric `_cc_tangent_weights`, Boehm clamping `_uniform_clamp_matrix`, `16×16` `C²` multi-span packing, atomic `.part`+`os.replace` writes, mandatory `.3dm` readback verification, hard integrity gates (`valid`, `solid`, `positive_volume`, `flipped_quads == 0`, `0` missing shells). |
| `app/static/index.html` | Three.js `0.160.0` side-by-side viewer (`Mesh (Smooth)`, `Mesh → NURBS`, `NURBS (OCCT)`), Shape Check (Matte / Curvature / Zebra / Distance-to-ref, Cross-section, Close-up, Measure, Parts list). Fixed camera sync (`copyCamera` / `syncViewOnce`), job-scoped timers / abort / generation guards, Rhino 8 option, `flipped_quads` / `M→N` / `quality_warnings` display, and **Identify Parts ghost-selection fix** (`picked = null` at lines `735`, `1215`, `1334`, and `1456`). |
| `app/parser.py`, `app/exporter.py`, `app/rhino_version.py`, `app/logging_setup.py`, `app/resources.py` | Full-coverage cached Brep check, unit validation (`Decimeters` / `Yards` / `Mils`), atomic `.part` exports, Rhino `5/6/7/8` re-save & readback, closed-stdout-safe logging, RAM-based worker sizing via `psutil`. |
| `app/geometry_engine.py`, `app/analysis.py`, `app/trimmer.py`, `app/extend.py`, `app/tessellate.py`, `app/preview.py`, `app/compare.py` | Stone-frame fitting, prong height/roundness recommendations, `manifold3d` trimming/doming/Taubin smoothing, extension/bead rounding/thin-strand filter, OCCT tessellation for Save Small files, preview payloads, reference alignment/heatmap (`compare.py` still wired to OCCT only). |
| `app/nurbs.py`, `app/nurbs_polish.py`, `app/brep3dm.py` | Legacy opt-in `NURBS (OCCT)` pipeline + custom openNURBS binary Brep encoder (reused by `mesh_to_nurbs.py` to write real degree `(3, 3)` `ON_Brep` solids). |
| `tests/` | **114 tests** (`test_originals.py`: original surfaces and true shading; `test_audit_fixes.py` has 12 regression tests covering serial-tile thread safety, shell accounting, dual-diagonal flatness, quad allocation, parser units & partial Brep, sigma/Rhino 8, manifest/readback, `lay_flat` preview alignment, `_unfold_triangles`, `NaN` rejection & proxy detection, `smooth_voxel_mm=0.036` default, and `_score_quad_mesh`). |

---

## 5. Complete Chronological History (`5a10188` → Present)

1. **`5a10188` → `96f50d8` (`checkpoint-occt-v1` on `handoff/context-and-images`):** Fixed 8 baseline audit bugs, added `app/nurbs_polish.py` + `app/logging_setup.py`; OCCT valid closed solids `14/28 → 27/28`.
2. **`55ed1f9` (`Version 1.0`):** Built `app/surface_polish.py` exact narrow-band SDF mesh smoother, bore (`0.020 mm`) / retainer (`0.52 * crown_h`) handling, per-layer heights, `blend` default **on**. Resolved `Latest_1`–`Latest_3`.
3. **`57aab67` (`Version 1.0.1`):** Added `_groove_preserving_smooth()`, `+2%` sapphire prong heights (`Gem 01`: `0.49 → 0.45 mm`), protected shared prongs via explicit `static_meshes`, opt-in `drop_thin_strands`. **User approved `Mesh (Smooth)` in `Latest_5/235420.png`.**
4. **`2f68486` (`Version 1.0.2`):** Fixed 4 OCCT bugs (`_try_fuse`, `skipped_fuse`, `_polish_isolated` timeout, `0.76 * R` cutter) and shipped **Option 2 `Mesh → NURBS`** (v1 `28k` → diagnosed `Tests_all/Meshtonurb1/` → upgraded to v2 `60k`, `16×16` `C²` packing, 4-phase shrinkwrap, twist smoothing: `folded 101 → 0`, `M→N p95: 29.7 → 10.1 µm`, `46.78 MB`, `109 s`).
5. **`1fd83cd`..`e1551d8` (team commits):** Prong protection from retainer trim (`1fd83cd`), `0.02 mm` tiled SDF + `_repair_watertight` + download buttons (`819e80d`), immediate `"preparing…"` `#dlMeshNurbs` + fast async test (`e08aa24`), lattice offset + adaptive `max_input_tris` (`93b058e`), UI timer & label polish (`e1551d8`).
6. **`26550cc` (Audit & integrity fixes):**
   - Fixed canonical global tile-seam discretization (`OutputOrigin` + integer `OutputWholeExtent` + `float64`, `0` boundary diffs), added `_SERIAL_VTK_LOCK`.
   - Added explicit shell accounting (refuse to discard open main shell), `_ensure_outward`, `_unfold_triangles`, `unprotected_prongs` reporting, `dual-diagonal` quad flatness check.
   - Added bidirectional deviation reporting, mandatory `.3dm` readback verification, hard integrity gates (`valid`, `solid`, `positive_volume`, `flipped_quads == 0`, `0` missing shells), atomic `.part`+`os.replace` writes.
   - Fixed `lay_flat_xform` preview alignment (`inv(lay_flat_xform)` on preview copies only), Rhino 8 archive export, parser unit/partial-Brep guards, `with np.load` / `p.close()` cleanup, UI timers/abort/generation guards.
7. **`3acc41f` (`Tests_all/Meshtonurb2/` investigation & fixes + pushed assets):**
   - Diagnosed all 18 paired screenshots (`s1`–`s9` / `sm1`–`sm9` on `tmpwi668sbs`) and ran 19+ controlled `pyQuadriFlow` benchmarks (see Section 6.1).
   - Changed default `smooth_voxel_mm` **`0.02 → 0.036`** (`5.8×` faster smooth mesh: `~466 s → 80.4 s`, `p50=0.0009 mm / p95=0.0084 mm / max=0.0513 mm` vs `0.020 mm`, `<0.02 mm` micro-edges `2,514 → 551`, `asp>50` slivers `62 → 24`).
   - Added `_needs_qf_proxy`, `_build_qf_proxy`, `_score_quad_mesh`, `np.isfinite` guard, 3-candidate ladder (`proxy40_s0 → proxy45_s0 → raw_s0`), Phase 1 constrained re-projection, Phase 3 tangential-only (removed `0.05 * lap_n` shrinkage), Jacobian fold-guard in `_smooth_extraordinary_twists`, `_count_inverted_patches`.
   - Added 3 regression tests (`tests/test_audit_fixes.py`); full suite **`77 passed, 443 warnings` (`191.56s`)**. Pushed `Tests_all/`, `Expected/Screenshot*.png`, both `.3dm` files, and `HANDOFF_V2.md`.
8. **Current commit (`Tests_all/Meshtonurb3/` review & fixes):**
   - Inspected all 14 paired screenshots (`s1`–`s7` red-circled NURBS vs `sm1`–`sm7` smooth mesh) against exact run `tmp_o3ofje5` (see Section 6.2).
   - **Fixed Identify Parts ghost-selection bug** in `app/static/index.html` (`picked = null` at lines `735`, `1215`, `1334`, `1456`).
   - **Reduced `_build_qf_proxy` pre-blur** in `app/mesh_to_nurbs.py`: `gauss_mm` **`0.040 → 0.018 mm`**, `groove_sigma_mm=min(0.008, gauss_mm * 0.5)` (and call site in `_quad_remesh`).
   - **Added reverse `N→M` dent scoring & gate** in `_score_quad_mesh`: sampled closest-point `Q → ref` (`n_p99`, `n_max`), penalty `max(0.0, n_max - 0.10) * 400.0 + (m_p99 + n_p99) * 400.0`, and gate `n_max <= 0.15` so sunken dents (`s1`/`s3`) are rejected during candidate selection.
   - **Verified:** `node --check` on `app/static/index.html` `<script type="module">` (`74,312` chars, **`exit=0`**); `pytest tests/test_audit_fixes.py tests/test_mesh_to_nurbs.py -v` (**`16 passed, 221 warnings in 137.94s`**).
   - **Committed & pushed** `HANDOFF_V2.md`, `app/mesh_to_nurbs.py`, `app/static/index.html`, and `Tests_all/Meshtonurb3/` (14 PNGs).

---

## 6. Exact Technical Findings & Rejected Experiments

### 6.1 Proven `pyQuadriFlow` Ceilings (from `Meshtonurb2` / 19+ Controlled Runs)
- **`out.3dm` is NOT secretly noisy:** `tmpwi668sbs\out.3dm` (`0.020 mm`) was smoother (`|lap_n| p50=0.00158 mm`) than `out_v4.3dm` (`0.00172 mm`). Local `asp > 10` slivers didn't correlate with bad patches (`spread p50=6.9°` vs `9.7°`), though `0.020 mm` decimated ~10× had `4.5×` more `<0.02 mm` edges (`2,514` vs `563`) and sharp creases (`57°–110°`) at the `x=±8.93` shoulder step.
- **Flag bugs:** `flag_adaptive_scale` and `flag_aggresive_sat` are **ignored** by bundled `ctypes_QuadriFlow.dll` (bit-for-bit identical output on `seed=0`).
- **Timeouts & `NaN`:** `100k` quads timed out `>300 s`; generic 3D rotation `(23°, 17°, 31°)` returned `NaN` vertices (now rejected by `np.isfinite`).
- **`1e-6 mm` (`1 nm`) chaotic instability:** two identical `360k`-tri proxies (`px_tm` vs `px_vf`, `dims=[470, 239, 456]`, max diff `4.76e-7 mm`) jumped between **`Q=62,266, df_neg=44, m_max=0.145 mm (score=173.3)`** and **`Q=52,577, df_neg=141, m_max=1.329 mm (score=1269.1)`**. Across 19 runs: only ~4 hit the clean basin on the first try; 3 returned non-manifold/open edges, 1 returned `NaN`, 2 timed out, and 9 hit `105–311` folds / `0.58–1.92 mm` missing holes.
- **Rejected smoothing/shrinkwrap experiments:**
  - **Global / adaptive biharmonic (`LᵀL`):** uniform `lam=2.0` cut `dih>35°` `1,538 → 731` and `spread>25°` `7,221 → 2,536`, **but** flattened `0.15 mm` castle grooves `0.181 → 0.116 mm`; ref-mesh curvature-adaptive `LᵀL` left grooves at `0.134–0.137 mm` when `QuadriFlow` had already bridged them.
  - **`V3 GROOVE-RAY SW` (`vtkOBBTree` normal-ray shrinkwrap):** tested on cached `qf_vf_px40_g40.npz`; lifted mean groove depth only `0.176 → 0.180 mm` (`<0.15`: `9 → 8/28`) while regressing inverted patch interiors **`6 → 16`** (`>120°`: `1 → 5`). **Abandoned.**

### 6.2 Exact `Meshtonurb3` Red-Circle Defect Map (`tmp_o3ofje5`)
Timestamps: `out.3dm` `10:39:07` → `out_mesh_nurbs.3dm` `10:55:48` (**`16m 41s`** — all 3 candidates ran because none passed the strict gate, then fell back to the best *bad* run before `N→M` dent scoring existed).
Stats: `ms edges <0.02=568` (confirms `0.036 mm` default ran), `Q≈57,878 → 9,146` Brep faces, `valid=True, solid=True`, `vol=233.89` (mesh `234.31`), `M→N p50/p95/p99/max = [0.0016, 0.0126, 0.0470, 0.2091]` (`784 >0.08`), `N→M p50/p95/p99/max = [0.0003, 0.0037, 0.0146, 0.2762]` (`133 >0.08`).

| Screenshot | Defect | Exact 3D Coordinate (orig frame) | Measured Root Cause |
|---|---|---|---|
| **`s1`** vs `sm1` | Sharp V-notch dent below first blue sapphire | `(-8.43, -3.27, -0.23)` (`N→M=0.2762 mm`, 59 verts) | `out.3dm` is smooth (`dih max=29.7°`); `NURBS` sank `0.276 mm` (`45.9°`, `11` edges `>35°`). |
| **`s2`, `s7`** vs `sm2`, `sm7` | Dented/rough lower-left shoulder strip | `(-8.93, 0.25, 0.01)` & `(-8.73, -0.99, -2.53)` (`M→N=0.172–0.192 mm`, `N→M=0.091 mm`) | Shoulder step corner (`88.4°` max dihedral in `out.3dm`) + bad `QuadriFlow` candidate. |
| **`s3`** vs `sm3` | Pinched thin strut neck | `(-3.55, 0.48, 7.98)` (`N→M=0.2168 mm`, 74 verts; `M→N=0.169 mm`) | `out.3dm` is smooth (`dih max=28.5°`); `NURBS` pinched `0.217 mm` (`54.7°`, `24` edges `>35°`). |
| **`s4`, `s5`, `s6`** vs `sm4`–`sm6` | Vanished white-diamond castle grooves | Worst `gap#6` `(1.05, -1.36, 9.28)`: `0.276 → 0.075 mm`; `gap#5`: `0.273 → 0.076`; `gap#0`: `0.249 → 0.061`; `gap#4`: `0.249 → 0.064` | **`13/28` grooves `<0.15 mm`** (`mean=0.158` vs `0.252 mm` mesh). Partly `gauss_mm=0.040` pre-blur (now `0.018`), partly `~0.12 mm` uniform quad Nyquist limit. |

**Clean `QuadriFlow` baseline comparison (`qf_vf_px40_g40.npz`, `Q=62,266, df_neg=44`):**
- `N→M`: `p50/p95/p99/max = 0.0003 / 0.0030 / 0.0097 / 0.0611 mm` (**`0` verts `>0.08 mm`**).
- `s1 >35°` edges: **`11 → 1`** (`max 38.1°`); `s3 >35°` edges: **`24 → 4`** (`max 44.5°`).
- `M→N`: `p95=0.0104 mm`, `p99=0.0319 mm`, `pinv=6`, `dih max=124.4°` (`>120°: 1`).

---

## 7. #1 Active Problem — CAD Reviewer Feedback: Dense NURBS Seam Lines (Evaluated 2026-12-28)

> **Status:** **Investigated and measured only — NO production code changed** (trial edits were reverted back to clean `3bdd03b` per user request; clone of `quadwild-bimdf` in scratch was cancelled). Everything under **7.4** is listed strictly as **potential fixes/hypotheses to benchmark**, not guaranteed outcomes.

### 7.1 What the CAD Reviewer Saw (Rhino Screenshot)
- **Main complaint (real CAD blocker):** The ring body is covered in a dense patchwork of **green rectangular NURBS Brep surface seams** (`ON_BrepFace` edges) — *not* flat triangle polygons. In Rhino, that hurts `FilletEdge` / `Boolean` stability, clutters reflection inspection, and makes models heavier/slower to edit.
- **Direct visual inspection of the uploaded Rhino screenshot** (`media_1798460408451_30a88c6c.jpg`, close-up with a Google Meet overlay):
  - **Left smooth shank:** Clearly shows **brickwork of rectangular `16×16` and skinny `1×16` / `1×N` strips** running across a completely smooth regular region with zero visible EVs.
  - **Middle / right scalloped castle rail around 2 round azur holes:** Azur holes look round and the horizontal strut looks clean, **but** the rail has dense irregular `1×1` patches hugging scattered extraordinary vertices (`EVs`) plus wavy/bumpy shaded castle walls (matching `s4`/`s5`/`s6`).
  - **Separate unconfirmed note from the independent agent's brief:** Mentioned "three red-circled leftover protruding sprues/bridges/tags" and sacrificial raised size tags (like `12`) on pins inside the shank. **That was NOT visible in `media_1798460408451_30a88c6c.jpg`** — confirm the exact circled screenshot with the user/CAD reviewer before writing any deletion logic.

### 7.2 Exact Verified Measurements (Actual Disk Data)

**A. Face-span breakdown of `tmp_o3ofje5/out_mesh_nurbs.3dm` (`3bdd03b`-era output, `9,146` faces, `43,952` edges, `57,830` verts):**
- **`1×1` single faces:** **`5,606` (`61.3%`)**
- **`1×N` skinny slivers:** **`2,736` (`29.9%`)** — including **`861` of `1×2`**, **`566` of `1×16`**, **`343` of `1×3`**, `186` of `1×4`, `156` of `1×5`, `117` of `1×6`, `112` of `1×7`, `77` of `1×8`, `60` of `1×9`, `51` of `1×10`
- **`2×N` strips:** **`438` (`4.8%`)** — including `132` of `2×16`, `66` of `2×2`, `59` of `2×3`
- **`≥3×3` grids:** **only `366` (`4.0%`)**
- **Takeaway:** **`91.2%` (`8,342/9,146`) of all faces are `1×1` singles or `1×N` slivers!**

**B. Why it happens — TWO separate root causes measured on `qf_vf_px40_g40.npz` (`V=62,202, Q=62,266`):**
1. **Our greedy `pack_max = 16` raster packer in `app/mesh_to_nurbs.py` (`_pack_regular_faces`):**
   - Hard-caps every sheet at `16×16`, shoots blindly along arbitrary `fi0`'s `+u` edge, hits earlier strips sideways, and strands **`2,024` completely regular all-valence-4 quads as `1×1` singles** plus **`2,947` `1×N` slivers** (including the `1×16` brick walls on the smooth left shank!).
   - In a **scratch-only** comparison (`pack16` vs `multipass(128)`, keeping exact `C²` geometry to `1.58e-16`), `pack128` yielded `faces: 9,280 → 4,999 (-46.1%)`, `edges: 46,864 → 20,229 (-56.8%)`, `size: 43.35 → 21.99 MB (-49.3%)`, `extra_reg 1×1: 2,024 → 173`, `1×N slivers: 2,947 → 473`, single patches up to `66×91`, `66×77`, `39×128`, and passed `IsValid=True, IsSolid=True` across Rhino 5/6/7/8. *(Caveat: a pure EV-free `40×24` torus wrapped completely around itself, failed the unique-vertex check, and fell back to `960` singles — periodic wrap trimming MUST be fixed before shipping any `pack128` packer.)*
2. **Scattered `QuadriFlow` extraordinary vertices (EVs):**
   - `qf_vf_px40_g40.npz` has **`956` EVs (`1.54%`)**: **`350` valence-3 + `606` valence-5** (`4,080` outgoing EV half-edges).
   - Euler characteristic check: `sum(4 - val) = 350 - 606 = -256` (`genus = 33`, forced by the 25 azur holes + inner shank + gallery arches). That means **~`700` of the `956` EVs (`73%`) are unnecessary cancelling `+1 / -1` dipole pairs** scattered by `QuadriFlow`.
   - Those `956` EVs force **`3,478` faces (`5.59%` of quads, and `~70%` of the `4,999` faces even after `pack128`!)** to remain `1×1` singles under our uniform `C²` cubic B-spline scheme.

**C. Codebase & toolchain facts verified for a new agent (2026-12-28):**
- **`app/brep3dm.py`:** Pure Python openNURBS binary encoder decoded via `rhino3dm.CommonObject.Decode` (does **NOT** wrap C++ `openNURBS`). `_surface_record(rational, orders, counts, cvs, ku, kv)` encodes per-face `orders`, so **mixed degree `(3,3)` / `(4,4)` / `(5,5)` inside one `ON_Brep` is structurally supported** (shared 3D `c3` edge curves would need exact degree elevation + Rhino 5/6/7/8 readback verification).
- **`rhino3dm 8.35.0` `SubD` bindings:** `SubD` exists (`Decode`, `Encode`, `Subdivide`, etc.), **but** there is **NO** `AddVertex` / `AddEdge` / `AddFace` / `CreateFromMesh`, **NO** `File3dm.Objects.AddSubD`, and **NO** `Brep.CreateFromSubD`. Pure-Python `ON_SubD` export would require reverse-engineering an undocumented binary format (risky); a tiny MIT-licensed C++ `openNURBS` CLI (`ON_SubD::CreateFromMesh`) would be much cleaner if ever desired.
- **Shrinkwrap target (`app/mesh_to_nurbs.py`):** `_shrinkwrap_limit` **already** projects onto the untouched `src_m` (`out.3dm`), **NOT** onto the `0.040–0.045 mm` SDF proxy.
- **Artifact removal (`app/extend.py`):** Only `loose_parts()` (unattached parts, `gap_mm=0.1, max_share=0.05`, skips `PRONG`) and opt-in `thin_strands()` (hair-thin stray wires `< 0.10 mm` thick, `< 0.05 mm³`). **No detector exists for *attached* sprues, bridges, or raised size tags (like `12`) on pins inside the shank.**
- **Local Windows C++ toolchain:** `CMake` (`C:\Program Files\CMake\bin\cmake.exe`), `git`, `g++` (`C:\msys64\ucrt64\bin\g++.exe`), and **Visual Studio 2022 BuildTools** (`C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools`) are installed (`ninja`, `cl`, `msbuild` are not on default `PATH` — use VS generator or Developer Prompt).
- **Pre-exported benchmark mesh in scratch:** `ring_out.obj` (`V=179,936, F=360,000, wt=True`, exported from `tmp_o3ofje5/out.3dm`) sits in conversation `c0f101a3` scratch `qw_bench/ring_out.obj`.

### 7.3 Evaluation of the Independent Agent's Brief
- **Confirmed right / high value:**
  - The CAD seam-density diagnosis is 100% real and explains why `FilletEdge`/`Boolean`/inspection/Rhino speed suffer.
  - **`QuadWild-biMDF` (`cgg-bern/quadwild-bimdf`) is likely a stronger candidate than `Instant Meshes`:** web-verified that `Instant Meshes` outputs **quad-dominant** meshes by default and its pure-quad mode (`-d`) just applies a subdivision split pass that quadruples face count (still scatters poles, no macro-patch layout). `QuadWild-biMDF` uses open-source `libSatsuma` (`-DQUADRETOPOLOGY_WITH_GUROBI=OFF -DSATSUMA_ENABLE_BLOSSOM5=0`, no Gurobi needed) and outputs an explicit coarse patch layout (`_rem_p0.obj` / `.patch`).
  - Macro-patch `ON_NurbsSurface` packing (1 macro 3D edge curve per shared macro-patch side, eliminating split sub-trims) attacks the root seam complaint directly.
  - Passing groove polylines as `.sharp` alignment hints is worth exploring (keep surfaces smoothly rounded, not razor-sharp `C⁰` creases).
  - `rhino3dm` `SubD` API caveat is 100% accurate.
- **Overstated / inaccurate / poor fits in that brief:**
  - *"Project shrinkwrap onto un-smoothed original mesh"* — `mesh_to_nurbs.py` **already** projects onto `src_m` (`out.3dm`); projecting onto the raw pre-SDF CAD Brep would re-introduce un-blended joins and bore intrusions unless zone-masked.
  - *"Skip SDF proxy on clean regions"* — `raw_s0` is already fallback candidate #3; `pyQuadriFlow` failed worse on raw `out.3dm`. Only worth re-testing **after** changing remesher.
  - *"Use `OpenVDB` (~0.015 mm)"* — poor fit on Windows / Python `3.13.7` (no reliable `pyopenvdb` pip wheels); only reconsider on Linux Docker.
  - *"Pass an arbitrary curvature sizing field (`0.05–0.07 mm` vs `0.4–0.8 mm`) into `QuadWild-biMDF`"* — documented `QuadWild-biMDF` config files expose **global** `remesh_edge_length`, `scaleFact`, `alpha`, and `sharp_feature_thr` / `.sharp`, **not** a plug-and-play per-vertex custom sizing-field map.
  - *"Face count drops from ~9,000 to a few hundred"* — likely optimistic for a genus-33, 25-hole scalloped multi-row ring (still expect potentially **`~500–2,000+` patches**, though far cleaner than `9,146`).
  - *"Bicubic `(3,3)` cannot achieve exact `G¹` around an EV"* — slightly imprecise (split/reparameterized Peters bicubic schemes exist); the practical suggestion to elevate only the EV 1-ring to `(4,4)` / `(5,5)` is still sound.
  - *"Three red-circled sprues/tags"* — not shown in the uploaded screenshot; verify before acting.
  - **GPL-3.0 nuance:** `QuadWild-biMDF` is GPL-3.0 (and disable `BLOSSOM5` due to restrictive research license). Server-side CLI invocation typically avoids triggering GPL source disclosure for a hosted SaaS (unlike AGPL), *whereas bundling/distributing binaries to clients carries GPL obligations* — confirm legally before external distribution.

### 7.4 Potential Fixes to Evaluate & Benchmark (Not Finalized — Treat as Hypotheses)
1. **Potential quick win — Fix `_pack_regular_faces` (pure Python, zero new deps):**
   - Replace `pack_max = 16` greedy raster growth with a multi-pass area-vs-perimeter packer (`max=128`, with **proper periodic-wrap trimming** so EV-free tori don't fall back to singles!).
   - *Expected upside (already seen in scratch on `qf_vf_px40_g40.npz`):* ~`9,280 → ~5,000` faces, `~46.9k → ~20.2k` edges, `~43.4 → ~22.0 MB`, eliminates `1×16` shank brickwork. *Limitation:* does **not** remove `QuadriFlow`'s `956` EVs (`3,478` EV-touching `1×1` faces) or castle-rail dents/waviness.
2. **Potential edge cleanup — Merge contiguous shared `ON_BrepEdge` runs:**
   - Where two packed faces share a contiguous straight strip of `k` edges, emit **1** multi-span `ON_BrepEdge` instead of `k` sub-edges to remove seam vertex ticks and trim edge counts further.
3. **Potential main remesher upgrade — Benchmark `QuadWild-biMDF` CLI (isolated in scratch first!):**
   - Build `cgg-bern/quadwild-bimdf` using VS 2022 BuildTools (`-DQUADRETOPOLOGY_WITH_GUROBI=OFF -DSATSUMA_ENABLE_BLOSSOM5=0`) — note recursive submodule cloning includes `libs/eigen`, which can take several minutes. Use shallow clones or local Eigen if slow.
   - Run on `qw_bench/ring_out.obj` (try clean `alpha` / `remesh_edge_length` / optional `.sharp` groove alignment hints) and compare against `pyQuadriFlow`: EV count (`956 → ?`), macro-patch count (`9,146 → ?`), all 28 `Gem 03` groove depths, `s1`/`s2`/`s3`/`s7` dents, and runtime.
   - *If* `QuadWild-biMDF` wins, evaluate **macro-patch `ON_NurbsSurface` packing** directly from its patch layout (potential biggest drop in Rhino seams).
4. **Potential Phase-2 continuity / surface-fairness upgrades:**
   - EV 1-ring elevation to **`(4,4)` or `(5,5)` exact `G¹` patches** (Peters / Loop-Schaefer-style, leveraging `brep3dm.py`'s existing per-face `orders` support + exact degree-elevated shared `c3` edges).
   - Localized 1× Catmull-Clark refinement around narrow `0.15 mm` castle grooves / shoulder steps if uniform quad density stays too coarse.
5. **Potential Rhino 7/8 dual-export:**
   - Optional `ON_SubD` export alongside default `ON_Brep` via a tiny MIT-licensed C++ `openNURBS` CLI (`ON_SubD::CreateFromMesh`) — only worth building if a C++ toolchain is already introduced for `QuadWild-biMDF`.
6. **Potential commercial alternative (if client approves `~\$0.10`/vCPU-hr):**
   - **`Rhino.Compute`** (`ShrinkWrap → QuadRemesh → ToSubD → ToNURBS` + native `.3dm` I/O), which would replace `mesh_to_nurbs.py`, `brep3dm.py`, remesher licensing, and custom `G¹` math.
7. **Potential attached sprue/tag cleanup (blocked on screenshot):**
   - Ask the CAD reviewer for the exact screenshot circling the 3 protruding sprues/tags (and confirm whether the inner-shank square peg / `12` tag is junk or design intent). Consider flag-and-confirm rather than blind auto-deletion.

### 7.5 Deferred Minor Items (Do After Seam Density)
- Prong rounding / heights tweaks, fresh end-to-end `DR100180SB` run checking `3bdd03b`'s `gauss_mm=0.018` + `n_max <= 0.15` edits, browser `Ctrl+F5` check of Identify Parts fix, full `pytest -v` (77 tests), pinning `numpy < 2.6`.
- `app/compare.py` wired to `Mesh → NURBS` (reusing `lay_flat_xform`), binary progressive preview instead of `~8–10 MB` base64 JSON, SQLite job store + single heavy worker, Linux Docker smoke test for `ctypes_QuadriFlow.so`, other ring styles (solitaires, eternity bands, bezels, knife-edges, channel baguettes, engravings, inch/cm, Save Small), manufacturing checks (finger bore circularity, min wall thickness, post-NURBS gem seat check, alloy-density weight).

---

## 8. Screenshot Folders & Local Diagnostic Artifacts

### Tracked Repo Screenshot Folders
- `Current/` (8 JPEGs) — original baseline defects.
- `Expected/` (5 JPEGs + 2 PNGs) — target Ring V2 look.
- `Tests_all/Latest_1/` (3 PNGs), `Latest_2/` (6 PNGs), `Latest_3/` (10 PNGs), `Latest_4/` (2 PNGs), `Latest_5/` (3 PNGs; `235420.png` = approved `Mesh (Smooth)`).
- `Tests_all/Meshtonurb1/` (12 PNGs) — `v1 (28k)` defects (twisted strut, ripples, uneven castle ridges).
- `Tests_all/Meshtonurb2/` (18 PNGs: `s1`–`s9` / `sm1`–`sm9`) — `tmpwi668sbs` paired comparisons that drove `3acc41f`.
- `Tests_all/Meshtonurb3/` (14 PNGs: `s1`–`s7` / `sm1`–`sm7`) — `tmp_o3ofje5` red-circled paired comparisons fixed in `3bdd03b`.

### Local Diagnostic Files (Outside Repo, Read-Only Reference)
- Conversation `c0f101a3-e9bd-435d-9f92-24ee274ac93e` scratch dir (`C:\Users\Aangir Doshi\.gemini\antigravity\brain\c0f101a3-e9bd-435d-9f92-24ee274ac93e\scratch\`):
  - `diag2/qf_vf_px40_g40.npz`, `diag2/mesh_orig.ply`, `diag2/out_v4_mesh.ply`, `diag2/qf_m36_prot_60k.npz`, `verify_final/final_verified_cmp.png`, `diag2/old_vs_curr_cmp.png`, `diag2/after_e2e_cmp.png`.
  - `qw_bench/ring_out.obj` (`360k`-tri clean outward mesh exported from `tmp_o3ofje5/out.3dm`), `qw_bench/b_pack16.3dm` (`43.35 MB`, `9,280` faces), `qw_bench/b_pack128.3dm` (`21.99 MB`, `4,999` faces) + `_r5/_r6/_r7/_r8.3dm`.
  - *(Incomplete cancelled clone `quadwild-bimdf/` may exist in scratch — safe to delete or replace.)*
- Prior conversation `403e2cb7-36de-4ec8-9241-3652b8d92658` scratch dir: `renders_v4/out_v4.3dm`, `diag_m2n1/out_v4_60k_v2.3dm` (`46.78 MB`).
- Live `%TEMP%` run folders: `tmp_o3ofje5` (`Meshtonurb3`), `tmpwi668sbs` (`Meshtonurb2`).
