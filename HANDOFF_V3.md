# GlamShot ring finisher: handoff V3 (2026-12-30)

For the next Claude Code session. Read this file first. It covers both branches and is current. Older files:

| File | Use it for |
|---|---|
| `HANDOFF_V2.md` | Full engineering log. It differs per branch: on `version1.0` see Section 0, on `version2.0-multisolid` see Section 00. Its header ("current priority") and Section 7 are history. |
| `AGENTS.md` (loaded automatically) | Basic description. Outdated in places: test counts, "open questions", and the Rhino.Compute recommendation. Where it disagrees with this file, this file is right. |
| `CONVERSATION_HANDOFF.md` | History from the first laptop. Rarely needed. |

**Contents:** 1 Goal and rules · 2 Open problems: two comments and one fault · 3 Git state · 4 Branch `version1.0` · 5 Branch `version2.0-multisolid` · 6 What worked and what failed · 7 Key facts · 8 Run, test, measure · 9 What to do next · 10 Open questions

---

## 1. Goal and rules

**Goal.** A raw ring CAD file (`.3dm`) goes in, a finished ring comes out that is so close to final that the CAD designer only reviews it or makes small edits. Hours of handwork should become minutes. The software will later be sold to several people.

**What "finished" means:** prongs cut to height with round tips, sharp edges softly rounded, parts running smoothly into each other, stones in clean seats, holes under the stones clean, and everything that was already smooth left exactly as it was.

**What the user has decided**

| Topic | Decision |
|---|---|
| Rhino version | The designer uses **Rhino 5**. It is the default output. The user never changes that setting. |
| Editable | The most important property. The output must be NURBS solids that Rhino 5 can cut, drill and join. Never only a triangle mesh. |
| Lines on the body | As few and as long as possible. "No lines at all" is impossible in Rhino 5 with any tool; the user was told this. |
| Untouched surfaces | Faces that are plain and smooth in the CAD file must come out exactly as they were, without roughness. |
| Edits wanted | Mostly: soften sharp edges ("two faces merged with a smooth curve") and trim prongs. Everything else stays. |
| Out of scope | Sprues, removing the size tag inside the band, engraving the logo. |
| Tools | Stay open source. A Gemini API key can be paid for if it helps. Rhino.Compute only if it is really valuable. |
| Help at the start | A person or an AI call may help in the first step if the result gets better. |
| Commits | Commit and push only when the user asks. Never commit `.venv/`, `.cache/`, `__pycache__/`, `.pytest_cache/` or duplicate `.zip` files. |

**How the user likes to work:** plain, short language; results first; honest about what was not checked. They test by opening the file in Rhino and sending screenshots.

**Test files** (in the project folder)
- `DR100180SB-DCRG0366-LJ-R01084.3dm`: the raw ring. 63 metal parts, 25 stones: 10 blue ones (layer `Gem 01`, radius 1.25 mm) and 15 white ones (layer `Gem 03`, radius 0.825 to 0.925 mm). The ring's axis is the y axis, up is +z.
- `Ring V2.3dm`: the same ring finished by hand by the designer. It is made of meshes. It is the reference for the look, not for the file type.
- `Current/`, `Expected/`: early pictures of the problems and of the wanted look.

---

## 2. Open problems (start here)

The user looked at our file in Rhino on 2026-12-30 and sent two pictures. They will send them again (2.1 and 2.2). A third problem, 2.3, was found while writing this file. Copies of the pictures: `.cache/handoff/feedback_1_step_below_last_stone.png` and `feedback_2_small_prong_height.png`. **None of the three is fixed. No code has been changed for them.** The body in the pictures is one blended piece, so they come from the one-solid route (`version1.0`). Which exact file it was is not known; v2 and v3 both show the same two things.

### 2.1 "It is not merging properly" (picture 1)

**What it is.** Below the last white stone, the part that carries the white stones (object **#35**) ends on top of the band (object **#37** on the +x side). The end stands up to 0.09 mm proud of the band. In our result a bump with two dents is left there, instead of one part running smoothly into the other.

**Where.** Circled spot: about x = 9.5, y = 0 to 2, z = 0.2 (stone #38 is just above it). The other end of the row has the same step at about x = -9.5, z = 0.05 (stone #52).

**Measured** (outside radius of the band from the ring's axis, +x side; 1 degree is about 0.17 mm along the band):

| Angle above horizontal | y = 0.35: raw / ours v3 / Ring V2 | y = 1.00 | y = 1.70 |
|---|---|---|---|
| 8 deg | 9.603 / 9.586 / 9.572 | (stone) | 9.580 / 9.574 / 9.559 |
| 4 deg | 9.576 / 9.571 / 9.535 | 9.603 / 9.603 / 9.597 | 9.561 / 9.562 / 9.542 |
| 2 deg | 9.555 / 9.548 / 9.498 | 9.601 / 9.602 / 9.597 | 9.553 / 9.547 / 9.520 |
| 1.5 deg | 9.549 / 9.533 / 9.480 | 9.601 / 9.601 / 9.595 | 9.550 / 9.527 / 9.507 |
| 1 deg | **9.468** / 9.503 / 9.460 | 9.599 / 9.600 / 9.593 | **9.476** / 9.497 / 9.492 |
| 0 deg | 9.465 / 9.468 / 9.432 | 9.595 / 9.599 / 9.591 | 9.474 / 9.477 / 9.474 |
| -2 deg | 9.461 / 9.462 / 9.417 | 9.595 / 9.597 / 9.587 | 9.473 / 9.476 / 9.471 |

- The step is about **0.08 mm on both shoulders of the band and zero in the middle**, because the two parts have different cross-sections. That is why it looks like two dents.
- **We spread the step over about 0.25 to 0.3 mm. The designer spread it over about 1.3 mm** and took a little metal off the row's end (up to 0.04 mm) to do it.

**Why our software does this**
- `version1.0`: the smoothing has one fixed strength (`sigma_mm = 0.078`), good for edges but far too short for a step between two nearly level parts. The newer step that puts untouched metal back on its original surface (`app/originals.py`) did not cause it (v2 has the same bump), **but it will undo a wider blend**: from 0.24 mm beside an edge it moves every point back onto the CAD surface. A blend zone must be excluded from it.
- `version2.0-multisolid`: `solids.around()` recognises exactly this case ("the edge is only a small step") and leaves it sharp on purpose, because rounding it would dig a groove. Measured in the finished multi-solid file: the step is still completely sharp there, 0.08 mm at y = 0.35 and y = 1.70.

**Ideas, not tried yet**
1. *Find the places.* `solids.around()` (branch `version2.0-multisolid`) already labels such edges `FLUSH`. The same test can list all places where a part ends as a small step on a nearly level neighbour (step under about 0.15 mm, faces within about 20 degrees). Look for more of them than the two ends of the row. For example, picture 1 also shows the inside of the row ending in a hard step on the right-hand side of the ring.
2. *`version1.0`:* after smoothing, take the mesh points within about 0.7 mm of such a step (not near stones, holes or prongs), hold the rim of that zone and let the inside relax into the smoothest surface (bi-Laplacian). `originals._spread` already solves this kind of system. Then mark the zone as a new shape so `originals.restore` leaves it alone.
3. *`version2.0-multisolid`:* taper the last 0.8 mm or so of the row down to the band with an exact cut, or a very unequal chamfer (about 0.09 x 0.8 mm) on the end edge. The parts stay separate solids; only the step goes.
4. Goal: no visible bump, transition 1 to 1.5 mm long, within about 0.02 mm of Ring V2 in the table above, stone seat and prongs of stones #38 and #52 unchanged.

**Do not repeat:** "merge nearly equal overlapping surfaces everywhere" was built and removed on 2026-12-30. It worked on all nearly level surfaces of the ring, moved metal by about 0.02 mm, gave more faces (231 instead of 192) and no visible gain. This step is four times higher and needs a wide local blend, not a general merge.

### 2.2 "Please increase the height of the prong" (picture 2)

**Which prongs.** The small ones beside the white stones. They are not separate parts: they are cut out of object #35. The code calls them "castle prongs" or "retainers".

**Measured** (top of the prong above the stone's girdle)

| | Small prongs | Table of the white stone |
|---|---|---|
| Raw file | 0.20 mm, flat | 0.29 to 0.33 mm |
| Ours now | 0.25 mm (0.27 to 0.28 at the five larger stones in the middle) | 0.29 to 0.33 mm |
| Ring V2 | 0.26 mm (0.24 to 0.27) | 0.26 to 0.31 mm |

**So we already match Ring V2, and the user wants them higher than that.** The user has not said how high. A sensible first try is level with the table or slightly above it: 0.30 to 0.35 mm, better written as a share of the crown height (1.0 to 1.15 instead of 0.85) so it fits every stone size.

**The blue stones' prongs, in case the user means those too:** ours end about 0.44 mm above the girdle, Ring V2's about 0.50 mm (0.47 to 0.58). They are set by the main height on the page (0.45). Picture 2 shows the small prongs in front, so start there and ask about the blue ones.

**Where the height is set**
- `app/castle.py`: `castle_height()` = `0.85 x crown height`; `MAX_RAISE_MM = 0.12`: a tip is never built more than 0.12 mm above the metal in the raw file. **That caps the height at about 0.31 mm whatever is typed.** The cap is applied in `app/nurbs_polish.py`, `_retainer_zones()`.
- On the page: the height field of the stone group `Gem 03`. In code: `layer_heights={"Gem 03": 0.30}`.
- `app/pipeline.py`, `static_hs`: a separate low cap for the earlier "extend" step. It does not limit the final height when the metal is smoothed.
- `version2.0-multisolid`: `RISE_MM = 0.12` in `app/multisolid.py` is the same kind of cap; the height comes from the plan (field per stone group on the page `/multi`).

**Tested on 2026-12-30, no code change:** with 0.30 typed for `Gem 03`, the small prongs come out at 0.30 mm everywhere (the two end walls stay at 0.17), still nicely rounded, mesh closed. The result is saved as `white030` in the measuring kit; picture `.cache/handoff/prongs_white030.png`. So up to about 0.31 mm only the default has to change. Higher than that needs `MAX_RAISE_MM` raised too, and a look at the shape.

**Watch out for**
- The prong also has to stay wide enough and lean over the stone. A thin, tall prong looks like a spike. Above about 0.33 mm the dome may need a taller straight part under it (`rise`, `h0` in `castle.dome_tools`).
- The walls behind the last stones (#38 and #52) are deliberately not domed or raised (0.17 mm; Ring V2 has 0.16 to 0.18).
- Change the default as well, because the user never changes settings. The suggested value on the page comes from `app/analysis.py`.
- Look at picture 2 again when done: under the prongs there is also a soft, slightly wavy line along the band. It has not been measured.

### 2.3 A fault in our newest work: leaning prongs (found while writing this)

**The nine prongs shared by two blue stones (#55 to #63) lean to one side in v3.** Their tips sit 0.11 to 0.16 mm off the prong's axis. In v2 it was 0.03 to 0.06 mm, in Ring V2 0.01 to 0.04 mm. Picture: `.cache/handoff/leaning_prong_v3.png` (top row). The user has not mentioned it. **Fix it first, and do not send v3 to the designer.** The work was committed with this fault so that nothing could get lost. The tests did not catch it, so add one.

**Cause, confirmed.** `trimmer.trim_and_polish` places the round tip at the plain average of the corner points of the cut (`ctr = cap.mean(0)`) and takes its direction from the same points. Both depend on how the mesh is divided, not on the shape. Since the fine meshes are used (`parser.fine_meshes`), the points are spread differently and the tip moved sideways.

**Fix, half tested** (`.cache/handoff/tip_centre_test.py` runs it on a copy, project code untouched):
1. Take the centre and the two axes from the **area** of the cut instead of its corner points. Tip offset on the fine mesh: 0.14 to 0.07 mm for shared prongs, 0.02 to 0.006 mm for the others.
2. The remaining 0.07 mm most likely comes from `geometry_engine.choose_plane` (reasoned, not tested): for a shared prong it uses the direction of only one of the two stones, so the cut is tilted by about 9 degrees. Use the mean direction, or centre the dome on the prong's own axis. Take care that the prong never ends below the wanted height on either stone.

A quick way back to the v2 behaviour is to cut prongs on the ordinary meshes and use the fine ones only for the other metal.

---

## 3. Git state

| Branch | State | What it is |
|---|---|---|
| `version1.0` | committed and pushed on 2026-12-30, on top of `fc6dffd` | One blended solid. The main route. Checked out now. |
| `version2.0-multisolid` | `358647b`, pushed, complete | Every part its own solid. Made from `fc6dffd`, so it does not have the newest work of `version1.0`, nor this file (`git show version1.0:HANDOFF_V3.md` shows it from there). |
| `main` | `f5c9d18` on GitHub | Old. |
| `handoff/context-and-images`, `test-improve` | old | Not needed. |

**In the newest commit on `version1.0`** (exact original surfaces, true shading, this handoff):
changed: `HANDOFF_V2.md`, `app/exporter.py`, `app/main.py`, `app/mesh_to_nurbs.py`, `app/parser.py`, `app/pipeline.py`, `app/preview.py`, `app/static/index.html`, `app/surface_fit.py`, `app/surface_polish.py`, `app/tessellate.py`
new: `app/originals.py`, `app/shading.py`, `tests/test_originals.py`, `HANDOFF_V3.md`

All 114 tests passed on this code, but it contains the leaning-prong fault (2.3). To see the state before it, use `fc6dffd`.

**Combining the branches:** a trial merge (nothing was changed) gives conflicts in only two files, `HANDOFF_V2.md` and `app/main.py` (one import line and the lines beside it). `app/static/index.html` merges by itself. The new pieces are separate files and separate pages, so one branch with both routes is realistic.

**Which route for what**

| | One solid (`version1.0`) | Multi-solid (`version2.0-multisolid`) |
|---|---|---|
| Result | one closed solid, all metal melted together | 63 separate closed solids |
| Joins | smooth blends like Ring V2 | a clean crease where parts meet |
| Surfaces | new NURBS faces laid exactly over the originals | the original Rhino faces themselves |
| Faces | 182 | 1,451 over 56 finished parts |
| Match with Ring V2 within 0.1 mm | 98.0% (measured from our surface to Ring V2) | 99.4% (measured from Ring V2 to ours) |
| Time | about 7 min | about 5.5 min plugged in, 16 on battery |
| Page | `/` | `/multi` |

The two percentages were measured in opposite directions, so do not compare them directly.

---

## 4. Branch `version1.0`: one blended solid

### 4.1 How it works

1. **Read** (`app/parser.py`): load the file, sort objects into stones, prongs, other metal and hidden. Mesh the metal. Cached in `.cache/*.npz` (only the 5 newest are kept).
2. **Prongs and stones** (`app/pipeline.py`, `geometry_engine.py`, `trimmer.py`, `extend.py`): find every stone's centre, direction, girdle and table; cut prongs to height; extend short ones.
3. **Fine meshes** (`parser.fine_meshes`, new): metal is meshed again from its exact surfaces at 0.002 mm.
4. **Join and smooth** (`app/surface_polish.py`, `unify_and_smooth`): join all metal; clean the holes under stones; give the small prongs domes (`castle.py`); compute a distance field on a fine grid (0.036 mm asked; on this ring it becomes 0.040 mm because of a size limit in `_choose_voxel`); smooth it (`sigma 0.078 mm`, grooves protected); cut the stone seats (`seats.py`); turn the field into a mesh of 360,000 triangles.
5. **Put points back** (new): `_settle` pulls the points onto the smoothed field; `originals.restore` puts every untouched point exactly back on its CAD surface. Within 0.10 mm of an edge the softened shape stays; from 0.24 mm on it is original; in between it fades. Near stones 0.02 to 0.12 mm.
6. **NURBS** (`app/mesh_to_nurbs.py`, `app/surface_fit.py`): split the mesh into large regions, unroll each, fit one trimmed bicubic surface per region, join them along shared curves into one closed solid. If a body fails, it falls back to the older quad grid (`quad_layout.py`) and the page says so.
7. **Write and check** (`app/brep3dm.py`, `rhino_version.py`): write a real Rhino polysurface with our own encoder, read it back and check it.
8. **Show** (`app/preview.py`, `app/shading.py`, `app/static/index.html`): three panes with true surface directions. `?guess` in the address shows the old guessed shading.

There is also an older, optional route `NURBS (OCCT)` (`app/nurbs.py`, `app/nurbs_polish.py`). It is slow and joins few parts. Keep it as it is.

### 4.2 Settings the page uses

Prong height 0.45 mm above the girdle for the blue stones, tip roundness 0.75, extend, join, smooth, cut seats, drop curves, Rhino 5, grid 0.036 mm. The small prongs follow `castle_height()` unless a height is typed for `Gem 03`.

### 4.3 Results on the real ring (full run through the page, 2026-12-30)

- One valid closed solid, 182 faces, 699 edges, 958 mm of edges, 20.7 MB, 25 stones, no quality notes.
- Largest distance from the smooth mesh: 0.018 mm.
- Untouched faces against the CAD surface: 0.0 um typical, 0.5 um for 90%. Before this work: 9.2 and 14.7 um.
- Against Ring V2: 98.0% within 0.1 mm, 99.4% within 0.2 mm.
- Editing test in OpenCascade: 2 cuts in half and 9 holes or ball cuts, all right.
- Time when nothing else runs: about 3.5 min for the mesh, about 3.5 min for the NURBS.

### 4.4 Known limits

- About two thirds of this delicate ring lies within 0.24 mm of an edge, so only about 31% of the surface is exactly original and about 59% at least partly. (The log's `original_share` says 0.25: it counts only triangles with all three corners back.)
- The leaning shared prongs (2.3).
- Small beads between neighbouring blue stone holders are only blended. In Ring V2 the designer filled those gaps with a clean, flat bridge. This is a visible difference.
- Ring V2's stones are about 6% larger. Not changed automatically; there is a size field per stone group.
- A few creased spots remain on seams at tiny sharp features.
- About a quarter of the NURBS surfaces have a tiny fold just outside their trimmed border. Harmless so far, but a suspect if an edit in Rhino fails.
- On the previous file (v2), 1 of 36 random edits gave an invalid solid and one ball cut was 0.23 mm3 off.

---

## 5. Branch `version2.0-multisolid`: every part its own solid

### 5.1 Why and how

The user showed a picture of a multi-solid ring (`.cache/handoff/earlier_multi_solid_example.png`) and asked for a file like it: cup, prongs, rails and stones separate, each polished by itself, most surfaces untouched, no trip through a mesh.

Each Rhino solid is read exactly into OpenCascade, finished with real CAD operations, and written back in place of the old one. Stones, layers, curves and parts with nothing to do stay the original objects.

| File | What it does |
|---|---|
| `app/brepread.py` | Rhino solid to OpenCascade solid: same surfaces, same trims |
| `app/solids.py` | the tools: `around` (which edges show), `soften`, `round_edges`, `pillow` (domes for small prongs), `cut_seats`, `shorten`, `stitch`, `loosest` (quality check) |
| `app/multisolid.py` | the plan per part, the jobs, writing the file |
| `app/jobs.py` | worker processes; a step that hangs or crashes is skipped and the part continues without it |
| `app/planner.py` | optional Gemini helper: corrects the plan, never supplies geometry |
| `app/multisolid_api.py`, `app/static/multisolid.html` | web API and page `/multi` |
| `tests/test_multisolid.py` | 23 tests |

**Roles:** prong, holder (cup), row (bar with several small stones), band, strut (connector), keep. Edge radius 0.12 mm (`EDGE_MM`), seat play 0.02 mm.

**Steps for the user:** upload, look at the coloured plan, click a part to change its role, softness or height (or describe a wish to Gemini), start, download.

### 5.2 Results on the real ring

- 63 metal solids, all valid and closed; 56 finished, 7 left as they were.
- 91% of the surface is still on its original place (within 0.006 mm).
- 360 of 378 mm of visible sharp edge outside the stone row is rounded; 84 of 256 mm inside the row (the rest are slits and grooves).
- No metal inside the white stones (raw file: 13 to 15%).

### 5.3 Known limits

- Creases where parts meet. That is what separate solids means.
- Small steps between nearly level parts stay sharp on purpose. This is comment 2.1.
- Slits between twin prongs keep sharp sides. Connectors #53 and #54 are 0.1 mm thin plates; about 5 mm of their edge stays sharp.
- Stones that are not round get no seat. Rows with more than one line of stones are treated like a band. Neither has been tested.
- The Gemini helper has never been run with a real key (`GEMINI_API_KEY`), only with recorded answers.
- This branch does not have the true shading and exact-surface work of `version1.0`.

### 5.4 Lessons about OpenCascade

- It changes the shapes it is given. A failed cut widens tolerances in its input and every later try fails. Use `SetNonDestructive(True)` and copies.
- Time limits must count work, not seconds. On battery the laptop runs at half speed and results got worse. `jobs._Clock` corrects for that.
- "Valid" is not enough: it accepts corners 0.06 mm apart. `loosest()` refuses more than 0.012 mm.
- To round only part of an edge: round all of it, then put the rest back (`_restore`).
- The seam line of a round cutting tool must lie outside the metal: 0.5 s instead of 10 to 29 s per cut.

---

## 6. What worked and what failed

### 6.1 Worked

| Problem | What solved it |
|---|---|
| Thousands of small faces and lines (9,146 faces) | First straight seams between special points (2,653), then large fitted faces (`surface_fit.py`, 152 to 197, now 182) |
| Hidden gaps up to 1.7 mm between edges that looked closed | Measure the gap along the whole edge, not only at its points (`_Seams.true_gap`) |
| Flat small prongs (0.15 mm, lower than the raw file) | One dome per prong from its own outline (`castle.py`) |
| Metal inside the stones (about 12%) | Cut seats **after** smoothing (`seats.py`). Cutting before wore the prong tips off the stone. |
| Roughness on untouched faces | Fine input meshes, `_settle`, `originals.restore` |
| "Stretched cloth" look in our viewer | Mostly the viewer guessing shading from triangles; now true directions (`shading.py`) |
| Hole in the preview while the file was fine | `_untangle` and `_fill_lost` in `tessellate.py` |
| Old suggested prong heights remembered by the browser | Suggested values are marked `data-auto` and not stored |
| No metal visible when opening a SubD file | `parser._subd_mesh` |
| Separate solids without a mesh | The whole multi-solid branch |

### 6.2 Tried and dropped (do not repeat without a new reason)

| Tried | Why it was dropped |
|---|---|
| Joining all metal exactly in OpenCascade | Returns nothing when done at once; many pairs time out or give invalid results |
| Melting prongs into cups with exact fillets | Only about a quarter of the joins worked, some crashed OpenCascade |
| Ball caps on small prongs followed by fillets | Corners rarely close |
| QuadWild (another remesher, GPL) | 12 settings: 19% fewer patches at about twice the error |
| AutoRemesher, vtkSurfaceNets, OpenVDB on Windows | Broken meshes, or no usable packages |
| "A few hundred faces" with a quad mesh | Impossible: 33 holes force at least about 256 special points |
| SubD as the main output | Rhino 5 cannot open it. Still offered for Rhino 7 and 8. |
| Merging nearly level surfaces everywhere | More faces, further from the original, no visible gain |
| Tighter NURBS fit (0.0015 instead of 0.004 mm) | Three times the control points, no better |
| Stiffer fitting, or forcing neighbours to the same slope | No calmer surface, up to 0.09 mm less accurate |
| Threads for the closest-point search | No faster |
| Smoothing the finished file with Rhino's own tools (calculated, not tried in Rhino) | `Smooth` opens gaps up to 0.04 mm; `Rebuild` and `FitSrf` about 0.13 mm and more ripple |
| Rhino.Compute | Not needed so far. About $0.10 per core-hour. The free Rhino trial would do for a local comparison. |

### 6.3 Short history

1. Before 2026-12-28 (other agents): smooth mesh, then quad grid NURBS. Designer's complaint: far too many lines.
2. 2026-12-28: new patch layout, then large faces, Rhino 5 as default (`fbdfd12`).
3. 2026-12-29: compared with Ring V2; small prongs domed, stone seats cut (`fc6dffd`).
4. 2026-12-29: looked into the "stretched cloth" look; mostly the viewer.
5. 2026-12-29 and 30: multi-solid route on its own branch (`ba268c0`, `358647b`).
6. 2026-12-30: untouched surfaces kept exactly on `version1.0`. It brought in the leaning prongs, noticed only while writing this file.
7. 2026-12-30: two new comments, Section 2.

---

## 7. Key facts worth knowing

- **Files checked only with rhino3dm and OpenCascade.** There is no Rhino on this computer. The user's pictures are the only view we have of how it looks in Rhino.
- **Only one real ring has been tested.** Other styles (one big stone, bezels, channels, engraving, inch files) are untested.
- `tessellate.brep_to_shape` is good enough for viewing but not a fair check of our NURBS files: rhino3dm does not give the 2D trims, so it has to guess them. It may print "1 of N surfaces could not be meshed" while the file is fine.
- OpenCascade's `VolumeProperties` is about 1% off on our fitted faces and makes good cuts look wrong. Measure volumes with a fine mesh.
- rhino3dm is pinned below version 9 (`requirements.txt`): version 9 broke surface point access. It has no `QuadRemesh`, `ToSubD` or fillet functions.
- VTK filters must not run at the same time in several threads of one process (`_SERIAL_VTK_LOCK`).
- The NURBS and multi-solid steps use many worker processes. On battery the laptop is about half as fast.
- Object numbers used here (#35, #37, ...) are positions in the raw file's object list and are the same everywhere in the code (`p.index`).
- The "lay flat" option turns the ring before saving. Coordinates in this file are in the ring's own position, before that.

---

## 8. Run, test, measure

**Start the app** (PowerShell; then `Ctrl+F5` in the browser):
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --port 8000
```

**Tests:** 114 on `version1.0`, 127 on `version2.0-multisolid`. Run them in groups at the same time; the whole suite takes several minutes:
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_audit_fixes.py tests/test_castle.py tests/test_rhino_version.py tests/test_viewer_api.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline.py tests/test_tessellate.py tests/test_quad_layout.py tests/test_surface_fit.py tests/test_surgical_nurbs.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_originals.py tests/test_mesh_to_nurbs.py tests/test_analysis.py tests/test_preview_payload.py tests/test_refine.py
```
A test that waits for a NURBS job has a 90-second limit and can fail when the computer is busy. Run it alone before believing it.

**Measuring kit** (in `.cache/handoff/`, only on this computer, not in git):
```powershell
.\.venv\Scripts\python.exe .cache\handoff\tools.py step v3        # table of Section 2.1
.\.venv\Scripts\python.exe .cache\handoff\tools.py heights v3     # table of Section 2.2
.\.venv\Scripts\python.exe .cache\handoff\tools.py lean v3        # leaning prongs, Section 2.3
.\.venv\Scripts\python.exe .cache\handoff\tools.py pictures v3    # raw, v2, v3 and Ring V2 side by side
.\.venv\Scripts\python.exe .cache\handoff\tools.py mesh new1      # run the smoothing step, save it as "new1" (several minutes)
.\.venv\Scripts\python.exe .cache\handoff\tools.py untouched new1 # are untouched faces still exact?
.\.venv\Scripts\python.exe .cache\handoff\tools.py file some.3dm  # valid, solid, faces, edges
.\.venv\Scripts\python.exe .cache\handoff\tools.py ringv2 some.3dm # distance to Ring V2
```
`mesh` takes about 4 min, the others under a minute. `ringv2` needs the saved mesh file, not the NURBS file; it is the only command not yet run from this folder. The kit holds Ring V2 already aligned to the raw ring (`ringv2.npz`), our results (`v2.npz`, `v3.npz`, `white030.npz`) and comparison pictures (`compare_step.png`, `compare_prongs.png`). `page_run.mjs` drives the real page in hidden Edge: start the server on port 8123, then `node .cache\handoff\page_run.mjs full`. It has not been run from its new place.

**Files made for the designer** (in `.cache/`, not in git)

| File | What |
|---|---|
| `ring_for_designer_rhino5_v3.3dm` | newest one-solid result, with exact untouched surfaces, but with the leaning prongs (2.3) |
| `ring_for_designer_rhino5_v2.3dm` | the one before |
| `ring_multisolid_rhino5.3dm` | multi-solid result |

**Before calling a change done:** run the tests; run the whole ring once; check valid, solid, face count, `untouched`, `step`, `heights`; look at pictures from several sides; save a new numbered file for the designer; update this file. Compare the new pictures with v2 as well as with the raw file and Ring V2: that is how the leaning prongs were finally noticed.

---

## 9. What to do next

**First**
1. Fix the leaning prongs (2.3), add a test, run all tests.
2. Comment 2.1: blend the ends of the stone row, and look for other such steps.
3. Comment 2.2: raise the small prongs, as a new default.
4. Make a new file for the designer and show before and after pictures of exactly these spots.

**Then, most useful first**
5. Fill the gaps between neighbouring blue stone holders with a clean bridge, as in Ring V2.
6. Have the designer open the files in Rhino 5 and try normal edits: one closed polysurface? cut, hole, added piece, fillet? Which do they prefer, one solid or multi-solid?
7. Bring both comments to `version2.0-multisolid`, and merge the two branches so one program offers both routes.
8. Test other rings. One ring proves little for a product to be sold.
9. Try the Gemini helper with a real key. It could also look at before and after pictures and point out bumps like 2.1.
10. Speed: each route takes 5 to 7 minutes.
11. For selling: storing jobs, several users, running on a server (Docker image not tested with the current code), licence check of all parts.

---

## 10. Open questions

For the user:
1. How high should the small prongs be: level with the stone's table, or a little above it?
2. Which file were the two pictures taken from (v2, v3, or a new run)?
3. One solid or multi-solid as the main product, or both?

For the designer:
4. Does the file open in Rhino 5 as one closed polysurface, and do normal edits work?
5. Are the remaining lines acceptable?
