# GlamShot ring finisher: handoff V3 (2026-12-30, updated 2027-01-02)

For the next Claude Code session. Read this file first, starting with Section 0. Older files:

| File | Use it for |
|---|---|
| `HANDOFF_V2.md` | Full engineering log. It differs per branch: on `version1.0` see Section 0, on `version2.0-multisolid` see Section 00. Its header ("current priority") and Section 7 are history. |
| `AGENTS.md` (loaded automatically) | Basic description. Outdated in places: test counts, "open questions", and the Rhino.Compute recommendation. Where it disagrees with this file, this file is right. |
| `CONVERSATION_HANDOFF.md` | History from the first laptop. Rarely needed. |

**Contents:** 0 State on 2027-01-01 · 1 Goal and rules · 2 The designer's comments, leaning prongs, roughness: fixed on `version1.0` · 3 Git state · 4 Branch `version1.0` · 5 Branch `version2.0-multisolid` · 6 What worked and what failed · 7 Key facts · 8 Run, test, measure · 9 What to do next · 10 Open questions

---

## 0. State on 2027-01-01: everything in one program

**Use the branch `version2.0-multisolid`.** It now holds all work: the one-solid route (page `/`), the multi-solid route (page `/multi`), the teammate's two updates of `new-ring-fix` (`2cd20d7`, `f4f9dea`) and the fixes below. `version1.0` holds the one-solid route with the same fixes, without the multi-solid engine. Where a later section says something else about branches or open work, this section is right.

### 0.1 Second test ring: `AJLRG-212`

- `AJLRG-212 (1).3dm`: raw, Rhino 5, 77 metal solids, 28 stones: one cushion stone 8.65 x 6.76 mm in 4 long pointed claws (#75 to #78), 27 round ones. 40 bead prongs (#7 to #46) on a band (#56), 19 side prongs, 9 side cups, 4 bands.
- `AJLRG-212 (1) CONV.3dm`: the same ring finished by hand by the designer, 37 meshes with 1.18 million triangles and one solid. It is a real answer sheet, like `Ring V2.3dm` for the first ring. Both are in the project folder, not in git.

### 0.2 What the check of this ring found and how it was solved

| Found | Solved by |
|---|---|
| Notches in the four claw arms under the big stone: `detect_bores` took the space between them for a drilled hole | `nurbs_polish._wall_share`: rays from the hole's axis; a hole needs a wall all round (62% of it, 90% under stones from 2.5 mm radius). First ring: 25 of 25 holes kept, lowest share 0.73; the false one had 0.54 |
| Claw tips cut and capped, in the designer's ring they keep their point | `trimmer.claw_law` and `curl_claw`: from one prong height under the girdle upwards every level moves down and in over the stone, with the claw's own taper. `CLAW_POINT_WORN` makes up for the 0.045 mm that the smoothing takes off a point. Claws without a point still use the teammate's `lean_claw` |
| The multi-solid route cut claws like prongs | `solids.bend`: moves the control points of the claw's surface along the same law. One surface stays one surface; it follows the law within 0.008 mm; anything with an edge in the bend is refused and cut as before |
| Page `/multi` could not draw any ring after the merge (surface directions are sent in 16-bit steps now) | both pages use the same format; `test_web_api_from_upload_to_download` checks it. **Tests without a browser did not notice this. Open both pages in a browser after every merge.** |
| A finished multi-solid file showed holes and notches when it was opened again on page `/` (27 + 21 surfaces missing, tips with slits). **The file was right**, the quick reader for the picture was not | `tessellate.tessellate`: if surfaces are lost, or a closed solid comes out open by more than 0.5 mm, the part is read by `brepread` instead. Raw rings are read as before (at most 0.22 mm open). Picture cache version 4 |
| The one-solid file of this ring had two face borders that cross beside a shared corner (a 0.06 mm hook). Valid for Rhino, but another CAD program could not fill that surface | `surface_fit.fit_brep`: surfaces whose borders still cross at the end are cut in two and everything is fitted again, at most twice; the best try is written (only when needed; 41 seconds on this ring). On this ring: 2 crossing borders before, 0 after, largest gap 0.020 instead of 0.031 mm. Tried first and removed: straightening both borders beside the corner. It worked on a small example, not on the ring, because the surface itself is bad in that corner |
| The file check on page `/` counted loose curves as open metal, so the first ring's raw file was called "not multi-solid" | `preview._summary` counts curves, points and text apart ("loose") |
| Parts named "Stone holder 3" by the multi-solid route were read as stones when the file was opened again | files now say "Collet" and "Row"; `parser.HOLDS_STONES` handles old files |
| Two different multi-solid results in one program | the teammate's tick box on `/` now calls `multisolid.for_main_page`. Their version (prongs cut, nothing else) runs only if that fails, for resized stones, flat heads, or heights not measured from the girdle |

**Taken from the teammate:** claw recognition (`parser._is_claw`), suggested height 0.56 x crown for stones from 5 mm, the file check line and "Colour each object" on the page, `/api/check`, sewing of parts with small gaps (`nurbs._resew`, not yet used by the multi-solid engine), looser joins as a second try when writing.

### 0.3 Results

Measured with `.cache/handoff/ring2/w/` against the designer's hand-finished rings.

| | `DR100180SB` one-solid | `AJLRG-212` one-solid | `DR100180SB` multi-solid | `AJLRG-212` multi-solid |
|---|---|---|---|---|
| Solids, all valid and closed | 1 | 1 | 63 | 77 |
| Faces / edges | 211 / 793 | 138 / 555 | 1,509 | 939 |
| Within 0.05 / 0.1 / 0.2 mm, ours to designer | 85.4 / 98.6 / 99.2% | 96.3 / 99.5 / 99.9% | | |
| The same, designer to ours | 85.8 / 99.1 / 99.9% | (the designer's ring has inner walls) | 87.8 / 99.5 / 100.0% | 97.3 / 99.6 / 100.0% |
| Surface within 0.01 mm of its CAD place | | | 91% | 96% |
| Sharp edge rounded | | | 465 of 634 mm | 168 of 236 mm |
| Parts finished / left as they were | | | 56 / 7 | 75 / 2 |
| File | 24.9 MB | 35.8 MB | 26.4 MB | 14.0 MB |
| Time | 8 to 14 min | 10 to 13 min | 5.5 min (10.5 with tests running beside it) | 4.6 min |

Claws of `AJLRG-212`: top 0.701 mm above the girdle (designer 0.702), tip 3.738 mm from the stone's axis (designer 3.727).
The one-solid file of the first ring has the same 211 faces and 793 edges as the approved version 5: the new claw code does not touch it.
Editing test on `AJLRG-212` one-solid (18 cuts, holes, balls in a second CAD program): 15 right at the first try. Failed: ball cuts at (-6.96, -4.39, 5.11) and (7.54, 3.43, 5.72), both right after moving the ball by 0.03 mm, and an added ball at (-3.78, 7.32, 2.84), which after moving gives a valid solid with 0.14 mm3 too little. Cuts in half are judged with 0.1 mm3 tolerance, because the volume of this heavier ring (488 mm3) is only measured to about 0.02%.
Tests: 182 passed on `version2.0-multisolid` (final code, in four groups at the same time, about 8 minutes). `tests/test_mesh_to_nurbs.py` has a 4 minute limit of its own for the slow SubD step: run it alone, it failed once while the computer was busy with other tests. All 152 tests passed on `version1.0` too (2027-01-02, before it went to GitHub).

The user's own run of `AJLRG-212` on page `/` with both results took 37 minutes on the same laptop, the first 10 of them on battery.

Files for the designer, all Rhino 5, in `.cache/final/`: `DR100180SB_one_solid_rhino5.3dm`, `DR100180SB_multi_solid_rhino5.3dm`, `AJLRG-212_one_solid_rhino5.3dm`, `AJLRG-212_multi_solid_rhino5.3dm`.

### 0.4 Still open

1. **Nobody has opened the new files in real Rhino 5.** First thing to ask the designer.
2. Stones that are not round get no seat in the multi-solid route (the claws of `AJLRG-212` reach slightly into the cushion stone).
3. Use `nurbs._resew` in the multi-solid route for parts that arrive with small gaps (now they stay as they are).
4. More rings in other styles. See also Section 9, items 3, 4, 8, 9 and 10.
5. **The names on page `/` do not say which file is which.** The tab "Mesh → NURBS" and the button "Download trimmed_mesh_to_nurbs.3dm" are always the single solid. The multi-solid result is behind the tab "NURBS (OCCT)" and the gold button "Download multi-solid NURBS .3dm". On 2027-01-02 the user ticked multi-solid, opened the first one and took it for a fault. Proposed, not done: call them "Single solid" and "Multi-solid", and show the multi-solid result first when its box is ticked. The times on the page are too short as well: "usually 2–4 min" for a step that took 13 minutes in that run, and "A few seconds" for opening the multi-solid tab, which takes 1 to 2 minutes the first time.
6. A very small test piece (a bar with one stone and 4 prongs, 229 mm2 of metal) could not be laid out in large surfaces (35 regions left after 16 rounds), so the program fell back to the older method: still one closed, valid solid, but of 235 smaller surfaces. The multi-solid route did it without trouble. Real rings need 4 to 6 rounds. Ear studs and other small pieces could be affected; not tested.

**Reports for the boss:** `reports/` (two PDF files and the same as web pages).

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

## 2. The two comments and the leaning prongs (fixed on `version1.0`, 2026-12-30)

*(Since 2027-01-01 these fixes are also in the branch `version2.0-multisolid`, for its page `/`. The multi-solid engine still leaves the step at the row ends, comment 2.1, as it is.)*

The user looked at our file in Rhino on 2026-12-30 and sent two pictures (`.cache/handoff/feedback_1_step_below_last_stone.png`, `feedback_2_small_prong_height.png`). A third fault was found while writing this file. All three are now fixed on `version1.0`; a fourth point (2.4) came later the same day and is fixed too. **`version2.0-multisolid` still has 2.1 and 2.2.** Committed and pushed together after the user agreed (2026-12-30).

### 2.1 "It is not merging properly" (picture 1): fixed

**What it was.** The part that carries the white stones (object #35) ended up to 0.07 mm proud of the band (#37 on the +x side, #36 on the -x side). The smoothing only rounded that step into a short bump with two dents.

**How it is solved** (new file `app/part_ends.py`, called from `unify_and_smooth` before the smoothing)
1. `find` looks for places where one part ends as a small step on another. It measures the profile across every sharp edge with rays: both sides straight to 0.006 mm over 0.45 mm, level with each other to 6 degrees, step at most 0.15 mm and at its highest at least 0.03 mm, at least 0.4 mm long, two different parts. No object numbers are used.
2. `blend` takes the step out: the upper part comes down and the lower one comes up, each by half the step at the end and by nothing 0.65 mm further on, along a curve without kinks.
3. `originals.restore` puts the points there onto the *blended* original surface (`part_ends.on_surface`), so it neither undoes the blend nor leaves waves.

**Result** (outside radius of the band, +x side; 1 degree is about 0.17 mm)

| Angle | y = 0.35: raw / v3 / v4 / Ring V2 | y = 1.70: raw / v3 / v4 / Ring V2 |
|---|---|---|
| 4 deg | 9.576 / 9.571 / 9.569 / 9.535 | 9.561 / 9.562 / 9.560 / 9.542 |
| 2 deg | 9.555 / 9.548 / 9.531 / 9.498 | 9.553 / 9.547 / 9.529 / 9.520 |
| 1 deg | 9.468 / 9.503 / 9.504 / 9.460 | 9.476 / 9.497 / 9.507 / 9.492 |
| 0 deg | 9.465 / 9.468 / 9.485 / 9.432 | 9.474 / 9.477 / 9.493 / 9.474 |
| -2 deg | 9.461 / 9.462 / 9.463 / 9.417 | 9.473 / 9.476 / 9.476 / 9.471 |

At y = 1.70 v4 is within 0.02 mm of Ring V2. At y = 0.35 Ring V2 lies about 0.04 mm lower everywhere, also far from the step, where nothing had to change; we stay on the CAD surface there.

**Other places like this.** All small steps of the ring were listed and the whole surface was compared with Ring V2 (direction of the surface, 90,000 points). Only the two ends of the white row had a bump that Ring V2 does not have. The other steps (along the strands, under the collets, on the size tag) look the same in Ring V2: they are design. The one other visible difference is the beads between the blue holders (Section 4.4).

### 2.2 "Please increase the height of the prong" (picture 2): done, new default

Top of the small prongs above the girdle: raw 0.20, v3 0.25, **v4 0.32 to 0.36 mm**, Ring V2 0.26. That is a little above the stone's table (0.29 to 0.33). The two end walls behind the last stones stay at 0.17.

- `castle.CROWN_SHARE = 1.10` (was 0.85), `MAX_RAISE_MM = 0.18` (was 0.12). The page suggests the same height (0.34 for `Gem 03`).
- **Raising the height alone gave slanted tips like a shark fin.** The flat tops in the CAD file fall away from the stone by about 0.06 mm, so an outline taken near the top misses the low side. Now the outline is taken where the prong is still whole, a short straight piece stands on it, and the dome (nearly a quarter circle) sits on top.
- **The button "Fill hand-finished preset" gave thin, uneven small prongs** (also in v3's designer file, 0.21 to 0.24 mm). It ticks "Dome the beads of micro settings" (`extend.round_beads`), which melted these prongs before the dome step reached them. `pipeline._domed_later` now makes that older tool skip every stone whose small prongs `castle.py` shapes. With and without the button the shape is now the same; with it each stone gets its own height (0.32 or 0.36), without it 0.34 for all.
- The user did not say how high. If they want another height, change `CROWN_SHARE`, or type a height for `Gem 03`. The cap is the raw file's metal + 0.18 mm.
- The blue stones' prongs were not changed (0.44 mm; Ring V2 about 0.50).

### 2.3 Leaning prongs: fixed

The nine prongs shared by two blue stones (#55 to #63) leaned by 0.11 to 0.16 mm in v3. Now 0.002 to 0.013 mm (v2 0.03 to 0.06, Ring V2 0.01 to 0.04). They still stand 0.45 mm above both stones.
1. `trimmer.trim_and_polish` takes the centre and directions of the round tip from the area of the cut, not from its corner points.
2. `geometry_engine.choose_plane(..., prong=mesh)` cuts a prong shared by equal stones square to the middle of their directions. It used one stone's plane, tilted by 9 degrees. A clearly lower stone nearby (more than 0.10 mm) has no say. The "flush" finish still uses one stone's plane.

`tests/test_prong_tips.py` fails with either of the two old versions.

### 2.4 "Can you see the roughness in our rendering?" (picture 3, 2026-12-30 evening): fixed

The user opened our finished NURBS file in the page (panel "Original") and saw dark patches and streaks on the inside of the white stone row. **It was both the drawing and the surfaces.**

1. **Drawing (the big patches).** Large faces hold rounded edges and plain areas at once. The page made triangles reaching from a rounded rim far into the plain area, so the rim's shine was drawn across it. `tessellate._finer` now cuts triangles where the surface between two points faces another way than the points suggest. Only for metal finished here (`parser._fitted`); CAD parts are meshed exactly as before, because those meshes also feed the calculation. **Trap:** a surface read from a file has the type `Surface`, never `NurbsSurface`. The first version of `_fitted` asked for the type, so it never recognised a file, while tests with shapes made in memory passed. Always test with a saved file. The smooth-mesh and NURBS panels never showed the fault: they draw directions only at the mesh points, where the surface was right. **So check a finished file by opening it in the real page**, not only in the result panel, and not only in own pictures: soft light hid ragged rims that the page's hard light shows (`compare_v5_roughness.png`, made with `open_page.mjs`).
2. **Surfaces (the fine streaks), real and also in v2 to v4.** Control points lie 0.03 to 0.05 mm apart wherever a small feature needs it, and because the grid is rectangular they run on through plain areas. There the mesh has a point only every 0.14 mm. In between nothing held the surface, and it wobbled by less than 0.001 mm. That is up to 5 degrees of direction at the worst places. The fix is in `surface_fit.py`:
   - `Chart._samples` gives the fit points of the true curved shape every 0.04 mm (`_curved`, PN triangles), not only mesh points and edge middles.
   - `Chart._align` also fits the surface to the known directions there.
   - The true directions now travel from the smoothing step through the mesh file into the fit (`mesh_to_nurbs._known_directions`). Before, they were guessed again from triangles.

This is also the "wavy line under the small prongs" of picture 2. An earlier version of this file said it is not in our surfaces. **That was wrong**: it was measured only at the mesh points.

| Direction error on plain, untouched metal, exact surfaces sampled every 0.05 mm (`ripple.py`) | 50% | 90% | 99% |
|---|---|---|---|
| v3 | 0.10 | 0.44 | 1.92 |
| v4 | 0.10 | 0.44 | 2.02 |
| v5 | 0.05 | 0.30 | 1.60 |

Neighbouring faces also meet more smoothly: 90% of the seam points within 1.2 degrees (4.1 before), 99% within 3.4 (13.7 before), measured with one and the same division into 214 faces.

**What is left:** very faint marks close to a few hole rims under the white stones, visible only zoomed in. Our smooth mesh shows some of them too.

**Crossing edges.** The first full run reported "3 face edges cross each other". Cause: `_Seams.untangle` smoothed a whole seam even when only two of its points were too close, which straightened real bends. Now such points are only slid along the seam (`crowded`), and the best round is kept. Four divisions of the ring were checked: none crossing.

---

## 3. Git state on 2027-01-02

All branches are on GitHub. `version2.0-multisolid` contains every other branch completely.

| Branch | Last change | What is in it |
|---|---|---|
| `main` | `f5c9d18`, 2026-12-23 | The first program: cuts prongs, writes NURBS and STEP, page with preview. Nothing newer was brought into it. |
| `handoff/context-and-images` | `96f50d8`, 2026-12-23 | `main`, plus notes and pictures from the first laptop, plus the first repair of the NURBS route. Not needed any more. |
| `test-improve` | `e1551d8`, 2026-12-24 | The one above, plus versions 1.0 to 1.0.2 (the whole ring smoothed, "Mesh → NURBS"), finer smoothing in tiles, prongs protected beside small stones. Not needed any more. |
| `new-ring-fix` | `f4f9dea`, 2027-01-01 | `version1.0` as it was on 2026-12-30, plus long curved claws, the tick box for separate solids (prongs cut only) and the file check. |
| `version1.0` | `82e82c0`, 2027-01-01 | The one-solid route: everything of `new-ring-fix`, plus the fixes of Section 0.2 that concern it. No page `/multi`; its tick box writes the simple version (prongs cut only). |
| `version2.0-multisolid` | newest | **The complete program. Use this one.** |

**How they were merged (2027-01-01).** Five merges. Git reported conflicts in one of them (`b8d5690`), in two files: `app/main.py` (one import line, both sides kept) and `HANDOFF_V2.md` (the sections of both routes kept). Git could not notice two other problems: after the merge page `/multi` drew nothing, and there were two different multi-solid results in one program. Both are solved (Section 0.2, rows 4 and 9).

### History: 2026-12-30

**In commit `50c4072`** (exact original surfaces, true shading, this handoff):
changed: `HANDOFF_V2.md`, `app/exporter.py`, `app/main.py`, `app/mesh_to_nurbs.py`, `app/parser.py`, `app/pipeline.py`, `app/preview.py`, `app/static/index.html`, `app/surface_fit.py`, `app/surface_polish.py`, `app/tessellate.py`
new: `app/originals.py`, `app/shading.py`, `tests/test_originals.py`, `HANDOFF_V3.md`

That commit contains the leaning-prong fault. To see the state before it, use `fc6dffd`.

**In the commit after it** (the fixes of Section 2):
changed: `app/analysis.py`, `app/castle.py`, `app/geometry_engine.py`, `app/mesh_to_nurbs.py`, `app/originals.py`, `app/parser.py`, `app/pipeline.py`, `app/surface_fit.py`, `app/surface_polish.py`, `app/tessellate.py`, `app/trimmer.py`, `app/static/index.html`, `tests/test_castle.py`, `tests/test_surface_fit.py`, `tests/test_surgical_nurbs.py`, `tests/test_tessellate.py`, `HANDOFF_V3.md`
new: `app/part_ends.py`, `tests/test_part_ends.py`, `tests/test_prong_tips.py`

All 137 tests passed (run in groups). One old test was changed on purpose: `test_mixed_stone_rec_layer_heights...` in `tests/test_surgical_nurbs.py` demanded that small prongs end *under* the table, which is what the user asked to change.

**Which route for what**

| | One solid (`version1.0`) | Multi-solid (`version2.0-multisolid`) |
|---|---|---|
| Result | one closed solid, all metal melted together | 63 separate closed solids |
| Joins | smooth blends like Ring V2 | a clean crease where parts meet |
| Surfaces | new NURBS faces laid exactly over the originals | the original Rhino faces themselves |
| Faces | 211 (v3 182) | 1,451 over 56 finished parts |
| Match with Ring V2 within 0.1 mm | 98.0% (measured from our surface to Ring V2) | 99.4% (measured from Ring V2 to ours) |
| Time | about 9 to 14 min | about 5.5 min plugged in, 16 on battery |
| Page | `/` | `/multi` |

The two percentages were measured in opposite directions, so do not compare them directly.

---

## 4. Branch `version1.0`: one blended solid

### 4.1 How it works

1. **Read** (`app/parser.py`): load the file, sort objects into stones, prongs, other metal and hidden. Mesh the metal. Cached in `.cache/*.npz` (only the 5 newest are kept).
2. **Prongs and stones** (`app/pipeline.py`, `geometry_engine.py`, `trimmer.py`, `extend.py`): find every stone's centre, direction, girdle and table; cut prongs to height; extend short ones.
3. **Fine meshes** (`parser.fine_meshes`, new): metal is meshed again from its exact surfaces at 0.002 mm.
4. **Join and smooth** (`app/surface_polish.py`, `unify_and_smooth`): join all metal; clean the holes under stones; give the small prongs domes (`castle.py`); blend part ends into the band (`part_ends.py`); compute a distance field on a fine grid (0.036 mm asked; on this ring it becomes 0.040 mm because of a size limit in `_choose_voxel`); smooth it (`sigma 0.078 mm`, grooves protected); cut the stone seats (`seats.py`); turn the field into a mesh of 360,000 triangles.
5. **Put points back** (new): `_settle` pulls the points onto the smoothed field; `originals.restore` puts every untouched point exactly back on its CAD surface. Within 0.10 mm of an edge the softened shape stays; from 0.24 mm on it is original; in between it fades. Near stones 0.02 to 0.12 mm.
6. **NURBS** (`app/mesh_to_nurbs.py`, `app/surface_fit.py`): split the mesh into large regions, unroll each, fit one trimmed bicubic surface per region through points *and* directions (Section 2.4), join them along shared curves into one closed solid. If a body fails, it falls back to the older quad grid (`quad_layout.py`) and the page says so.
7. **Write and check** (`app/brep3dm.py`, `rhino_version.py`): write a real Rhino polysurface with our own encoder, read it back and check it.
8. **Show** (`app/preview.py`, `app/shading.py`, `app/static/index.html`): three panes with true surface directions. `?guess` in the address shows the old guessed shading.

There is also an older, optional route `NURBS (OCCT)` (`app/nurbs.py`, `app/nurbs_polish.py`). It is slow and joins few parts. Keep it as it is.

### 4.2 Settings the page uses

Prong height 0.45 mm above the girdle for the blue stones, tip roundness 0.75, extend, join, smooth, cut seats, drop curves, Rhino 5, grid 0.036 mm. The small prongs follow `castle_height()` (110% of the stone's crown height) unless a height is typed for `Gem 03`; the page fills in 0.34 by itself.

### 4.3 Results on the real ring (file v5, full run through the page without the preset button, 2026-12-30)

- One valid closed solid, Rhino 5, 211 faces, 793 edges, 1033 mm of edges, 24.9 MB, 25 stones, no quality notes. The division into faces is the same as before the change of Section 2.4. v3 had 182 faces, 699 edges, 958 mm. With the preset button v4 had 224 faces. See Section 9, item 3.
- Largest distance from the smooth mesh 0.015 mm. Largest gap between edges 0.011 mm at a single edge (the old fit gives 0.008 on the same division; up to 0.018 on others).
- 721,000 control points (about a third more than the old fit on the same division), therefore the larger file.
- Untouched faces against the CAD surface: 0.0 um typical, 0.3 um for 90%, 3.8 um for 99% in the mesh (as v3).
- Against Ring V2: 98.0% within 0.1 mm, 99.4% within 0.2 mm (v4's mesh; the mesh step did not change).
- Editing test in OpenCascade (`edits.py`): 17 of 18 right. The added ball at (-9.46, 0.16, -1.52) fails, as in v3 and v4; with another division (214 faces) all 18 were right.
- Time 9 to 14 min, depending on what else the computer does: about 5 min for the mesh, the rest for the NURBS. Opening the finished file in the page takes about 40 s (30 before).

### 4.4 Known limits

- About two thirds of this delicate ring lies within 0.24 mm of an edge, so only about 31% of the surface is exactly original and about 59% at least partly. (The log's `original_share` says 0.25: it counts only triangles with all three corners back.)
- `part_ends` only treats steps up to 0.15 mm on straight, level neighbours. Higher steps, curved ends and steps inside one part are left alone.
- Rhino draws the file with its own triangles. With the setting "Jagged & faster" it can show the same kind of patches as in 2.4 (1) although the surface is right. Ask the designer to set Document Properties > Mesh > "Smooth & slower". rhino3dm cannot store that setting in the file. `BrepFace.SetMesh` exists: finished display meshes could be saved with the file (not tried).
- Small beads between neighbouring blue stone holders are only blended. In Ring V2 the designer filled those gaps with a clean, flat bridge. This is a visible difference.
- Ring V2's stones are about 6% larger. Not changed automatically; there is a size field per stone group.
- A few creased spots remain on seams at tiny sharp features.
- About a quarter of the NURBS surfaces have a tiny fold just outside their trimmed border. Harmless so far, but a suspect if an edit in Rhino fails.
- Now and then an edit fails: v5 1 of 18, v4 1 of 18, v3 the same spot, v2 1 of 36 (and one ball cut 0.23 mm3 off). All known spots are on the side or bottom of the band.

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
- Stones that are not round get no seat. Rows with more than one line of stones are treated like a band.
- The Gemini helper has never been run with a real key (`GEMINI_API_KEY`), only with recorded answers.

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
| Streaks on plain NURBS areas | Points of the true shape every 0.04 mm plus known directions in the fit (`_samples`, `_align`) |
| Dark patches when a finished file is opened in the page | Smaller triangles where the light needs them (`tessellate._finer`) |
| Bump where the stone row ends on the band | Take the step out of both parts **before** the smoothing (`part_ends.py`) and tell `restore` the new shape |
| Leaning shared prongs | Centre from the cut's area, cut square to the middle of the stones' directions |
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
| Directions in the fit without extra points, with a high weight (`reach` 0.15 to 0.4) | Worse between the points: up to 9 and 30 degrees at 99 and 99.9% |
| Choosing control points with the directions switched on | Three times the control points |
| Adding seam points once more after `untangle` | New crossings, a gap of 0.09 mm in one case |
| Rounding the small prongs twice (`round_beads`, then `castle.py`) | Thin, pointed, uneven prongs and half-filled slits |
| Only raising the height of the small prongs | Slanted tips like a fin: the raw tops slope. Take the outline lower, add a straight piece, then the dome |
| Smoothing the row end more strongly instead of blending it | Not tried on purpose: it would also soften the grooves and stones beside it |
| Rhino.Compute | Not needed so far. About $0.10 per core-hour. The free Rhino trial would do for a local comparison. |

### 6.3 Short history

1. Before 2026-12-28 (other agents): smooth mesh, then quad grid NURBS. Designer's complaint: far too many lines.
2. 2026-12-28: new patch layout, then large faces, Rhino 5 as default (`fbdfd12`).
3. 2026-12-29: compared with Ring V2; small prongs domed, stone seats cut (`fc6dffd`).
4. 2026-12-29: looked into the "stretched cloth" look; mostly the viewer.
5. 2026-12-29 and 30: multi-solid route on its own branch (`ba268c0`, `358647b`).
6. 2026-12-30: untouched surfaces kept exactly on `version1.0`. It brought in the leaning prongs, noticed only while writing this file.
7. 2026-12-30: two new comments and the leaning prongs fixed on `version1.0` (Section 2).
8. 2026-12-30, evening: roughness on plain areas fixed, in the NURBS fit and in the page (Section 2.4).

---

## 7. Key facts worth knowing

- **Files checked only with rhino3dm and OpenCascade.** There is no Rhino on this computer. The user's pictures are the only view we have of how it looks in Rhino.
- **Only two real rings have been tested.** Other styles (bezels, channels, engraving, inch files) are untested.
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

**Tests:** 137 on `version1.0`, 127 on `version2.0-multisolid`. Run them in groups at the same time; the whole suite takes several minutes:
```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_audit_fixes.py tests/test_castle.py tests/test_part_ends.py tests/test_prong_tips.py tests/test_rhino_version.py tests/test_viewer_api.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_pipeline.py tests/test_tessellate.py tests/test_quad_layout.py tests/test_surface_fit.py tests/test_surgical_nurbs.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_originals.py tests/test_mesh_to_nurbs.py tests/test_analysis.py tests/test_preview_payload.py tests/test_refine.py
```
The two slow cases in `tests/test_mesh_to_nurbs.py` each take almost 4 minutes alone and give up after 4 minutes of waiting, so run that file when nothing else is running.

**Measuring kit** (in `.cache/handoff/`, only on this computer, not in git):
```powershell
.\.venv\Scripts\python.exe .cache\handoff\tools.py step v4        # table of Section 2.1
.\.venv\Scripts\python.exe .cache\handoff\tools.py heights v4     # table of Section 2.2
.\.venv\Scripts\python.exe .cache\handoff\tools.py lean v4        # leaning prongs, Section 2.3
.\.venv\Scripts\python.exe .cache\handoff\tools.py pictures v4    # raw, v2, v3 and Ring V2 side by side
.\.venv\Scripts\python.exe .cache\handoff\tools.py mesh new1      # run the smoothing step, save it as "new1" (several minutes)
.\.venv\Scripts\python.exe .cache\handoff\tools.py untouched new1 # are untouched faces still exact?
.\.venv\Scripts\python.exe .cache\handoff\tools.py file some.3dm  # valid, solid, faces, edges
.\.venv\Scripts\python.exe .cache\handoff\tools.py ringv2 some.3dm # distance to Ring V2
.\.venv\Scripts\python.exe .cache\handoff\tools.py take some.3dm page # a saved file, turned back, as "page" for the commands above
```
`mesh` takes about 4 min, the others under a minute. `ringv2` needs the saved mesh file, not the NURBS file. The kit holds Ring V2 already aligned to the raw ring (`ringv2.npz`), our results (`v2.npz`, `v3.npz`, `v4.npz` without the preset button, `v4_page.npz` with it, `white030.npz`; `new1` is a half-way version with slanted small prongs, do not use it) and comparison pictures (`compare_v4_row_ends.png`, `compare_v4_small_prongs.png`: v2, v3, v4, Ring V2; `compare_v4_seam_lines.png`: lines of v3 and v4). `edits.py FILE.3dm`, then `edits.py go 5`, does real cuts and holes on a NURBS file. `ripple.py FILE.3dm` measures how calm the exact surfaces are (Section 2.4, about 2 min). `open_page.mjs FILE.3dm NAME PORT` opens finished files in the real page and takes pictures from fixed places: `VIEWS='[["name",[target],[eye]]]'` in mm of the file, `MORE='[["FILE2","NAME2"]]'` for more files. `page_run.mjs` drives the real page in hidden Edge: start the server on port 8123, then `node .cache\handoff\page_run.mjs full 8123`. It works from there and takes about 15 min (21 when tests run beside it). Its tab must stay visible: a browser pauses hidden tabs, and Edge once opened extension pages in front of it, so the NURBS step never started. The script now switches extensions off. The same can happen to a user who changes tabs while waiting: the NURBS step then starts when they come back.

**Files made for the designer** (in `.cache/`, not in git)

| File | What |
|---|---|
| `ring_for_designer_rhino5_v5.3dm` | **newest**: as v4, but calm surfaces without streaks |
| `ring_for_designer_rhino5_v4.3dm` | smooth row ends, higher small prongs, straight shared prongs; fine streaks |
| `ring_for_designer_rhino5_v3.3dm` | exact untouched surfaces, but leaning prongs and the bump |
| `ring_for_designer_rhino5_v2.3dm` | the one before |
| `ring_multisolid_rhino5.3dm` | multi-solid result |

**Before calling a change done:** run the tests; run the whole ring once; check valid, solid, face count, `untouched`, `step`, `heights`; run `ripple.py`; open the finished file in the page and look at it from several sides, also from the inside; save a new numbered file for the designer; update this file. Compare the new pictures with v2 as well as with the raw file and Ring V2: that is how the leaning prongs were finally noticed.

---

## 9. What to do next

**First**
1. Hear what the user and the designer say about `ring_for_designer_rhino5_v5.3dm`: row ends, height of the small prongs, calm surfaces.
2. Bring the row ends and the small-prong height to `version2.0-multisolid` (see also 6).
3. Fewer lines. How the ring is divided into faces is partly chance: it starts with about 150 regions, and every region that cannot be laid out flat is cut in half, up to 9 times. The same method gives 195 faces for the v3 shape without the preset button and 211 to 224 for v4. Two ideas, not tried: cut a failing region where it fails instead of in the middle; or divide the ring in two or three ways and keep the one with the least line.

**Then, most useful first**
4. Fill the gaps between neighbouring blue stone holders with a clean bridge, as in Ring V2.
5. Have the designer open the files in Rhino 5 and try normal edits: one closed polysurface? cut, hole, added piece, fillet? Which do they prefer, one solid or multi-solid?
6. Merge the two branches so one program offers both routes.
7. Test other rings. One ring proves little for a product to be sold.
8. Try the Gemini helper with a real key. It could also look at before and after pictures and point out bumps like 2.1.
9. Speed, now about 9 to 14 min. In `surface_fit._Planner.plan` every round of splitting lays out all 200 regions again although only a few changed. Keeping the ones whose border did not change should give exactly the same result much faster (not tried).
10. For selling: storing jobs, several users, running on a server (Docker image not tested with the current code), licence check of all parts.

---

## 10. Open questions

For the user:
1. Is the new height of the small prongs right (a little above the table)?
2. Should the blue stones' prongs also go up a little (ours 0.44 mm, Ring V2 about 0.50)?
3. One solid or multi-solid as the main product, or both?

For the designer:
4. Does the file open in Rhino 5 as one closed polysurface, and do normal edits work?
5. Are the remaining lines acceptable?
