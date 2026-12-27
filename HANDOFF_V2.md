# `glamshot-3dm-prong-analyzer` — Complete Engineering Handoff (`HANDOFF_V2.md`)

> **Updated:** 2026-12-26 (`IST`, `+05:30`)
> **Branch / HEAD:** `version1.0` at **`e1551d8`** (`origin/version1.0`, `origin/test-improve` — includes `2f68486` + 5 subsequent team commits `1fd83cd`..`e1551d8`).
> **Python / Tests:** Python `3.13.7` in `.venv/`, **`65` tests** in `tests/` *(last full run verified by this session was `61 passed, 55 warnings in 153.58s` at `2f68486`; 4 tests were added in `tests/test_surgical_nurbs.py` by the team — re-run `pytest -v` to verify `e1551d8`)*.
> **Companion docs:**
> - `AGENTS.md` — concise auto-loaded workspace rules & original `Current/` vs `Expected/` defect list.
> - `CONVERSATION_HANDOFF.md` — verbatim transcript from the **previous laptop** (up through commit `5a10188`).
> - **This file (`HANDOFF_V2.md`)** — everything done on the current device after `5a10188`: client clarifications, cost/licensing analysis, all workflow options considered, chosen path, every code change & commit, every test iteration (`Latest_1`–`Latest_5`, `Meshtonurb1`), all benchmarks, what worked vs what failed, and exact next steps.

---

## 1. Quick-Start (For a New Agent or Developer)

### Environment & Commands (Windows PowerShell 5.1 — no `&&` or `||`)
```powershell
# Setup (only if .venv is missing)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run full automated test suite (65 tests at e1551d8; previously 61 passed at 2f68486)
.\.venv\Scripts\python.exe -m pytest -v

# Start local FastAPI server + Three.js viewer UI
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000

# Standalone CLI Rhino version converter (Rhino 5 / 6 / 7)
.\.venv\Scripts\python.exe convert_3dm.py <file.3dm> --rhino 5 6
```
- **Docker:** `Dockerfile` uses `python:3.11-slim` with `libgl1 libglib2.0-0 libgomp1`.
- **Dependencies (`requirements.txt`):** `rhino3dm>=8.0,<9` *(pinned `<9` because v9 broke `NurbsSurfacePointList` subscripting)*, `trimesh>=4.0`, `manifold3d>=2.5`, `cadquery-ocp` (OpenCascade / `OCP` + `vtk` 9.6), `numpy`, `scipy`, `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `pytest`, `httpx`, `psutil`, `networkx`, **`pyquadriflow>=0.0.4`** *(added uncommitted; MIT license, wheel bundles Windows `ctypes_QuadriFlow.dll` and Linux `ctypes_QuadriFlow.so`)*.
- **Browser UI note:** After restarting `uvicorn`, **hard-refresh (`Ctrl+F5`)** so updated `app/static/index.html` JS loads.

### Real Reference `.3dm` Files in Repo Root *(UNTRACKED — NEVER COMMIT)*
Inspected directly with `rhino3dm`:
- `DR100180SB-DCRG0366-LJ-R01084.3dm` — **raw input** ring. Rhino 5 (`archive=50`), `Millimeters`, `95` active objects (`63 Brep`, `25 InstanceReference`, `6 NurbsCurve`, `1 LineCurve`). Layers include `Gem 01` (10 blue sapphires), `Gem 03` (15 small white diamonds inside a scalloped/castle rail), `Gem` (1 hidden), `Metal 01` (prongs + static bodies).
- `Ring V2.3dm` — **expected visual reference** (NOT editable CAD!). Rhino 5 (`archive=50`), `Millimeters`, `79` active objects (`54 Mesh`, `15 InstanceReference`, `10 Brep`). Only the 10 `Gem 02` stones are `Brep`; **all metal is triangle `Mesh`**. Its slightly pillowy blends and gently wavy hole rims strongly indicate volumetric smoothing / `ShrinkWrap` / `SubD` / ZBrush rather than hand-rolled exact analytic fillets.

---

## 2. Hard Product Requirements, User Decisions & Resolved Ambiguities

These were explicitly confirmed by the user across sessions:

| Topic | Decision / Requirement |
|---|---|
| **Input format** | Current `.3dm` format (Rhino 5/6/7, including "Save Small" without render meshes). |
| **Output format (hard rule)** | Final file **MUST** be editable **`.3dm` NURBS polysurface** (`rhino3dm.Brep` with curved `ON_NurbsSurface` faces, closed/solid/valid — **NOT** just baked triangle meshes and **NOT** flat triangles from `Brep.CreateFromMesh`). Doesn't matter if we break/reconstruct geometry internally to get there. |
| **Cached render meshes** | **Not required** in output `.3dm` (changeable later). |
| **Metal merging** | Selecting a metal component in the expected output selected the whole metal, so **merge all metal into one closed solid** (while keeping gems, layers, materials, blocks, and mm units intact). |
| **Purpose / urgency** | Both rendering/glamshots AND eventual manufacturing. Immediate priority was looking clean on screen for product launch in a few days; exact manufacturing rules can be tuned later. Expected output doesn't need to be an exact geometric match — just very close to ready for working ahead. |
| **Square peg in shank (`Current/04.53.46 (1)`)** | User viewed from all angles — likely a rendering artifact; no junk geometry confirmed. |
| **Big blue sapphire prongs (`Gem 01`)** | User wanted slightly taller than v3 (`0.43–0.44 mm`) but shorter than v4-draft (`0.49 mm`) → settled on **`+2%` above crown** (`round(crown_h * 1.02, 2)` ≈ **`0.45 mm`** above girdle). |
| **White-diamond castle walls (`Gem 03`)** | Must be **both trimmed AND rounded** (just enough metal to hold the stone: `max(0.14, 0.52 * crown_h)` ≈ `0.15 mm` above girdle), **AND deep narrow ridges/divider slits MUST stay deep/unfilled** (only mild rounding at the bottom of the valley, NOT filled into shallow waves). |
| **Sharp/geometric designs** | Future add-on (e.g., emerald bezels, knife-edges, channel baguettes, engravings). Future UX idea: jeweler describes requirements in natural language, AI maps to structured recipe flags, deterministic math executes. |
| **Volume / latency** | **Low volume, on-demand** (a person uploads one ring and we process it live). Waiting **minutes is completely acceptable**. |
| **External APIs** | **NO Rhino.Compute and NO Gemini API right now** — build and test everything **100% open-source** first. Gemini API key exists (client willing to pay if added later); Rhino commercial approval is still pending verification. |
| **AI layer rule (future)** | Gemini Vision + structured JSON only for **semantic/planning/QA/natural-language control** tasks — **never** emit raw 3D geometry or coordinates. |
| **Logging** | Keep `app/logging_setup.py` and backend progress logs intact (added by user so pipeline progress can be monitored live). |
| **Git hygiene** | **Never commit** `.venv/`, `.cache/`, `__pycache__/`, `.pytest_cache/`, duplicate `.zip` archives, client `.3dm` files (`DR100180SB*.3dm`, `Ring V2.3dm`), `Tests_all/`, or untracked `Expected/Screenshot*.png`. Always ask before committing/pushing. |

---

## 3. Workflow Options Considered (Chosen vs Active vs Future vs Rejected)

### Summary Matrix

| Option | Status | Editable `.3dm` NURBS? | Quality vs `Expected/` | Cost / License | Speed (63-Brep ring) |
|---|---|---|---|---|---|
| **Option 1: Surgical OpenCascade Upgrade** (`app/nurbs.py`, `app/nurbs_polish.py`) | Built & kept as opt-in tab **`NURBS (OCCT)`** (unchecked checkbox) | Yes — exact analytic OCCT `Brep` polysurface | Limited (~40–60% on complex cast rings; fails vertical castle corners & many curved joins) | Free (LGPL OpenCascade) | ~14 min (timeouts/skips on messy joins) |
| **Option 2: Unified SDF Mesh → `QuadriFlow` → Catmull-Clark → Packed Bicubic `ON_Brep`** (`app/surface_polish.py` + `app/mesh_to_nurbs.py`) | **CHOSEN & ACTIVE** (tabs **`Mesh (Smooth)`** + auto-launched **`Mesh → NURBS`**) | **Yes** — real closed solid degree `(3, 3)` `ON_NurbsSurface` `ON_Brep` (up to `16×16` C² multi-span sheets) | `Mesh (Smooth)` ≈ 95%+ (user called it "perfect" in `Latest_5`); `Mesh → NURBS` v2 (`60k`) matches to `p50=1.6 µm / p95=10.1 µm` *(awaiting user visual re-test)* | Free (MIT `pyquadriflow`, Apache 2.0 `manifold3d`, BSD `vtk`/`scipy`) | Mesh: ~20–40s; `Mesh → NURBS` v2: **`109s`** (runs async in background) |
| **Option 3: `Rhino.Compute`** (McNeel headless Rhino 8 API: `ShrinkWrap → QuadRemesh → ToSubD → ToNURBS` + native `.3dm` I/O) | **Planned upgrade** if client approves commercial billing | **Yes** — native McNeel `Brep` / `SubD` / lossless `.3dm` (5/6/7/8) | Highest (~95–99%) + eliminates `brep3dm.py` binary encoder | ~$0.10 / vCPU-hr + EC2 VM (see Section 3.1) | ~30–120s (cold start ~1 min if VM stopped) |
| **Option 4: Gemini Vision QA + Recipe Layer** | Future add-on | Semantic/QA helper only | Catches missed defects via macro crops + retry loop; enables natural-language zone overrides | ~$0.01–$0.02 / ring (Gemini 2.5 Flash) | +5–15s |

### 3.1 `Rhino.Compute` Exact Billing & Low-Volume Slabs (Researched 2026-12-23)
- **Rate:** **`$0.10` per logical core / thread (vCPU) per hour**, pro-rated per minute.
  - Hyperthreading counts (6 physical cores / 12 threads = 12 vCPUs = `$1.20/hr`).
  - Uptime-based while `compute.geometry.exe` workers are alive (NOT per-request, NOT per-instance).
  - Parent `rhino.compute.exe` HTTP listener does NOT accrue charges while idle; default `--idlespan` is `3600 s` (1 hr) — lowering to `5–15 min` cuts idle spend (cold start several seconds to ~1 min).
  - No stated monthly minimum on direct McNeel billing.
- **License trap:** Dev/testing on a desktop OS can use a single-user Rhino 8 Commercial License (`$995` USD perpetual, `$595` upgrade). **Production on Windows Server REQUIRES Core-Hour Billing** via a separate Rhino Accounts Team with zero regular Commercial/Educational licenses attached (`RHINO_TOKEN`), **OR** via the **AWS Marketplace AMI** (same `$0.10/vCPU-hr` metered on your AWS bill, stopping EC2 stops metering).
- **Recommended prod VM:** Windows Server `m6i.large` (2 vCPU, 8 GB RAM):
  - 24/7 active: ~$140 EC2 + `$146` McNeel + ~$5 EBS ≈ **`$291/mo`**.
  - On-demand auto-start/stop (EC2 stopped when idle, 5 min `--idlespan`):
    - **1–50 rings/mo:** ~$5 EBS + ~$0.03–$0.05/ring compute → **~$5.30–$7.50/mo** total (`~$0.11–$0.15/ring` + ~$0.015 Gemini optional).
    - **51–150 rings/mo:** **~$6–$11/mo** total.
    - **151–500 rings/mo:** ~60% warm (`$0.026/ring`) + `$5` EBS → **`$8.93–$18.00/mo`** (`$0.036–$0.059/ring`, or `$0.051–$0.074` w/ Gemini).
    - **501–2,000 rings/mo:** ~88% warm (`$0.015/ring`) + `$5` EBS → **`$12.52–$35.00/mo`** (`$0.018–$0.025/ring`, or `$0.033–$0.040` w/ Gemini).
    - **2,001–10,000 rings/mo:** ~95%+ warm (`$0.011/ring`) + `$5` EBS → **`$29–$103/mo`** (`$0.010–$0.014/ring`, or `$0.025–$0.029` w/ Gemini).
  - **Linux caveat:** `Rhino.Compute` on Linux/Docker (Ubuntu 24.04 / Amazon Linux 2023) halves EC2 cost (`m6i.large` ~$70 vs ~$140), **but** is currently a **Beta tied to Rhino 9** and McNeel advises against critical production use right now.
- **Note on `rhino3dm 8.35.0`:** Verified directly — `rhino3dm` has **NO** `QuadRemesh`, `ToSubD`, `SubD.ToBrep`, or `Brep.CreateFromSubD` APIs.

### 3.2 Exploratory / Rejected Alternatives & Licensing Notes
- **`AutoRemesher 1.2.0` (MIT, Windows CLI):** Benchmarked on `360k`-tri `metal_v4.obj` (`target=15000`). Result: `11.518s`, `10,413` quads, **`96` non-quads** (`2` tris + `94` pentagons), **`32` non-manifold edges**, `p50=0.034 mm / p95=0.089 mm`. **Rejected** in favor of `pyQuadriFlow` (pure-quad, zero non-manifold edges).
- **`rqmesh 0.1.0` (Apache 2.0):** Wheel downloaded to old scratch only; NOT benchmarked because `pyQuadriFlow` passed manifold/pure-quad checks cleanly.
- **`MeshLib`:** Commercial paid license required for business use — **avoided**.
- **`PyMeshLab`:** GPL v3 — **avoided** for commercial compatibility.
- **`OpenVDB` (`pyopenvdb`):** Apache 2.0, great for SDF smooth-min (`smin`), **no reliable Windows/Python 3.13 pip wheels** (would need Conda/Docker). Replaced cleanly by `vtk` 9.6 (`vtkPolyDataToImageStencil` + `vtkImageEuclideanDistance` + `vtkImplicitPolyDataDistance`) + `scipy.ndimage` already bundled with `cadquery-ocp`.
- **`pynanoinstantmeshes`:** Lacks reliable Windows/Python 3.13 pip wheels.
- **Pure SDF/OpenVDB triangle mesh final output:** **Rejected** by hard requirement (not editable NURBS).
- **Direct `ON_SubD` binary encoding in `brep3dm.py`:** Rejected (undocumented complex openNURBS binary format; `ON_Brep` degree `(3,3)` already works cleanly in Rhino 5/6/7/8).
- **`QuadriFlow` flags tested & rejected (Section 5.7):**
  - `minimum_cost_flow=True` (`-mcf`): **hung past 300s** — never enable in production.
  - `preserve_sharp=True` (`-sharp`): **worse** (`dot<0 = 38`, `max = 0.8025 mm` vs `0.3639 mm` at `28k`).
  - `adaptive_scale=True`: produced identical fold count (`35`) & twist on `28k`; set to `False` for uniform scale on thin struts.
- **Future strong exploratory candidates (if `Mesh → NURBS` v2 still shows imperfections):**
  1. **Direct SDF → pure-quad Surface Nets / Manifold Dual Contouring** (straight from `surface_polish.py`'s exact `sdf_smooth` grid, bypassing `QuadriFlow` completely — ~0.5s, **zero** strut twists, 100% symmetric capture of all 14 `Gem 03` ridges; needs careful grid resolution + fairing to hide axis alignment).
  2. **Exact Loop-Schaefer / Peters `G¹` extraordinary corner patches** (or degree `(4, 4)`/`(5, 5)` patches around valence `!= 4` vertices) — eliminates remaining `p50=3.05° / p95=10.40°` spoke normal jump.
  3. **Localized or global 1× Catmull-Clark subdivision** before shrinkwrap/packing (shrinks extraordinary zone radius by `2×`, area by `4×`; watch `.3dm` size and edge count).

---

## 4. Current Codebase Architecture Map

### `app/` Modules
| File | Role |
|---|---|
| `app/main.py` | FastAPI server, job cache (`_JOBS`, last 10 jobs), `_M2N_STATE`, sync endpoints (`/api/preview`, `/api/process`, `/api/preview-nurbs/{job}`, `/api/compare/{job}`, `/api/download*`, `/process-3dm`), **`smooth_voxel_mm`** param (`0` or `0.015–0.08`, default **`0.02`**), and async `Mesh → NURBS` endpoints (`/api/mesh-to-nurbs/{job}`, `/api/mesh-to-nurbs-status/{job}`, `/api/preview-mesh-nurbs/{job}`, `/api/download-mesh-nurbs/{job}`). |
| `app/static/index.html` | Three.js `0.160.0` side-by-side viewer, Shape Check (Matte/Curvature/Zebra/Distance-to-ref, Cross-section, Close-up, Measure, Parts list), `#srcTog` **3 tabs (`Mesh (Smooth)`, `Mesh → NURBS`, `NURBS (OCCT)`)**, auto-launches `startMeshToNurbs(job)`, shows **`trimmed.3dm (MESH only — not NURBS)`** & `.step` downloads immediately, shows `#dlMeshNurbs` right away as `"preparing…"` with live timer / tab title notification / `scrollIntoView`, unchecked `nurbs` (OCCT) checkbox, opt-in `drop_thin_strands` checkbox, `blend` checked by default. |
| `app/pipeline.py` | End-to-end orchestrator: loads `.3dm`, analyzes frames, trims/domes/extends/rounds beads, removes thin strands (opt-in), runs `surface_polish.unify_and_smooth()` (passing **`protect_meshes=[...PRONG]`** and **`voxel=smooth_voxel_mm, tile_mm=4.0`** when `smooth_voxel_mm` is non-zero, default `0.02`), exports `out.3dm`, optionally runs legacy `nurbs.export_step()`. |
| `app/parser.py` | Reads `.3dm` into mm, handles block instances (`InstanceDefinition`/`InstanceReference`), disk mesh cache (`.cache/`), classifies `GEM`/`PRONG`/`STATIC`/`HIDDEN`. |
| `app/tessellate.py` | OpenCascade tessellation of `rhino3dm.Brep` NURBS (handles "Save Small" files with no cached render meshes). |
| `app/geometry_engine.py` | Fits stone frames (center, table normal, girdle height, radius, crown angle); matches prongs to stones; computes trim planes. |
| `app/analysis.py` | Measures prong heights/roundness/tip radius; geometric prong-ownership detection per stone layer; recommends **`round(crown_h * 1.02, 2)`** for standalone prong layers (`Gem 01` → `0.45 mm`, `Gem 03` → `0.15 mm`), **`rec_roundness = 0.75–0.80`**. |
| `app/trimmer.py` | `manifold3d` watertight plane cut, ellipsoidal dome cap, conformal local edge refinement, Taubin smoothing with `0.08 mm` gem keep-out lock. |
| `app/extend.py` | Short-prong extension, bead rounding (with lower-wall protection), metal union (`_solid`, `_drop_voids`), lay-flat Z=0, stone resizing, loose-part removal, **`thin_strands()`** opt-in filter (`< 0.10 mm`). |
| `app/surface_polish.py` | **Core `Mesh (Smooth)` engine (preserve quality — user confirmed `Latest_5` mesh looks "perfect"):** merges all metal via `manifold3d`, removes bore overshoots & boxy castle retainers (inspecting only `static_meshes`, subtracting **`protect_meshes` prongs** from the retainer ring tool), **`_tiled_isosurface()`** fine-voxel **`0.02 mm`** tiled SDF builder (`tile_mm=4.0`, lattice shifted `[0.2713, 0.3719, 0.4241]` voxels off round CAD planes, parallel workers sized by free RAM, `vtkCleanPolyData` seam welding; falls back to single coarser grid if `smooth_voxel_mm=0` or `drop_thin_strands=True`), **`_groove_preserving_smooth()`** (`sigma_mm=0.078`, `groove_sigma_mm=0.022`, gradient gate `|∇G_0.052| < 0.74`), bore & gem SDF clamping, `vtkFlyingEdges3D` + `vtkWindowedSincPolyDataFilter` (`30` iters, `PassBand=0.04`, `max_faces=360000`), and **`_repair_watertight()`** (drops smallest extra faces on >2-way edges + `fill_holes`). |
| `app/mesh_to_nurbs.py` | **Option 2 `Mesh → NURBS` engine:** isolated `pyquadriflow` worker (`ctypes_QuadriFlow.dll`/`.so` direct call with fixed `free_mem(md)` pointer bug), `60k` uniform-scale remesh (`max_input_tris=min(360000, max(60000, 8*target_quads))`, `adaptive_scale=False`), 4-phase untangle + flip-guarded normal-only inverse-limit shrinkwrap, exact mirror-symmetric Catmull-Clark tangent masks (`_cc_tangent_weights`), `_smooth_extraordinary_twists()`, Boehm knot-insertion clamping (`_uniform_clamp_matrix`, verified `M=1..16 < 1e-11`), exact `C²` multi-span regular-strip packing up to **`16×16`**, in-place `File3dm` replacement preserving gems/blocks/layers/materials/mm units, `m2n_preview.npz` cache. |
| `app/nurbs.py` | Legacy OCCT NURBS pipeline (`export_step`, `smooth_tip`, `extend_to_plane`, `dome_beads`, checkpointed `_blend_isolated`, `_polish_isolated`). |
| `app/nurbs_polish.py` | Surgical OCCT helpers (`detect_bores`, `clean_azur_bores`, `_retainer_zones`, `trim_and_round_retainers`, `soften_convex_edges`, `edge_dihedral`, `unify`). `_retainer_zones` is also reused by `surface_polish.py`! |
| `app/brep3dm.py` | Custom openNURBS binary encoder building real valid closed `rhino3dm.Brep` polysurfaces from OCCT solids OR from `mesh_to_nurbs.py` patch grids (`_assemble_once`, `_surface_record`, `_curve_record`). Expects **full clamped knot vectors** (`order + n_cv`, drops `[1:-1]` internally). |
| `app/exporter.py` | Writes modified mesh results back into `.3dm`. |
| `app/preview.py` | Builds compact preview payloads + `_suggest()` (fixed to default stone scale to `100%`, no hardcoded Ring-V2 enlargement). |
| `app/compare.py` | Reference alignment + vertex deviation heatmap (currently wired to `NURBS (OCCT)` only). |
| `app/rhino_version.py` | Re-save + read-back verification for Rhino 5/6/7. |
| `app/logging_setup.py` | Timestamped backend logging (keep intact!). |
| `app/resources.py` | RAM check via `psutil` for safe worker concurrency. |

### `tests/` (65 tests at `e1551d8`)
`test_analysis.py` (2), `test_mesh_to_nurbs.py` (4), `test_pipeline.py` (17), `test_preview_payload.py` (1), `test_refine.py` (2), `test_rhino_version.py` (12), `test_surgical_nurbs.py` (21 — 4 added by team commits `1fd83cd`..`93b058e`), `test_tessellate.py` (4), `test_viewer_api.py` (2).

---

## 5. Complete Chronological History (What Was Tried, What Worked, What Failed)

### 5.1 Baseline & Initial Deep Audit (up to `5a10188`)
Original code had 8 real bugs discovered on audit:
1. `NURBS` didn't merge metal unless `blend=True`, and even then skipped `STATIC↔STATIC`.
2. Single OCCT crash in `_blend_isolated` wiped out ALL fillets for the whole ring.
3. Missing `SetFuzzyValue(1e-4)`, `ShapeUpgrade_UnifySameDomain`, `QuasiAngular` / chamfer / per-contour fallbacks.
4. `preview.py` `_suggest()` hardcoded Ring-V2 stone scaling (`106.5%` / `106.3%`) onto every uploaded ring.
5. `smooth_tip` ignored `finish="flush"` and `tip_roundness`.
6. Castle/scalloped walls inside `STATIC` bodies were undetected; `dome_beads` failed all-or-nothing.
7. Zero azur-bore intrusion cleanup.
8. Dangling `MaterialIndex` in `_write_3dm`, unconditional `.step` export, dead `_cover()` code in `brep3dm.py`, missing `nurbs`/`blend` flags on `/process-3dm`.

### 5.2 Commit `96f50d8` (tag `checkpoint-occt-v1` on `handoff/context-and-images`) — OCCT Surgical Upgrade v1
- Added `app/nurbs_polish.py` + `app/logging_setup.py`, fixed all 8 audit bugs above, upgraded `app/brep3dm.py`, added `tests/test_surgical_nurbs.py`.
- Verified: **`48 passed, 1 warning`**; valid closed OCCT solids jumped `14/28 → 27/28` (rescuing `[27]`, the 448-face scalloped rail).

### 5.3 `Tests_all/Latest_1/` & `Tests_all/Latest_2/` — Diagnostics
- **`Latest_1/`** looked unchanged because **all 3 screenshots were on the `Mesh` tab** (OCCT upgrades only ran in `NURBS`!), and `round_beads()` dented the white-diamond outer band wall (120-pass plain Laplacian smoothing down to `lo=-0.3 mm` with no gem lock).
- **`Latest_2/`** looked unchanged because **"Merge & polish all metal" (`blend`) started unchecked by default** (and wasn't ticked by `#preset` or `_suggest()`), so `do_smooth`, `do_bores`, `do_retainers`, `do_soften`, and `merge_all` were all `False`. Also discovered `Ring V2.3dm` is mostly `Mesh`, not `Brep`.

### 5.4 Commit `55ed1f9` (`version1.0`) — Exact Narrow-Band SDF Mesh Smoothing
- Built `app/surface_polish.py` (exact narrow-band SDF via `vtkImplicitPolyDataDistance`, `sigma_mm=0.078`, `WindowedSinc` 35 iters / `PassBand=0.03`, `max_faces=360k`), fixed bore (`0.020 mm`) / retainer (`0.52 * crown_h`) handling, per-layer heights, `blend` default **on**.
- Resolved `Latest_3/` feedback ("70% there, wavy flat walls, sapphire prongs slightly tall, white-diamond walls too tall").

### 5.5 Commit `57aab67` (`HEAD -> version1.0, origin/version1.0`) — `Version 1.0.1`
- Resolved `Latest_4/` feedback + uploaded eternity-ring screenshots:
  1. **Groove-preserving SDF (`_groove_preserving_smooth`):** pure-geometry `|∇ G_0.052(sdf_raw)| < 0.74` gate blocks upward metal filling inside narrow opposing-wall slits/ridges (`groove_sigma_mm=0.022`) while keeping flat walls mirror-smooth and wide 90° joins (`0.978–0.999`) fully filleted.
  2. **Sapphire prongs `+2%`:** `round(crown_h * 1.02, 2)` (`Gem 01`: `0.49 → 0.45 mm` above girdle). `#preset` set to `0.01 mm` above table, `tip_roundness=0.8`.
  3. **Other jewelry shared-prong fix:** passed `static_meshes` explicitly into `_retainer_zones()` (even when `[]`) so standalone prongs on eternity bands aren't chopped down; raised flat-top threshold `0.92 → 0.96`; stopped `analysis.py` from downgrading `rec_roundness` to `0.5` (now `0.75–0.80`).
  4. **Opt-in thin-strand removal:** `drop_thin_strands` checkbox (`< 0.10 mm`) wired through `extend.thin_strands` + `surface_polish._strip_thin_bridges`.
- **User verdict in `Tests_all/Latest_5/Screenshot 2026-12-23 235420.png`:** **`Mesh (Smooth)` looks PERFECT.**

### 5.6 `Tests_all/Latest_5/` — Why `NURBS (Editable)` Missed Edits *(Uncommitted OCCT Fixes)*
- `Latest_5/image.png` & `235432.png` really only had prong trimming. Found & fixed **4 bugs** in `app/nurbs.py` + `app/nurbs_polish.py`:
  1. `_try_fuse` upper volume bound `a_v + b_v + 1e-4` rejected 5 valid curved fusions drifting `+0.01%..+1.3%` → widened to `(a_v + b_v) * 1.02 + 0.05` (`vr > 0`, lower `max(a_v, b_v) * 0.99`).
  2. Rejected/failed pairs weren't persisted into `skipped_fuse` (retried until timeout) → persisted + raised `_blend_isolated` to `timeout=120s, max_total_s=360s`.
  3. `_polish_isolated` timed out at `90s` on `obj[35]` (`66s + 49s`) → raised to `180s`, skip tiny unmerged parts (`_volume(s) < 2.0`), castle-wall deadline `40s → 25s`, smaller radii `(0.04, 0.025)` / chamfer `(0.025,)`.
  4. Inner annular cutter `0.85 * R` left a thin inner flange → changed to **`0.76 * R`**.
- **Why we still moved to Option 2:** even fixed, OCCT took **~14 min** on the 62-part ring, merged only **`10/62`** parts (`filleted=1, sharp=9`), got `rounded_edges=0` on vertical castle corners, and left sapphire bores unmerged. Verified `57 passed` at that point.

### 5.7 Option 2: `Mesh → NURBS` v1 (`28k`) — Built, Fixed Bugs, Tested on Real Ring *(Uncommitted)*
- Benchmarked `AutoRemesher 1.2.0` (rejected: `32` non-manifold edges, `96` non-quads) vs **`pyQuadriFlow 0.0.4`** (MIT, winner: 100% pure-quad, 100% closed 2-manifold, `euler=-64` exact).
- Bugs fixed while building `app/mesh_to_nurbs.py`:
  - `pyQuadriFlow.py` upstream wrapper passed `mdc` struct instead of `md` pointer to `free_mem` → called `ctypes_QuadriFlow.dll` directly with `ctypes.POINTER(_QFMeshData)`.
  - Skewed `n=4` eigenvector (`we[1]=0.04231`) → exact analytical mirror-symmetric tangent mask (`_cc_tangent_weights`, verified to `1e-12` at `n=4`: `we=[1/9,0,-1/9,0]`, `wc=[1/36,-1/36,-1/36,1/36]`).
  - `nf.InstanceDefinitions.Add` signature mismatch → edited `File3dm.Read()` **in place**, deleting/replacing only metal `Mesh` objects.
  - Windows `WinError 32` temp-dir lock → `with np.load(out_p) as out:`.
  - `_uniform_clamp_matrix(M)` Boehm right-endpoint clamping `IndexError: 16` → fixed span selection `[knots[k] < M <= knots[k+1]]` and `i <= k - p`, verified against `rhino3dm.NurbsCurve` (`< 1e-11`).
  - `_diag_corner` wrong CCW edge lookup + missing loop self-edge guard → fixed to `he[(v_mid, v_a)]` checking `(tk+3)%4 == v_b`, duplicate edge rejection, and 4-corner `V_lim` check (`< 1e-7`).
- Result on `out_v4.3dm` (`28k` packed `10×10`): `27,871 → 7,061` faces, `29.8 MB`, `50.59s`, `IsSolid=True, IsValid=True`, `NURBS→Mesh p50=0.6 µm / p95=8.3 µm / max=0.1267 mm`. Rhino 5/6/7 readback all valid & solid.
- Added 3rd tab **`Mesh → NURBS`** + auto-launch + async endpoints; switched legacy `nurbs` (`OCCT`) to unchecked opt-in checkbox. `61 passed`.

### 5.8 `Tests_all/Meshtonurb1/` Diagnosis & `v2` (`60k`) Upgrade *(CURRENT WORKING TREE — Uncommitted)*
User manually tested v1 (`28k`) and uploaded **12 screenshots** in `Tests_all/Meshtonurb1/`:
- **Symptoms seen:** crumpled/hammered ripples on bore rims, inner rail wall, and outer shoulders; **twisted/crushed vertical strut** (`013950`, `014001`); **white-diamond castle ridges bridged/melted on some stones and preserved on others** (`013512`, `013658`, `013808`, `013818`).
- **Stage-by-stage isolation proved 4 exact root causes in `mesh_to_nurbs.py` (`Mesh (Smooth)` itself was clean!):**
  - `Mesh (Smooth)` had `p99=20.20°`, `gt25=0.43%`, all 14 `Gem 03` gaps uniform (`0.186–0.214 mm`).
  - `v1 (28k)` had `Mesh→NURBS p99=34.12°`, `gt25=2.84%`, `Gem 03` gaps swinging wildly (`0.150–0.249 mm`), and a **`0.38 mm` collapsed crater** on strut `part #93` at `[-3.48, 1.42, 7.52]`.
  1. **Raw `QuadriFlow` (`28k`, `150k` decimated, `ada=T`) already folded `35` quads** (`min_dot=-0.994`, `max=0.3639 mm`).
  2. **Unregularized per-vertex shrinkwrap tripled folds (`35 → 101`, `p99: 64° → 80°`, `vol: 230.6 → 236.5 mm³`)** and created hammered ripples via hard `dot > 0.25` cutoff + Nyquist amplification.
  3. **Uncorrected extraordinary-vertex twists (`val = 3, 5`)** caused `p50=5.24° / p95=16.15°` cross-edge normal jumps right under Three.js's `35°` crease angle.
  4. **`10×10` packing cap** limited sheet merging.

- **`QuadriFlow` Flag Benchmark (real `out_v4.3dm`, `360k` full input for `45k`/`60k`):**

  | Preset | Time | Manifold | Quads | `e50` (mm) | `dot<0` | `dot<0.5` | `minD` | `p95` (mm) | `max` (mm) | Vol (`mm³`) |
  |---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `28k ada=F mcf=F sh=F` | 67.4s | OK | 27,871 | 0.176 | 35 | 159 | -0.99 | 0.0353 | 0.3639 | 230.62 |
  | `28k ada=F mcf=T sh=F` | >300s (hung) | — | — | — | — | — | — | — | — | — |
  | `28k ada=F mcf=F sh=T` | ~95s | OK | 26,324 | 0.178 | 38 | 177 | -1.00 | 0.0381 | **0.8025** | 228.71 |
  | `45k ada=F mcf=F sh=F` | ~106s | OK | 45,679 | 0.137 | 49 | 209 | -0.98 | 0.0229 | 0.7235 | 231.53 |
  | **`60k ada=F mcf=F sh=F`** | ~110s *(80–109s solo)* | **OK** | **58,059** | **0.121** | **15** | **116** | -0.97 | **0.0158** | **0.1456** | **232.51** |

- **Fixes applied in current `app/mesh_to_nurbs.py` + `app/main.py` (`v2 60k`):**
  - `_quad_remesh`: default `60,000` quads, `max_input_tris=360,000` (no destructive decimation), `adaptive_scale=False`, `timeout=240s`.
  - `_shrinkwrap_limit`: 4-phase **local untangle (`df < 0.25`) → global tangential equalization → flip-guarded normal-only inverse-limit shrinkwrap** (smoothstep cosine `[0.15, 0.65]`, delta smoothing `0.65/0.35`, rollback on flip) **→ final local untangle**.
  - `_smooth_extraordinary_twists`: aligns interior twist CVs (`B[1,1], B[2,1], B[2,2], B[1,2]`) across spoke edges touching valence `!= 4` vertices into their shared tangent plane (note: caught & fixed an initial double-negation sign bug where `nL @ (-nR)` pushed twists apart instead of together). Leaves `C⁰` boundaries bit-exact and all regular `C²` packed faces untouched.
  - `_pack_regular_faces`: raised sheet cap `10×10 → 16×16` (`_uniform_clamp_matrix` re-verified `M=1..16 < 1e-11`).
  - `main.py`: default `target_quads=60000`, clamped `[4000, 90000]`.
  - `index.html`: hides `#dlMeshNurbs` inside `resetNurbs()`, makes `Close-up` prefer `m2n` over `nurbs`.

- **Measured Before vs After (`out_v4.3dm`, `233.67 mm³`):**

  | Metric | v1 (`Meshtonurb1`, `28k`) | **v2 (Current, `60k`)** | `Mesh (Smooth)` |
  |---|---:|---:|---:|
  | Folded quads (post-SW) | `101` | **`0`** | — |
  | Quads → NURBS faces | `27,871 → 7,061` (`10×10`) | **`58,059 → 9,271`** (`16×16` `C²`) | `360,000` tris |
  | `NURBS → Mesh` (`p50`/`p95`/`max`) | `0.6 µm` / `8.3 µm` / `0.1267 mm` | **`0.3 µm` / `2.8 µm` / `0.0488 mm`** | — |
  | `Mesh → NURBS` (`p50`/`p95`/`p99`) | `3.6 µm` / `29.7 µm` / `72.5 µm` | **`1.6 µm` / `10.1 µm` / `24.3 µm`** | — |
  | Dihedral `p99` / `>25°` | `34.12°` / `2.84%` | **`25.87°` / `1.15%`** | `20.20°` / `0.43%` |
  | Extraordinary `G¹` jump (`p50`/`p95`) | `5.24°` / `16.15°` | **`3.05°` / `10.40°`** | — |
  | Volume (`mm³`) | `232.44` | **`233.32`** | `233.67` |
  | Solid / Valid / Degree | `True` / `True` / `(3, 3)` | **`True` / `True` / `(3, 3)`** | — |
  | `.3dm` MB / Runtime | `29.8 MB` / `50.6s` | **`46.78 MB` / `109.0s`** | — |
  | Rhino 5 re-save | `True`, solid, valid, `29.76 MB` | **`True`, solid, valid, `46.73 MB`** | — |
  | Preview cache (`m2n_preview.npz`) | `4.01 MB` (`222,968` tris) | **`8.36 MB` (`464,472` tris)** | `360,000` tris |
  | `pytest -v` | `61 passed` | **`61 passed, 55 warnings` (`153.58s`)** | — |

---

### 5.9 Team Commits Pulled After `2f68486` (`1fd83cd`..`e1551d8`, Author: `vairag shah`)
Five commits were pushed to `origin/version1.0` and `origin/test-improve` and pulled locally:
1. **`1fd83cd` — Protect prongs from the retainer-trim ring in `surface_polish.py`:**
   - Bug found: the `0.85–1.50×R` retainer-trim ring around small stones cut straight through adjacent prongs (notching the stem and causing sagging after SDF smoothing).
   - Fix: `unify_and_smooth(..., protect_meshes=...)` subtracts closed `PRONG` solids from the retainer-trim ring tool (bore cuts remain unprotected so bore intrusions are still removed). Added regression test in `tests/test_surgical_nurbs.py`.
2. **`819e80d` — Fine-voxel (`0.02 mm`) tiled SDF smoothing + watertight repair + download links:**
   - Built `_tiled_isosurface()` (`tile_mm=4.0`, `clip_mm=0.35`, parallel `ProcessPoolExecutor` workers sized by free RAM at ~`44 B/voxel + 0.4 GB`, `vtkCleanPolyData` seam weld at `1e-5 mm`). Default **`smooth_voxel_mm=0.02`** wired through `app/main.py` (`_check_voxel`: `0` or `0.015–0.08`) and `app/pipeline.py` — eliminates sawtooth rims on thin ~`0.17 mm` castle walls without allocating a ~500 M-voxel single grid.
   - Added `_repair_watertight()` (drops smallest extra faces on >2-way edges + `trimesh.repair.fill_holes` up to 4 rounds) so stray thin-feature flaws don't drop the main shell inside `mesh_to_nurbs_breps(only_watertight=True)`.
   - Wired `#dl` and `#dlStep` display immediately after `/api/process`. Added tests for tiled vs single-tile agreement and watertight repair.
3. **`e08aa24` — Show `#dlMeshNurbs` immediately as "preparing" + speed up async API test:**
   - `tests/test_mesh_to_nurbs.py` passes `"smooth_voxel_mm": "0"` so the async API test avoids the slower fine-voxel tiled path.
4. **`93b058e` — Fix tile-seam holes + adaptive `QuadriFlow` input cap:**
   - Shifted the tiled lattice by `[0.2713, 0.3719, 0.4241] * vx` so flat CAD planes on round coordinates don't straddle tile seam planes with float-rounding disagreement (fixes seam holes; regression test added in `tests/test_surgical_nurbs.py`).
   - Changed `_quad_remesh()` default `max_input_tris` from fixed `360000` to `min(360000, max(60000, 8 * target_quads))` so coarse targets don't waste time/timeout on 360k-tri inputs while `60k` still receives full `360k` tris.
5. **`e1551d8` — UI clarity & NURBS progress UX:**
   - Relabeled `#dl` to `"Download trimmed.3dm (MESH only — not NURBS)"`.
   - Added live elapsed timer (`MM:SS`, `"usually 2–5 min"`), status explanation, tab-title completion badge (`✓ NURBS ready — ...`), and `scrollIntoView` in `startMeshToNurbs()`.

---

## 6. Exact Current Git State

- **Branch:** `version1.0` (tracking `origin/version1.0`; also matches `origin/test-improve`)
- **Recent commits:**
  - `e1551d8` *(HEAD, pushed)* — `UI: label the mesh download as mesh-only and show NURBS preparation progress (timer, message, tab title)`
  - `93b058e` *(pushed)* — `Fix holes at tile seams in the fine-voxel smoother ... and shrink QuadriFlow input for coarse quad targets`
  - `e08aa24` *(pushed)* — `Show the editable-NURBS download link immediately (as 'preparing') and keep the async mesh-to-NURBS test off the slow fine-voxel path`
  - `819e80d` *(pushed)* — `Fine-voxel tiled SDF smoothing for clean thin-plate rims, watertight repair, and wire up download buttons`
  - `1fd83cd` *(pushed)* — `Protect prongs from the retainer-trim ring in the SDF smoother`
  - `2f68486` *(pushed)* — `Version 1.0.2: Mesh-to-NURBS (60k QuadriFlow + CC packed Brep), OCCT fixes, and HANDOFF_V2`
  - `57aab67` *(pushed)* — `Version 1.0.1: groove-preserving SDF, +2% prong heights, protect shared prongs, thin-strand option`
  - `55ed1f9` *(pushed)* — `Version 1.0: exact narrow-band SDF smoothing, bore/retainer fixes, per-layer heights`
  - `96f50d8` *(tag `checkpoint-occt-v1`, local on `handoff/context-and-images`)* — `checkpoint: OCCT surgical upgrade v1 + backend logging (pre-redesign)`
  - `5a10188` *(on `origin/handoff/context-and-images`)* — previous-laptop handoff
  - `f5c9d18` *(on `origin/main`)* — tangent prong tips
- **User manual check (2026-12-24, at `2f68486`):** Confirmed `Mesh (Smooth)` looks good and `Mesh → NURBS` (`v2 60k`) is decent; approved pushing. *(Team commits `1fd83cd`..`e1551d8` have not yet been benchmarked end-to-end by this session.)*
- **Untracked user data (NEVER commit):**
  - `DR100180SB-DCRG0366-LJ-R01084.3dm`, `Ring V2.3dm`
  - `Expected/Screenshot 2026-12-23 202326.png`, `Expected/Screenshot 2026-12-23 203724.png`
  - `Tests_all/` (`Latest_1`–`Latest_5`, `Meshtonurb1/`)

---

## 7. Known Issues, Limitations & Immediate Next Steps

### What Still Needs Verification / Fixing
1. **Rhino editability check still pending:** User confirmed the browser/output looks decent ("mesh file is also good as well as the nurf is decent"); still verify `trimmed_mesh_to_nurbs.3dm` inside **Rhino** (Zebra stripes, control-point editing, boolean/trim ops, and `46.78 MB` open/edit responsiveness).
2. **Residual localized deviation:** `42 / 25,000` (`0.17%`) sampled `Mesh → NURBS` points exceed `0.08 mm`, all clustered near **`x = ±8.93, y ≈ ±0.3..0.7, z ≈ 0.0`** (`max = 0.2493 mm`) — inspect the inner shoulder/shank pocket there!
3. **`Gem 03` castle divider slits:** much more consistent visually in `wd_ridges_v2.png`, though average gap error is still **`0.0301 mm`** (`max = 0.0681 mm`) — slightly softer than `Mesh (Smooth)` on tight vertical slits.
4. **Remaining extraordinary `G¹` jump:** `p50 = 3.05°`, `p95 = 10.40°` (halved from `5.24° / 16.15°`, still non-zero). Might show faint dimples under strict Rhino Zebra analysis.
5. **Preview payload size:** `m2n_preview.npz` is `8.36 MB` (`464,472` tris at `steps=3`) → base64 JSON response to browser is larger; check load time / WebGL smoothness in Chrome (consider `steps=2` fallback or binary response if slow).
6. **Minor polish items:**
   - `convert_3dm()` `combined` dict doesn't include `flipped_quads` (only logged inside `mesh_to_nurbs_breps`).
   - `api/compare/{job}` and `#cmpBtn` are still tied to `NURBS (OCCT)` rather than `Mesh → NURBS`.
   - `app/main.py` `_JOBS` is an in-memory dict (last 10 jobs); production needs Redis/DB + disk cleanup.
   - Only tested end-to-end on `DR100180SB` + synthetic torus/test rings — needs testing on **other** jewelry styles (solitaires, eternity bands, bezels, knife-edges, Save Small files).

7. **New items from pulled team commits (`1fd83cd`..`e1551d8`) to verify & consider:**
   - **Re-benchmark `0.02 mm` tiled SDF → `60k` `Mesh → NURBS`:** Check end-to-end wall time, peak RAM (each `4.0 mm` tile with `P ≈ 41` padding is ~`282³` voxels ≈ `1 GB+` per worker), watertightness, and whether omitting `_refine_narrow_band_exact_sdf` at `0.02 mm` leaves any subtle stepping on flat planes or improves castle rims.
   - **`drop_thin_strands` disables tiled fine-voxel mode:** In `surface_polish.py` line 408, enabling `drop_thin_strands` forces `tile_mm = None` (falls back to single coarser grid). Consider applying `_strip_thin_bridges` per padded tile.
   - **UI `tick` interval cleanup in `startMeshToNurbs()`:** `resetNurbs()` resets `dlm.textContent` and hides `#dlMeshNurbs` without clearing `dlm.dataset.busy`, so resubmitting mid-job can leave an old 1-second `tick` interval overwriting the button label. Clear `delete dlm.dataset.busy` (and/or store `M2N_TICK` like `M2N_TIMER`) in `resetNurbs()`.
   - **`_repair_watertight()` fallback safety:** `trimesh.repair.fill_holes()` only patches simple triangular holes; if repair ever returns `False`, `mesh_to_nurbs_breps()` filters `only_watertight=True` and could silently skip the main shell (raise a clear error or use a stronger hole-repair path).
   - **Minor `WindowedSinc` drift check:** note `app/surface_polish.py` currently uses `30` iterations / `PassBand=0.04` (earlier v3 notes mentioned `35 / 0.03`).

### Recommended Next Steps for the New Agent
1. Run `.\.venv\Scripts\python.exe -m pytest -v` on `e1551d8` (expect 65 tests), verify `0.02 mm` tiled SDF end-to-end on `DR100180SB-DCRG0366-LJ-R01084.3dm` (latency, RAM, rim quality, `Mesh → NURBS` deviation & `flipped_quads`), and fix the minor `dlm.dataset.busy` / `tick` timer leak in `index.html`.
2. Verify `trimmed_mesh_to_nurbs.3dm` inside **Rhino** (Zebra stripes, control-point editing, boolean/trim ops, `46.78 MB` open/edit responsiveness) and test on **other** jewelry styles (solitaires, eternity bands, bezels, knife-edges, Save Small files).
3. Push `Mesh → NURBS` quality & architecture further (audit **all** aspects: speed, `.3dm` file size, editability, manufacturing safety, sharp-edge preservation, and error handling):
   - Inspect `x = ±8.93, z ≈ 0.0` shoulder/shank pocket deviation and `Gem 03` `0.030 mm` avg slit error.
   - Evaluate **(a) Direct SDF → pure-quad Surface Nets / Manifold Dual Contouring** (bypass `QuadriFlow` entirely for zero twists & identical ridge symmetry in ~0.5s), **(b) True Loop-Schaefer / Peters `G¹` extraordinary corner patches** or localized 1-ring Catmull-Clark refinement, **(c) per-tile `_strip_thin_bridges`**, **(d) `compare.py` wired to `Mesh → NURBS`**, and **(e) streaming/binary preview instead of `8.36 MB` base64 JSON**.
4. **If client approves `Rhino.Compute`:** replace `mesh_to_nurbs.py` + `brep3dm.py` with a headless Rhino 8 plugin running native `.3dm` I/O + `ShrinkWrap → QuadRemesh → ToSubD → ToNURBS` (and optional Gemini Vision QA critic + natural-language recipe layer).

---

## 8. Screenshots & Prior Diagnostic Artifacts Reference

### Repo Screenshot Folders
- `Current/` (8 JPEGs) — original baseline defects.
- `Expected/` (5 JPEGs + 2 untracked PNGs `202326`, `203724`) — target Ring V2 look.
- `Tests_all/Latest_1/` (3 PNGs) — Mesh tab vs OCCT mismatch, `round_beads` dent.
- `Tests_all/Latest_2/` (6 PNGs) — `blend` checkbox was unchecked.
- `Tests_all/Latest_3/` (10 PNGs) — first unified SDF run (~70% there, waves + heights).
- `Tests_all/Latest_4/` (2 PNGs) — melted ridges + `+0.49` sapphire prongs.
- `Tests_all/Latest_5/` (3 PNGs) — `235420.png` (`Mesh (Smooth)` = **"perfect"**) vs `image.png`/`235432.png` (`NURBS (OCCT)` missing edits).
- `Tests_all/Meshtonurb1/` (12 PNGs) — `v1 (28k)` `Mesh → NURBS` defects (twisted strut, ripples, uneven castle ridges).

### Prior Agent Scratch Outputs *(Local Disk Only — Outside Repo, May Be Read-Only Reference)*
Path: `C:\Users\Aangir Doshi\.gemini\antigravity\brain\403e2cb7-36de-4ec8-9241-3652b8d92658\scratch\`
- `renders_v4/out_v4.3dm` — saved `Mesh (Smooth)` test input used for all `Mesh → NURBS` benchmarks.
- `test_remeshers/out_v4_packed_nurbs.3dm`, `sn28_*.png`, `rep_ar15k.txt` — `v1 (28k)` packed Brep & AutoRemesher report.
- `diag_m2n1/` — `bench_qf_flags.py`, `qf_{28_fff,28_fft,45_fff,60_fff}.npz`, `sw_{28_fff,60_fff}.npz`, `test_v2_60k.py`, `out_v4_60k_v2.3dm` (`46.78 MB`), `out_v4_60k_v2_pv.npz` (`8.36 MB`), and side-by-side renders `strut_worst_{mesh,nurbs,60k,v2}.png`, `rail_bores_{mesh,nurbs,60k,v2}.png`, `wd_ridges_{mesh,nurbs,60k,v2}.png`.
