# `glamshot-3dm-prong-analyzer` — Complete Engineering Handoff (`HANDOFF_V2.md`)

> **Updated:** 2026-12-28 (`IST`, `+05:30`)
> **Branch:** `version1.0` (tracking `origin/version1.0`; latest pushed base before this commit was `3acc41f`)
> **Python / Tests:** Python `3.13.7` in `.venv/`, **`77 passed, 443 warnings` (`191.56s`)** at `3acc41f`; after the `Meshtonurb3` fixes, `tests/test_audit_fixes.py` + `tests/test_mesh_to_nurbs.py` passed (**`16 passed, 221 warnings`, `137.94s`**) and `node --check` passed on the `app/static/index.html` module script (`exit=0`) *(note: `numpy 2.6.0rc1` causes VTK `result.shape = shape` deprecation warnings)*.
> **Current User Visual Verdict (2026-12-28):** *"The current jewel looks fine visually, there are minor improvements to make, but overall it looks okay."*
> **Companion docs:**
> - `AGENTS.md` — auto-loaded workspace context & original `Current/` vs `Expected/` defect list.
> - `CONVERSATION_HANDOFF.md` — verbatim transcript from the previous laptop (up through `5a10188`).
> - **This file (`HANDOFF_V2.md`)** — complete engineering state, chronology, root causes, test results, rejected experiments, and next steps for seamless handoff.

---

## 1. Quick-Start (Windows PowerShell 5.1 — no `&&` or `||`)

```powershell
# Setup (only if .venv is missing)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run full automated test suite (~3m11s, 77 tests)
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
| **Heights & grooves** | Big sapphire prongs (`Gem 01`): **`+2%` above crown** (`round(crown_h * 1.02, 2)` ≈ `0.45 mm` above girdle). White-diamond castle walls (`Gem 03`): trimmed (`max(0.14, 0.52 * crown_h)` ≈ `0.15 mm` above girdle) AND rounded, **keeping narrow divider grooves deep and unfilled**. |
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
| `app/mesh_to_nurbs.py` | `Mesh → NURBS` engine: isolated `pyQuadriFlow` worker (`ctypes_QuadriFlow.dll`/`.so`, fixed `free_mem(md)`, `timeout=360s`, `np.isfinite` guard, `with np.load`, `p.close()`), `_needs_qf_proxy`, `_build_qf_proxy` (`0.040 mm` exact-SDF + **groove-preserving `gauss_mm=0.018`, `groove_sigma=0.008`**), `_score_quad_mesh` (**bidirectional** `M→N` + `N→M` dent check, `df_neg`, `df_bad`, `q_short`, finite, closed 2-manifold, gate `n_max <= 0.15`), 3-candidate ladder (`proxy40_s0 → proxy45_s0 → raw_s0`), `lay_flat_xform` un-rotation before `QuadriFlow`, Phase 1 constrained untangle/re-projection, Phase 2 tangential equalization, Phase 3 tangential-only inverse-limit shrinkwrap (no `0.05 * lap_n` shrinkage), Phase 4 outward-planarizing untangle, Jacobian-guarded `_smooth_extraordinary_twists`, `_count_inverted_patches`, exact mirror-symmetric `_cc_tangent_weights`, Boehm clamping `_uniform_clamp_matrix`, `16×16` `C²` multi-span packing, atomic `.part`+`os.replace` writes, mandatory `.3dm` readback verification, hard integrity gates (`valid`, `solid`, `positive_volume`, `flipped_quads == 0`, `0` missing shells). |
| `app/static/index.html` | Three.js `0.160.0` side-by-side viewer (`Mesh (Smooth)`, `Mesh → NURBS`, `NURBS (OCCT)`), Shape Check (Matte / Curvature / Zebra / Distance-to-ref, Cross-section, Close-up, Measure, Parts list). Fixed camera sync (`copyCamera` / `syncViewOnce`), job-scoped timers / abort / generation guards, Rhino 8 option, `flipped_quads` / `M→N` / `quality_warnings` display, and **Identify Parts ghost-selection fix** (`picked = null` at lines `735`, `1215`, `1334`, and `1456`). |
| `app/parser.py`, `app/exporter.py`, `app/rhino_version.py`, `app/logging_setup.py`, `app/resources.py` | Full-coverage cached Brep check, unit validation (`Decimeters` / `Yards` / `Mils`), atomic `.part` exports, Rhino `5/6/7/8` re-save & readback, closed-stdout-safe logging, RAM-based worker sizing via `psutil`. |
| `app/geometry_engine.py`, `app/analysis.py`, `app/trimmer.py`, `app/extend.py`, `app/tessellate.py`, `app/preview.py`, `app/compare.py` | Stone-frame fitting, prong height/roundness recommendations, `manifold3d` trimming/doming/Taubin smoothing, extension/bead rounding/thin-strand filter, OCCT tessellation for Save Small files, preview payloads, reference alignment/heatmap (`compare.py` still wired to OCCT only). |
| `app/nurbs.py`, `app/nurbs_polish.py`, `app/brep3dm.py` | Legacy opt-in `NURBS (OCCT)` pipeline + custom openNURBS binary Brep encoder (reused by `mesh_to_nurbs.py` to write real degree `(3, 3)` `ON_Brep` solids). |
| `tests/` | **77 tests** (`test_audit_fixes.py` has 12 regression tests covering serial-tile thread safety, shell accounting, dual-diagonal flatness, quad allocation, parser units & partial Brep, sigma/Rhino 8, manifest/readback, `lay_flat` preview alignment, `_unfold_triangles`, `NaN` rejection & proxy detection, `smooth_voxel_mm=0.036` default, and `_score_quad_mesh`). |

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

## 7. Known Minor Issues & Prioritized Next Steps

Overall the jewel looks **visually acceptable** now with only minor improvements left.

### A. Quick Manual Verification Still Pending
1. **Fresh end-to-end `DR100180SB` run** after the `gauss_mm=0.018` + `n_max` scoring edits (check groove depth across all 28 valleys, `s1`/`s2`/`s3`/`s7`, and wall time).
2. **Browser check (`Ctrl+F5`):** click a part, turn Identify off (and/or open Close-up/Measure), switch `Mesh (Smooth)` → `Mesh → NURBS` — confirm the ring does **not** ghost-highlight.
3. **Desktop Rhino check:** open an exported `out_mesh_nurbs.3dm` in Rhino to confirm Zebra stripes, control-point editability, boolean/trim operations, and interactive speed.
4. **Full suite re-run:** run full `pytest -v` (77 tests) whenever modifying geometry further; pin stable `numpy` (`<2.6`) when ready to remove the 200+ VTK deprecation warnings.

### B. Minor Visual / Geometry Improvements (Highest Impact First)
1. **Replace `pyQuadriFlow`** to eliminate random `1e-6 mm` basin roulette, rare dents/pinches (`s1`/`s2`/`s3`/`s7`), and slow 3-candidate retries:
   - **Open-source:** benchmark **`Instant Meshes`** (BSD-3-Clause, deterministic, faster, crease-aligned + adaptive density) directly on `tmp_o3ofje5/out.3dm`.
   - **Commercial (if client approves):** **`Rhino.Compute`** (`ShrinkWrap → QuadRemesh → ToSubD → ToNURBS` + native `.3dm` I/O, replacing `mesh_to_nurbs.py` and `brep3dm.py`).
2. **Deepen remaining `0.15 mm` castle grooves (`s4`/`s5`/`s6`):** uniform `~60k` quads (`~0.12 mm` edge) cannot cleanly descend and climb a `0.15 mm`-wide, `0.25 mm`-deep slot. Use **adaptive curvature-weighted quad density** (if switching remesher) or **localized 1× Catmull-Clark refinement** around `M→N > 0.04 mm` / castle grooves / shoulder steps / thin struts followed by constrained shrinkwrap.
3. **Surface fairness:** evaluate **Peters-style `G¹` extraordinary patches** to eliminate residual `p50=3.05° / p95=10.40°` spoke normal jumps around valence `!= 4` vertices; test `steps=4` preview option.
4. **File size & packing:** optimize rectangle packing heuristics in `_pack_regular_faces` (current output ~`43–47 MB`, `~9,100–9,300` faces).

### C. Deferred Production / UX / Generalization Items
- Wire `app/compare.py` to `Mesh → NURBS` (currently OCCT only) and reuse stored `lay_flat_xform` instead of unnecessary ICP.
- Replace `~8–10 MB` base64 JSON preview with binary typed-array / compressed progressive streaming.
- Replace in-memory `_JOBS` / daemon threads with SQLite job store + single bounded geometry worker + disk artifact cleanup.
- Smoke-test `Dockerfile` + bundled Linux `ctypes_QuadriFlow.so` inside Linux Docker.
- Test and add feature-zone protection on other ring styles: **solitaires, eternity bands, pavé halos, full bezels, knife-edges, channel baguettes, engravings, inch/cm files, Save Small files**.
- Manufacturing readiness checks: finger-bore circularity protection, configurable min wall thickness, post-NURBS gem bearing-seat check, alloy-density weight report.

---

## 8. Screenshot Folders & Local Diagnostic Artifacts

### Tracked Repo Screenshot Folders
- `Current/` (8 JPEGs) — original baseline defects.
- `Expected/` (5 JPEGs + 2 PNGs) — target Ring V2 look.
- `Tests_all/Latest_1/` (3 PNGs), `Latest_2/` (6 PNGs), `Latest_3/` (10 PNGs), `Latest_4/` (2 PNGs), `Latest_5/` (3 PNGs; `235420.png` = approved `Mesh (Smooth)`).
- `Tests_all/Meshtonurb1/` (12 PNGs) — `v1 (28k)` defects (twisted strut, ripples, uneven castle ridges).
- `Tests_all/Meshtonurb2/` (18 PNGs: `s1`–`s9` / `sm1`–`sm9`) — `tmpwi668sbs` paired comparisons that drove `3acc41f`.
- `Tests_all/Meshtonurb3/` (14 PNGs: `s1`–`s7` / `sm1`–`sm7`) — `tmp_o3ofje5` red-circled paired comparisons analyzed & fixed in this commit.

### Local Diagnostic Files (Outside Repo, Read-Only Reference)
- Conversation `c0f101a3-e9bd-435d-9f92-24ee274ac93e` scratch dir (`C:\Users\Aangir Doshi\.gemini\antigravity\brain\c0f101a3-e9bd-435d-9f92-24ee274ac93e\scratch\`): `diag2/qf_vf_px40_g40.npz`, `diag2/mesh_orig.ply`, `diag2/out_v4_mesh.ply`, `diag2/qf_m36_prot_60k.npz`, `verify_final/final_verified_cmp.png`, `diag2/old_vs_curr_cmp.png`, `diag2/after_e2e_cmp.png`.
- Prior conversation `403e2cb7-36de-4ec8-9241-3652b8d92658` scratch dir: `renders_v4/out_v4.3dm`, `diag_m2n1/out_v4_60k_v2.3dm` (`46.78 MB`).
- Live `%TEMP%` run folders: `tmp_o3ofje5` (`Meshtonurb3`), `tmpwi668sbs` (`Meshtonurb2`).
