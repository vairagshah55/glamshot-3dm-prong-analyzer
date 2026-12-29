---
description: Project context and handoff guidelines for glamshot-3dm-prong-analyzer
---

# `glamshot-3dm-prong-analyzer` — Workspace Context

> This file is auto-loaded by Antigravity. For the **full verbatim conversation history** from the previous laptop (all prompts, full analysis, research, and brainstorming), read `CONVERSATION_HANDOFF.md`. Reference screenshots are in `Current/` (8 JPEGs) and `Expected/` (5 JPEGs).

## 1. What This Repo Does
A FastAPI microservice (`app/main.py`) that takes raw jewelry CAD `.3dm` files (Rhino 5/6/7, including "Save Small" files without render meshes) and automates digital finishing:
- Parses `.3dm` into mm units and classifies `GEM` / `PRONG` / `STATIC` / `HIDDEN` (`app/parser.py`, `app/tessellate.py`).
- Analyzes stone frames (center, table normal, girdle height, radius, crown angle) and matches prongs (`app/geometry_engine.py`, `app/analysis.py`).
- **Mesh pipeline:** trims prongs (`manifold3d`), domes/flush-cuts tips, locally refines tip triangles, Taubin-smooths with a `0.08 mm` stone keep-out lock (`app/trimmer.py`), optionally rounds micro-beads, extends short tips, joins metal, drops curves/loose parts, resizes stones, lays flat on Z=0 (`app/extend.py`, `app/exporter.py`).
- **NURBS pipeline (`nurbs=true`):** trims/domes exact OpenCascade (`cadquery-ocp` / `OCP`) solids, rebuilds plain round stems with tangent spheres (`smooth_tip`, updated in commit `f5c9d18`), optionally fuses/fillets prongs into bodies (`blend=true`, `0.1 mm` fillet in an isolated child process), writes `.step` (AP214IS) and real polysurface `.3dm` via a custom openNURBS binary encoder (`app/nurbs.py`, `app/brep3dm.py`).
- **Multi-solid pipeline (page `/multi`, branch `version2.0-multisolid`):** no mesh at all. Every part stays its own solid on its original surfaces; prongs lowered with ball tips, sharp edges that show rounded, stone seats cut (`app/multisolid.py`, `app/solids.py`, `app/brepread.py`, `app/jobs.py`; plan can be corrected by a person or by the optional Gemini helper, `app/planner.py`). See `HANDOFF_V2.md` Section 00.
- **Extras:** Rhino 5/6/7 re-save + read-back verification (`app/rhino_version.py`, `convert_3dm.py`), reference alignment + deviation heatmap (`app/compare.py`), Three.js 3D preview UI (`app/static/index.html`).

## 2. Hard Requirement From the User
**Output files MUST remain editable and further workable (e.g., Rhino `.3dm` NURBS polysurfaces / SubD, NOT just baked visual triangle meshes).**
- Do **not** propose pure SDF/OpenVDB triangle meshes as the final output unless paired with an editable conversion path (`QuadRemesh -> SubD -> ToNURBS`) or kept strictly as a preview/fallback mode.
- **OpenAI/Gemini AI Layer:** The user has a **Gemini API key** and the client is willing to pay API costs. Use Gemini Vision + structured JSON only for **semantic/planning/QA tasks** (part classification, per-zone finishing recipe planning, macro before/after QA critic + retry loop, natural-language controls) — **never** to emit raw 3D geometry or coordinates.
- **Architecture options under consideration:**
  - **Recommended:** Evaluate `Rhino.Compute` (official headless McNeel API, ~$0.10/core-hour) for native `FilletEdge` / `BlendSrf` / `BooleanUnion` / `ShrinkWrap` / `QuadRemesh` / `ToSubD` / `ToNURBS` and lossless `.3dm` read/write (replacing fragile `brep3dm.py` binary hacking).
  - **Open-source alternative:** Upgrade `app/nurbs.py` (fuse `STATIC`+`STATIC` seams too, chamfer/variable-radius fallbacks, azur-bore subtraction, geometry-based `GEM_RETAINER` detection) and optionally pair with an Apache 2.0 / LGPL hybrid fallback. Note licensing: `OpenVDB` (Apache 2.0), `manifold3d` (Apache 2.0), `OpenCascade` (LGPL); `MeshLib` requires a paid commercial license for business use; `PyMeshLab` is GPL v3.

## 3. Exact Defects Found in `Current/` vs `Expected/`
Inspect `Current/` (8 images) and `Expected/` (5 images — reference Ring V2) when working on geometry changes:
1. **Un-blended metal-to-metal seams:** Curved strut↔rail, strut↔shank, collet↔collet, and prong↔collet seams are sharp hard intersections (`Current/04.53.45`, `04.53.46 (2)`, `04.53.47*`). `Expected/` shows smooth concave fillets across *all* joins.
2. **Undetected sharp gem-retaining metal inside `STATIC` bodies:** The white diamond row's scalloped/castle-style walls are flat-topped, razor-sharp rectangular blocks with sharp V-notches (`Current/04.53.46 (1)`, `04.53.46 (2)`). `Expected/04.53.09 (1)` transforms them into plump, rounded, slightly trimmed scalloped prongs with smooth U-valleys while keeping the gems crisp and faceted.
3. **Prong poking inside azur hole:** A sharp wedge of prong metal pokes right through the inside bore wall beneath the sapphire (`Current/04.53.47 (1)`, `04.53.47 (2)`, highlighted pink in `04.53.48`). `Expected/` bores are clean and smooth.
4. **Razor-sharp convex edges & rims:** Circular azur hole rims under both sapphires and white diamonds, collet top/bottom rims, inner shank edges, and a recessed vertical slot on the inner band (`Current/04.53.45`, `04.53.46`). `Expected/` softens all of them (though note `Expected/04.53.09 (2)` is slightly wavy/pillowy — aim for cleaner flat planes + dead-round holes if possible).
5. **Shading ripples & stray/notch artifacts:** Uneven CAD tessellation causes bumpy highlights on curved prongs/band sides; tiny cutter slits appear in the white-diamond rail edge (`Current/04.53.47 (1)`); a square-headed peg protrudes inward from the back shank (`Current/04.53.46 (1)`).

## 4. Open Questions Still to Confirm With the User
Before committing to major implementation changes, confirm:
1. What geometry type is the `Ring V2` reference file (`Brep`, `SubD`, or `Mesh`)?
2. Is `Rhino.Compute` (~$0.10/core-hour) acceptable, or must we stay 100% open-source?
3. Are `Expected/` images exact targets, or do they want even crisper flat mirror faces and perfectly round azur holes?
4. Is the square-headed peg inside the shank (`Current/04.53.46 (1)`) intentional design geometry or CAD junk? Should white-diamond castle walls be mildly shortened too or only rounded?
5. Should we support sharp/geometric rings (emerald bezels, knife-edges, channel baguettes, engravings) where some edges must stay sharp?

## 5. Setup & Run Commands
- Dependencies: `requirements.txt` (`rhino3dm>=8.0,<9` is pinned because v9 broke `NurbsSurfacePointList` subscripting; `cadquery-ocp` is required for NURBS/STEP).
- Setup & verify (verified `40 passed, 1 warning` on Python 3.13.15):
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe -m pytest -v
  .\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
  ```
- CLI Rhino version converter: `.\.venv\Scripts\python.exe convert_3dm.py <file.3dm> --rhino 5 6`
- Docker: `Dockerfile` builds on `python:3.11-slim` with `libgl1 libglib2.0-0 libgomp1`.
- Never commit `.venv/`, `.cache/`, `__pycache__/`, or duplicate `.zip` archives.
