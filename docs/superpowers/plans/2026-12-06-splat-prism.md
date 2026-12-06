# SplatPrism (析光) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution under `/goal`) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build **析光 · SplatPrism**, a pure Native WebGPU + WGSL mixed-reality 3D Gaussian Splatting fusion sandbox and algorithm visualization workbench (zero 3D engine dependencies), fully tested, live-browser visually verified, and published to GitHub.

**Architecture:** Pure TypeScript + Vite + Native WebGPU + WGSL implementing a 7-pass MR hybrid rendering graph (Pass 0 online 64×64×6 Cubemap→L2 SH & Key Light reduction; Pass 1A Virtual Shadow Map & Pass 1B Real Proxy Shadow Map; Pass 2 Virtual PBR & optional Proxy Mesh depth pre-pass; Pass 3 3DGS Compute preprocess + 2-Pass 8-bit GPU Radix Sort; Pass 4A MRT hybrid splat rasterization + Pass 4B alpha-cutout hard depth & semantic ID; Pass 5 depth-reconstructed Shadow Catcher & 7-mode debug composite; Pass 6 3D gizmos & SH probe sphere), paired with a deterministic 110K Studio Desk 3DGS generator, external `.ply`/`.splat`/`.meta.json` loader with 300K importance auto-decimation and unified 1:1 semantic/proxy auto-onboarding, and a 120 Hz TypeScript rigid-body physics engine.

**Tech Stack:** TypeScript 5.x, Vite 6.x, Native WebGPU (`@webgpu/types`), WGSL, Vitest (zero 3D engine dependencies, zero heavy UI frameworks).

**Spec:** `docs/superpowers/specs/2026-12-06-splat-prism-design.md`

## Global Constraints

- Zero 3D rendering engines (no Three.js, Babylon.js, etc.); pure Native WebGPU + WGSL + TypeScript + Vite.
- World space is right-handed Y-up (`+X` right, `+Y` up, `-Z` forward); WebGPU NDC depth is `[0, 1]` with `depthCompare: 'less'`.
- Single `viewProj` / `invViewProj` convention shared across Virtual PBR, 3DGS depth accumulation, Shadow Catcher reconstruction, and GPU picking.
- External `.ply`/`.splat` uploads cap at 300,000 Gaussians with automatic importance decimation (`opacity * scaleVolume`) and user notification.
- Semantic edits (`visible`, `isolate`, `offset`) couple 1:1 with per-semantic `ProxyGroup` colliders (waking resting rigid bodies), Pass 1B real shadows, Pass 2 proxy occlusion, and Pass 6 wireframes.
- Spatial slicing (`Clip Plane` / `Clip Box`) affects only the real 3DGS layer, preserving virtual PBR meshes and physical supporting surfaces.
- Graceful non-WebGPU fallback view when `navigator.gpu` or adapter is unavailable; graceful fallback when `timestamp-query` or `shader-f16` optional features are absent.
- Static SPA `dist/` output deployable directly to GitHub Pages / Vercel / iframe.

## Review Focus

1. **External `.ply` files with >300K splats or non-standard SH degrees (SH0 only, SH3, or missing optional properties)**: Must never exceed WebGPU default 128 MB storage binding or OOM, must preserve color/opacity/scale decoding (`sigmoid` / `exp`), and must emit a clear decimation notice.
2. **Coordinate handedness & NDC `[0, 1]` depth mismatch between 3DGS, Virtual PBR, and Shadow Catcher**: A virtual sphere resting on the desk at `y = deskY + r` must produce matching `ndcZ` in Pass 2 and Pass 4A, cast a contact shadow flush at its base in Pass 5 without acne/peter-panning, and get occluded by the mug/bridge in front of it.
3. **2-Pass 8-bit GPU Radix Sort edge cases (`visibleCount == 0`, non-power-of-two counts, 300K cap, extreme near/far depths)**: Must never read out-of-bounds, hang, or drop splats when all splats are clipped/culled (`visibleCount == 0`).
4. **Hiding or offsetting a semantic object with resting rigid bodies on/against it**: Resting balls on the book stack or near the mug must immediately wake and fall/move cleanly without ghost collisions or ghost proxy-occlusion silhouettes.
5. **WebGPU optional feature absence (`timestamp-query` or `shader-f16` unsupported, canvas resize to 0×0 or high DPR)**: Must degrade cleanly without WebGPU validation errors or uncaught exceptions.

---

### Task 1: Project Scaffolding, Math & SH Reference Core

**Files:**
- Create: `package.json`, `tsconfig.json`, `vite.config.ts`, `index.html`, `.gitignore`
- Create: `src/math/vec.ts`, `src/math/sh.ts`, `src/camera/orbitCamera.ts`
- Test: `tests/math.test.ts`

**Interfaces:**
- Produces:
  - `src/math/vec.ts`: `Vec3`, `Vec4`, `Quat`, `Mat4`, `vec3*`, `quatNormalize`, `quatToMat3`, `mat4PerspectiveZeroToOne`, `mat4OrthoZeroToOne`, `mat4LookAt`, `mat4Multiply`, `mat4Invert`, `unprojectNdcToWorld`, `screenRayFromPointer`
  - `src/math/sh.ts`: `evalShBasisL2(dir: Vec3): Float32Array`, `projectCubemapToShL2AndKeyLight(faces: Float32Array[], size: number): EstimatedLighting`, `evalShIrradiance(sh: Float32Array, normal: Vec3): Vec3`, `SH_C0`
  - `src/camera/orbitCamera.ts`: `OrbitCamera` (orbit/pan/zoom/WASD/reset/preset interpolation + `getViewMatrix()`, `getProjMatrix(aspect)`, `getViewProj()`, `getInvViewProj()`)

- [ ] **Step 1: Scaffold Vite + TypeScript + Vitest config with zero 3D engine deps and run `npm install`**
- [ ] **Step 2: Write failing tests in `tests/math.test.ts`** covering RH Y-up `[0, 1]` perspective & ortho depth bounds (`near -> 0`, `far -> 1`), `unprojectNdcToWorld` exact roundtrip, `evalShIrradiance` exact constant radiance & directional lobe recovery from a synthetic 6-face cubemap, and `OrbitCamera` damped movement.
- [ ] **Step 3: Run `npx vitest run tests/math.test.ts`** — Expected: FAIL (modules missing).
- [ ] **Step 4: Implement `src/math/vec.ts`, `src/math/sh.ts`, and `src/camera/orbitCamera.ts`**.
- [ ] **Step 5: Run `npx vitest run tests/math.test.ts`** — Expected: PASS.
- [ ] **Step 6: Commit Task 1 (`feat: scaffold splat-prism with RH WebGPU math, SH lighting math, and camera`)**.

---

### Task 2: Scene Types, Studio Desk 3DGS Generator, PLY/Splat Loader & Auto-Onboarding

**Files:**
- Create: `src/scene/types.ts`
- Create: `src/scene/studioDeskGenerator.ts`
- Create: `src/scene/plyLoader.ts`
- Create: `src/scene/autoOnboarding.ts`
- Test: `tests/studioDesk.test.ts`, `tests/plyLoader.test.ts`, `tests/autoOnboarding.test.ts`

**Interfaces:**
- Consumes: `src/math/vec.ts`, `src/math/sh.ts`
- Produces:
  - `src/scene/types.ts`: `SceneData`, `SplatArrays` (SoA typed arrays), `SemanticClassDef`, `SemanticClassState`, `ProxyPlane`, `ProxyBox`, `ProxyGroup`, `MetaJson`, `SliceParams`, `DebugViewMode`, `OcclusionMode`, `LoadNotice`
  - `src/scene/studioDeskGenerator.ts`: `generateStudioDeskScene(targetCount?: number): SceneData` (~110K anisotropic surface-aligned Gaussians: `0: Desk & Backdrop`, `1: Ceramic Mug`, `2: Desk Lamp`, `3: Book Stack`, `4: Potted Plant`, `5: Wooden Bridge Riser`, exact baked lamp shading/AO, exact per-semantic `ProxyGroup` colliders)
  - `src/scene/plyLoader.ts`: `MAX_SPLATS = 300_000`, `parsePlyBuffer(buf: ArrayBuffer, meta?: MetaJson): SceneData`, `parseSplatBuffer(buf: ArrayBuffer, meta?: MetaJson): SceneData`, `parseMetaJson(text: string): MetaJson`, `decimateSplats(arrays: SplatArrays, maxCount: number): { arrays: SplatArrays; originalCount: number; decimated: boolean }`
  - `src/scene/autoOnboarding.ts`: `onboardRawSplats(arrays: SplatArrays, meta?: MetaJson): SceneData` (normalizes scale/centering, runs RANSAC dominant floor plane detection, runs unified 1:1 semantic clustering & OBB/AABB `ProxyGroup` extraction — honoring `semantic_id` when present)

- [ ] **Step 1: Write failing tests** in `tests/studioDesk.test.ts` (count ~110K, finite normalized quats/scales/opacities, 6 semantic classes, mug/books/bridge proxy groups aligned with splat bounds), `tests/plyLoader.test.ts` (binary PLY SH0 & SH3 decoding with sigmoid/exp, 32-byte `.splat` decoding, >300K importance decimation retaining high-opacity large splats + setting `LoadNotice`, `.meta.json` validation), and `tests/autoOnboarding.test.ts` (RANSAC plane recovery on tilted/noisy plane, 1:1 semantic cluster ↔ proxy box match, `.ply` `semantic_id` preservation).
- [ ] **Step 2: Run `npx vitest run tests/studioDesk.test.ts tests/plyLoader.test.ts tests/autoOnboarding.test.ts`** — Expected: FAIL.
- [ ] **Step 3: Implement `src/scene/types.ts`, `src/scene/studioDeskGenerator.ts`, `src/scene/plyLoader.ts`, `src/scene/autoOnboarding.ts`**.
- [ ] **Step 4: Run tests** — Expected: PASS.
- [ ] **Step 5: Commit Task 2 (`feat: add Studio Desk 3DGS generator, PLY/Splat loader with 300K decimation, and 1:1 auto-onboarding`)**.

---

### Task 3: Procedural PBR Meshes & 120 Hz Rigid-Body Physics Coupled to Semantic Proxies

**Files:**
- Create: `src/physics/shapes.ts`
- Create: `src/physics/rigidBodyWorld.ts`
- Test: `tests/physics.test.ts`

**Interfaces:**
- Consumes: `src/math/vec.ts`, `src/scene/types.ts`
- Produces:
  - `src/physics/shapes.ts`: `MeshGeometry` (`vertices`, `indices`, `aabb`), `VirtualObjectKind` (`'chrome-sphere' | 'ceramic-torus' | 'copper-cube' | 'prism-bot'`), `createVirtualMesh(kind)`, `buildProxyGroupMesh(group: ProxyGroup)` (solid & wireframe buffers), `createUnitSphereMesh(segments)`
  - `src/physics/rigidBodyWorld.ts`: `RigidBody`, `ContactEvent`, `RigidBodyWorld` (`setProxyGroups`, `syncSemanticStates`, `spawnObject`, `clearObjects`, `step(dt)`, `getBodies()`, `getRecentContacts()`)

- [ ] **Step 1: Write failing tests in `tests/physics.test.ts`**: sphere dropped onto desk settles cleanly at `y = deskY + radius` with contact event recorded; sphere resting on book stack (`ID 3`) immediately wakes and drops to desk when `ID 3` is hidden or offset upward/sideways; hidden mug (`ID 1`) produces zero ghost collisions for a replacement object dropped at its coordinates; inter-body bounce separates overlapping spheres.
- [ ] **Step 2: Run `npx vitest run tests/physics.test.ts`** — Expected: FAIL.
- [ ] **Step 3: Implement `src/physics/shapes.ts` and `src/physics/rigidBodyWorld.ts`**.
- [ ] **Step 4: Run `npx vitest run tests/physics.test.ts`** — Expected: PASS.
- [ ] **Step 5: Commit Task 3 (`feat: add procedural PBR geometries and semantic-coupled 120Hz rigid-body physics`)**.

---

### Task 4: WebGPU Context, 16-Byte GPU Buffers, 3DGS Compute Preprocess & 2-Pass GPU Radix Sort

**Files:**
- Create: `src/gpu/context.ts`, `src/gpu/buffers.ts`, `src/gpu/radixSort.ts`
- Create: `src/gpu/shaders/splatPreprocess.wgsl`, `src/gpu/shaders/radixSort.wgsl`
- Test: `tests/buffers.test.ts`

**Interfaces:**
- Consumes: `src/math/vec.ts`, `src/scene/types.ts`
- Produces:
  - `src/gpu/context.ts`: `GpuContext`, `initWebGPU(canvas)`, `GpuPassTimer` (optional `timestamp-query` with safe CPU fallback)
  - `src/gpu/buffers.ts`: exact 16-byte aligned uniform/storage encoders (`packCameraUniform`, `packSemanticStates`, `packSliceUniform`, `packLightingUniform`, `quantizeDepthKey16`) and GPU upload helpers
  - `src/gpu/radixSort.ts`: `GpuRadixSorter` (2-Pass 8-bit GPU Radix Sort handling `0 .. 300_000` visible splats safely, including `visibleCount == 0`)

- [ ] **Step 1: Write failing tests in `tests/buffers.test.ts`** verifying 16-byte struct byte offsets match WGSL layouts, `quantizeDepthKey16` maps farther `viewZ` to smaller keys monotonically for back-to-front sorting across `[near, far]`, `packSemanticStates` encodes `visible/highlight/isolate/cutExempt` bitflags + offsets accurately, and `packSliceUniform` normalizes plane normals cleanly.
- [ ] **Step 2: Run `npx vitest run tests/buffers.test.ts`** — Expected: FAIL.
- [ ] **Step 3: Implement `src/gpu/context.ts`, `src/gpu/buffers.ts`, `src/gpu/shaders/splatPreprocess.wgsl`, `src/gpu/shaders/radixSort.wgsl`, `src/gpu/radixSort.ts`**.
- [ ] **Step 4: Run `npx vitest run tests/buffers.test.ts`** — Expected: PASS.
- [ ] **Step 5: Commit Task 4 (`feat: implement WebGPU context, aligned GPU buffers, 3DGS preprocess, and 2-pass GPU radix sort`)**.

---

### Task 5: Full 7-Pass Hybrid MR Renderer (Occlusion, Bidirectional Shadows, Online SH Probe, Semantic Slicing, 7 Debug Views & Gizmos)

**Files:**
- Create: `src/gpu/shaders/splatRaster.wgsl`
- Create: `src/gpu/shaders/virtualPbr.wgsl`
- Create: `src/gpu/shaders/lightReduce.wgsl`
- Create: `src/gpu/shaders/composite.wgsl`
- Create: `src/gpu/shaders/gizmo.wgsl`
- Create: `src/gpu/lightProbe.ts`
- Create: `src/gpu/renderer.ts`

**Interfaces:**
- Consumes: `src/gpu/context.ts`, `src/gpu/buffers.ts`, `src/gpu/radixSort.ts`, `src/physics/shapes.ts`, `src/scene/types.ts`
- Produces:
  - `src/gpu/lightProbe.ts`: `LightProbeEstimator` (Pass 0: renders `64×64×6` cubemap from probe pos via 3DGS pipeline, runs `lightReduce.wgsl` solid-angle L2 SH + Key Light extraction, exposes live `EstimatedLighting` + cubemap preview RGBA)
  - `src/gpu/renderer.ts`: `SplatPrismRenderer` (`loadScene`, `updateSemanticStates`, `updateSliceParams`, `setDebugView`, `setOcclusionMode`, `setLightingEstimateEnabled`, `setProbePosition`, `recomputeLightProbe`, `pickAtPixel(x, y)`, `renderFrame(camera, bodies, contacts)`, `getTelemetry()`, `resize(w, h)`)

- [ ] **Step 1: Write all 5 WGSL shaders** (`splatRaster.wgsl`, `virtualPbr.wgsl`, `lightReduce.wgsl`, `composite.wgsl`, `gizmo.wgsl`) strictly aligned to the 16-byte structs verified in `tests/buffers.test.ts`.
- [ ] **Step 2: Implement `src/gpu/lightProbe.ts` and `src/gpu/renderer.ts`** implementing Pass 0, Pass 1A, Pass 1B, Pass 2, Pass 3, Pass 4A, Pass 4B, Pass 5, Pass 6, GPU pixel picking (`semanticId` + reconstructed 3D world pos), and resize guard (skipping 0×0 frames safely).
- [ ] **Step 3: Run `npx tsc --noEmit` and `npx vitest run`** — Expected: 0 TypeScript errors, all tests pass.
- [ ] **Step 4: Commit Task 5 (`feat: implement 7-pass WebGPU MR renderer with occlusion, bidirectional shadows, SH probe, and debug views`)**.

---

### Task 6: App Controller, 3 One-Click Demo Presets, Dark-Glass HUD & Entrypoint

**Files:**
- Create: `src/app/presets.ts`, `src/app/controller.ts`, `src/app/hud.ts`, `src/styles/app.css`, `src/main.ts`
- Test: `tests/presets.test.ts`

**Interfaces:**
- Consumes: `src/gpu/renderer.ts`, `src/physics/rigidBodyWorld.ts`, `src/camera/orbitCamera.ts`, `src/scene/*`
- Produces:
  - `src/app/presets.ts`: `DEMO_PRESETS` (`occlusion-bounce`, `lighting-probe`, `semantic-slice`) with deterministic camera targets, spawned objects, semantic toggles, slice animation config, and debug view defaults.
  - `src/app/controller.ts`: `AppController` coordinating pointer raycasting (spawn/pick/drag-probe/drag-slice), drag-and-drop `.ply`/`.splat`/`.meta.json`, preset playback, and RAF loop.
  - `src/app/hud.ts`: collapsible dark-glass R&D HUD (top preset pills + dropzone badge; right dock with 7 debug modes, 3 occlusion modes, lighting estimate toggle + probe trigger, interactive semantic list, clip plane/box sliders; bottom-left collapsible GPU telemetry bar; WebGPU unsupported fallback card).

- [ ] **Step 1: Write failing tests in `tests/presets.test.ts`** verifying each of the 3 presets configures valid camera/occlusion/lighting/semantic/slice state, hides mug `ID 1` in Preset 3 while spawning a replacement at mug coordinates, and cleanly resets prior state.
- [ ] **Step 2: Run `npx vitest run tests/presets.test.ts`** — Expected: FAIL.
- [ ] **Step 3: Implement `src/app/presets.ts`, `src/app/controller.ts`, `src/app/hud.ts`, `src/styles/app.css`, `src/main.ts`**.
- [ ] **Step 4: Run `npx vitest run` and `npm run build`** — Expected: all tests PASS and production `dist/` builds cleanly with zero warnings/errors.
- [ ] **Step 5: Commit Task 6 (`feat: add app controller, 3 demo presets, and collapsible dark-glass R&D HUD`)**.

---

### Task 7: Live WebGPU Browser Verification, Visual Polish & Documentation

**Files:**
- Create: `README.md` (comprehensive English/Chinese portfolio README with architecture diagram, PICO JD mapping, controls, local dev & deployment guide)
- Modify: any shader / generator / HUD issues surfaced during live WebGPU visual inspection

- [ ] **Step 1: Start Vite dev server and inspect the live running WebGPU app in Chrome via the `browser` subagent** — verify zero console errors, zero WebGPU validation warnings, crisp 3DGS Studio Desk rendering, working Demo Presets 1/2/3, bidirectional occlusion & shadows, all 7 debug views (`MR Final`, `3DGS Depth`, `Occlusion X-Ray`, `Env Collision Mesh`, `Semantic Mask`, `Lighting Probe`, `Overdraw Heatmap`), semantic hide/pick, and smooth FPS telemetry.
- [ ] **Step 2: Fix any visual, WGSL, depth-alignment, lighting, or UX issues found in live browser verification**, with regression tests where applicable, and re-verify visually until screenshots look genuinely portfolio-grade!
- [ ] **Step 3: Write `README.md`** and run full `npx tsc --noEmit && npx vitest run && npm run build`.
- [ ] **Step 4: Commit Task 7 (`docs: add portfolio README and visual polish from live WebGPU verification`)**.

---

### Task 8: Whole-Branch Independent Code Review & GitHub Repository Publication

- [ ] **Step 1: Dispatch fresh reviewer subagent** to audit the full branch against the spec and the 5 Review Focus items.
- [ ] **Step 2: Fix any Critical/Important findings via RED→GREEN TDD**, verify `npx tsc --noEmit && npx vitest run && npm run build`.
- [ ] **Step 3: Create GitHub repository `RobinSongx/splat-prism` via `gh repo create`** and push `main` cleanly (`git status` clean, verify remote URL & pushed commits).

---

## Self-Review Checklist (Completed)

1. **Spec coverage**: Every spec requirement (Pass 0–6, 300K decimation, 1:1 semantic-proxy coupling, bidirectional shadows, 3DGS-only slicing, `.meta.json`, 7 debug views, 3 occlusion modes, 3 demo presets, GPU telemetry, WebGPU fallback, static SPA) maps to a specific task.
2. **Type consistency**: Buffer packers in Task 4 match WGSL structs in Task 5; `SceneData`/`ProxyGroup`/`SemanticClassState` in Task 2 match Tasks 3, 4, 5, 6.
3. **Review Focus**: All 5 high-risk failure modes have concrete tests assigned across Tasks 1–6 plus live WebGPU browser audit in Task 7.
