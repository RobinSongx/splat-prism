<div align="center">

<h1>◆ SplatPrism</h1>

<p><strong>Real-Time WebGPU Mixed-Reality Workbench &amp; Diagnostic Studio for 3D Gaussian Splatting</strong></p>

<p>
  Zero 3D engines. Zero external decoders. Pure native WebGPU + WGSL rendering 1M–3M+ Gaussians
  at full resolution with bidirectional MR depth occlusion, live cubemap-to-SH lighting,
  120 Hz semantic-coupled physics, and zero-reload EN / 中文 UI switching.
</p>

<p>
  <a href="https://splat-prism.vercel.app">
    <img src="https://img.shields.io/badge/Live_Demo-splat--prism.vercel.app-6366f1?style=for-the-badge" alt="Live Demo" />
  </a>
  <img src="https://img.shields.io/badge/Engine-Native_WebGPU_%C2%B7_WGSL-0ea5e9?style=for-the-badge" alt="Native WebGPU WGSL" />
  <img src="https://img.shields.io/badge/3D_Deps-Zero_Engine-10b981?style=for-the-badge" alt="Zero 3D Engine Dependencies" />
  <img src="https://img.shields.io/badge/Scale-1M%E2%80%933M%2B_Splats-18181b?style=for-the-badge" alt="1M-3M+ Full-Resolution Splats" />
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge" alt="MIT License" />
  </a>
</p>

<p>
  <strong><a href="https://splat-prism.vercel.app">Launch Live Demo</a></strong>
  &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a>
  &nbsp;·&nbsp;
  <a href="#interactive-presets">Presets</a>
  &nbsp;·&nbsp;
  <a href="#diagnostic-views">Diagnostic Views</a>
  &nbsp;·&nbsp;
  <a href="#supported-formats--auto-onboarding">Formats</a>
  &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;·&nbsp;
  <a href="#architecture-overview">Architecture</a>
  &nbsp;·&nbsp;
  <strong>English</strong> | <a href="./README.zh-CN.md">简体中文</a>
</p>

</div>

---

<p align="center">
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset1-mr-occlusion.png" width="49%" alt="Preset 01: 3DGS Depth Occlusion, Bidirectional Shadows and 120 Hz Physics" /></a>
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset2-lighting-probe.png" width="49%" alt="Preset 02: Live 64x64x6 Cubemap to L2 Spherical Harmonics & Key-Light Probe" /></a>
</p>
<p align="center">
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/preset3-semantic-slice.png" width="49%" alt="Preset 03: 1:1 Semantic Object Hiding and Holographic Spatial Slicing" /></a>
  <a href="https://splat-prism.vercel.app"><img src="./docs/screenshots/debug-occlusion-xray.png" width="49%" alt="Diagnostic Channel: Occlusion X-Ray Revealing Depth-Occluded Virtual Objects" /></a>
</p>

<p align="center">
  <em>Click any preview above to launch live at <a href="https://splat-prism.vercel.app">splat-prism.vercel.app</a> — rendered natively at Retina 2× DPR in WebGPU, or drag &amp; drop any <code>.ply</code>, <code>.splat</code>, <code>.spz</code>, or <code>.sog</code> scan.</em>
</p>

---

## Highlights

- **Million-Scale Native WebGPU, Zero Engine Bloat** — Written directly on WebGPU and WGSL with no Three.js, Babylon.js, or compression packages (`~67 KB` gzip total). Compact 32-byte `SplatRaw` / `ProjectedSplat` storage layouts, IEEE-754 `f16` RGB-interleaved SH (degrees 0–3), 4-Pass 4-bit POPCNT (`countOneBits`) GPU Radix Sort, and up to 1 GB GPU storage buffer negotiation enable **1M–3M+ splat** rendering at 100% resolution with Mip-Splatting EWA opacity compensation.
- **Bidirectional MR Occlusion & 120 Hz Semantic Physics** — Virtual Cook-Torrance GGX PBR meshes are depth-tested per splat against the 3DGS layer, with one-click A/B/C occlusion switching (`3DGS Depth` / `Proxy Mesh` / `Off`) and an integrated 120 Hz rigid-body solver coupled 1:1 with scene planes and semantic proxy colliders.
- **Live Cubemap → L2 SH Lighting & Bidirectional Shadows** — Captures a real-time `64×64×6` floating-point cubemap from a movable 3D probe and reduces it via WGSL compute into L2 spherical harmonics (9 bands) plus dominant key-light direction, color, and shadow strength—driving mirror reflections, diffuse IBL, depth-reconstructed 3DGS shadow catching, and real-to-virtual shadows.
- **Zero-Config Multi-Format Import & Obsidian 3D Studio UI** — Drag and drop `.ply`, `.splat`, `.spz` (v1–v3), or `.sog` (v1–v3) files directly onto the viewport for 32 MB chunked streaming decode, outlier-robust normalization, RANSAC floor fitting, zero-GC voxel clustering, and one-click vertical flip—paired with a searchable outliner, collapsible inspector, live interactive 3D XYZ orientation gizmo, and zero-reload **EN / 中文** switching.

---

## Interactive Presets

SplatPrism opens instantly into a deterministic 119K-splat `Studio Desk` scene with three one-click presets (top floating capsule or keys `1`–`3`) that demonstrate each MR rendering subsystem:

| Preset | Key | Active Subsystems | What to Try |
| :--- | :---: | :--- | :--- |
| **01 · Occlusion & Physics** | `1` | 3DGS per-splat depth occlusion, 120 Hz rigid-body solver, bidirectional bridge shadow | Switch occlusion mode (`3DGS Depth` / `Proxy Mesh` / `Off`), toggle `Occlusion X-Ray`, or click surfaces to spawn PBR meshes (`Space`) |
| **02 · Light Probe** | `2` | Async `64×64×6` cubemap capture, GPU L2 SH irradiance & key-light estimation, chrome/ceramic/copper PBR trio | Switch tool to `Probe`, click anywhere in the scene to relocate the probe, and toggle `Live Lighting & Shadows` to compare |
| **03 · Semantic & Slice** | `3` | Dynamic 64-class semantic state buffer, 1:1 physics collider sync, holographic plane slicing | Toggle visibility/isolation icons on semantic rows, drag `Y Offset` to wake resting rigid bodies, or toggle auto-sweep playback |

---

## Diagnostic Views

Switch live between 7 real-time visualization passes from the collapsible **Inspector** panel (with optional WebGPU `timestamp-query` per-pass GPU timing in the bottom-left telemetry pill):

| View | GPU Source / Pass | Diagnostic Purpose |
| :--- | :--- | :--- |
| **MR Final** | Pass 2B + 4A + 5 | Full mixed-reality composite with depth occlusion, shadow catcher, and ACES / photo tone mapping |
| **Depth** | Pass 4A (`depthAccum`) | Turbo colormap of accumulated linear view-space 3DGS depth with adjustable max-depth slider |
| **Occlusion X-Ray** | Pass 2B + 4B | Highlights virtual geometry occluded behind real 3DGS surfaces using high-contrast diagonal striping |
| **Collision Mesh** | Pass 6 Gizmos | Renders semantic-coupled proxy planes, OBB/AABB wireframes, and live physics contact normals |
| **Semantic Mask** | Pass 4B (`r32uint`) | Color-coded hard-core semantic segmentation mask directly backing O(1) GPU pixel picking |
| **Light Probe** | Pass 0 + 6 | Displays the 3D L2 SH irradiance sphere, dominant key-light vector ray, and live 6-face cubemap strip |
| **Overdraw** | Pass 4A (`overdraw`) | Per-pixel Gaussian coverage heatmap for inspecting splat density and sorting/raster bottlenecks |

---

## Supported Formats & Auto-Onboarding

All decoders are implemented in zero-dependency TypeScript using native Web Streams and non-premultiplied WebGL pixel readback:

| Format | Specification | SH Degree | Decoding Pipeline |
| :--- | :--- | :---: | :--- |
| **`.ply`** | Binary little-endian INRIA 3DGS (+ optional `semantic_id`) | `0 – 3` | 32 MB chunked streaming reader; aligned fast path; full resolution up to GPU buffer limit |
| **`.splat`** | Standard 32-byte/splat compact binary | `0` | 32 MB chunked streaming reader |
| **`.spz`** | Niantic / Scaniverse / World Labs v1, v2, v3 | `0 – 3` | Native `DecompressionStream('gzip')`, 24-bit fixed-point coordinates, v2/v3 quaternion decode |
| **`.sog`** | PlayCanvas SuperSplat v1, v2, v3 ZIP archive | `0 – 3` | Pure-TS ZIP (`stored` / `deflate-raw`) + WebGL bit-exact non-premultiplied WebP/PNG readback |
| **`.meta.json`** | Optional companion metadata (drop alongside scan) | — | Supplies authored `worldTransform`, `semantics`, `proxyColliders`, `defaultCamera`, `defaultLightProbe` |

> [!TIP]
> **Zero-metadata scans & coordinate conventions**: External scans without `.meta.json` automatically run p2–p98 outlier-resistant normalization, RANSAC dominant floor extraction, zero-GC 26-neighbor voxel clustering, and async light-probe estimation. If a COLMAP or SuperSplat capture loads upside-down, click the floating **Vertical Flip** icon (`⇅`) in the top-left bar to apply an exact 180° X-axis rotation across positions, quaternions, and `f16` SH 1–3 sign bits while rebuilding colliders and lighting.

---

## Controls, Shortcuts & Sidecar Metadata

### Keyboard & Pointer Controls

| Input | Action |
| :--- | :--- |
| `1` `2` `3` | Switch built-in presets (`Occlusion` / `Light Probe` / `Semantic Slice`) |
| `Left Click` | Apply active tool (`Spawn` / `Pick` / `Probe`) |
| `Left Drag` | Orbit camera |
| `Right Drag` or `Shift + Drag` | Pan camera |
| `Scroll` | Zoom camera |
| `W` `A` `S` `D` / `Q` `E` | Fly camera horizontally / vertically |
| `Space` | Quick-spawn the selected virtual PBR mesh |
| `R` | Reset camera pose |
| `Drag & Drop` | Load `.ply`, `.splat`, `.spz`, `.sog` (with optional `.meta.json`) |

<details>
<summary><strong>Optional <code>.meta.json</code> sidecar schema</strong></summary>

Drop a `.json` file alongside any 3DGS model to provide authored world alignment, named semantic classes, or exact collision geometry:

```json
{
  "worldTransform": {
    "scale": 1.0,
    "rotationEulerDeg": [180, 0, 0],
    "translation": [0, 0.15, 0]
  },
  "defaultCamera": {
    "target": [0, 0.2, 0],
    "yaw": 0.4,
    "pitch": 0.35,
    "distance": 1.8
  },
  "defaultLightProbe": [0, 0.3, 0],
  "semantics": [
    { "id": 0, "name": "Floor & Backdrop", "color": "#6b8fb8" },
    { "id": 1, "name": "Table Prop", "color": "#f28547" }
  ],
  "proxyColliders": {
    "planes": [
      { "semanticId": 0, "point": [0, 0, 0], "normal": [0, 1, 0], "halfExtents": [1.5, 1.5] }
    ],
    "boxes": [
      { "semanticId": 1, "center": [0.2, 0.1, 0], "halfExtents": [0.08, 0.1, 0.08] }
    ]
  }
}
```

</details>

---

## Quick Start

### Prerequisites

- **Node.js** `20+`
- A WebGPU-capable desktop browser: **Chrome / Edge `113+`** or **Safari `26+`** (with WebGPU enabled)

### Run Locally

```bash
git clone https://github.com/RobinSongx/splat-prism.git
cd splat-prism
npm install
npm run dev
```

Open `http://localhost:5173` in a WebGPU-enabled browser.

### Test & Build

```bash
npm test          # Run all 9 Vitest suites (45 unit tests)
npm run typecheck # Strict TypeScript verification (tsc --noEmit)
npm run build     # Production static bundle -> dist/ (~67 KB gzip)
npm run preview   # Preview production build locally
```

> [!NOTE]
> `npm run build` outputs a self-contained static bundle in `dist/` with zero external font, CDN, or runtime asset requests—ready for zero-config hosting on Vercel, Netlify, Cloudflare Pages, or any static file server.

---

## Architecture Overview

SplatPrism executes a 7-pass native WebGPU pipeline. **Pass 0** runs asynchronously on scene load or probe relocation so Frame 1 never blocks, and **Pass 4B** runs strictly on demand when `Occlusion X-Ray`, `Semantic Mask`, or click-picking requires hard depth / semantic IDs.

```mermaid
flowchart TB
    P0["Pass 0 (Async): 64x64x6 Cubemap Capture -> WGSL L2 SH & Key-Light Reduction"]
    P1A["Pass 1A: Virtual Shadow Map (1024x1024 depth32float)"]
    P1B["Pass 1B: Real Proxy Shadow Map (512x512, semantic-synced)"]
    P2A["Pass 2A (Optional): Proxy Depth Pre-Pass (A/B/C occlusion comparison)"]
    P2B["Pass 2B: Virtual Cook-Torrance GGX PBR (L2 SH + Cubemap IBL + Bidirectional Shadows)"]
    P3["Pass 3: 3DGS Compute Preprocess (32B SplatRaw + f16 SH + Mip-Splatting EWA) + 4-Pass 4-bit POPCNT Radix Sort"]
    P4A["Pass 4A: 3DGS MRT Blended Raster (splatColor + linear viewZ depthAccum + overdraw)"]
    P4B["Pass 4B (On-Demand): Hard Core Depth + r32uint Semantic ID (X-Ray / Mask / GPU Pick)"]
    P5["Pass 5: Fullscreen Composite + Depth-Reconstructed Shadow Catcher + 7 Views + Tone Mapping"]
    P6["Pass 6: 3D Diagnostic Gizmos (Proxy Wireframes / Contact Normals / SH Sphere / Key Ray / Slice Frame)"]

    P0 -.-> P1A & P1B & P2B & P5
    P1A --> P2B & P5
    P1B --> P2B
    P2A --> P2B
    P2B --> P4A & P5
    P3 --> P4A & P4B
    P4A --> P5
    P4B --> P5
    P5 --> P6
```

### Memory & Performance Engineering

- **Compact GPU Footprint**: `SplatRaw` and `ProjectedSplat` are each tightly packed to **32 bytes/splat** (`2M` splats = `64 MB` per buffer), while higher-order SH 1–3 coefficients pack as RGB-interleaved IEEE-754 `f16` pairs (`5 / 12 / 23` `u32` words per splat; `2M` SH3 = `184 MB`) using core WGSL `unpack2x16float` with zero optional extensions required.
- **4-Pass 4-bit POPCNT GPU Radix Sort**: Sorts 16-bit logarithmic depth keys in 4 passes over 16 buckets using `countOneBits` warp-friendly 512 B workgroup bitmaps, L2-resident tile offset tables, and cached bind groups with zero CPU readbacks.
- **Streaming Upload & Lifecycle Safety**: Large GPU uploads stream in 8 MB / 16 MB chunks to avoid transient RAM spikes, and `GPUDevice.destroy()` / `context.unconfigure()` run cleanly on `pagehide`, `beforeunload`, and Vite HMR dispose.
- **Color Fidelity**: External `.ply` / `.splat` / `.spz` / `.sog` captures decode sRGB → linear during preprocessing and use a photo-faithful tone curve in composite so photographic scans retain accurate exposure and contrast, while the built-in HDR `Studio Desk` retains ACES filmic tone mapping.

### Project Layout

```text
splat-prism/
├── index.html                      # Entry HTML + drag-and-drop overlay
├── LICENSE                         # MIT License
├── README.md / README.zh-CN.md     # Bilingual product documentation
├── docs/screenshots/               # Live WebGPU captured visuals
├── src/
│   ├── main.ts                     # Bootstrap, HMR/unload GPU cleanup & WebGPU fallback
│   ├── styles/app.css              # Obsidian monochrome 3D studio UI & motion tokens
│   ├── math/                       # Right-handed Y-up WebGPU [0,1] matrices, quats & L2 SH
│   ├── camera/                     # Damped Orbit / Pan / Zoom / WASD camera
│   ├── physics/                    # Procedural PBR geometries & 120 Hz rigid-body solver
│   ├── scene/
│   │   ├── studioDeskGenerator.ts  # Deterministic 119K-splat Studio Desk (6 semantic classes)
│   │   ├── plyLoader.ts            # 32 MB chunked streaming .ply / .splat loader
│   │   ├── spzLoader.ts            # Zero-dependency Niantic .spz (v1–v3 + Gzip) decoder
│   │   ├── sogLoader.ts            # Zero-dependency PlayCanvas .sog (v1–v3 ZIP + WebGL WebP) decoder
│   │   └── autoOnboarding.ts       # Normalization, RANSAC floor, voxel clustering & X-180 flip
│   ├── gpu/
│   │   ├── context.ts              # WebGPU adapter/device init (up to 1 GB) & timestamp-query
│   │   ├── buffers.ts              # 32B SplatRaw / ProjectedSplat & f16 SH packing
│   │   ├── radixSort.ts            # Pure-WGSL 4-Pass 4-bit POPCNT stable GPU radix sort
│   │   ├── lightProbe.ts           # Pass 0 64x64x6 cubemap capture & SH/key-light reduction
│   │   ├── renderer.ts             # 7-Pass MR renderer, chunked upload & on-demand picking
│   │   └── shaders/                # 7 hand-authored WGSL compute, raster & composite shaders
│   └── app/
│       ├── controller.ts           # Render loop, pointer raycast router & scene lifecycle
│       ├── gizmo.ts                # 60 FPS 3D XYZ orientation gizmo projection & axis snap
│       ├── hud.ts                  # Outliner, floating toolbar, accordion inspector & gizmo
│       ├── i18n.ts                 # Zero-reload EN / 中文 dictionary & locale persistence
│       ├── icons.ts                # Zero-dependency 24x24 inline SVG icon set
│       └── presets.ts              # Built-in MR showcase presets
└── tests/                          # 9 Vitest suites (45 unit tests)
```

---

## License

Released under the [MIT License](./LICENSE).
