import { OrbitCamera } from '../camera/orbitCamera';
import type { GpuContext, GpuTelemetry } from '../gpu/context';
import { SplatPrismRenderer } from '../gpu/renderer';
import type { EstimatedLighting } from '../math/sh';
import { screenRayFromPointer, type Vec3, vec3Dot, vec3Normalize } from '../math/vec';
import { RigidBodyWorld } from '../physics/rigidBodyWorld';
import type { VirtualObjectKind } from '../physics/shapes';
import { flipSplatsVerticalInPlace, onboardRawSplats } from '../scene/autoOnboarding';
import { parseMetaJson, parsePlyFile, parseSplatFile } from '../scene/plyLoader';
import { parseSogFile } from '../scene/sogLoader';
import { parseSpzFile } from '../scene/spzLoader';
import { generateStudioDeskScene } from '../scene/studioDeskGenerator';
import {
  createDefaultSliceParams,
  createInitialSemanticStates,
  type DebugViewMode,
  type MetaJson,
  type OcclusionMode,
  type SceneData,
  type SemanticClassState,
  type SliceParams,
} from '../scene/types';
import { getAxisSnapAngles, type AxisSnapId } from './gizmo';
import {
  detectInitialLocale,
  getStrings,
  localizeSemanticName,
  persistLocale,
  type Locale,
} from './i18n';
import { applyDemoPreset, type DemoPresetId } from './presets';

export type InteractionTool = 'spawn' | 'semantic' | 'probe';

export interface AppSnapshot {
  locale: Locale;
  scene: SceneData;
  activePreset: DemoPresetId | null;
  debugView: DebugViewMode;
  occlusionMode: OcclusionMode;
  lightingEstimateEnabled: boolean;
  estimatedLighting: EstimatedLighting;
  tool: InteractionTool;
  spawnKind: VirtualObjectKind;
  semanticStates: SemanticClassState[];
  selectedSemanticId: number | null;
  slice: SliceParams;
  autoSweepSlice: boolean;
  depthVisMax: number;
  virtualCount: number;
  adapterName: string;
}

export class AppController {
  private canvas: HTMLCanvasElement;
  private gpu: GpuContext;
  private renderer: SplatPrismRenderer;
  private camera: OrbitCamera;
  private physics: RigidBodyWorld;

  private scene: SceneData;
  private locale: Locale = detectInitialLocale();
  private semanticStates: SemanticClassState[];
  private slice: SliceParams = createDefaultSliceParams();
  private activePreset: DemoPresetId | null = 'occlusion-bounce';
  private debugView: DebugViewMode = 'mr-final';
  private occlusionMode: OcclusionMode = 'splat-depth';
  private lightingEstimateEnabled = true;
  private tool: InteractionTool = 'spawn';
  private spawnKind: VirtualObjectKind = 'chrome-sphere';
  private selectedSemanticId: number | null = 1;
  private autoSweepSlice = false;
  private sweepPhase = 0;
  private depthVisMax = 3.2;

  private rafId = 0;
  private abortController = new AbortController();
  private lastTickMs = performance.now();
  private dragging = false;
  private dragButton = 0;
  private dragMoved = 0;
  private lastPtrX = 0;
  private lastPtrY = 0;

  private onStateChange?: (snap: AppSnapshot) => void;
  private onTelemetry?: (t: GpuTelemetry) => void;
  private onToast?: (message: string, level?: 'info' | 'warning') => void;
  private onCameraChange?: (yaw: number, pitch: number) => void;
  private lastTelemetryEmitMs = 0;
  private lastGizmoYaw = Number.NaN;
  private lastGizmoPitch = Number.NaN;

  constructor(
    canvas: HTMLCanvasElement,
    gpu: GpuContext,
    callbacks: {
      onStateChange?: (snap: AppSnapshot) => void;
      onTelemetry?: (t: GpuTelemetry) => void;
      onToast?: (message: string, level?: 'info' | 'warning') => void;
      onCameraChange?: (yaw: number, pitch: number) => void;
    },
  ) {
    this.canvas = canvas;
    this.gpu = gpu;
    this.onStateChange = callbacks.onStateChange;
    this.onTelemetry = callbacks.onTelemetry;
    this.onToast = callbacks.onToast;
    this.onCameraChange = callbacks.onCameraChange;

    this.scene = generateStudioDeskScene();
    this.semanticStates = createInitialSemanticStates(this.scene.semantics);
    this.camera = new OrbitCamera(this.scene.defaultCamera);
    this.physics = new RigidBodyWorld();
    this.renderer = new SplatPrismRenderer(gpu);

    this.bindEvents();
  }

  async start(): Promise<void> {
    this.handleResize();
    await this.activateScene(this.scene, true);
    this.runPreset('occlusion-bounce');

    this.lastTickMs = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTickMs) * 0.001));
      this.lastTickMs = now;

      this.camera.update(dt);
      if (
        Math.abs(this.camera.yaw - this.lastGizmoYaw) > 1e-4 ||
        Math.abs(this.camera.pitch - this.lastGizmoPitch) > 1e-4
      ) {
        this.lastGizmoYaw = this.camera.yaw;
        this.lastGizmoPitch = this.camera.pitch;
        this.onCameraChange?.(this.camera.yaw, this.camera.pitch);
      }
      this.physics.step(dt);

      if (this.autoSweepSlice && this.slice.mode === 'plane') {
        this.sweepPhase += dt * 0.65;
        const span = Math.max(0.38, Math.min(0.46, this.scene.bounds.radius * 0.36));
        const offset = Math.sin(this.sweepPhase) * span;
        const n = vec3Normalize(this.slice.planeNormal);
        this.slice.planeOrigin = [
          this.scene.bounds.center[0] + n[0] * offset,
          this.scene.bounds.center[1] + n[1] * offset,
          this.scene.bounds.center[2] + n[2] * offset,
        ];
        this.renderer.updateSliceParams(this.slice);
      }

      this.renderer.renderFrame(
        this.camera,
        this.physics.getBodies(),
        this.physics.getRecentContacts(),
      );

      if (now - this.lastTelemetryEmitMs > 180) {
        this.lastTelemetryEmitMs = now;
        this.onTelemetry?.(this.renderer.getTelemetry());
      }

      this.rafId = requestAnimationFrame(loop);
    };
    this.rafId = requestAnimationFrame(loop);
  }

  private async activateScene(scene: SceneData, snapCamera = false): Promise<void> {
    this.scene = scene;
    this.semanticStates = createInitialSemanticStates(scene.semantics);
    this.slice = createDefaultSliceParams();
    this.autoSweepSlice = false;
    this.selectedSemanticId = scene.semantics.length > 1 ? scene.semantics[1].id : 0;

    this.camera.setDefaultPose(scene.defaultCamera, snapCamera);
    this.physics.setProxyGroups(scene.proxyGroups);
    this.physics.clearObjects();
    this.physics.syncSemanticStates(this.semanticStates);

    await this.renderer.loadScene(scene);
    for (const notice of scene.notices) {
      this.onToast?.(notice.message, notice.level);
    }
    this.emitState();
    // Kick off Pass 0 cubemap -> L2 SH estimation asynchronously so Frame 1 never blocks
    void this.renderer.recomputeLightProbe().then(() => this.emitState());
  }

  getSnapshot(): AppSnapshot {
    return {
      locale: this.locale,
      scene: this.scene,
      activePreset: this.activePreset,
      debugView: this.debugView,
      occlusionMode: this.occlusionMode,
      lightingEstimateEnabled: this.lightingEstimateEnabled,
      estimatedLighting: this.renderer.getEstimatedLighting(),
      tool: this.tool,
      spawnKind: this.spawnKind,
      semanticStates: this.semanticStates,
      selectedSemanticId: this.selectedSemanticId,
      slice: this.slice,
      autoSweepSlice: this.autoSweepSlice,
      depthVisMax: this.depthVisMax,
      virtualCount: this.physics.getBodies().length,
      adapterName: this.gpu.adapterName,
    };
  }

  private emitState(): void {
    this.onStateChange?.(this.getSnapshot());
  }

  setLocale(locale: Locale): void {
    if (this.locale === locale) return;
    this.locale = locale;
    persistLocale(locale);
    this.emitState();
  }

  toggleLocale(): void {
    this.setLocale(this.locale === 'zh' ? 'en' : 'zh');
  }

  runPreset(id: DemoPresetId): void {
    this.activePreset = id;
    const res = applyDemoPreset(
      id,
      this.scene,
      this.camera,
      this.physics,
      this.semanticStates,
      this.slice,
    );
    this.debugView = res.debugView;
    this.occlusionMode = res.occlusionMode;
    this.lightingEstimateEnabled = res.lightingEstimateEnabled;
    this.autoSweepSlice = res.autoSweepSlice;
    this.sweepPhase = 0;

    this.renderer.setDebugView(this.debugView);
    this.renderer.setOcclusionMode(this.occlusionMode);
    this.renderer.setLightingEstimateEnabled(this.lightingEstimateEnabled);
    this.renderer.setProbePosition(res.probePos);
    this.renderer.updateSemanticStates(this.semanticStates);
    this.renderer.updateSliceParams(this.slice);

    if (id === 'lighting-probe') {
      void this.renderer.recomputeLightProbe().then(() => this.emitState());
    }
    this.onToast?.(getStrings(this.locale).presets[id].toast, 'info');
    this.emitState();
  }

  setDebugView(mode: DebugViewMode): void {
    this.debugView = mode;
    this.renderer.setDebugView(mode);
    this.emitState();
  }

  setOcclusionMode(mode: OcclusionMode): void {
    this.occlusionMode = mode;
    this.renderer.setOcclusionMode(mode);
    this.emitState();
  }

  setLightingEstimateEnabled(enabled: boolean): void {
    this.lightingEstimateEnabled = enabled;
    this.renderer.setLightingEstimateEnabled(enabled);
    this.emitState();
  }

  async recomputeLightProbe(): Promise<void> {
    await this.renderer.recomputeLightProbe();
    this.onToast?.(getStrings(this.locale).toastProbeResampled, 'info');
    this.emitState();
  }

  setTool(tool: InteractionTool): void {
    this.tool = tool;
    this.emitState();
  }

  setSpawnKind(kind: VirtualObjectKind): void {
    this.spawnKind = kind;
    this.emitState();
  }

  setDepthVisMax(val: number, silent = false): void {
    this.depthVisMax = val;
    this.renderer.setDepthVisMax(val);
    if (!silent) this.emitState();
  }

  spawnVirtualAtDefault(): void {
    const c = this.scene.bounds.center;
    const jitterX = (Math.random() - 0.5) * 0.28;
    const jitterZ = (Math.random() - 0.5) * 0.22;
    this.physics.spawnObject(this.spawnKind, [c[0] + jitterX, c[1] + 0.22, c[2] + jitterZ]);
    this.emitState();
  }

  clearVirtualObjects(): void {
    this.physics.clearObjects();
    this.emitState();
  }

  resetCamera(): void {
    this.camera.reset(false);
  }

  getCameraAngles(): { yaw: number; pitch: number } {
    return { yaw: this.camera.yaw, pitch: this.camera.pitch };
  }

  snapCameraAxis(axis: AxisSnapId): void {
    const { yaw, pitch } = getAxisSnapAngles(axis);
    this.camera.setPose(this.scene.defaultCamera.target, yaw, pitch, this.camera.distance, false);
  }

  selectSemantic(id: number | null): void {
    this.selectedSemanticId = id;
    for (const s of this.semanticStates) {
      s.highlighted = id !== null && s.id === id;
    }
    this.renderer.updateSemanticStates(this.semanticStates);
    this.emitState();
  }

  toggleSemanticVisible(id: number): void {
    const st = this.semanticStates[id];
    if (!st) return;
    st.visible = !st.visible;
    this.renderer.updateSemanticStates(this.semanticStates);
    this.physics.syncSemanticStates(this.semanticStates);
    this.emitState();
  }

  toggleSemanticIsolate(id: number): void {
    const st = this.semanticStates[id];
    if (!st) return;
    const next = !st.isolated;
    for (const s of this.semanticStates) s.isolated = false;
    st.isolated = next;
    if (next) st.visible = true;
    this.renderer.updateSemanticStates(this.semanticStates);
    this.physics.syncSemanticStates(this.semanticStates);
    this.emitState();
  }

  toggleSemanticCutExempt(id: number): void {
    const st = this.semanticStates[id];
    if (!st) return;
    st.cutExempt = !st.cutExempt;
    this.renderer.updateSemanticStates(this.semanticStates);
    this.emitState();
  }

  setSemanticOffsetY(id: number, y: number, silent = false): void {
    const st = this.semanticStates[id];
    if (!st) return;
    st.offset = [st.offset[0], y, st.offset[2]];
    this.renderer.updateSemanticStates(this.semanticStates);
    this.physics.syncSemanticStates(this.semanticStates);
    if (!silent) this.emitState();
  }

  resetAllSemantics(): void {
    for (const s of this.semanticStates) {
      s.visible = true;
      s.highlighted = false;
      s.isolated = false;
      s.cutExempt = false;
      s.offset = [0, 0, 0];
    }
    this.selectedSemanticId = null;
    this.renderer.updateSemanticStates(this.semanticStates);
    this.physics.syncSemanticStates(this.semanticStates);
    this.emitState();
  }

  updateSlice(patch: Partial<SliceParams>, autoSweep?: boolean, silent = false): void {
    Object.assign(this.slice, patch);
    if (autoSweep !== undefined) {
      this.autoSweepSlice = autoSweep;
    }
    this.renderer.updateSliceParams(this.slice);
    if (!silent) this.emitState();
  }

  async loadFiles(files: FileList | File[]): Promise<void> {
    const list = Array.from(files);
    const modelFile = list.find((f) => /\.(ply|splat|spz|sog)$/i.test(f.name));
    const metaFile = list.find((f) => /\.json$/i.test(f.name));
    if (!modelFile) {
      this.onToast?.(getStrings(this.locale).toastInvalidFile, 'warning');
      return;
    }

    try {
      let meta: MetaJson | undefined;
      if (metaFile) {
        meta = parseMetaJson(await metaFile.text());
      }
      const maxBufferBytes = Math.min(
        this.gpu.maxStorageBufferBindingSize,
        this.gpu.maxBufferSize,
      );
      let lastPct = -1;
      const loadOpts = {
        maxBufferBytes,
        onProgress: (pct: number, loaded: number, total: number) => {
          if (pct - lastPct >= 15 || pct === 100) {
            lastPct = pct;
            this.onToast?.(
              getStrings(this.locale).toastLoading(modelFile.name, pct, loaded, total),
              'info',
            );
          }
        },
      };
      const lower = modelFile.name.toLowerCase();
      const loaded = lower.endsWith('.ply')
        ? await parsePlyFile(modelFile, meta, loadOpts)
        : lower.endsWith('.spz')
          ? await parseSpzFile(modelFile, meta, loadOpts)
          : lower.endsWith('.sog')
            ? await parseSogFile(modelFile, meta, loadOpts)
            : await parseSplatFile(modelFile, meta, loadOpts);
      this.activePreset = null;
      await this.activateScene(loaded, true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.onToast?.(getStrings(this.locale).toastLoadFailed(msg), 'warning');
    }
  }

  async flipSceneVertical(): Promise<void> {
    const arrays = this.scene.splats;
    flipSplatsVerticalInPlace(arrays);
    const rebuilt = onboardRawSplats(arrays, this.scene.name);
    rebuilt.notices = [
      {
        level: 'info',
        message: getStrings(this.locale).toastFlippedY(this.scene.name),
      },
    ];
    this.activePreset = null;
    await this.activateScene(rebuilt, true);
  }

  async reloadStudioDesk(): Promise<void> {
    const desk = generateStudioDeskScene();
    await this.activateScene(desk, true);
    this.runPreset('occlusion-bounce');
  }

  private handleResize = (): void => {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(0, Math.floor(rect.width * dpr));
    const h = Math.max(0, Math.floor(rect.height * dpr));
    if (w === 0 || h === 0) return;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.renderer.resize(w, h);
  };

  private async handleCanvasClick(clientX: number, clientY: number): Promise<void> {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = (clientX - rect.left) / rect.width;
    const normY = (clientY - rect.top) / rect.height;

    const pick = await this.renderer.pickAtPixel(normX, normY, this.camera);

    if (this.tool === 'semantic') {
      if (pick.semanticId !== null) {
        this.selectSemantic(pick.semanticId);
        const def = this.scene.semantics.find((s) => s.id === pick.semanticId);
        const displayName = def
          ? localizeSemanticName(this.scene.name, def.id, def.name, this.locale)
          : `#${pick.semanticId}`;
        this.onToast?.(
          getStrings(this.locale).toastSelectedSemantic(displayName, pick.semanticId),
          'info',
        );
      } else {
        this.selectSemantic(null);
      }
      return;
    }

    // Resolve world hit (prefer exact 3DGS picked depth; fallback to floor plane intersection)
    let hitPos: Vec3 | null = pick.worldPos;
    if (!hitPos) {
      const aspect = rect.width / rect.height;
      const ray = screenRayFromPointer(this.camera.getInvViewProj(aspect), normX, normY);
      const planeY =
        this.scene.proxyGroups.find((g) => g.semanticId === 0)?.planes[0]?.point[1] ?? 0;
      const denom = vec3Dot(ray.direction, [0, 1, 0]);
      if (Math.abs(denom) > 1e-4) {
        const t = (planeY - ray.origin[1]) / denom;
        if (t > 0.05 && t < 12) {
          hitPos = [
            ray.origin[0] + ray.direction[0] * t,
            planeY,
            ray.origin[2] + ray.direction[2] * t,
          ];
        }
      }
    }
    if (!hitPos) return;

    if (this.tool === 'probe') {
      const nextProbe: Vec3 = [hitPos[0], Math.max(hitPos[1] + 0.22, 0.14), hitPos[2]];
      this.renderer.setProbePosition(nextProbe);
      if (this.debugView !== 'lighting-probe') {
        this.debugView = 'lighting-probe';
        this.renderer.setDebugView('lighting-probe');
      }
      await this.renderer.recomputeLightProbe();
      this.onToast?.(
        getStrings(this.locale).toastProbeMoved(
          nextProbe[0].toFixed(2),
          nextProbe[1].toFixed(2),
          nextProbe[2].toFixed(2),
        ),
        'info',
      );
      this.emitState();
      return;
    }

    // Default tool: spawn virtual PBR object slightly above picked 3D point
    const spawnPos: Vec3 = [hitPos[0], hitPos[1] + 0.22, hitPos[2]];
    this.physics.spawnObject(this.spawnKind, spawnPos);
    this.emitState();
  }

  private bindEvents(): void {
    const sig = { signal: this.abortController.signal };
    window.addEventListener('resize', this.handleResize, sig);

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault(), sig);
    this.canvas.addEventListener('pointerdown', (e) => {
      this.dragging = true;
      this.dragButton = e.button;
      this.dragMoved = 0;
      this.lastPtrX = e.clientX;
      this.lastPtrY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    }, sig);
    this.canvas.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastPtrX;
      const dy = e.clientY - this.lastPtrY;
      this.lastPtrX = e.clientX;
      this.lastPtrY = e.clientY;
      this.dragMoved += Math.hypot(dx, dy);
      if (this.dragButton === 2 || e.shiftKey) {
        this.camera.pan(dx, dy);
      } else {
        this.camera.orbit(dx, dy);
      }
    }, sig);
    this.canvas.addEventListener('pointerup', (e) => {
      if (!this.dragging) return;
      this.dragging = false;
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      if (this.dragMoved < 5 && e.button === 0) {
        void this.handleCanvasClick(e.clientX, e.clientY);
      }
    }, sig);
    this.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.camera.zoom(e.deltaY);
      },
      { passive: false, signal: this.abortController.signal },
    );

    window.addEventListener('keydown', (e) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT')) return;
      this.camera.setKey(e.code, true);
      if (e.code === 'KeyR') this.resetCamera();
      else if (e.code === 'Digit1') this.runPreset('occlusion-bounce');
      else if (e.code === 'Digit2') this.runPreset('lighting-probe');
      else if (e.code === 'Digit3') this.runPreset('semantic-slice');
      else if (e.code === 'Space') {
        e.preventDefault();
        this.spawnVirtualAtDefault();
      }
    }, sig);
    window.addEventListener('keyup', (e) => {
      this.camera.setKey(e.code, false);
    }, sig);

    // Global drag-and-drop for .ply / .splat / .meta.json
    const dropOverlay = document.getElementById('drop-overlay');
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth++;
      dropOverlay?.classList.remove('hidden');
    }, sig);
    window.addEventListener('dragover', (e) => e.preventDefault(), sig);
    window.addEventListener('dragleave', () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) dropOverlay?.classList.add('hidden');
    }, sig);
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      dragDepth = 0;
      dropOverlay?.classList.add('hidden');
      if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
        void this.loadFiles(e.dataTransfer.files);
      }
    }, sig);
  }

  destroy(): void {
    cancelAnimationFrame(this.rafId);
    this.abortController.abort();
    this.renderer.destroy();
  }
}
