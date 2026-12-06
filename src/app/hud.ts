import type { GpuTelemetry } from '../gpu/context';
import type { VirtualObjectKind } from '../physics/shapes';
import type { DebugViewMode, OcclusionMode, SliceMode } from '../scene/types';
import type { AppController, AppSnapshot, InteractionTool } from './controller';
import { getStrings, localizeSemanticName } from './i18n';
import { ICONS } from './icons';
import { DEMO_PRESETS } from './presets';

const DEBUG_VIEW_IDS: DebugViewMode[] = [
  'mr-final',
  'depth',
  'occlusion-xray',
  'env-mesh',
  'semantic-mask',
  'lighting-probe',
  'overdraw',
];

const OCCLUSION_MODE_IDS: OcclusionMode[] = ['splat-depth', 'proxy-mesh', 'none'];

const TOOL_SPECS: Array<{ id: InteractionTool; icon: () => string }> = [
  { id: 'spawn', icon: () => ICONS.box(13) },
  { id: 'semantic', icon: () => ICONS.pointer(13) },
  { id: 'probe', icon: () => ICONS.sun(13) },
];

const VIRTUAL_OBJECT_IDS: VirtualObjectKind[] = [
  'chrome-sphere',
  'ceramic-torus',
  'copper-cube',
  'prism-bot',
];

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatSplatCount(count: number): string {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`;
  return `${(count / 1000).toFixed(1)}K`;
}

function rgbToCss(rgb: [number, number, number]): string {
  const r = Math.min(255, Math.max(0, Math.round(Math.pow(Math.min(1, rgb[0]), 1 / 2.2) * 255)));
  const g = Math.min(255, Math.max(0, Math.round(Math.pow(Math.min(1, rgb[1]), 1 / 2.2) * 255)));
  const b = Math.min(255, Math.max(0, Math.round(Math.pow(Math.min(1, rgb[2]), 1 / 2.2) * 255)));
  return `rgb(${r}, ${g}, ${b})`;
}

export class SplatPrismHud {
  private root: HTMLElement;
  private controller: AppController;
  private dockCollapsed = false;
  private telemetryExpanded = false;
  private toastTimer = 0;

  private brandNameEl!: HTMLElement;
  private uploadBtn!: HTMLButtonElement;
  private resetCamBtn!: HTMLButtonElement;
  private externalActionsEl!: HTMLElement;
  private presetBar!: HTMLElement;
  private dockTitleEl!: HTMLElement;
  private dockBody!: HTMLElement;
  private dockEl!: HTMLElement;
  private dockToggleBtn!: HTMLButtonElement;
  private telemetryEl!: HTMLElement;
  private langBtn!: HTMLButtonElement;
  private toastEl!: HTMLElement;
  private toolHintEl!: HTMLElement;
  private fileInput!: HTMLInputElement;

  private lastSnap: AppSnapshot | null = null;
  private lastTelemetry: GpuTelemetry | null = null;

  constructor(root: HTMLElement, controller: AppController) {
    this.root = root;
    this.controller = controller;
    this.buildShell();
  }

  private buildShell(): void {
    this.root.innerHTML = `
      <div class="hud-top-left">
        <div class="floating-pill brand-pill">
          <span class="prism-mark">${ICONS.prism(16)}</span>
          <span class="brand-name" id="hud-brand-name">析光</span>
        </div>
        <button class="floating-pill action-pill btn-with-icon" id="btn-upload">
          ${ICONS.upload(13)}<span id="hud-import-label">导入</span>
        </button>
        <button class="floating-pill icon-pill" id="btn-reset-cam">
          ${ICONS.rotateCcw(14)}
        </button>
        <div class="external-actions hidden" id="hud-external-actions">
          <button class="floating-pill icon-pill" id="btn-flip-y">${ICONS.flipVertical(14)}</button>
          <button class="floating-pill icon-pill" id="btn-back-desk">${ICONS.home(14)}</button>
        </div>
        <input type="file" id="file-input" multiple accept=".ply,.splat,.spz,.sog,.json" hidden />
      </div>

      <div class="hud-presets glass" id="hud-presets"></div>

      <aside class="hud-dock glass" id="hud-dock">
        <div class="dock-header">
          <span class="dock-title" id="hud-dock-title">渲染与调试</span>
          <button class="btn-icon btn-icon-sq" id="btn-dock-toggle">${ICONS.panelClose(14)}</button>
        </div>
        <div class="dock-body" id="hud-dock-body"></div>
      </aside>

      <div class="hud-bottom-left">
        <div class="hud-telemetry glass" id="hud-telemetry"></div>
        <button class="floating-pill lang-pill" id="btn-lang">EN</button>
      </div>
      <div class="hud-bottom-hint" id="hud-tool-hint"></div>
      <div class="hud-toast hidden" id="hud-toast"></div>
    `;

    this.brandNameEl = this.root.querySelector('#hud-brand-name')!;
    this.uploadBtn = this.root.querySelector('#btn-upload')!;
    this.resetCamBtn = this.root.querySelector('#btn-reset-cam')!;
    this.externalActionsEl = this.root.querySelector('#hud-external-actions')!;
    this.presetBar = this.root.querySelector('#hud-presets')!;
    this.dockTitleEl = this.root.querySelector('#hud-dock-title')!;
    this.dockEl = this.root.querySelector('#hud-dock')!;
    this.dockBody = this.root.querySelector('#hud-dock-body')!;
    this.dockToggleBtn = this.root.querySelector('#btn-dock-toggle')!;
    this.telemetryEl = this.root.querySelector('#hud-telemetry')!;
    this.langBtn = this.root.querySelector('#btn-lang')!;
    this.toastEl = this.root.querySelector('#hud-toast')!;
    this.toolHintEl = this.root.querySelector('#hud-tool-hint')!;
    this.fileInput = this.root.querySelector('#file-input')!;

    this.uploadBtn.addEventListener('click', () => this.fileInput.click());
    this.resetCamBtn.addEventListener('click', () => this.controller.resetCamera());
    this.root.querySelector('#btn-flip-y')!.addEventListener('click', () => {
      void this.controller.flipSceneVertical();
    });
    this.root.querySelector('#btn-back-desk')!.addEventListener('click', () => {
      void this.controller.reloadStudioDesk();
    });
    this.langBtn.addEventListener('click', () => {
      this.controller.toggleLocale();
    });
    this.fileInput.addEventListener('change', () => {
      if (this.fileInput.files && this.fileInput.files.length > 0) {
        void this.controller.loadFiles(this.fileInput.files);
        this.fileInput.value = '';
      }
    });

    this.dockToggleBtn.addEventListener('click', () => {
      this.dockCollapsed = !this.dockCollapsed;
      this.dockEl.classList.toggle('collapsed', this.dockCollapsed);
      this.syncDockToggleIcon();
    });

    this.telemetryEl.addEventListener('click', () => {
      this.telemetryExpanded = !this.telemetryExpanded;
      if (this.lastTelemetry) {
        this.updateTelemetry(this.lastTelemetry);
      }
    });
  }

  private syncDockToggleIcon(): void {
    const s = getStrings(this.lastSnap?.locale ?? 'zh');
    this.dockToggleBtn.innerHTML = this.dockCollapsed ? ICONS.panelOpen(14) : ICONS.panelClose(14);
    const label = this.dockCollapsed ? s.expandPanelTitle : s.collapsePanelTitle;
    this.dockToggleBtn.title = label;
    this.dockToggleBtn.setAttribute('aria-label', label);
  }

  showToast(message: string, level: 'info' | 'warning' = 'info'): void {
    this.toastEl.textContent = message;
    this.toastEl.className = `hud-toast ${level}`;
    window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.toastEl.classList.add('hidden');
    }, 5200);
  }

  updateTelemetry(t: GpuTelemetry): void {
    this.lastTelemetry = t;
    const s = getStrings(this.lastSnap?.locale ?? 'zh');
    const adapter = this.lastSnap?.adapterName ?? 'WebGPU';
    const visStr = formatSplatCount(t.visibleSplats);
    const totStr = formatSplatCount(t.totalSplats);

    const detail = this.telemetryExpanded
      ? `
        <div class="tele-grid">
          <span>Preprocess</span><b>${t.gpuTimingsSupported ? `${t.preprocessMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Radix Sort</span><b>${t.gpuTimingsSupported ? `${t.sortMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Virtual & Shadow</span><b>${t.gpuTimingsSupported ? `${t.virtualShadowMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Splat Raster</span><b>${t.gpuTimingsSupported ? `${t.splatRasterMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Composite</span><b>${t.gpuTimingsSupported ? `${t.compositeMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>GPU</span><b class="tele-adapter">${escapeHtml(adapter)}</b>
        </div>
        ${!t.gpuTimingsSupported ? `<div class="tele-note">${s.telemetryNoTimestamp}</div>` : ''}
      `
      : '';

    this.telemetryEl.innerHTML = `
      <div class="tele-summary" title="${s.telemetryTitle}">
        <span class="tele-fps">${Math.round(t.fps)} FPS</span>
        <span class="tele-sep">·</span>
        <span>${t.frameMs.toFixed(1)} ms</span>
        <span class="tele-sep">·</span>
        <span>${visStr} / ${totStr} ${s.splatUnit}</span>
        <span class="tele-caret">${this.telemetryExpanded ? ICONS.chevronDown(12) : ICONS.chevronRight(12)}</span>
      </div>
      ${detail}
    `;
  }

  render(snap: AppSnapshot): void {
    this.lastSnap = snap;
    const s = getStrings(snap.locale);

    document.documentElement.lang = snap.locale === 'zh' ? 'zh-CN' : 'en';
    document.title = s.pageTitle;
    document.body.setAttribute('data-preset', snap.activePreset ?? 'occlusion-bounce');

    // Sync dropzone overlay localization
    const dropTitleEl = document.getElementById('drop-title');
    const dropSubEl = document.getElementById('drop-sub');
    if (dropTitleEl) dropTitleEl.textContent = s.dropTitle;
    if (dropSubEl) dropSubEl.textContent = s.dropSub;

    // Top-left minimal brand + standalone floating action pills
    this.brandNameEl.textContent = s.brandName;
    const importLabelEl = this.root.querySelector('#hud-import-label');
    if (importLabelEl) importLabelEl.textContent = s.importBtn;
    this.uploadBtn.title = s.importTitle;
    this.resetCamBtn.title = s.resetCamTitle;
    this.resetCamBtn.setAttribute('aria-label', s.resetCamTitle);

    const isExternal = snap.scene.name !== 'Studio Desk';
    this.externalActionsEl.classList.toggle('hidden', !isExternal);
    const flipBtn = this.root.querySelector<HTMLButtonElement>('#btn-flip-y');
    const backBtn = this.root.querySelector<HTMLButtonElement>('#btn-back-desk');
    if (flipBtn) {
      flipBtn.title = s.flipYTitle;
      flipBtn.setAttribute('aria-label', s.flipYTitle);
    }
    if (backBtn) {
      backBtn.title = s.defaultSceneTitle;
      backBtn.setAttribute('aria-label', s.defaultSceneTitle);
    }

    // Bottom-left language pill + refresh telemetry wording if already active
    this.langBtn.textContent = s.langSwitchLabel;
    this.langBtn.title = s.langSwitchTitle;
    this.langBtn.setAttribute('aria-label', s.langSwitchTitle);
    if (this.lastTelemetry) {
      this.updateTelemetry(this.lastTelemetry);
    }

    // Dock header
    this.dockTitleEl.textContent = s.dockTitle;
    this.syncDockToggleIcon();

    // Top-center 3 Demo Preset pills
    this.presetBar.innerHTML = DEMO_PRESETS.map((p) => {
      const copy = s.presets[p.id];
      return `
        <button class="preset-pill ${snap.activePreset === p.id ? 'active' : ''}" data-preset="${p.id}" title="${escapeHtml(copy.description)}">
          <span class="preset-num">${p.badge}</span>${escapeHtml(copy.label)}
        </button>
      `;
    }).join('');
    this.presetBar.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.runPreset(btn.dataset.preset as (typeof DEMO_PRESETS)[number]['id']);
      });
    });

    const activeToolCopy = s.tools[snap.tool];
    this.toolHintEl.textContent = `${activeToolCopy.hint} · ${s.hintSuffix}`;

    const selId = snap.selectedSemanticId;
    const selState = selId !== null ? snap.semanticStates[selId] : null;
    const selDef = selId !== null ? snap.scene.semantics.find((item) => item.id === selId) : null;
    const keyDir = snap.estimatedLighting.keyLightDir;

    const prevScrollTop = this.dockBody.scrollTop;
    this.dockBody.innerHTML = `
      <section class="dock-sec">
        <div class="sec-title">${s.secViews}</div>
        <div class="chip-grid">
          ${DEBUG_VIEW_IDS.map(
            (id) => `<button class="chip ${snap.debugView === id ? 'active' : ''}" data-view="${id}">${s.views[id]}</button>`,
          ).join('')}
        </div>
        ${
          snap.debugView === 'depth'
            ? `<label class="slider-row"><span>${s.depthMax}</span><input id="inp-depth-max" type="range" min="0.8" max="8" step="0.1" value="${snap.depthVisMax.toFixed(1)}" /><span id="val-depth-max">${snap.depthVisMax.toFixed(1)}m</span></label>`
            : ''
        }
      </section>

      <section class="dock-sec">
        <div class="sec-title">${s.secInteraction}</div>
        <div class="seg-row">
          ${TOOL_SPECS.map((t) => {
            const copy = s.tools[t.id];
            return `<button class="seg-btn btn-with-icon ${snap.tool === t.id ? 'active' : ''}" data-tool="${t.id}" title="${escapeHtml(copy.hint)}">${t.icon()}<span>${copy.label}</span></button>`;
          }).join('')}
        </div>
        <div class="chip-grid four-col" style="margin-top:6px;">
          ${VIRTUAL_OBJECT_IDS.map(
            (k) =>
              `<button class="chip ${snap.spawnKind === k ? 'active' : ''}" data-spawn="${k}">${s.virtualObjects[k]}</button>`,
          ).join('')}
        </div>
        <div class="action-row">
          <button class="btn-soft btn-with-icon" id="btn-drop-one" title="${s.spawnTitle}">${ICONS.plus(13)}<span>${s.spawnBtn}</span></button>
          <button class="btn-soft btn-with-icon btn-clear-compact ${snap.virtualCount === 0 ? 'is-empty' : ''}" id="btn-clear-objs" title="${s.clearObjectsTitle}" aria-label="${s.clearObjectsTitle}">${ICONS.trash(13)}<span>${snap.virtualCount}</span></button>
        </div>
        <div class="sub-label">${s.occlusionLabel}</div>
        <div class="seg-row">
          ${OCCLUSION_MODE_IDS.map(
            (id) => `<button class="seg-btn ${snap.occlusionMode === id ? 'active' : ''}" data-occ="${id}">${s.occlusionModes[id]}</button>`,
          ).join('')}
        </div>
      </section>

      <section class="dock-sec">
        <div class="sec-title">${s.secLighting}</div>
        <div class="light-row">
          <label class="toggle-label">
            <input type="checkbox" id="chk-lighting" ${snap.lightingEstimateEnabled ? 'checked' : ''} />
            <span>${s.liveLighting}</span>
          </label>
          <button class="btn-mini btn-icon-sq" id="btn-reprobe" title="${s.resampleProbeTitle}" aria-label="${s.resampleProbeTitle}">${ICONS.refresh(13)}</button>
        </div>
        <div class="light-readout">
          <span class="swatch" style="background:${rgbToCss(snap.estimatedLighting.keyLightColor)}"></span>
          <span>${s.keyLightLabel} (${keyDir[0].toFixed(2)}, ${keyDir[1].toFixed(2)}, ${keyDir[2].toFixed(2)})</span>
          <span class="muted">${s.shadowLabel} ${(snap.estimatedLighting.shadowStrength * 100).toFixed(0)}%</span>
        </div>
      </section>

      <section class="dock-sec">
        <div class="sec-header-row">
          <span class="sec-title">${s.secSemantics}</span>
          <button class="btn-link btn-icon-ghost" id="btn-reset-sem" title="${s.resetSemanticsTitle}" aria-label="${s.resetSemanticsTitle}">${ICONS.rotateCcw(13)}</button>
        </div>
        <div class="sem-list">
          ${snap.scene.semantics
            .map((item) => {
              const st = snap.semanticStates[item.id];
              if (!st) return '';
              const isSel = snap.selectedSemanticId === item.id;
              const localized = localizeSemanticName(snap.scene.name, item.id, item.name, snap.locale);
              const safeName = escapeHtml(localized);
              const visTitle = st.visible ? s.hideSemanticTitle : s.showSemanticTitle;
              const isoTitle = st.isolated ? s.unisolateTitle : s.isolateTitle;
              return `
                <div class="sem-item ${isSel ? 'selected' : ''} ${!st.visible ? 'hidden-cls' : ''}" data-sem-row="${item.id}">
                  <span class="sem-dot" style="background:${rgbToCss(item.color)}"></span>
                  <span class="sem-name" title="${safeName}">${safeName}</span>
                  <span class="sem-cnt">${formatSplatCount(item.splatCount)}</span>
                  <button class="sem-btn ${!st.visible ? 'off' : ''}" data-sem-vis="${item.id}" title="${visTitle}" aria-label="${visTitle}">${st.visible ? ICONS.eye(12) : ICONS.eyeOff(12)}</button>
                  <button class="sem-btn ${st.isolated ? 'on' : ''}" data-sem-iso="${item.id}" title="${isoTitle}" aria-label="${isoTitle}">${ICONS.focus(12)}</button>
                </div>
              `;
            })
            .join('')}
        </div>
        ${
          selState && selDef
            ? `
            <div class="sem-edit-box">
              <div class="sem-edit-head">
                <span>${escapeHtml(localizeSemanticName(snap.scene.name, selDef.id, selDef.name, snap.locale))}</span>
                <label class="toggle-mini">
                  <input type="checkbox" id="chk-cut-exempt" ${selState.cutExempt ? 'checked' : ''} />
                  <span>${s.sliceExempt}</span>
                </label>
              </div>
              <label class="slider-row">
                <span>${s.yOffset}</span>
                <input id="inp-sem-y" type="range" min="-0.15" max="0.45" step="0.01" value="${selState.offset[1].toFixed(2)}" />
                <span id="val-sem-y">${selState.offset[1].toFixed(2)}m</span>
              </label>
            </div>
          `
            : ''
        }
      </section>

      <section class="dock-sec">
        <div class="sec-title">${s.secSlice}</div>
        <div class="seg-row">
          ${(['none', 'plane', 'box'] as SliceMode[])
            .map(
              (m) =>
                `<button class="seg-btn ${snap.slice.mode === m ? 'active' : ''}" data-slice-mode="${m}">${s.sliceModes[m]}</button>`,
            )
            .join('')}
        </div>
        ${
          snap.slice.mode === 'plane'
            ? `
            <div class="slice-controls">
              <div class="action-row">
                <button class="btn-soft" data-slice-axis="x">X</button>
                <button class="btn-soft" data-slice-axis="y">Y</button>
                <button class="btn-soft" data-slice-axis="z">Z</button>
                <button class="btn-soft btn-icon-sq" id="btn-slice-flip" title="${s.flipNormalTitle}" aria-label="${s.flipNormalTitle}">${ICONS.flipHorizontal(13)}</button>
              </div>
              <div class="slider-row">
                <span>${s.slicePosition}</span>
                <input id="inp-slice-pos" type="range" min="-1.0" max="1.0" step="0.01" value="${(
                  snap.slice.planeOrigin[0] * snap.slice.planeNormal[0] +
                  snap.slice.planeOrigin[1] * snap.slice.planeNormal[1] +
                  snap.slice.planeOrigin[2] * snap.slice.planeNormal[2]
                ).toFixed(2)}" />
                <button class="btn-soft btn-icon-sq ${snap.autoSweepSlice ? 'active' : ''}" id="btn-slice-sweep" title="${snap.autoSweepSlice ? s.pauseSweepTitle : s.startSweepTitle}" aria-label="${snap.autoSweepSlice ? s.pauseSweepTitle : s.startSweepTitle}">${snap.autoSweepSlice ? ICONS.pause(11) : ICONS.play(11)}</button>
              </div>
            </div>
          `
            : ''
        }
        ${
          snap.slice.mode === 'box'
            ? `
            <label class="slider-row" style="margin-top:6px;">
              <span>${s.boxRadius}</span>
              <input id="inp-box-r" type="range" min="0.2" max="1.3" step="0.02" value="${((snap.slice.boxMax[0] - snap.slice.boxMin[0]) * 0.5).toFixed(2)}" />
              <span id="val-box-r">${((snap.slice.boxMax[0] - snap.slice.boxMin[0]) * 0.5).toFixed(2)}m</span>
            </label>
          `
            : ''
        }
      </section>
    `;

    this.dockBody.scrollTop = prevScrollTop;
    this.bindDockHandlers(snap);
  }

  private bindDockHandlers(snap: AppSnapshot): void {
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () =>
        this.controller.setDebugView(btn.dataset.view as DebugViewMode),
      );
    });
    const inpDepth = this.dockBody.querySelector<HTMLInputElement>('#inp-depth-max');
    const valDepth = this.dockBody.querySelector<HTMLElement>('#val-depth-max');
    inpDepth?.addEventListener('input', (e) => {
      const v = parseFloat((e.target as HTMLInputElement).value);
      if (valDepth) valDepth.textContent = `${v.toFixed(1)}m`;
      this.controller.setDepthVisMax(v, true);
    });
    inpDepth?.addEventListener('change', (e) => {
      this.controller.setDepthVisMax(parseFloat((e.target as HTMLInputElement).value), false);
    });

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach((btn) => {
      btn.addEventListener('click', () =>
        this.controller.setTool(btn.dataset.tool as InteractionTool),
      );
    });
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-spawn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.setSpawnKind(btn.dataset.spawn as VirtualObjectKind);
        this.controller.setTool('spawn');
      });
    });
    this.dockBody.querySelector('#btn-drop-one')?.addEventListener('click', () => {
      this.controller.spawnVirtualAtDefault();
    });
    this.dockBody.querySelector('#btn-clear-objs')?.addEventListener('click', () => {
      this.controller.clearVirtualObjects();
    });

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-occ]').forEach((btn) => {
      btn.addEventListener('click', () =>
        this.controller.setOcclusionMode(btn.dataset.occ as OcclusionMode),
      );
    });

    this.dockBody.querySelector<HTMLInputElement>('#chk-lighting')?.addEventListener('change', (e) => {
      this.controller.setLightingEstimateEnabled((e.target as HTMLInputElement).checked);
    });
    this.dockBody.querySelector('#btn-reprobe')?.addEventListener('click', () => {
      void this.controller.recomputeLightProbe();
    });

    this.dockBody.querySelector('#btn-reset-sem')?.addEventListener('click', () => {
      this.controller.resetAllSemantics();
    });
    this.dockBody.querySelectorAll<HTMLElement>('[data-sem-row]').forEach((row) => {
      row.addEventListener('click', (e) => {
        if ((e.target as Element | null)?.closest('button')) return;
        this.controller.selectSemantic(parseInt(row.dataset.semRow!, 10));
      });
    });
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-sem-vis]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.toggleSemanticVisible(parseInt(btn.dataset.semVis!, 10));
      });
    });
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-sem-iso]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.toggleSemanticIsolate(parseInt(btn.dataset.semIso!, 10));
      });
    });
    if (snap.selectedSemanticId !== null) {
      const selId = snap.selectedSemanticId;
      this.dockBody.querySelector<HTMLInputElement>('#chk-cut-exempt')?.addEventListener('change', () => {
        this.controller.toggleSemanticCutExempt(selId);
      });
      const inpSemY = this.dockBody.querySelector<HTMLInputElement>('#inp-sem-y');
      const valSemY = this.dockBody.querySelector<HTMLElement>('#val-sem-y');
      inpSemY?.addEventListener('input', (e) => {
        const y = parseFloat((e.target as HTMLInputElement).value);
        if (valSemY) valSemY.textContent = `${y.toFixed(2)}m`;
        this.controller.setSemanticOffsetY(selId, y, true);
      });
      inpSemY?.addEventListener('change', (e) => {
        this.controller.setSemanticOffsetY(selId, parseFloat((e.target as HTMLInputElement).value), false);
      });
    }

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-slice-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.sliceMode as SliceMode;
        this.controller.updateSlice({ mode }, mode === 'plane' ? snap.autoSweepSlice : false);
      });
    });
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-slice-axis]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const a = btn.dataset.sliceAxis;
        const normal: [number, number, number] =
          a === 'y' ? [0, 1, 0] : a === 'z' ? [0, 0, 1] : [1, 0, 0];
        this.controller.updateSlice({ planeNormal: normal });
      });
    });
    this.dockBody.querySelector('#btn-slice-flip')?.addEventListener('click', () => {
      const n = snap.slice.planeNormal;
      this.controller.updateSlice({ planeNormal: [-n[0], -n[1], -n[2]] });
    });
    const inpSlicePos = this.dockBody.querySelector<HTMLInputElement>('#inp-slice-pos');
    const btnSweep = this.dockBody.querySelector<HTMLButtonElement>('#btn-slice-sweep');
    inpSlicePos?.addEventListener('input', (e) => {
      const d = parseFloat((e.target as HTMLInputElement).value);
      const n = snap.slice.planeNormal;
      if (btnSweep) {
        btnSweep.classList.remove('active');
        btnSweep.innerHTML = ICONS.play(11);
      }
      this.controller.updateSlice({ planeOrigin: [n[0] * d, n[1] * d, n[2] * d] }, false, true);
    });
    inpSlicePos?.addEventListener('change', (e) => {
      const d = parseFloat((e.target as HTMLInputElement).value);
      const n = snap.slice.planeNormal;
      this.controller.updateSlice({ planeOrigin: [n[0] * d, n[1] * d, n[2] * d] }, false, false);
    });
    btnSweep?.addEventListener('click', () => {
      const cur = this.lastSnap?.autoSweepSlice ?? snap.autoSweepSlice;
      this.controller.updateSlice({}, !cur);
    });
    const inpBoxR = this.dockBody.querySelector<HTMLInputElement>('#inp-box-r');
    const valBoxR = this.dockBody.querySelector<HTMLElement>('#val-box-r');
    const applyBoxR = (r: number, silent: boolean) => {
      const c = snap.scene.bounds.center;
      if (valBoxR) valBoxR.textContent = `${r.toFixed(2)}m`;
      this.controller.updateSlice(
        {
          boxMin: [c[0] - r, -0.05, c[2] - r * 0.8],
          boxMax: [c[0] + r, Math.max(0.45, c[1] + r), c[2] + r * 0.8],
        },
        undefined,
        silent,
      );
    };
    inpBoxR?.addEventListener('input', (e) => applyBoxR(parseFloat((e.target as HTMLInputElement).value), true));
    inpBoxR?.addEventListener('change', (e) => applyBoxR(parseFloat((e.target as HTMLInputElement).value), false));
  }
}
