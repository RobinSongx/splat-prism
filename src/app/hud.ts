import type { GpuTelemetry } from '../gpu/context';
import type { VirtualObjectKind } from '../physics/shapes';
import type { DebugViewMode, OcclusionMode, SliceMode } from '../scene/types';
import type { AppController, AppSnapshot, InteractionTool } from './controller';
import { type AxisSnapId, projectGizmoAxes } from './gizmo';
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
  { id: 'spawn', icon: () => ICONS.box(14) },
  { id: 'semantic', icon: () => ICONS.pointer(14) },
  { id: 'probe', icon: () => ICONS.sun(14) },
];

const VIRTUAL_OBJECT_IDS: VirtualObjectKind[] = [
  'chrome-sphere',
  'ceramic-torus',
  'copper-cube',
  'prism-bot',
];

type AccordionKey = 'render' | 'lighting' | 'slice';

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
  private searchQuery = '';
  private accordions: Record<AccordionKey, boolean> = {
    render: true,
    lighting: true,
    slice: true,
  };
  private toastTimer = 0;

  private outlinerEl!: HTMLElement;
  private outlinerToggleBtn!: HTMLButtonElement;
  private outlinerOpenBtn!: HTMLButtonElement;
  private brandNameEl!: HTMLElement;
  private sceneNameEl!: HTMLElement;
  private searchInput!: HTMLInputElement;
  private searchClearBtn!: HTMLButtonElement;
  private resetSemBtn!: HTMLButtonElement;
  private outlinerTreeEl!: HTMLElement;
  private outlinerFooterEl!: HTMLElement;

  private toolbarEl!: HTMLElement;
  private uploadBtn!: HTMLButtonElement;
  private dockTitleEl!: HTMLElement;
  private dockBody!: HTMLElement;
  private dockEl!: HTMLElement;
  private dockToggleBtn!: HTMLButtonElement;
  private telemetryEl!: HTMLElement;
  private gizmoEl!: HTMLElement;
  private gizmoSvg!: SVGSVGElement;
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
      <aside class="studio-panel hud-outliner" id="hud-outliner">
        <div class="panel-header outliner-header">
          <div class="brand-lockup">
            <span class="prism-mark">${ICONS.prism(15)}</span>
            <span class="brand-name" id="hud-brand-name">析光</span>
            <span class="scene-sep">/</span>
            <span class="scene-name" id="hud-scene-name">Studio Desk</span>
          </div>
          <button class="icon-btn" id="btn-outliner-toggle">${ICONS.panelLeftClose(14)}</button>
        </div>

        <div class="outliner-search-row">
          <div class="search-field">
            <span class="search-ico">${ICONS.search(12)}</span>
            <input type="text" id="inp-sem-search" autocomplete="off" spellcheck="false" />
            <button class="search-clear hidden" id="btn-sem-search-clear" type="button">${ICONS.x(11)}</button>
          </div>
          <button class="icon-btn" id="btn-reset-sem">${ICONS.rotateCcw(13)}</button>
        </div>

        <div class="outliner-tree" id="hud-outliner-tree"></div>
        <div class="outliner-footer" id="hud-outliner-footer"></div>
      </aside>

      <button class="studio-panel floating-rail-btn left-rail-btn hidden" id="btn-outliner-open">
        ${ICONS.panelLeftOpen(14)}
      </button>

      <div class="studio-status hud-telemetry" id="hud-telemetry"></div>

      <div class="studio-panel hud-toolbar" id="hud-toolbar"></div>

      <aside class="studio-panel hud-dock" id="hud-dock">
        <div class="panel-header dock-header">
          <div class="dock-header-left">
            <button class="icon-btn" id="btn-dock-toggle">${ICONS.panelClose(14)}</button>
            <span class="dock-title" id="hud-dock-title">检查器</span>
          </div>
          <button class="btn-cta btn-with-icon" id="btn-upload">
            ${ICONS.upload(12)}<span id="hud-import-label">导入</span>
          </button>
        </div>
        <div class="dock-body" id="hud-dock-body"></div>
      </aside>

      <div class="axis-gizmo" id="hud-axis-gizmo">
        <svg class="axis-gizmo-svg" id="hud-axis-svg" width="64" height="64" viewBox="0 0 64 64"></svg>
      </div>

      <div class="hud-bottom-hint" id="hud-tool-hint"></div>
      <div class="hud-toast hidden" id="hud-toast"></div>
      <input type="file" id="file-input" multiple accept=".ply,.splat,.spz,.sog,.json" hidden />
    `;

    this.outlinerEl = this.root.querySelector('#hud-outliner')!;
    this.outlinerToggleBtn = this.root.querySelector('#btn-outliner-toggle')!;
    this.outlinerOpenBtn = this.root.querySelector('#btn-outliner-open')!;
    this.brandNameEl = this.root.querySelector('#hud-brand-name')!;
    this.sceneNameEl = this.root.querySelector('#hud-scene-name')!;
    this.searchInput = this.root.querySelector('#inp-sem-search')!;
    this.searchClearBtn = this.root.querySelector('#btn-sem-search-clear')!;
    this.resetSemBtn = this.root.querySelector('#btn-reset-sem')!;
    this.outlinerTreeEl = this.root.querySelector('#hud-outliner-tree')!;
    this.outlinerFooterEl = this.root.querySelector('#hud-outliner-footer')!;

    this.toolbarEl = this.root.querySelector('#hud-toolbar')!;
    this.uploadBtn = this.root.querySelector('#btn-upload')!;
    this.dockTitleEl = this.root.querySelector('#hud-dock-title')!;
    this.dockEl = this.root.querySelector('#hud-dock')!;
    this.dockBody = this.root.querySelector('#hud-dock-body')!;
    this.dockToggleBtn = this.root.querySelector('#btn-dock-toggle')!;
    this.telemetryEl = this.root.querySelector('#hud-telemetry')!;
    this.gizmoEl = this.root.querySelector('#hud-axis-gizmo')!;
    this.gizmoSvg = this.root.querySelector('#hud-axis-svg')!;
    this.toastEl = this.root.querySelector('#hud-toast')!;
    this.toolHintEl = this.root.querySelector('#hud-tool-hint')!;
    this.fileInput = this.root.querySelector('#file-input')!;

    this.uploadBtn.addEventListener('click', () => this.fileInput.click());
    this.fileInput.addEventListener('change', () => {
      if (this.fileInput.files && this.fileInput.files.length > 0) {
        void this.controller.loadFiles(this.fileInput.files);
        this.fileInput.value = '';
      }
    });

    this.outlinerToggleBtn.addEventListener('click', () => this.setLeftCollapsed(true));
    this.outlinerOpenBtn.addEventListener('click', () => this.setLeftCollapsed(false));

    this.dockToggleBtn.addEventListener('click', () => {
      this.dockCollapsed = !this.dockCollapsed;
      this.dockEl.classList.toggle('collapsed', this.dockCollapsed);
      document.body.dataset.rightCollapsed = String(this.dockCollapsed);
      this.syncPanelToggleIcons();
    });

    this.resetSemBtn.addEventListener('click', () => {
      this.controller.resetAllSemantics();
    });

    this.searchInput.addEventListener('input', () => {
      this.searchQuery = this.searchInput.value;
      this.searchClearBtn.classList.toggle('hidden', this.searchQuery.length === 0);
      if (this.lastSnap) {
        this.renderOutlinerTree(this.lastSnap);
      }
    });

    this.searchClearBtn.addEventListener('click', () => {
      this.searchQuery = '';
      this.searchInput.value = '';
      this.searchClearBtn.classList.add('hidden');
      this.searchInput.focus();
      if (this.lastSnap) {
        this.renderOutlinerTree(this.lastSnap);
      }
    });

    this.telemetryEl.addEventListener('click', () => {
      this.telemetryExpanded = !this.telemetryExpanded;
      if (this.lastTelemetry) {
        this.updateTelemetry(this.lastTelemetry);
      }
    });

    this.gizmoSvg.addEventListener('click', (e) => {
      const hit = (e.target as Element | null)?.closest<SVGGElement>('[data-axis]');
      if (!hit) return;
      const axis = hit.dataset.axis as AxisSnapId;
      this.controller.snapCameraAxis(axis);
    });

    document.body.dataset.leftCollapsed = 'false';
    document.body.dataset.rightCollapsed = 'false';
  }

  private setLeftCollapsed(collapsed: boolean): void {
    this.outlinerEl.classList.toggle('collapsed', collapsed);
    this.outlinerOpenBtn.classList.toggle('hidden', !collapsed);
    document.body.dataset.leftCollapsed = String(collapsed);
    this.syncPanelToggleIcons();
  }

  private syncPanelToggleIcons(): void {
    const s = getStrings(this.lastSnap?.locale ?? 'zh');
    this.outlinerToggleBtn.title = s.collapseOutlinerTitle;
    this.outlinerToggleBtn.setAttribute('aria-label', s.collapseOutlinerTitle);
    this.outlinerOpenBtn.title = s.expandOutlinerTitle;
    this.outlinerOpenBtn.setAttribute('aria-label', s.expandOutlinerTitle);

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
    }, 4800);
  }

  updateAxisGizmo(yaw: number, pitch: number): void {
    const nodes = projectGizmoAxes(yaw, pitch, 32, 21);
    const parts: string[] = ['<circle cx="32" cy="32" r="29" class="gizmo-bg" />'];
    for (const n of nodes) {
      const r = n.positive ? 7.2 : 4.2;
      const opacity = n.depth < -0.15 ? 0.42 : 0.96;
      const xStr = n.x.toFixed(1);
      const yStr = n.y.toFixed(1);
      if (n.positive) {
        parts.push(
          `<line x1="32" y1="32" x2="${xStr}" y2="${yStr}" stroke="${n.color}" stroke-width="1.4" stroke-opacity="${(opacity * 0.72).toFixed(2)}" />`,
        );
      } else {
        parts.push(
          `<line x1="32" y1="32" x2="${xStr}" y2="${yStr}" stroke="rgba(255,255,255,0.16)" stroke-width="1" />`,
        );
      }
      if (n.positive) {
        parts.push(
          `<g class="gizmo-node" data-axis="${n.id}" opacity="${opacity.toFixed(2)}">` +
            `<circle cx="${xStr}" cy="${yStr}" r="${r}" fill="${n.color}" />` +
            `<text x="${xStr}" y="${(n.y + 0.5).toFixed(1)}" text-anchor="middle" dominant-baseline="central" class="gizmo-label">${n.label}</text>` +
          `</g>`,
        );
      } else {
        parts.push(
          `<g class="gizmo-node" data-axis="${n.id}" opacity="${opacity.toFixed(2)}">` +
            `<circle cx="${xStr}" cy="${yStr}" r="${r}" fill="#111114" stroke="${n.color}" stroke-width="1.3" />` +
          `</g>`,
        );
      }
    }
    this.gizmoSvg.innerHTML = parts.join('');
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
          <span>Frame</span><b>${t.frameMs.toFixed(1)} ms</b>
          <span>Visible</span><b>${visStr} / ${totStr}</b>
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
        <span>${totStr}</span>
        <span class="tele-caret">${this.telemetryExpanded ? ICONS.chevronDown(11) : ICONS.chevronRight(11)}</span>
      </div>
      ${detail}
    `;
  }

  private renderOutlinerTree(snap: AppSnapshot): void {
    const s = getStrings(snap.locale);
    const query = this.searchQuery.trim().toLowerCase();
    const prevScroll = this.outlinerTreeEl.scrollTop;

    const filteredSemantics = snap.scene.semantics.filter((item) => {
      if (!query) return true;
      const localized = localizeSemanticName(snap.scene.name, item.id, item.name, snap.locale);
      return (
        localized.toLowerCase().includes(query) ||
        item.name.toLowerCase().includes(query) ||
        `#${item.id}`.includes(query)
      );
    });

    this.outlinerTreeEl.innerHTML = `
      <div class="tree-group">
        <div class="micro-label">${s.outlinerPresets}</div>
        <div class="tree-list">
          ${DEMO_PRESETS.map((p, idx) => {
            const copy = s.presets[p.id];
            const active = snap.activePreset === p.id;
            return `
              <button class="tree-row preset-row ${active ? 'active' : ''}" data-preset="${p.id}" title="${escapeHtml(copy.description)}">
                <span class="tree-ico">${ICONS.layers(12)}</span>
                <span class="tree-label">${escapeHtml(copy.label)}</span>
                <span class="kbd-badge">${idx + 1}</span>
              </button>
            `;
          }).join('')}
        </div>
      </div>

      <div class="tree-divider"></div>

      <div class="tree-group">
        <div class="micro-label-row">
          <span class="micro-label">${s.outlinerObjects}</span>
          <span class="micro-count">${filteredSemantics.length}</span>
        </div>
        <div class="tree-list">
          ${
            filteredSemantics.length === 0
              ? `<div class="tree-empty">${s.searchEmpty}</div>`
              : filteredSemantics
                  .map((item) => {
                    const st = snap.semanticStates[item.id];
                    if (!st) return '';
                    const isSel = snap.selectedSemanticId === item.id;
                    const localized = localizeSemanticName(
                      snap.scene.name,
                      item.id,
                      item.name,
                      snap.locale,
                    );
                    const safeName = escapeHtml(localized);
                    const visTitle = st.visible ? s.hideSemanticTitle : s.showSemanticTitle;
                    const isoTitle = st.isolated ? s.unisolateTitle : s.isolateTitle;
                    const pinned = !st.visible || st.isolated;
                    return `
                      <div class="tree-row sem-item ${isSel ? 'selected' : ''} ${!st.visible ? 'hidden-cls' : ''} ${pinned ? 'has-state' : ''}" data-sem-row="${item.id}">
                        <span class="sem-dot" style="background:${rgbToCss(item.color)}"></span>
                        <span class="sem-name" title="${safeName}">${safeName}</span>
                        <span class="sem-cnt">${formatSplatCount(item.splatCount)}</span>
                        <div class="row-actions">
                          <button class="sem-btn ${!st.visible ? 'off' : ''}" data-sem-vis="${item.id}" title="${visTitle}" aria-label="${visTitle}">${st.visible ? ICONS.eye(12) : ICONS.eyeOff(12)}</button>
                          <button class="sem-btn ${st.isolated ? 'on' : ''}" data-sem-iso="${item.id}" title="${isoTitle}" aria-label="${isoTitle}">${ICONS.focus(12)}</button>
                        </div>
                      </div>
                    `;
                  })
                  .join('')
          }
        </div>
      </div>
    `;

    this.outlinerTreeEl.scrollTop = prevScroll;

    this.outlinerTreeEl.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.runPreset(btn.dataset.preset as (typeof DEMO_PRESETS)[number]['id']);
      });
    });

    this.outlinerTreeEl.querySelectorAll<HTMLElement>('[data-sem-row]').forEach((row) => {
      row.addEventListener('click', (e) => {
        if ((e.target as Element | null)?.closest('button')) return;
        this.controller.selectSemantic(parseInt(row.dataset.semRow!, 10));
      });
    });

    this.outlinerTreeEl.querySelectorAll<HTMLButtonElement>('[data-sem-vis]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.toggleSemanticVisible(parseInt(btn.dataset.semVis!, 10));
      });
    });

    this.outlinerTreeEl.querySelectorAll<HTMLButtonElement>('[data-sem-iso]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.toggleSemanticIsolate(parseInt(btn.dataset.semIso!, 10));
      });
    });
  }

  private renderOutlinerFooter(snap: AppSnapshot): void {
    const s = getStrings(snap.locale);
    const selId = snap.selectedSemanticId;
    const selState = selId !== null ? snap.semanticStates[selId] : null;
    const selDef = selId !== null ? snap.scene.semantics.find((item) => item.id === selId) : null;
    const isExternal = snap.scene.name !== 'Studio Desk';

    const editMarkup =
      selState && selDef
        ? `
          <div class="sem-edit-box">
            <div class="sem-edit-head">
              <span class="sem-dot" style="background:${rgbToCss(selDef.color)}"></span>
              <span class="sem-edit-name">${escapeHtml(localizeSemanticName(snap.scene.name, selDef.id, selDef.name, snap.locale))}</span>
            </div>
            <div class="prop-block">
              <div class="micro-label">${s.sliceExempt}</div>
              <div class="seg-track two-col">
                <button class="seg-btn ${selState.cutExempt ? 'active' : ''}" data-cut-exempt="1">${s.toggleOn}</button>
                <button class="seg-btn ${!selState.cutExempt ? 'active' : ''}" data-cut-exempt="0">${s.toggleOff}</button>
              </div>
            </div>
            <div class="prop-block">
              <div class="slider-row">
                <span class="slider-label">${s.yOffset}</span>
                <input id="inp-sem-y" type="range" min="-0.15" max="0.45" step="0.01" value="${selState.offset[1].toFixed(2)}" />
                <span class="num-pill" id="val-sem-y">${selState.offset[1].toFixed(2)}m</span>
              </div>
            </div>
          </div>
        `
        : '';

    const extMarkup = isExternal
      ? `
          <div class="ext-actions-row">
            <button class="btn-subtle btn-with-icon" id="btn-flip-y" title="${s.flipYTitle}">${ICONS.flipVertical(12)}<span>${s.flipYBtn}</span></button>
            <button class="btn-subtle btn-with-icon" id="btn-back-desk" title="${s.defaultSceneTitle}">${ICONS.home(12)}<span>${s.defaultSceneBtn}</span></button>
          </div>
        `
      : '';

    this.outlinerFooterEl.innerHTML = `${editMarkup}${extMarkup}`;
    this.outlinerFooterEl.classList.toggle('hidden', !editMarkup && !extMarkup);

    if (selId !== null && selState) {
      this.outlinerFooterEl
        .querySelectorAll<HTMLButtonElement>('[data-cut-exempt]')
        .forEach((btn) => {
          btn.addEventListener('click', () => {
            const want = btn.dataset.cutExempt === '1';
            if (selState.cutExempt !== want) {
              this.controller.toggleSemanticCutExempt(selId);
            }
          });
        });
      const inpSemY = this.outlinerFooterEl.querySelector<HTMLInputElement>('#inp-sem-y');
      const valSemY = this.outlinerFooterEl.querySelector<HTMLElement>('#val-sem-y');
      inpSemY?.addEventListener('input', (e) => {
        const y = parseFloat((e.target as HTMLInputElement).value);
        if (valSemY) valSemY.textContent = `${y.toFixed(2)}m`;
        this.controller.setSemanticOffsetY(selId, y, true);
      });
      inpSemY?.addEventListener('change', (e) => {
        this.controller.setSemanticOffsetY(
          selId,
          parseFloat((e.target as HTMLInputElement).value),
          false,
        );
      });
    }

    this.outlinerFooterEl.querySelector('#btn-flip-y')?.addEventListener('click', () => {
      void this.controller.flipSceneVertical();
    });
    this.outlinerFooterEl.querySelector('#btn-back-desk')?.addEventListener('click', () => {
      void this.controller.reloadStudioDesk();
    });
  }

  private renderToolbar(snap: AppSnapshot): void {
    const s = getStrings(snap.locale);
    this.toolbarEl.innerHTML = `
      <button class="tb-add-btn" id="btn-drop-one" title="${s.spawnTitle}" aria-label="${s.spawnTitle}">
        ${ICONS.plus(14)}
      </button>
      <span class="tb-sep"></span>
      <div class="tb-group">
        ${TOOL_SPECS.map((t) => {
          const copy = s.tools[t.id];
          return `
            <button class="tb-btn ${snap.tool === t.id ? 'active' : ''}" data-tool="${t.id}" title="${escapeHtml(copy.label)} · ${escapeHtml(copy.hint)}" aria-label="${escapeHtml(copy.label)}">
              ${t.icon()}
            </button>
          `;
        }).join('')}
      </div>
      <span class="tb-sep"></span>
      <div class="tb-group">
        <button class="tb-btn" id="btn-reset-cam" title="${s.resetCamTitle}" aria-label="${s.resetCamTitle}">
          ${ICONS.rotateCcw(14)}
        </button>
        <button class="tb-btn tb-trash ${snap.virtualCount === 0 ? 'is-empty' : ''}" id="btn-clear-objs" title="${s.clearObjectsTitle}" aria-label="${s.clearObjectsTitle}">
          ${ICONS.trash(13)}<span class="tb-count">${snap.virtualCount}</span>
        </button>
      </div>
      <span class="tb-sep"></span>
      <button class="tb-lang" id="btn-lang" title="${s.langSwitchTitle}" aria-label="${s.langSwitchTitle}">
        ${s.langSwitchLabel}
      </button>
    `;

    this.toolbarEl.querySelector('#btn-drop-one')?.addEventListener('click', () => {
      this.controller.spawnVirtualAtDefault();
    });
    this.toolbarEl.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach((btn) => {
      btn.addEventListener('click', () =>
        this.controller.setTool(btn.dataset.tool as InteractionTool),
      );
    });
    this.toolbarEl.querySelector('#btn-reset-cam')?.addEventListener('click', () => {
      this.controller.resetCamera();
    });
    this.toolbarEl.querySelector('#btn-clear-objs')?.addEventListener('click', () => {
      this.controller.clearVirtualObjects();
    });
    this.toolbarEl.querySelector('#btn-lang')?.addEventListener('click', () => {
      this.controller.toggleLocale();
    });
  }

  render(snap: AppSnapshot): void {
    this.lastSnap = snap;
    const s = getStrings(snap.locale);

    document.documentElement.lang = snap.locale === 'zh' ? 'zh-CN' : 'en';
    document.title = s.pageTitle;
    document.body.setAttribute('data-preset', snap.activePreset ?? 'occlusion-bounce');

    const dropTitleEl = document.getElementById('drop-title');
    const dropSubEl = document.getElementById('drop-sub');
    if (dropTitleEl) dropTitleEl.textContent = s.dropTitle;
    if (dropSubEl) dropSubEl.textContent = s.dropSub;

    this.brandNameEl.textContent = s.brandName;
    this.sceneNameEl.textContent = snap.scene.name;
    this.searchInput.placeholder = s.searchPlaceholder;
    this.resetSemBtn.title = s.resetSemanticsTitle;
    this.resetSemBtn.setAttribute('aria-label', s.resetSemanticsTitle);

    const importLabelEl = this.root.querySelector('#hud-import-label');
    if (importLabelEl) importLabelEl.textContent = s.importBtn;
    this.uploadBtn.title = s.importTitle;
    this.dockTitleEl.textContent = s.dockTitle;
    this.gizmoEl.title = s.gizmoTitle;
    this.syncPanelToggleIcons();

    if (this.lastTelemetry) {
      this.updateTelemetry(this.lastTelemetry);
    }

    this.renderOutlinerTree(snap);
    this.renderOutlinerFooter(snap);
    this.renderToolbar(snap);

    const activeToolCopy = s.tools[snap.tool];
    this.toolHintEl.textContent = `${activeToolCopy.hint} · ${s.hintSuffix}`;

    const keyDir = snap.estimatedLighting.keyLightDir;
    const sliceOffsetVal =
      snap.slice.planeOrigin[0] * snap.slice.planeNormal[0] +
      snap.slice.planeOrigin[1] * snap.slice.planeNormal[1] +
      snap.slice.planeOrigin[2] * snap.slice.planeNormal[2];
    const boxRVal = (snap.slice.boxMax[0] - snap.slice.boxMin[0]) * 0.5;

    const prevScrollTop = this.dockBody.scrollTop;
    this.dockBody.innerHTML = `
      <section class="acc-sec ${this.accordions.render ? 'open' : ''}" data-acc="render">
        <button class="acc-head" data-acc-toggle="render" type="button">
          <span>${s.accRender}</span>
          <span class="acc-chevron">${ICONS.chevronDown(12)}</span>
        </button>
        <div class="acc-body">
          <div class="prop-block">
            <div class="micro-label">${s.secViews}</div>
            <div class="chip-grid">
              ${DEBUG_VIEW_IDS.map(
                (id) =>
                  `<button class="chip ${snap.debugView === id ? 'active' : ''}" data-view="${id}">${s.views[id]}</button>`,
              ).join('')}
            </div>
            ${
              snap.debugView === 'depth'
                ? `<div class="slider-row" style="margin-top:6px;"><span class="slider-label">${s.depthMax}</span><input id="inp-depth-max" type="range" min="0.8" max="8" step="0.1" value="${snap.depthVisMax.toFixed(1)}" /><span class="num-pill" id="val-depth-max">${snap.depthVisMax.toFixed(1)}m</span></div>`
                : ''
            }
          </div>

          <div class="prop-divider"></div>

          <div class="prop-block">
            <div class="micro-label">${s.occlusionLabel}</div>
            <div class="seg-track three-col">
              ${OCCLUSION_MODE_IDS.map(
                (id) =>
                  `<button class="seg-btn ${snap.occlusionMode === id ? 'active' : ''}" data-occ="${id}">${s.occlusionModes[id]}</button>`,
              ).join('')}
            </div>
          </div>

          <div class="prop-divider"></div>

          <div class="prop-block">
            <div class="micro-label">${s.secVirtualMesh}</div>
            <div class="chip-grid">
              ${VIRTUAL_OBJECT_IDS.map(
                (k) =>
                  `<button class="chip ${snap.spawnKind === k ? 'active' : ''}" data-spawn="${k}">${s.virtualObjects[k]}</button>`,
              ).join('')}
            </div>
          </div>
        </div>
      </section>

      <section class="acc-sec ${this.accordions.lighting ? 'open' : ''}" data-acc="lighting">
        <button class="acc-head" data-acc-toggle="lighting" type="button">
          <span>${s.accLighting}</span>
          <span class="acc-chevron">${ICONS.chevronDown(12)}</span>
        </button>
        <div class="acc-body">
          <div class="prop-block">
            <div class="micro-label">${s.secLighting}</div>
            <div class="seg-track two-col">
              <button class="seg-btn ${snap.lightingEstimateEnabled ? 'active' : ''}" data-lighting="1">${s.toggleOn}</button>
              <button class="seg-btn ${!snap.lightingEstimateEnabled ? 'active' : ''}" data-lighting="0">${s.toggleOff}</button>
            </div>
          </div>

          <div class="prop-divider"></div>

          <div class="prop-block">
            <div class="micro-label-row">
              <span class="micro-label">${s.keyLightLabel}</span>
              <span class="micro-mono">${s.shadowLabel} ${(snap.estimatedLighting.shadowStrength * 100).toFixed(0)}%</span>
            </div>
            <div class="light-readout">
              <span class="swatch" style="background:${rgbToCss(snap.estimatedLighting.keyLightColor)}"></span>
              <span class="light-vec">(${keyDir[0].toFixed(2)}, ${keyDir[1].toFixed(2)}, ${keyDir[2].toFixed(2)})</span>
              <button class="icon-btn inline-icon-btn" id="btn-reprobe" title="${s.resampleProbeTitle}" aria-label="${s.resampleProbeTitle}">${ICONS.refresh(12)}</button>
            </div>
          </div>
        </div>
      </section>

      <section class="acc-sec ${this.accordions.slice ? 'open' : ''}" data-acc="slice">
        <button class="acc-head" data-acc-toggle="slice" type="button">
          <span>${s.accSlice}</span>
          <span class="acc-chevron">${ICONS.chevronDown(12)}</span>
        </button>
        <div class="acc-body">
          <div class="prop-block">
            <div class="micro-label">${s.secSlice}</div>
            <div class="seg-track three-col">
              ${(['none', 'plane', 'box'] as SliceMode[])
                .map(
                  (m) =>
                    `<button class="seg-btn ${snap.slice.mode === m ? 'active' : ''}" data-slice-mode="${m}">${s.sliceModes[m]}</button>`,
                )
                .join('')}
            </div>
          </div>

          ${
            snap.slice.mode === 'plane'
              ? `
              <div class="prop-divider"></div>
              <div class="prop-block">
                <div class="seg-track four-col">
                  <button class="seg-btn ${Math.abs(snap.slice.planeNormal[0]) > 0.5 ? 'active' : ''}" data-slice-axis="x">X</button>
                  <button class="seg-btn ${Math.abs(snap.slice.planeNormal[1]) > 0.5 ? 'active' : ''}" data-slice-axis="y">Y</button>
                  <button class="seg-btn ${Math.abs(snap.slice.planeNormal[2]) > 0.5 ? 'active' : ''}" data-slice-axis="z">Z</button>
                  <button class="seg-btn" id="btn-slice-flip" title="${s.flipNormalTitle}" aria-label="${s.flipNormalTitle}">${ICONS.flipHorizontal(12)}</button>
                </div>
                <div class="slider-row" style="margin-top:8px;">
                  <span class="slider-label">${s.slicePosition}</span>
                  <input id="inp-slice-pos" type="range" min="-1.0" max="1.0" step="0.01" value="${sliceOffsetVal.toFixed(2)}" />
                  <span class="num-pill" id="val-slice-pos">${sliceOffsetVal.toFixed(2)}</span>
                  <button class="icon-btn sweep-btn ${snap.autoSweepSlice ? 'active' : ''}" id="btn-slice-sweep" title="${snap.autoSweepSlice ? s.pauseSweepTitle : s.startSweepTitle}" aria-label="${snap.autoSweepSlice ? s.pauseSweepTitle : s.startSweepTitle}">${snap.autoSweepSlice ? ICONS.pause(11) : ICONS.play(11)}</button>
                </div>
              </div>
            `
              : ''
          }
          ${
            snap.slice.mode === 'box'
              ? `
              <div class="prop-divider"></div>
              <div class="prop-block">
                <div class="slider-row">
                  <span class="slider-label">${s.boxRadius}</span>
                  <input id="inp-box-r" type="range" min="0.2" max="1.3" step="0.02" value="${boxRVal.toFixed(2)}" />
                  <span class="num-pill" id="val-box-r">${boxRVal.toFixed(2)}m</span>
                </div>
              </div>
            `
              : ''
          }
        </div>
      </section>
    `;

    this.dockBody.scrollTop = prevScrollTop;
    this.bindDockHandlers(snap);
  }

  private bindDockHandlers(snap: AppSnapshot): void {
    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-acc-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.accToggle as AccordionKey;
        this.accordions[key] = !this.accordions[key];
        const sec = this.dockBody.querySelector<HTMLElement>(`[data-acc="${key}"]`);
        sec?.classList.toggle('open', this.accordions[key]);
      });
    });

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

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-spawn]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.setSpawnKind(btn.dataset.spawn as VirtualObjectKind);
        this.controller.setTool('spawn');
      });
    });

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-occ]').forEach((btn) => {
      btn.addEventListener('click', () =>
        this.controller.setOcclusionMode(btn.dataset.occ as OcclusionMode),
      );
    });

    this.dockBody.querySelectorAll<HTMLButtonElement>('[data-lighting]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.setLightingEstimateEnabled(btn.dataset.lighting === '1');
      });
    });

    this.dockBody.querySelector('#btn-reprobe')?.addEventListener('click', () => {
      void this.controller.recomputeLightProbe();
    });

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
    const valSlicePos = this.dockBody.querySelector<HTMLElement>('#val-slice-pos');
    const btnSweep = this.dockBody.querySelector<HTMLButtonElement>('#btn-slice-sweep');
    inpSlicePos?.addEventListener('input', (e) => {
      const d = parseFloat((e.target as HTMLInputElement).value);
      const n = snap.slice.planeNormal;
      if (valSlicePos) valSlicePos.textContent = d.toFixed(2);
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
    inpBoxR?.addEventListener('input', (e) =>
      applyBoxR(parseFloat((e.target as HTMLInputElement).value), true),
    );
    inpBoxR?.addEventListener('change', (e) =>
      applyBoxR(parseFloat((e.target as HTMLInputElement).value), false),
    );
  }
}
