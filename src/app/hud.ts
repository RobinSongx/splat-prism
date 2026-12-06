import type { GpuTelemetry } from '../gpu/context';
import { VIRTUAL_OBJECT_LABELS, type VirtualObjectKind } from '../physics/shapes';
import type { DebugViewMode, OcclusionMode, SliceMode } from '../scene/types';
import type { AppController, AppSnapshot, InteractionTool } from './controller';
import { DEMO_PRESETS } from './presets';

const DEBUG_VIEWS: Array<{ id: DebugViewMode; label: string }> = [
  { id: 'mr-final', label: 'MR 融合' },
  { id: 'depth', label: '3DGS 深度' },
  { id: 'occlusion-xray', label: '遮挡 X-Ray' },
  { id: 'env-mesh', label: '碰撞网格' },
  { id: 'semantic-mask', label: '语义掩码' },
  { id: 'lighting-probe', label: '光照探针' },
  { id: 'overdraw', label: '过绘热力图' },
];

const OCCLUSION_MODES: Array<{ id: OcclusionMode; label: string }> = [
  { id: 'splat-depth', label: '3DGS 深度' },
  { id: 'proxy-mesh', label: '环境网格' },
  { id: 'none', label: '关闭遮挡' },
];

const TOOLS: Array<{ id: InteractionTool; label: string; hint: string }> = [
  { id: 'spawn', label: '投放物体', hint: '左键点击场景表面投放虚拟 PBR 物体' },
  { id: 'semantic', label: '语义拾取', hint: '左键点击现实物体进行语义选中与编辑' },
  { id: 'probe', label: '移动探针', hint: '左键点击场景迁移光照探针并重算 SH' },
];

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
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

  private presetBar!: HTMLElement;
  private sceneBadge!: HTMLElement;
  private dockBody!: HTMLElement;
  private dockEl!: HTMLElement;
  private dockToggleBtn!: HTMLButtonElement;
  private telemetryEl!: HTMLElement;
  private toastEl!: HTMLElement;
  private toolHintEl!: HTMLElement;
  private fileInput!: HTMLInputElement;

  private lastSnap: AppSnapshot | null = null;

  constructor(root: HTMLElement, controller: AppController) {
    this.root = root;
    this.controller = controller;
    this.buildShell();
  }

  private buildShell(): void {
    this.root.innerHTML = `
      <div class="hud-top-left glass">
        <div class="brand-row">
          <span class="prism-mark">◆</span>
          <div class="brand-text">
            <div class="brand-title">析光 · SplatPrism <span class="pill-gpu">WebGPU</span></div>
            <div class="brand-sub" id="hud-scene-badge">Studio Desk · 110K Gaussians</div>
          </div>
        </div>
        <div class="top-actions">
          <button class="btn-mini" id="btn-upload" title="导入 .ply / .splat 与可选 .meta.json">导入 .ply</button>
          <button class="btn-mini" id="btn-reset-cam" title="重置相机 (R)">重置视角</button>
          <input type="file" id="file-input" multiple accept=".ply,.splat,.json" hidden />
        </div>
      </div>

      <div class="hud-presets glass" id="hud-presets"></div>

      <aside class="hud-dock glass" id="hud-dock">
        <div class="dock-header">
          <span class="dock-title">MR 算法可视化与调试台</span>
          <button class="btn-icon" id="btn-dock-toggle" title="折叠/展开面板">收起</button>
        </div>
        <div class="dock-body" id="hud-dock-body"></div>
      </aside>

      <div class="hud-telemetry glass" id="hud-telemetry"></div>
      <div class="hud-bottom-hint" id="hud-tool-hint"></div>
      <div class="hud-toast hidden" id="hud-toast"></div>
    `;

    this.presetBar = this.root.querySelector('#hud-presets')!;
    this.sceneBadge = this.root.querySelector('#hud-scene-badge')!;
    this.dockEl = this.root.querySelector('#hud-dock')!;
    this.dockBody = this.root.querySelector('#hud-dock-body')!;
    this.dockToggleBtn = this.root.querySelector('#btn-dock-toggle')!;
    this.telemetryEl = this.root.querySelector('#hud-telemetry')!;
    this.toastEl = this.root.querySelector('#hud-toast')!;
    this.toolHintEl = this.root.querySelector('#hud-tool-hint')!;
    this.fileInput = this.root.querySelector('#file-input')!;

    this.root.querySelector('#btn-upload')!.addEventListener('click', () => this.fileInput.click());
    this.root.querySelector('#btn-reset-cam')!.addEventListener('click', () => this.controller.resetCamera());
    this.fileInput.addEventListener('change', () => {
      if (this.fileInput.files && this.fileInput.files.length > 0) {
        void this.controller.loadFiles(this.fileInput.files);
        this.fileInput.value = '';
      }
    });

    this.dockToggleBtn.addEventListener('click', () => {
      this.dockCollapsed = !this.dockCollapsed;
      this.dockEl.classList.toggle('collapsed', this.dockCollapsed);
      this.dockToggleBtn.textContent = this.dockCollapsed ? '展开' : '收起';
    });

    this.telemetryEl.addEventListener('click', () => {
      this.telemetryExpanded = !this.telemetryExpanded;
    });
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
    const adapter = this.lastSnap?.adapterName ?? 'WebGPU';
    const visK = (t.visibleSplats / 1000).toFixed(1);
    const totK = (t.totalSplats / 1000).toFixed(1);

    const detail = this.telemetryExpanded
      ? `
        <div class="tele-grid">
          <span>Preprocess</span><b>${t.gpuTimingsSupported ? `${t.preprocessMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Radix Sort</span><b>${t.gpuTimingsSupported ? `${t.sortMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Virtual & Shadow</span><b>${t.gpuTimingsSupported ? `${t.virtualShadowMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Splat Raster</span><b>${t.gpuTimingsSupported ? `${t.splatRasterMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>Composite</span><b>${t.gpuTimingsSupported ? `${t.compositeMs.toFixed(2)} ms` : 'N/A'}</b>
          <span>GPU 适配器</span><b class="tele-adapter">${escapeHtml(adapter)}</b>
        </div>
        ${!t.gpuTimingsSupported ? '<div class="tele-note">当前浏览器未开放 timestamp-query，已自动显示帧率与总耗时</div>' : ''}
      `
      : '';

    this.telemetryEl.innerHTML = `
      <div class="tele-summary" title="点击展开/收起 GPU 分阶段耗时">
        <span class="tele-fps">${Math.round(t.fps)} FPS</span>
        <span class="tele-sep">·</span>
        <span>${t.frameMs.toFixed(1)} ms</span>
        <span class="tele-sep">·</span>
        <span>${visK}K / ${totK}K 高斯</span>
        <span class="tele-caret">${this.telemetryExpanded ? '▾' : '▸'}</span>
      </div>
      ${detail}
    `;
  }

  render(snap: AppSnapshot): void {
    this.lastSnap = snap;
    this.sceneBadge.textContent = `${snap.scene.name} · ${(snap.scene.splats.count / 1000).toFixed(1)}K 高斯 · SH${snap.scene.splats.shDegree}`;

    // Top 3 Demo Preset pills
    this.presetBar.innerHTML = DEMO_PRESETS.map(
      (p) => `
        <button class="preset-pill ${snap.activePreset === p.id ? 'active' : ''}" data-preset="${p.id}" title="${p.description}">
          <span class="preset-num">${p.badge}</span>${p.label}
        </button>
      `,
    ).join('');
    this.presetBar.querySelectorAll<HTMLButtonElement>('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.controller.runPreset(btn.dataset.preset as (typeof DEMO_PRESETS)[number]['id']);
      });
    });

    const activeToolMeta = TOOLS.find((t) => t.id === snap.tool)!;
    this.toolHintEl.textContent = `${activeToolMeta.hint}  ·  拖拽旋转 / Shift+拖拽平移 / 滚轮缩放 / 1-3 切换演示剧本`;

    const selId = snap.selectedSemanticId;
    const selState = selId !== null ? snap.semanticStates[selId] : null;
    const selDef = selId !== null ? snap.scene.semantics.find((s) => s.id === selId) : null;
    const keyDir = snap.estimatedLighting.keyLightDir;

    const prevScrollTop = this.dockBody.scrollTop;
    this.dockBody.innerHTML = `
      <section class="dock-sec">
        <div class="sec-title">1. 算法可视化通道（7 视图）</div>
        <div class="chip-grid">
          ${DEBUG_VIEWS.map(
            (v) => `<button class="chip ${snap.debugView === v.id ? 'active' : ''}" data-view="${v.id}">${v.label}</button>`,
          ).join('')}
        </div>
        ${
          snap.debugView === 'depth'
            ? `<label class="slider-row"><span>深度可视化上限</span><input id="inp-depth-max" type="range" min="0.8" max="8" step="0.1" value="${snap.depthVisMax.toFixed(1)}" /><span id="val-depth-max">${snap.depthVisMax.toFixed(1)}m</span></label>`
            : ''
        }
      </section>

      <section class="dock-sec">
        <div class="sec-title">2. 虚实交互与遮挡对比（JD #1 & #4）</div>
        <div class="seg-row">
          ${TOOLS.map(
            (t) => `<button class="seg-btn ${snap.tool === t.id ? 'active' : ''}" data-tool="${t.id}">${t.label}</button>`,
          ).join('')}
        </div>
        <div class="chip-grid four-col" style="margin-top:6px;">
          ${(Object.keys(VIRTUAL_OBJECT_LABELS) as VirtualObjectKind[])
            .map(
              (k) =>
                `<button class="chip ${snap.spawnKind === k ? 'active' : ''}" data-spawn="${k}">${VIRTUAL_OBJECT_LABELS[k]}</button>`,
            )
            .join('')}
        </div>
        <div class="action-row">
          <button class="btn-soft" id="btn-drop-one">随机投放 (Space)</button>
          <button class="btn-soft" id="btn-clear-objs">清空虚拟体 (${snap.virtualCount})</button>
        </div>
        <div class="sub-label">遮挡模式 A/B/C 对照</div>
        <div class="seg-row">
          ${OCCLUSION_MODES.map(
            (m) => `<button class="seg-btn ${snap.occlusionMode === m.id ? 'active' : ''}" data-occ="${m.id}">${m.label}</button>`,
          ).join('')}
        </div>
      </section>

      <section class="dock-sec">
        <div class="sec-title">3. 在线 SH 光照与主光源估计（JD #3）</div>
        <div class="light-row">
          <label class="toggle-label">
            <input type="checkbox" id="chk-lighting" ${snap.lightingEstimateEnabled ? 'checked' : ''} />
            <span>启用实时光照与双向阴影</span>
          </label>
          <button class="btn-mini" id="btn-reprobe">重采样探针</button>
        </div>
        <div class="light-readout">
          <span class="swatch" style="background:${rgbToCss(snap.estimatedLighting.keyLightColor)}"></span>
          <span>主光方向 (${keyDir[0].toFixed(2)}, ${keyDir[1].toFixed(2)}, ${keyDir[2].toFixed(2)})</span>
          <span class="muted">阴影 ${(snap.estimatedLighting.shadowStrength * 100).toFixed(0)}%</span>
        </div>
      </section>

      <section class="dock-sec">
        <div class="sec-header-row">
          <span class="sec-title">4. 语义模型编辑（1:1 碰撞联动 · JD #5）</span>
          <button class="btn-link" id="btn-reset-sem">全部还原</button>
        </div>
        <div class="sem-list">
          ${snap.scene.semantics
            .map((s) => {
              const st = snap.semanticStates[s.id];
              if (!st) return '';
              const isSel = snap.selectedSemanticId === s.id;
              const safeName = escapeHtml(s.name);
              return `
                <div class="sem-item ${isSel ? 'selected' : ''} ${!st.visible ? 'hidden-cls' : ''}" data-sem-row="${s.id}">
                  <span class="sem-dot" style="background:${rgbToCss(s.color)}"></span>
                  <span class="sem-name" title="${safeName}">${safeName}</span>
                  <span class="sem-cnt">${(s.splatCount / 1000).toFixed(1)}K</span>
                  <button class="sem-btn ${!st.visible ? 'off' : ''}" data-sem-vis="${s.id}" title="显示/隐藏（联动碰撞体）">${st.visible ? '显' : '隐'}</button>
                  <button class="sem-btn ${st.isolated ? 'on' : ''}" data-sem-iso="${s.id}" title="孤立查看">孤</button>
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
                <span>编辑：${escapeHtml(selDef.name)}</span>
                <label class="toggle-mini">
                  <input type="checkbox" id="chk-cut-exempt" ${selState.cutExempt ? 'checked' : ''} />
                  <span>剖切豁免</span>
                </label>
              </div>
              <label class="slider-row">
                <span>Y 轴抬升</span>
                <input id="inp-sem-y" type="range" min="-0.15" max="0.45" step="0.01" value="${selState.offset[1].toFixed(2)}" />
                <span id="val-sem-y">${selState.offset[1].toFixed(2)}m</span>
              </label>
            </div>
          `
            : ''
        }
      </section>

      <section class="dock-sec">
        <div class="sec-title">5. 空间剖切渲染（仅切现实 3DGS · JD #5）</div>
        <div class="seg-row">
          ${(['none', 'plane', 'box'] as SliceMode[])
            .map((m) => {
              const label = m === 'none' ? '关闭' : m === 'plane' ? '平面剖切' : '盒体剖切';
              return `<button class="seg-btn ${snap.slice.mode === m ? 'active' : ''}" data-slice-mode="${m}">${label}</button>`;
            })
            .join('')}
        </div>
        ${
          snap.slice.mode === 'plane'
            ? `
            <div class="slice-controls">
              <div class="action-row">
                <button class="btn-soft" data-slice-axis="x">X 轴</button>
                <button class="btn-soft" data-slice-axis="y">Y 轴</button>
                <button class="btn-soft" data-slice-axis="z">Z 轴</button>
                <button class="btn-soft" id="btn-slice-flip">翻转</button>
              </div>
              <label class="slider-row">
                <span>剖切位置</span>
                <input id="inp-slice-pos" type="range" min="-1.0" max="1.0" step="0.01" value="${(
                  snap.slice.planeOrigin[0] * snap.slice.planeNormal[0] +
                  snap.slice.planeOrigin[1] * snap.slice.planeNormal[1] +
                  snap.slice.planeOrigin[2] * snap.slice.planeNormal[2]
                ).toFixed(2)}" />
                <label class="toggle-mini">
                  <input type="checkbox" id="chk-slice-sweep" ${snap.autoSweepSlice ? 'checked' : ''} />
                  <span>扫掠</span>
                </label>
              </label>
            </div>
          `
            : ''
        }
        ${
          snap.slice.mode === 'box'
            ? `
            <label class="slider-row" style="margin-top:6px;">
              <span>剖切盒半径</span>
              <input id="inp-box-r" type="range" min="0.2" max="1.3" step="0.02" value="${((snap.slice.boxMax[0] - snap.slice.boxMin[0]) * 0.5).toFixed(2)}" />
              <span id="val-box-r">${((snap.slice.boxMax[0] - snap.slice.boxMin[0]) * 0.5).toFixed(2)}m</span>
            </label>
          `
            : ''
        }
      </section>

      ${
        snap.scene.name !== 'Studio Desk'
          ? `<button class="btn-soft full-w" id="btn-back-desk">返回内置 Studio Desk 场景</button>`
          : ''
      }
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
        if ((e.target as HTMLElement).tagName === 'BUTTON') return;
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
    const chkSweep = this.dockBody.querySelector<HTMLInputElement>('#chk-slice-sweep');
    inpSlicePos?.addEventListener('input', (e) => {
      const d = parseFloat((e.target as HTMLInputElement).value);
      const n = snap.slice.planeNormal;
      if (chkSweep) chkSweep.checked = false;
      this.controller.updateSlice({ planeOrigin: [n[0] * d, n[1] * d, n[2] * d] }, false, true);
    });
    inpSlicePos?.addEventListener('change', (e) => {
      const d = parseFloat((e.target as HTMLInputElement).value);
      const n = snap.slice.planeNormal;
      this.controller.updateSlice({ planeOrigin: [n[0] * d, n[1] * d, n[2] * d] }, false, false);
    });
    chkSweep?.addEventListener('change', (e) => {
      this.controller.updateSlice({}, (e.target as HTMLInputElement).checked);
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
    this.dockBody.querySelector('#btn-back-desk')?.addEventListener('click', () => {
      void this.controller.reloadStudioDesk();
    });
  }
}
