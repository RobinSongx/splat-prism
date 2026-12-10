import type { VirtualObjectKind } from '../physics/shapes';
import type { DebugViewMode, OcclusionMode, SliceMode } from '../scene/types';
import type { InteractionTool } from './controller';
import type { DemoPresetId } from './presets';

export type Locale = 'zh' | 'en';

const STORAGE_KEY = 'splatprism.locale';

export function detectInitialLocale(): Locale {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'zh' || saved === 'en') return saved;
  } catch {
    // Ignore storage access failures in private/sandboxed environments
  }
  if (typeof navigator !== 'undefined' && navigator.language) {
    return navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en';
  }
  return 'zh';
}

export function persistLocale(locale: Locale): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, locale);
  } catch {
    // Ignore storage access failures
  }
}

export interface UiStrings {
  pageTitle: string;
  brandName: string;
  importBtn: string;
  importTitle: string;
  resetCamTitle: string;
  flipYTitle: string;
  defaultSceneTitle: string;
  langSwitchLabel: string;
  langSwitchTitle: string;
  dockTitle: string;
  collapsePanelTitle: string;
  expandPanelTitle: string;
  collapseOutlinerTitle: string;
  expandOutlinerTitle: string;
  searchPlaceholder: string;
  searchEmpty: string;
  outlinerPresets: string;
  outlinerObjects: string;
  accRender: string;
  accLighting: string;
  accSlice: string;
  secViews: string;
  secInteraction: string;
  secVirtualMesh: string;
  secLighting: string;
  secSemantics: string;
  secSlice: string;
  toggleOn: string;
  toggleOff: string;
  flipYBtn: string;
  defaultSceneBtn: string;
  gizmoTitle: string;
  depthMax: string;
  spawnBtn: string;
  spawnTitle: string;
  clearObjectsTitle: string;
  occlusionLabel: string;
  liveLighting: string;
  resampleProbeTitle: string;
  keyLightLabel: string;
  shadowLabel: string;
  resetSemanticsTitle: string;
  hideSemanticTitle: string;
  showSemanticTitle: string;
  isolateTitle: string;
  unisolateTitle: string;
  sliceExempt: string;
  yOffset: string;
  flipNormalTitle: string;
  slicePosition: string;
  startSweepTitle: string;
  pauseSweepTitle: string;
  boxRadius: string;
  splatUnit: string;
  telemetryTitle: string;
  telemetryNoTimestamp: string;
  hintSuffix: string;
  dropTitle: string;
  dropSub: string;
  views: Record<DebugViewMode, string>;
  occlusionModes: Record<OcclusionMode, string>;
  sliceModes: Record<SliceMode, string>;
  tools: Record<InteractionTool, { label: string; hint: string }>;
  virtualObjects: Record<VirtualObjectKind, string>;
  presets: Record<DemoPresetId, { label: string; description: string; toast: string }>;
  studioDeskSemantics: Record<number, string>;
  autoBackgroundName: string;
  autoClusterName: (id: number) => string;
  toastProbeResampled: string;
  toastInvalidFile: string;
  toastLoading: (fileName: string, pct: number, loaded: number, total: number) => string;
  toastLoadFailed: (msg: string) => string;
  toastFlippedY: (sceneName: string) => string;
  toastSelectedSemantic: (name: string, id: number) => string;
  toastProbeMoved: (x: string, y: string, z: string) => string;
  fallbackHeading: string;
  fallbackDesc: string;
  fallbackTip1: string;
  fallbackTip2: string;
}

const ZH: UiStrings = {
  pageTitle: '析光 · SplatPrism — WebGPU 3DGS 工作台',
  brandName: '析光',
  importBtn: '导入',
  importTitle: '导入 .ply / .splat / .spz / .sog 或 .meta.json',
  resetCamTitle: '重置视角 (R)',
  flipYTitle: '垂直翻转（绕 X 轴 180°）',
  defaultSceneTitle: '返回默认场景',
  langSwitchLabel: 'EN',
  langSwitchTitle: 'Switch to English',
  dockTitle: '检查器',
  collapsePanelTitle: '收起检查器',
  expandPanelTitle: '展开检查器',
  collapseOutlinerTitle: '收起大纲',
  expandOutlinerTitle: '展开大纲',
  searchPlaceholder: '搜索语义对象…',
  searchEmpty: '无匹配对象',
  outlinerPresets: '场景预设',
  outlinerObjects: '语义对象',
  accRender: '渲染设置',
  accLighting: '光照与环境',
  accSlice: '空间剖切',
  secViews: '渲染视图',
  secInteraction: '交互与遮挡',
  secVirtualMesh: '虚拟物体',
  secLighting: '实时光照估计',
  secSemantics: '语义编辑',
  secSlice: '剖切模式',
  toggleOn: '开启',
  toggleOff: '关闭',
  flipYBtn: '垂直翻转',
  defaultSceneBtn: '默认场景',
  gizmoTitle: '点击坐标轴对齐视角',
  depthMax: '深度上限',
  spawnBtn: '投放',
  spawnTitle: '投放虚拟体 (Space)',
  clearObjectsTitle: '清空虚拟体',
  occlusionLabel: '遮挡模式',
  liveLighting: '实时光照与阴影',
  resampleProbeTitle: '重采样光照探针',
  keyLightLabel: '主光',
  shadowLabel: '阴影',
  resetSemanticsTitle: '重置全部语义',
  hideSemanticTitle: '隐藏（同步碰撞体）',
  showSemanticTitle: '显示（同步碰撞体）',
  isolateTitle: '仅显示此项',
  unisolateTitle: '取消独显',
  sliceExempt: '豁免剖切',
  yOffset: 'Y 轴偏移',
  flipNormalTitle: '反转法线方向',
  slicePosition: '位置',
  startSweepTitle: '开启自动扫掠',
  pauseSweepTitle: '暂停自动扫掠',
  boxRadius: '盒体半径',
  splatUnit: '高斯',
  telemetryTitle: '展开/收起分阶段耗时',
  telemetryNoTimestamp: '当前浏览器不支持 GPU 时间戳，仅显示帧率与帧耗时',
  hintSuffix: '拖拽旋转 · Shift+拖拽平移 · 滚轮缩放 · 1–3 切换预设',
  dropTitle: '释放以导入 3DGS 场景',
  dropSub: '支持 .ply / .splat / .spz / .sog 及可选 .meta.json · 原生支持百万级全量渲染',
  views: {
    'mr-final': 'MR 融合',
    depth: '深度图',
    'occlusion-xray': '遮挡 X-Ray',
    'env-mesh': '碰撞网格',
    'semantic-mask': '语义掩码',
    'lighting-probe': '光照探针',
    overdraw: '过绘热力图',
  },
  occlusionModes: {
    'splat-depth': '3DGS 深度',
    'proxy-mesh': '环境网格',
    none: '关闭',
  },
  sliceModes: {
    none: '关闭',
    plane: '平面',
    box: '盒体',
  },
  tools: {
    spawn: { label: '投放', hint: '点击表面投放物体' },
    semantic: { label: '拾取', hint: '点击拾取语义对象' },
    probe: { label: '探针', hint: '点击放置光照探针' },
  },
  virtualObjects: {
    'chrome-sphere': '镜面铬球',
    'ceramic-torus': '陶瓷环结',
    'copper-cube': '拉丝铜块',
    'prism-bot': '棱镜机甲',
  },
  presets: {
    'occlusion-bounce': {
      label: '遮挡与物理',
      description: '展示 3DGS 深度遮挡、刚体碰撞与双向阴影',
      toast: '已切换至「遮挡与物理」：启用 3DGS 深度遮挡与刚体碰撞',
    },
    'lighting-probe': {
      label: '光照探针',
      description: '实时采样 64×64×6 Cubemap 估计 L2 球谐光照与主光源',
      toast: '已切换至「光照探针」：显示 L2 球谐探针与主光方向',
    },
    'semantic-slice': {
      label: '语义与剖切',
      description: '演示语义隐藏（联动碰撞体禁用）与空间平面剖切',
      toast: '已切换至「语义与剖切」：已隐藏马克杯并开启平面剖切',
    },
  },
  studioDeskSemantics: {
    0: '桌面与背景',
    1: '马克杯',
    2: '台灯',
    3: '书堆',
    4: '盆栽',
    5: '木质支架',
  },
  autoBackgroundName: '背景与地面',
  autoClusterName: (id) => `前景对象 #${id}`,
  toastProbeResampled: '光照探针已重采样（L2 球谐与主光已更新）',
  toastInvalidFile: '请选择 .ply / .splat / .spz / .sog 格式文件',
  toastLoading: (fileName, pct, loaded, total) => {
    const detail =
      total >= 1000
        ? `（${(loaded / 10_000).toFixed(1)} / ${(total / 10_000).toFixed(1)} 万高斯）`
        : '';
    return `正在加载 ${fileName}：${pct}%${detail}`;
  },
  toastLoadFailed: (msg) => `导入失败：${msg}`,
  toastFlippedY: (name) => `已垂直翻转「${name}」，碰撞与光照探针已重建`,
  toastSelectedSemantic: (name, id) => `已选中「${name}」(#${id})，可在右侧调整显隐或偏移`,
  toastProbeMoved: (x, y, z) => `探针已移至 (${x}, ${y}, ${z})，L2 SH 已重算`,
  fallbackHeading: '◆ 析光 · SplatPrism（需要 WebGPU）',
  fallbackDesc:
    '<strong>SplatPrism</strong> 基于原生 WebGPU 与 WGSL 构建，依赖 GPU Compute Shader 执行 3DGS 投影、4-Pass GPU 基数排序、在线球谐光照估计与混合深度光栅化。',
  fallbackTip1: '推荐使用桌面端 <strong>Chrome / Edge 113+</strong> 或 <strong>Safari 26+</strong>（开启 WebGPU）',
  fallbackTip2: '确认浏览器设置中已开启硬件加速',
};

const EN: UiStrings = {
  pageTitle: 'SplatPrism — Native WebGPU 3DGS Workbench',
  brandName: 'SplatPrism',
  importBtn: 'Import',
  importTitle: 'Import .ply / .splat / .spz / .sog or .meta.json',
  resetCamTitle: 'Reset View (R)',
  flipYTitle: 'Vertical Flip (180° X-axis)',
  defaultSceneTitle: 'Return to Studio Desk',
  langSwitchLabel: '中',
  langSwitchTitle: '切换为中文',
  dockTitle: 'Inspector',
  collapsePanelTitle: 'Collapse Inspector',
  expandPanelTitle: 'Expand Inspector',
  collapseOutlinerTitle: 'Collapse Outliner',
  expandOutlinerTitle: 'Expand Outliner',
  searchPlaceholder: 'Search objects…',
  searchEmpty: 'No matching objects',
  outlinerPresets: 'Presets',
  outlinerObjects: 'Objects',
  accRender: 'Scene settings',
  accLighting: 'Lighting & probe',
  accSlice: 'Spatial slice',
  secViews: 'View channel',
  secInteraction: 'Interaction & occlusion',
  secVirtualMesh: 'Virtual mesh',
  secLighting: 'Live SH lighting',
  secSemantics: 'Semantics',
  secSlice: 'Slice mode',
  toggleOn: 'On',
  toggleOff: 'Off',
  flipYBtn: 'Flip Y',
  defaultSceneBtn: 'Studio Desk',
  gizmoTitle: 'Click axis to snap camera',
  depthMax: 'Max Depth',
  spawnBtn: 'Spawn',
  spawnTitle: 'Spawn Virtual Object (Space)',
  clearObjectsTitle: 'Clear Virtual Objects',
  occlusionLabel: 'Occlusion',
  liveLighting: 'Live Lighting & Shadows',
  resampleProbeTitle: 'Resample Light Probe',
  keyLightLabel: 'Key',
  shadowLabel: 'Shadow',
  resetSemanticsTitle: 'Reset All Semantics',
  hideSemanticTitle: 'Hide (syncs collider)',
  showSemanticTitle: 'Show (syncs collider)',
  isolateTitle: 'Isolate',
  unisolateTitle: 'Clear Isolation',
  sliceExempt: 'Slice Exempt',
  yOffset: 'Y Offset',
  flipNormalTitle: 'Flip Plane Normal',
  slicePosition: 'Offset',
  startSweepTitle: 'Start Auto Sweep',
  pauseSweepTitle: 'Pause Auto Sweep',
  boxRadius: 'Box Radius',
  splatUnit: 'splats',
  telemetryTitle: 'Toggle GPU pass timings',
  telemetryNoTimestamp: 'WebGPU timestamp-query unavailable; showing FPS and frame time',
  hintSuffix: 'Drag Orbit · Shift+Drag Pan · Scroll Zoom · 1–3 Presets',
  dropTitle: 'Drop to Import 3DGS Scene',
  dropSub: 'Supports .ply / .splat / .spz / .sog & optional .meta.json · Native 1M–3M+ full resolution',
  views: {
    'mr-final': 'MR Final',
    depth: 'Depth',
    'occlusion-xray': 'Occlusion X-Ray',
    'env-mesh': 'Collision Mesh',
    'semantic-mask': 'Semantic Mask',
    'lighting-probe': 'Light Probe',
    overdraw: 'Overdraw',
  },
  occlusionModes: {
    'splat-depth': '3DGS Depth',
    'proxy-mesh': 'Proxy Mesh',
    none: 'Off',
  },
  sliceModes: {
    none: 'Off',
    plane: 'Plane',
    box: 'Box',
  },
  tools: {
    spawn: { label: 'Spawn', hint: 'Click surface to spawn object' },
    semantic: { label: 'Pick', hint: 'Click object to pick semantic group' },
    probe: { label: 'Probe', hint: 'Click surface to place light probe' },
  },
  virtualObjects: {
    'chrome-sphere': 'Chrome Sphere',
    'ceramic-torus': 'Ceramic Torus',
    'copper-cube': 'Copper Cube',
    'prism-bot': 'Prism Bot',
  },
  presets: {
    'occlusion-bounce': {
      label: 'Occlusion',
      description: 'Demonstrates 3DGS depth occlusion, rigid-body collisions, and bidirectional shadows',
      toast: 'Preset 01: 3DGS depth occlusion and rigid-body collisions active',
    },
    'lighting-probe': {
      label: 'Light Probe',
      description: 'Live 64×64×6 cubemap capture reduced to L2 SH irradiance and key light',
      toast: 'Preset 02: L2 spherical-harmonics probe and key-light ray active',
    },
    'semantic-slice': {
      label: 'Semantic Slice',
      description: 'Hides the ceramic mug (disabling its collider) and enables spatial plane slicing',
      toast: 'Preset 03: Mug hidden (collider synced) with animated spatial slice',
    },
  },
  studioDeskSemantics: {
    0: 'Desk & Backdrop',
    1: 'Ceramic Mug',
    2: 'Desk Lamp',
    3: 'Book Stack',
    4: 'Potted Plant',
    5: 'Wood Bridge',
  },
  autoBackgroundName: 'Floor & Backdrop',
  autoClusterName: (id) => `Object #${id}`,
  toastProbeResampled: 'Light probe resampled (L2 SH & key light updated)',
  toastInvalidFile: 'Please select a .ply, .splat, .spz, or .sog file',
  toastLoading: (fileName, pct, loaded, total) => {
    const detail =
      total >= 1000
        ? ` (${(loaded / 1000).toFixed(0)}K / ${(total / 1000).toFixed(0)}K splats)`
        : '';
    return `Loading ${fileName}: ${pct}%${detail}`;
  },
  toastLoadFailed: (msg) => `Import failed: ${msg}`,
  toastFlippedY: (name) => `Flipped "${name}" vertically; colliders and light probe rebuilt`,
  toastSelectedSemantic: (name, id) => `Selected "${name}" (#${id})`,
  toastProbeMoved: (x, y, z) => `Light probe moved to (${x}, ${y}, ${z}); L2 SH updated`,
  fallbackHeading: '◆ SplatPrism (WebGPU Required)',
  fallbackDesc:
    '<strong>SplatPrism</strong> runs on native WebGPU and WGSL compute shaders for 3DGS projection, 4-pass GPU radix sorting, live spherical-harmonics lighting, and mixed-depth rasterization.',
  fallbackTip1: 'Use desktop <strong>Chrome / Edge 113+</strong> or <strong>Safari 26+</strong> with WebGPU enabled',
  fallbackTip2: 'Ensure hardware acceleration is enabled in browser settings',
};

export const STRINGS: Record<Locale, UiStrings> = { zh: ZH, en: EN };

export function getStrings(locale: Locale): UiStrings {
  return STRINGS[locale];
}

export function localizeSemanticName(
  sceneName: string,
  semanticId: number,
  rawName: string,
  locale: Locale,
): string {
  const s = STRINGS[locale];
  if (sceneName === 'Studio Desk' && s.studioDeskSemantics[semanticId]) {
    return s.studioDeskSemantics[semanticId];
  }
  if (locale === 'en') {
    if (rawName === '背景与地面') return s.autoBackgroundName;
    const m = /^前景对象 #(\d+)$/.exec(rawName);
    if (m) return s.autoClusterName(parseInt(m[1], 10));
  }
  return rawName;
}
