import type { OrbitCamera } from '../camera/orbitCamera';
import type { Vec3 } from '../math/vec';
import type { RigidBodyWorld } from '../physics/rigidBodyWorld';
import {
  createDefaultSliceParams,
  type DebugViewMode,
  type OcclusionMode,
  type SceneData,
  type SemanticClassState,
  type SliceParams,
} from '../scene/types';

export type DemoPresetId = 'occlusion-bounce' | 'lighting-probe' | 'semantic-slice';

export interface DemoPresetMeta {
  id: DemoPresetId;
  badge: string;
  label: string;
  description: string;
}

export interface PresetApplyResult {
  debugView: DebugViewMode;
  occlusionMode: OcclusionMode;
  lightingEstimateEnabled: boolean;
  slice: SliceParams;
  autoSweepSlice: boolean;
  probePos: Vec3;
  toast: string;
}

export const DEMO_PRESETS: DemoPresetMeta[] = [
  {
    id: 'occlusion-bounce',
    badge: '01',
    label: '虚实遮挡与弹跳',
    description: '虚拟 PBR 物体滚穿木支架下方并躲在陶瓷杯与绿植后，可切换 Occlusion X-Ray / 环境网格遮挡对比',
  },
  {
    id: 'lighting-probe',
    badge: '02',
    label: '借光投影与探针',
    description: '在线 64×64×6 Cubemap → L2 SH 与主光源估计，实时驱动金属反射、漫反射 IBL 与双向阴影',
  },
  {
    id: 'semantic-slice',
    badge: '03',
    label: '语义点消与剖切',
    description: '隐藏真实陶瓷杯并原位落下虚拟替代物（碰撞体 1:1 联动），同时开启全息发光空间剖切面',
  },
];

function resetSemantics(states: SemanticClassState[]): void {
  for (const s of states) {
    s.visible = true;
    s.highlighted = false;
    s.isolated = false;
    s.cutExempt = false;
    s.tintStrength = 0;
    s.offset = [0, 0, 0];
  }
}

export function applyDemoPreset(
  presetId: DemoPresetId,
  scene: SceneData,
  camera: OrbitCamera,
  world: RigidBodyWorld,
  semanticStates: SemanticClassState[],
  targetSlice: SliceParams,
): PresetApplyResult {
  resetSemantics(semanticStates);
  world.clearObjects();

  const freshSlice = createDefaultSliceParams();
  Object.assign(targetSlice, freshSlice);

  const isStudioDesk = scene.name === 'Studio Desk';
  const baseTarget = scene.defaultCamera.target;
  const floorY =
    scene.proxyGroups.find((g) => g.semanticId === 0)?.planes[0]?.point[1] ?? scene.bounds.min[1];

  if (presetId === 'occlusion-bounce') {
    if (isStudioDesk) {
      camera.setPose([0.04, 0.16, 0.02], 0.36, 0.32, 1.62, false);
      // Chrome ball rolling under the wooden bridge riser (ID 5) into its shadow & behind legs
      world.spawnObject('chrome-sphere', [0.02, 0.11, 0.12], [-0.04, 0.0, -0.58]);
      // Matte ceramic torus landing on top of the book stack (ID 3)
      world.spawnObject('ceramic-torus', [-0.35, 0.34, 0.16], [0.05, 0.0, 0.02]);
      // Copper cube rolling behind the ceramic mug (ID 1 at [0.34, 0, 0.24]) for crisp curved occlusion
      world.spawnObject('copper-cube', [0.24, 0.18, 0.05], [0.18, 0.0, 0.14]);
      // Prism Bot standing near front-left desk casting crisp warm-lamp shadow
      world.spawnObject('prism-bot', [-0.08, 0.24, 0.32], [0, 0, 0]);
    } else {
      camera.setPose(baseTarget, 0.38, 0.36, scene.defaultCamera.distance, false);
      world.spawnObject('chrome-sphere', [baseTarget[0] - 0.12, floorY + 0.38, baseTarget[2]], [0.12, 0, -0.18]);
      world.spawnObject('ceramic-torus', [baseTarget[0] + 0.14, floorY + 0.42, baseTarget[2] + 0.05], [-0.08, 0, 0.06]);
      world.spawnObject('copper-cube', [baseTarget[0], floorY + 0.34, baseTarget[2] + 0.16], [0, 0, -0.1]);
    }
    world.syncSemanticStates(semanticStates);

    return {
      debugView: 'mr-final',
      occlusionMode: 'splat-depth',
      lightingEstimateEnabled: true,
      slice: { ...targetSlice },
      autoSweepSlice: false,
      probePos: [...scene.defaultLightProbe],
      toast: '剧本 01：已投放虚拟体展示 3DGS 精确深度遮挡、木桥下双向阴影与桌面物理碰撞',
    };
  }

  if (presetId === 'lighting-probe') {
    if (isStudioDesk) {
      camera.setPose([-0.04, 0.22, -0.02], 0.48, 0.28, 1.56, false);
      // Showcase trio: mirror chrome sphere, matte ceramic torus, brushed copper cube
      world.spawnObject('chrome-sphere', [0.02, 0.18, 0.24], [0, 0, 0]);
      world.spawnObject('ceramic-torus', [-0.14, 0.19, 0.30], [0, 0, 0]);
      world.spawnObject('copper-cube', [0.18, 0.17, 0.08], [0, 0, 0]);
    } else {
      camera.setPose(baseTarget, 0.48, 0.30, scene.defaultCamera.distance * 0.95, false);
      world.spawnObject('chrome-sphere', [baseTarget[0], floorY + 0.25, baseTarget[2] + 0.12], [0, 0, 0]);
      world.spawnObject('ceramic-torus', [baseTarget[0] - 0.16, floorY + 0.25, baseTarget[2] + 0.14], [0, 0, 0]);
    }
    world.syncSemanticStates(semanticStates);

    const probePos: Vec3 = isStudioDesk ? [-0.06, 0.30, 0.02] : [...scene.defaultLightProbe];
    return {
      debugView: 'lighting-probe',
      occlusionMode: 'splat-depth',
      lightingEstimateEnabled: true,
      slice: { ...targetSlice },
      autoSweepSlice: false,
      probePos,
      toast: '剧本 02：L2 球谐光照球与主光射线已开启，可点选场景移动探针或开关“光照估计”对比',
    };
  }

  // Preset 3: semantic-slice
  if (isStudioDesk) {
    camera.setPose([0.10, 0.18, 0.06], 0.24, 0.38, 1.66, false);
    // Hide real ceramic mug (ID 1) -> its proxy collider disables 1:1
    if (semanticStates[1]) {
      semanticStates[1].visible = false;
    }
    // Drop a virtual replacement directly into the mug's vacated spot!
    world.spawnObject('prism-bot', [0.34, 0.24, 0.24], [0, 0, 0]);
    world.spawnObject('chrome-sphere', [-0.04, 0.22, 0.22], [0.08, 0, 0]);
  } else {
    camera.setPose(baseTarget, 0.28, 0.38, scene.defaultCamera.distance, false);
    if (semanticStates[1]) {
      semanticStates[1].visible = false;
    }
    const targetBox = scene.proxyGroups.find((g) => g.semanticId === 1)?.boxes[0];
    const dropPos: Vec3 = targetBox
      ? [targetBox.center[0], targetBox.center[1] + 0.22, targetBox.center[2]]
      : [baseTarget[0] + 0.1, floorY + 0.28, baseTarget[2]];
    world.spawnObject('prism-bot', dropPos, [0, 0, 0]);
  }

  world.syncSemanticStates(semanticStates);

  targetSlice.mode = 'plane';
  targetSlice.planeOrigin = [0.22, 0.18, 0.0];
  targetSlice.planeNormal = [1.0, 0.0, 0.0];
  targetSlice.edgeWidth = 0.036;

  return {
    debugView: 'mr-final',
    occlusionMode: 'splat-depth',
    lightingEstimateEnabled: true,
    slice: { ...targetSlice },
    autoSweepSlice: true,
    probePos: [...scene.defaultLightProbe],
    toast: '剧本 03：真实马克杯已语义隐藏（碰撞体同步禁用）并原位落入虚拟体，全息剖切面扫掠中',
  };
}
