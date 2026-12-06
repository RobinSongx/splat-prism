import type { CameraPose } from '../camera/orbitCamera';
import type { Vec3 } from '../math/vec';

export type DebugViewMode =
  | 'mr-final'
  | 'depth'
  | 'occlusion-xray'
  | 'env-mesh'
  | 'semantic-mask'
  | 'lighting-probe'
  | 'overdraw';

export type OcclusionMode = 'splat-depth' | 'proxy-mesh' | 'none';

export type SliceMode = 'none' | 'plane' | 'box';

export interface SplatArrays {
  count: number;
  shDegree: 0 | 1 | 2 | 3;
  /** length = count * 3 (x, y, z) */
  positions: Float32Array;
  /** length = count * 3 (sx, sy, sz linear scale > 0) */
  scales: Float32Array;
  /** length = count * 4 (qx, qy, qz, qw normalized) */
  rotations: Float32Array;
  /** length = count (linear opacity in (0, 1]) */
  opacities: Float32Array;
  /** length = count * 3 (SH DC coefficients f_dc_0..2) */
  sh0: Float32Array;
  /** optional length = count * restFloatsPerSplat (9 for deg1, 24 for deg2, 45 for deg3) */
  shRest?: Float32Array;
  /** packed IEEE-754 float16 pairs (2 per u32) for high-density 1M-3M+ SH1-3 scenes */
  shRestPacked?: Uint32Array;
  /** length = count (semantic class ID in 0..63) */
  semanticIds: Uint32Array;
  /** true when input carried authored semantic_id labels */
  hasAuthoredSemantics?: boolean;
  /** 'linear' for procedural HDR Studio Desk; 'srgb' for standard INRIA/Polycam/Postshot PLY/Splat */
  colorSpace?: 'linear' | 'srgb';
}

export interface SemanticClassDef {
  id: number;
  name: string;
  color: Vec3; // linear/display RGB in [0, 1]
  splatCount: number;
}

export interface SemanticClassState {
  id: number;
  visible: boolean;
  highlighted: boolean;
  isolated: boolean;
  cutExempt: boolean;
  tint: Vec3;
  tintStrength: number;
  offset: Vec3;
}

export interface ProxyPlane {
  semanticId: number;
  point: Vec3;
  normal: Vec3;
  halfExtents: [number, number]; // [halfWidthX, halfDepthZ] in local plane frame
}

export interface ProxyBox {
  semanticId: number;
  center: Vec3;
  halfExtents: Vec3;
}

export interface ProxyGroup {
  semanticId: number;
  planes: ProxyPlane[];
  boxes: ProxyBox[];
}

export interface SliceParams {
  mode: SliceMode;
  planeOrigin: Vec3;
  planeNormal: Vec3;
  boxMin: Vec3;
  boxMax: Vec3;
  edgeWidth: number;
  edgeColor: Vec3;
  /** Bitmask over semantic IDs 0..31: bit set => affected; 0xFFFFFFFF = all */
  targetSemanticMask: number;
}

export interface LoadNotice {
  level: 'info' | 'warning';
  message: string;
}

export interface SceneBounds {
  min: Vec3;
  max: Vec3;
  center: Vec3;
  radius: number;
}

export interface SceneData {
  name: string;
  splats: SplatArrays;
  semantics: SemanticClassDef[];
  proxyGroups: ProxyGroup[];
  bounds: SceneBounds;
  defaultCamera: CameraPose;
  defaultLightProbe: Vec3;
  notices: LoadNotice[];
}

export interface MetaJson {
  worldTransform?: {
    scale?: number;
    rotationEulerDeg?: Vec3;
    translation?: Vec3;
  };
  defaultCamera?: CameraPose;
  defaultLightProbe?: Vec3;
  semantics?: Array<{
    id: number;
    name: string;
    color?: string;
  }>;
  proxyColliders?: {
    planes?: ProxyPlane[];
    boxes?: ProxyBox[];
  };
}

export const MAX_SEMANTIC_CLASSES = 64;

export const SEMANTIC_PALETTE: Vec3[] = [
  [0.42, 0.56, 0.72],
  [0.95, 0.52, 0.28],
  [0.98, 0.82, 0.25],
  [0.34, 0.78, 0.56],
  [0.62, 0.46, 0.96],
  [0.94, 0.36, 0.62],
  [0.24, 0.84, 0.88],
  [0.88, 0.66, 0.36],
  [0.54, 0.86, 0.34],
  [0.96, 0.44, 0.44],
  [0.44, 0.68, 0.98],
  [0.84, 0.52, 0.88],
];

export function createInitialSemanticStates(
  defs: SemanticClassDef[],
): SemanticClassState[] {
  const states: SemanticClassState[] = [];
  for (let id = 0; id < MAX_SEMANTIC_CLASSES; id++) {
    const def = defs.find((d) => d.id === id);
    states.push({
      id,
      visible: true,
      highlighted: false,
      isolated: false,
      cutExempt: false,
      tint: def ? [...def.color] : [0.3, 0.85, 1.0],
      tintStrength: 0,
      offset: [0, 0, 0],
    });
  }
  return states;
}

export function createDefaultSliceParams(): SliceParams {
  return {
    mode: 'none',
    planeOrigin: [0.0, 0.2, 0.0],
    planeNormal: [1.0, 0.0, 0.0],
    boxMin: [-0.75, -0.05, -0.55],
    boxMax: [0.75, 0.75, 0.55],
    edgeWidth: 0.032,
    edgeColor: [0.18, 0.92, 1.0],
    targetSemanticMask: 0xffffffff,
  };
}
