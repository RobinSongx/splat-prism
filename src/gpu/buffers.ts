import type { EstimatedLighting } from '../math/sh';
import { type Mat4, type Vec3, vec3Normalize } from '../math/vec';
import {
  MAX_SEMANTIC_CLASSES,
  type DebugViewMode,
  type OcclusionMode,
  type SemanticClassState,
  type SliceParams,
} from '../scene/types';

export const CAMERA_UNIFORM_BYTES = 320;
export const SEMANTIC_STATE_STRIDE_BYTES = 48;
export const SLICE_UNIFORM_BYTES = 96;
export const LIGHTING_UNIFORM_BYTES = 288;

export interface CameraUniformInput {
  view: Mat4;
  proj: Mat4;
  viewProj: Mat4;
  invViewProj: Mat4;
  cameraPos: Vec3;
  viewport: [number, number];
  near: number;
  far: number;
  focal: [number, number];
  splatCount: number;
  shDegree?: number;
  anyIsolated?: boolean;
  timeSec?: number;
  debugMode?: DebugViewMode;
  occlusionMode?: OcclusionMode;
  depthVisMax?: number;
}

export function debugModeToIndex(mode: DebugViewMode): number {
  switch (mode) {
    case 'mr-final':
      return 0;
    case 'depth':
      return 1;
    case 'occlusion-xray':
      return 2;
    case 'env-mesh':
      return 3;
    case 'semantic-mask':
      return 4;
    case 'lighting-probe':
      return 5;
    case 'overdraw':
      return 6;
  }
}

export function occlusionModeToIndex(mode: OcclusionMode): number {
  switch (mode) {
    case 'splat-depth':
      return 0;
    case 'proxy-mesh':
      return 1;
    case 'none':
      return 2;
  }
}

/**
 * Logarithmic 16-bit depth quantization mapping farther viewZ -> smaller u16 key
 * and nearer viewZ -> larger u16 key so ascending radix sort yields Back-to-Front order.
 * Matches `splatPreprocess.wgsl` identically.
 */
export function quantizeDepthKey16(viewZ: number, near: number, far: number): number {
  const safeNear = Math.max(1e-4, near);
  const safeFar = Math.max(safeNear + 1e-3, far);
  const clamped = Math.max(safeNear, Math.min(safeFar, viewZ));
  const t = Math.log(clamped / safeNear) / Math.log(safeFar / safeNear); // 0 near -> 1 far
  const key = Math.round((1.0 - t) * 65535);
  return Math.max(0, Math.min(65535, key));
}

export function packCameraUniform(input: CameraUniformInput): ArrayBuffer {
  const buf = new ArrayBuffer(CAMERA_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  f32.set(input.view, 0);
  f32.set(input.proj, 16);
  f32.set(input.viewProj, 32);
  f32.set(input.invViewProj, 48);

  // offset 256 (float 64): cameraPosNear
  f32[64] = input.cameraPos[0];
  f32[65] = input.cameraPos[1];
  f32[66] = input.cameraPos[2];
  f32[67] = input.near;

  // offset 272 (float 68): viewportFar
  f32[68] = input.viewport[0];
  f32[69] = input.viewport[1];
  f32[70] = input.far;
  f32[71] = input.shDegree ?? 0;

  // offset 288 (float 72): focalCounts
  f32[72] = input.focal[0];
  f32[73] = input.focal[1];
  f32[74] = input.splatCount;
  f32[75] = input.anyIsolated ? 1.0 : 0.0;

  // offset 304 (float 76): flagsTime
  f32[76] = input.timeSec ?? 0;
  f32[77] = debugModeToIndex(input.debugMode ?? 'mr-final');
  f32[78] = occlusionModeToIndex(input.occlusionMode ?? 'splat-depth');
  f32[79] = input.depthVisMax ?? 3.5;

  return buf;
}

export function packSemanticStates(states: SemanticClassState[]): ArrayBuffer {
  const buf = new ArrayBuffer(MAX_SEMANTIC_CLASSES * SEMANTIC_STATE_STRIDE_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  const stride = SEMANTIC_STATE_STRIDE_BYTES / 4; // 12 words

  for (let i = 0; i < MAX_SEMANTIC_CLASSES; i++) {
    const s = states[i];
    const base = i * stride;
    if (!s) {
      u32[base + 0] = 1; // visible default
      u32[base + 1] = i;
      continue;
    }
    let flags = 0;
    if (s.visible) flags |= 1;
    if (s.highlighted) flags |= 2;
    if (s.isolated) flags |= 4;
    if (s.cutExempt) flags |= 8;

    u32[base + 0] = flags;
    u32[base + 1] = s.id >>> 0;
    u32[base + 2] = 0;
    u32[base + 3] = 0;

    f32[base + 4] = s.tint[0];
    f32[base + 5] = s.tint[1];
    f32[base + 6] = s.tint[2];
    f32[base + 7] = s.tintStrength;

    f32[base + 8] = s.offset[0];
    f32[base + 9] = s.offset[1];
    f32[base + 10] = s.offset[2];
    f32[base + 11] = 0;
  }

  return buf;
}

export function packSliceUniform(slice: SliceParams): ArrayBuffer {
  const buf = new ArrayBuffer(SLICE_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const modeVal = slice.mode === 'plane' ? 1.0 : slice.mode === 'box' ? 2.0 : 0.0;
  const n = vec3Normalize(slice.planeNormal);
  const safeN: Vec3 = n[0] === 0 && n[1] === 0 && n[2] === 0 ? [1, 0, 0] : n;

  // float 0..3: planeOriginMode
  f32[0] = slice.planeOrigin[0];
  f32[1] = slice.planeOrigin[1];
  f32[2] = slice.planeOrigin[2];
  f32[3] = modeVal;

  // float 4..7: planeNormalEdge
  f32[4] = safeN[0];
  f32[5] = safeN[1];
  f32[6] = safeN[2];
  f32[7] = Math.max(0.002, slice.edgeWidth);

  // float 8..11: boxMin
  f32[8] = slice.boxMin[0];
  f32[9] = slice.boxMin[1];
  f32[10] = slice.boxMin[2];
  f32[11] = 0;

  // float 12..15: boxMax
  f32[12] = slice.boxMax[0];
  f32[13] = slice.boxMax[1];
  f32[14] = slice.boxMax[2];
  f32[15] = 0;

  // float 16..19: edgeColor
  f32[16] = slice.edgeColor[0];
  f32[17] = slice.edgeColor[1];
  f32[18] = slice.edgeColor[2];
  f32[19] = 1.0;

  // u32 20..23: targetSemanticMask
  u32[20] = slice.targetSemanticMask >>> 0;
  u32[21] = 0;
  u32[22] = 0;
  u32[23] = 0;

  return buf;
}

export function packLightingUniform(
  lighting: EstimatedLighting,
  lightViewProj: Mat4,
  lightingEnabled: boolean,
  probePos: Vec3,
  realShadowEnabled = true,
  shadowMapSize = 1024,
): ArrayBuffer {
  const buf = new ArrayBuffer(LIGHTING_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);

  // offset 0 (float 0..15): lightViewProj
  f32.set(lightViewProj, 0);

  // offset 64 (float 16..51): 9 x vec4 SH irradiance coefficients
  for (let k = 0; k < 9; k++) {
    const base = 16 + k * 4;
    f32[base + 0] = lighting.shCoefficients[k * 3 + 0];
    f32[base + 1] = lighting.shCoefficients[k * 3 + 1];
    f32[base + 2] = lighting.shCoefficients[k * 3 + 2];
    f32[base + 3] = 0;
  }

  // offset 208 (float 52..55): keyDirEnabled
  f32[52] = lighting.keyLightDir[0];
  f32[53] = lighting.keyLightDir[1];
  f32[54] = lighting.keyLightDir[2];
  f32[55] = lightingEnabled ? 1.0 : 0.0;

  // offset 224 (float 56..59): keyColorStrength
  f32[56] = lighting.keyLightColor[0];
  f32[57] = lighting.keyLightColor[1];
  f32[58] = lighting.keyLightColor[2];
  f32[59] = lighting.shadowStrength;

  // offset 240 (float 60..63): ambientShadowBias
  f32[60] = lighting.ambientColor[0];
  f32[61] = lighting.ambientColor[1];
  f32[62] = lighting.ambientColor[2];
  f32[63] = 0.0028;

  // offset 256 (float 64..67): probePos
  f32[64] = probePos[0];
  f32[65] = probePos[1];
  f32[66] = probePos[2];
  f32[67] = 1.0;

  // offset 272 (float 68..71): shadowParams
  f32[68] = shadowMapSize;
  f32[69] = realShadowEnabled ? 1.0 : 0.0;
  f32[70] = 0;
  f32[71] = 0;

  return buf;
}
