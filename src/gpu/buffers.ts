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
export const SPLAT_RAW_STRIDE_BYTES = 32;
export const PROJECTED_SPLAT_STRIDE_BYTES = 32;

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

/**
 * Encodes a JS number to IEEE-754 binary16 (uint16) matching WGSL `unpack2x16float`.
 * Clamps finite overflows to ±65504 and maps NaN to 0 so shaders never propagate NaN.
 */
export function encodeFloat16(value: number): number {
  if (!Number.isFinite(value) || value === 0) return 0;
  const clamped = Math.max(-65504, Math.min(65504, value));
  _f32Scratch[0] = clamped;
  const bits = _u32Scratch[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 112; // 127 - 15
  let mant = bits & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    if ((mant & 0x1000) !== 0) mant += 0x2000;
    return sign | (mant >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7bff;
  }
  // Round-to-nearest-even
  if ((mant & 0x1000) !== 0 && ((mant & 0x2fff) !== 0 || (mant & 0x2000) !== 0)) {
    mant += 0x2000;
    if ((mant & 0x800000) !== 0) {
      mant = 0;
      exp += 1;
      if (exp >= 31) return sign | 0x7bff;
    }
  }
  return sign | (exp << 10) | (mant >>> 13);
}

export function packHalf2x16(a: number, b: number): number {
  return (encodeFloat16(a) | (encodeFloat16(b) << 16)) >>> 0;
}

export function packSnorm4x8(x: number, y: number, z: number, w: number): number {
  const bx = Math.max(-127, Math.min(127, Math.round(x * 127))) & 0xff;
  const by = Math.max(-127, Math.min(127, Math.round(y * 127))) & 0xff;
  const bz = Math.max(-127, Math.min(127, Math.round(z * 127))) & 0xff;
  const bw = Math.max(-127, Math.min(127, Math.round(w * 127))) & 0xff;
  return (bx | (by << 8) | (bz << 16) | (bw << 24)) >>> 0;
}

/** Number of u32 words (2 x f16 each) per splat for higher-order SH coefficients. */
export function shRestWordsPerSplat(shDegree: 0 | 1 | 2 | 3): number {
  if (shDegree === 3) return 23; // 45 coeffs -> 23 u32 (92 bytes/splat)
  if (shDegree === 2) return 12; // 24 coeffs -> 12 u32 (48 bytes/splat)
  if (shDegree === 1) return 5;  // 9 coeffs  -> 5 u32  (20 bytes/splat)
  return 0;
}

/**
 * Computes maximum splat count safely supported by WebGPU storage/buffer limits
 * using 32-byte packed SplatRaw + ProjectedSplat and f16-packed SH rest buffers.
 */
export function computeHardwareMaxSplats(
  maxStorageBufferBindingSize: number,
  maxBufferSize: number,
  shDegree: 0 | 1 | 2 | 3,
): number {
  const limit = Math.min(maxStorageBufferBindingSize, maxBufferSize);
  const shBytesPerSplat = shRestWordsPerSplat(shDegree) * 4;
  const maxBytesPerSplat = Math.max(SPLAT_RAW_STRIDE_BYTES, PROJECTED_SPLAT_STRIDE_BYTES, shBytesPerSplat);
  // Leave small headroom below exact hardware limit and stay within 1D dispatchWorkgroups (65535 * 256)
  return Math.min(16_000_000, Math.floor((limit * 0.96) / maxBytesPerSplat));
}

/**
 * Packs a slice [start, start + count) of SplatArrays into compact 32-byte/splat GPU storage records:
 *   w0..w2: f32 pos.xyz
 *   w3:     pack4x8snorm(rot.xyzw)
 *   w4:     pack2x16float(scale.x, scale.y)
 *   w5:     pack2x16float(scale.z, opacity)
 *   w6:     pack2x16float(sh0.r, sh0.g)
 *   w7:     f16(sh0.b) | (semanticId << 16)
 */
export function packSplatRawRange(
  positions: Float32Array,
  scales: Float32Array,
  rotations: Float32Array,
  opacities: Float32Array,
  sh0: Float32Array,
  semanticIds: Uint32Array,
  start: number,
  count: number,
  outU32: Uint32Array,
): void {
  const outF32 = new Float32Array(outU32.buffer, outU32.byteOffset, count * 8);
  for (let i = 0; i < count; i++) {
    const src = start + i;
    const o = i * 8;
    const p3 = src * 3;
    const r4 = src * 4;

    outF32[o + 0] = positions[p3 + 0];
    outF32[o + 1] = positions[p3 + 1];
    outF32[o + 2] = positions[p3 + 2];
    outU32[o + 3] = packSnorm4x8(
      rotations[r4 + 0],
      rotations[r4 + 1],
      rotations[r4 + 2],
      rotations[r4 + 3],
    );
    outU32[o + 4] = packHalf2x16(scales[p3 + 0], scales[p3 + 1]);
    outU32[o + 5] = packHalf2x16(scales[p3 + 2], opacities[src]);
    outU32[o + 6] = packHalf2x16(sh0[p3 + 0], sh0[p3 + 1]);
    outU32[o + 7] = (encodeFloat16(sh0[p3 + 2]) | ((semanticIds[src] & 63) << 16)) >>> 0;
  }
}

/**
 * Converts channel-planar INRIA SH rest floats (R[0..K-1], G[0..K-1], B[0..K-1])
 * into RGB-interleaved IEEE-754 float16 pairs packed into u32 words.
 */
export function packShRestInterleavedHalf(
  shRest: Float32Array,
  count: number,
  shDegree: 0 | 1 | 2 | 3,
): Uint32Array {
  const wordsPerSplat = shRestWordsPerSplat(shDegree);
  if (wordsPerSplat === 0 || count === 0) return new Uint32Array(1);
  const restPerSplat = shDegree === 3 ? 45 : shDegree === 2 ? 24 : 9;
  const perChan = restPerSplat / 3;
  const out = new Uint32Array(count * wordsPerSplat);
  const tmp = new Float32Array(wordsPerSplat * 2);

  for (let i = 0; i < count; i++) {
    const srcBase = i * restPerSplat;
    for (let k = 0; k < perChan; k++) {
      tmp[k * 3 + 0] = shRest[srcBase + k];
      tmp[k * 3 + 1] = shRest[srcBase + perChan + k];
      tmp[k * 3 + 2] = shRest[srcBase + 2 * perChan + k];
    }
    if (restPerSplat < tmp.length) {
      tmp[restPerSplat] = 0;
    }
    const dstBase = i * wordsPerSplat;
    for (let w = 0; w < wordsPerSplat; w++) {
      out[dstBase + w] = packHalf2x16(tmp[w * 2], tmp[w * 2 + 1]);
    }
  }
  return out;
}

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
  isSrgbScene?: boolean;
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

  // offset 288 (float 72): focalCounts (w bitfield: bit0 = anyIsolated, bit1 = isSrgbScene)
  f32[72] = input.focal[0];
  f32[73] = input.focal[1];
  f32[74] = input.splatCount;
  f32[75] = (input.anyIsolated ? 1 : 0) | (input.isSrgbScene ? 2 : 0);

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
