import { computeHardwareMaxSplats, packHalf2x16, shRestWordsPerSplat } from '../gpu/buffers';
import { onboardRawSplats } from './autoOnboarding';
import { MAX_SPLATS, decimateSplats, type SplatLoadOptions } from './plyLoader';
import type { LoadNotice, MetaJson, SceneData, SplatArrays } from './types';

const SPZ_MAGIC = 0x5053474e; // "NGSP" little-endian
const SPZ_COLOR_SCALE = 0.15;
const SQRT1_2 = Math.SQRT1_2;
const LEGACY_SH_FLOAT_THRESHOLD = 50_000;

function decodeFloat16(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? 0 : s ? -65504 : 65504;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function shDimForDegree(deg: number): number {
  if (deg === 1) return 3;
  if (deg === 2) return 8;
  if (deg === 3) return 15;
  if (deg >= 4) return 24;
  return 0;
}

async function gunzipIfNeeded(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('当前运行环境不支持原生 DecompressionStream("gzip") 解压 .spz');
    }
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([buffer]).stream().pipeThrough(ds);
    return new Response(stream).arrayBuffer();
  }
  return buffer;
}

/**
 * Parses an uncompressed Niantic SPZ payload (v1 / v2 / v3) directly into SplatPrism SceneData.
 * Supports 1M-3M+ splats natively without forced 300K decimation.
 */
export function parseSpzUncompressedBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): SceneData {
  if (buffer.byteLength < 16) {
    throw new Error('Invalid .spz file: header smaller than 16 bytes');
  }

  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== SPZ_MAGIC) {
    throw new Error(`Invalid .spz magic 0x${magic.toString(16)}: expected NGSP (0x5053474e)`);
  }

  const version = dv.getUint32(4, true);
  if (version < 1 || version > 3) {
    throw new Error(`Unsupported .spz version ${version}: supported versions are v1, v2, and v3`);
  }

  const numPoints = dv.getUint32(8, true);
  const rawShDegree = dv.getUint8(12);
  const fractionalBits = dv.getUint8(13);
  if (numPoints <= 0) {
    throw new Error('SPZ file contains no Gaussians');
  }

  const srcShDim = shDimForDegree(rawShDegree);
  const shDegree: 0 | 1 | 2 | 3 =
    rawShDegree >= 3 ? 3 : rawShDegree === 2 ? 2 : rawShDegree === 1 ? 1 : 0;
  const usedShDim = shDimForDegree(shDegree);

  const usesFloat16Pos = version === 1;
  const usesSmallestThree = version >= 3;

  const posBytes = numPoints * 3 * (usesFloat16Pos ? 2 : 3);
  const alphaBytes = numPoints;
  const colorBytes = numPoints * 3;
  const scaleBytes = numPoints * 3;
  const rotBytes = numPoints * (usesSmallestThree ? 4 : 3);
  const shBytes = numPoints * srcShDim * 3;
  const expectedMinBytes = 16 + posBytes + alphaBytes + colorBytes + scaleBytes + rotBytes + shBytes;

  if (buffer.byteLength < expectedMinBytes) {
    throw new Error(
      `Truncated .spz file: expected at least ${expectedMinBytes} bytes, got ${buffer.byteLength}`,
    );
  }

  const bytes = new Uint8Array(buffer);
  let off = 16;
  const posOff = off; off += posBytes;
  const alphaOff = off; off += alphaBytes;
  const colorOff = off; off += colorBytes;
  const scaleOff = off; off += scaleBytes;
  const rotOff = off; off += rotBytes;
  const shOff = off;

  const positions = new Float32Array(numPoints * 3);
  const scales = new Float32Array(numPoints * 3);
  const rotations = new Float32Array(numPoints * 4);
  const opacities = new Float32Array(numPoints);
  const sh0 = new Float32Array(numPoints * 3);
  const semanticIds = new Uint32Array(numPoints);

  const wordsPerSplat = shRestWordsPerSplat(shDegree);
  const shRest =
    usedShDim > 0 && numPoints <= LEGACY_SH_FLOAT_THRESHOLD
      ? new Float32Array(numPoints * usedShDim * 3)
      : undefined;
  const shRestPacked = wordsPerSplat > 0 ? new Uint32Array(numPoints * wordsPerSplat) : undefined;
  const tmpSh = wordsPerSplat > 0 ? new Float32Array(wordsPerSplat * 2) : null;

  // 1. Positions
  if (usesFloat16Pos) {
    for (let i = 0; i < numPoints * 3; i++) {
      const h = dv.getUint16(posOff + i * 2, true);
      positions[i] = decodeFloat16(h);
    }
  } else {
    const posScale = 1.0 / (1 << fractionalBits);
    for (let i = 0; i < numPoints * 3; i++) {
      const b = posOff + i * 3;
      let fixed = bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16);
      if (fixed & 0x800000) fixed |= ~0xffffff;
      positions[i] = fixed * posScale;
    }
  }

  // 2. Linear opacities
  for (let i = 0; i < numPoints; i++) {
    opacities[i] = Math.max(0.001, bytes[alphaOff + i] / 255);
  }

  // 3. SH0 DC colors
  for (let i = 0; i < numPoints * 3; i++) {
    sh0[i] = (bytes[colorOff + i] / 255 - 0.5) / SPZ_COLOR_SCALE;
  }

  // 4. Scales (log scale -> linear scale)
  for (let i = 0; i < numPoints * 3; i++) {
    const logS = bytes[scaleOff + i] / 16.0 - 10.0;
    scales[i] = Math.exp(Math.max(-12, Math.min(4, logS)));
  }

  // 5. Rotations (v2 first-three or v3 smallest-three -> xyzw)
  if (usesSmallestThree) {
    const cMask = 511; // (1 << 9) - 1
    const qTmp = [0, 0, 0, 0];
    for (let i = 0; i < numPoints; i++) {
      const b = rotOff + i * 4;
      let comp =
        (bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16) | (bytes[b + 3] << 24)) >>> 0;
      const iLargest = comp >>> 30;
      let sumSq = 0;
      for (let c = 3; c >= 0; c--) {
        if (c !== iLargest) {
          const mag = comp & cMask;
          const neg = (comp >>> 9) & 1;
          comp >>>= 10;
          let v = (SQRT1_2 * mag) / cMask;
          if (neg) v = -v;
          qTmp[c] = v;
          sumSq += v * v;
        }
      }
      qTmp[iLargest] = Math.sqrt(Math.max(0, 1 - sumSq));
      const r4 = i * 4;
      rotations[r4 + 0] = qTmp[0];
      rotations[r4 + 1] = qTmp[1];
      rotations[r4 + 2] = qTmp[2];
      rotations[r4 + 3] = qTmp[3];
    }
  } else {
    for (let i = 0; i < numPoints; i++) {
      const b = rotOff + i * 3;
      const qx = bytes[b + 0] / 127.5 - 1.0;
      const qy = bytes[b + 1] / 127.5 - 1.0;
      const qz = bytes[b + 2] / 127.5 - 1.0;
      const qw = Math.sqrt(Math.max(0, 1.0 - (qx * qx + qy * qy + qz * qz)));
      const r4 = i * 4;
      rotations[r4 + 0] = qx;
      rotations[r4 + 1] = qy;
      rotations[r4 + 2] = qz;
      rotations[r4 + 3] = qw;
    }
  }

  // 6. Higher-order SH1-3 (SPZ stores RGB-interleaved per basis k -> matches shRestPacked directly!)
  if (usedShDim > 0 && shRestPacked && tmpSh) {
    const srcStride = srcShDim * 3;
    const usedFloats = usedShDim * 3;
    for (let i = 0; i < numPoints; i++) {
      const sBase = shOff + i * srcStride;
      for (let k = 0; k < usedShDim; k++) {
        const r = (bytes[sBase + k * 3 + 0] - 128) / 128;
        const g = (bytes[sBase + k * 3 + 1] - 128) / 128;
        const b = (bytes[sBase + k * 3 + 2] - 128) / 128;
        tmpSh[k * 3 + 0] = r;
        tmpSh[k * 3 + 1] = g;
        tmpSh[k * 3 + 2] = b;
        if (shRest) {
          const dBase = i * usedFloats;
          shRest[dBase + k] = r;
          shRest[dBase + usedShDim + k] = g;
          shRest[dBase + 2 * usedShDim + k] = b;
        }
      }
      if (usedFloats < tmpSh.length) tmpSh[usedFloats] = 0;
      const pBase = i * wordsPerSplat;
      for (let w = 0; w < wordsPerSplat; w++) {
        shRestPacked[pBase + w] = packHalf2x16(tmpSh[w * 2], tmpSh[w * 2 + 1]);
      }
    }
  }

  let arrays: SplatArrays = {
    count: numPoints,
    shDegree,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    shRest,
    shRestPacked,
    semanticIds,
    hasAuthoredSemantics: false,
    colorSpace: 'srgb',
  };

  const hwMax = options?.maxBufferBytes
    ? computeHardwareMaxSplats(options.maxBufferBytes, options.maxBufferBytes, shDegree)
    : MAX_SPLATS;
  const maxSplats = Math.max(1, options?.maxSplats ?? hwMax);
  const notices: LoadNotice[] = [];
  if (arrays.count > maxSplats) {
    const dec = decimateSplats(arrays, maxSplats);
    arrays = dec.arrays;
    notices.push({
      level: 'warning',
      message: `超出 GPU 缓冲上限，已按显著度抽稀：${(dec.originalCount / 10_000).toFixed(1)} 万 → ${(maxSplats / 10_000).toFixed(1)} 万高斯`,
    });
  }

  const scene = onboardRawSplats(arrays, fileName.replace(/\.spz$/i, ''), meta);
  scene.notices.unshift(...notices);
  return scene;
}

export async function parseSpzBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): Promise<SceneData> {
  const raw = await gunzipIfNeeded(buffer);
  return parseSpzUncompressedBuffer(raw, fileName, meta, options);
}

export async function parseSpzFile(
  file: File,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): Promise<SceneData> {
  options?.onProgress?.(20, 0, 1);
  const buf = await file.arrayBuffer();
  options?.onProgress?.(60, 0, 1);
  const scene = await parseSpzBuffer(buf, file.name, meta, options);
  options?.onProgress?.(100, scene.splats.count, scene.splats.count);
  return scene;
}
