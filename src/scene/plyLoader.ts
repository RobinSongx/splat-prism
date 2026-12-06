import { computeHardwareMaxSplats, packHalf2x16, shRestWordsPerSplat } from '../gpu/buffers';
import { SH_C0 } from '../math/sh';
import { quatFromEulerDeg, quatMultiply, quatNormalize, quatRotateVec3, type Vec3 } from '../math/vec';
import { onboardRawSplats } from './autoOnboarding';
import type { LoadNotice, MetaJson, SceneData, SplatArrays } from './types';

/**
 * Default native full-resolution ceiling (3,000,000 splats — zero decimation for 1M-2M+ scans!).
 * At runtime, AppController passes the exact WebGPU hardware limit via `options.maxSplats`.
 */
export const MAX_SPLATS = 3_000_000;

/** Populate legacy Float32Array shRest alongside packed f16 only for small scenes to save 360+ MB RAM on 2M+ PLYs */
const LEGACY_SH_FLOAT_THRESHOLD = 50_000;

export interface SplatLoadOptions {
  /** Override maximum splat count before hardware-safety importance decimation kicks in */
  maxSplats?: number;
  /** Optional WebGPU max storage/buffer bytes limit; dynamically derives hardware max splats per SH degree */
  maxBufferBytes?: number;
  /** Optional progress callback for streaming large files */
  onProgress?: (percent: number, loadedCount: number, totalCount: number) => void;
}

interface PlyProp {
  name: string;
  type: string;
  offset: number;
  size: number;
}

interface ParsedPlyHeader {
  dataStart: number;
  vertexCount: number;
  stride: number;
  shDegree: 0 | 1 | 2 | 3;
  usedRest: number;
  hasAuthoredSemantics: boolean;
  pX: PlyProp;
  pY: PlyProp;
  pZ: PlyProp;
  pDc0?: PlyProp;
  pDc1?: PlyProp;
  pDc2?: PlyProp;
  pRed?: PlyProp;
  pGreen?: PlyProp;
  pBlue?: PlyProp;
  pOp?: PlyProp;
  pS0?: PlyProp;
  pS1?: PlyProp;
  pS2?: PlyProp;
  pR0?: PlyProp;
  pR1?: PlyProp;
  pR2?: PlyProp;
  pR3?: PlyProp;
  semanticProp?: PlyProp;
  restProps: PlyProp[];
  allUsedAreFloat32: boolean;
}

const PLY_TYPE_SIZE: Record<string, number> = {
  char: 1,
  int8: 1,
  uchar: 1,
  uint8: 1,
  short: 2,
  int16: 2,
  ushort: 2,
  uint16: 2,
  int: 4,
  int32: 4,
  uint: 4,
  uint32: 4,
  float: 4,
  float32: 4,
  double: 8,
  float64: 8,
};

function safeFinite(v: number, fallback: number): number {
  return Number.isFinite(v) ? v : fallback;
}

function isFloat32Type(t?: string): boolean {
  return t === 'float' || t === 'float32';
}

function readPlyValue(view: DataView, byteOffset: number, type: string): number {
  switch (type) {
    case 'float':
    case 'float32':
      return view.getFloat32(byteOffset, true);
    case 'double':
    case 'float64':
      return view.getFloat64(byteOffset, true);
    case 'int':
    case 'int32':
      return view.getInt32(byteOffset, true);
    case 'uint':
    case 'uint32':
      return view.getUint32(byteOffset, true);
    case 'short':
    case 'int16':
      return view.getInt16(byteOffset, true);
    case 'ushort':
    case 'uint16':
      return view.getUint16(byteOffset, true);
    case 'char':
    case 'int8':
      return view.getInt8(byteOffset);
    case 'uchar':
    case 'uint8':
      return view.getUint8(byteOffset);
    default:
      return 0;
  }
}

/**
 * Selects top `maxCount` indices by positive importance scores using log-space histogram binning,
 * immune to giant floater outliers and non-finite inputs.
 */
function selectTopIndicesLogSpace(scores: Float32Array, maxCount: number): Uint32Array {
  const n = scores.length;
  const logScores = new Float32Array(n);
  let minLog = Infinity;
  let maxLog = -Infinity;

  for (let i = 0; i < n; i++) {
    const raw = scores[i];
    const s = Number.isFinite(raw) && raw > 0 ? raw : 1e-12;
    const ls = Math.log(Math.max(1e-12, s));
    logScores[i] = ls;
    if (ls < minLog) minLog = ls;
    if (ls > maxLog) maxLog = ls;
  }

  const kept = new Uint32Array(maxCount);
  if (!Number.isFinite(minLog) || !Number.isFinite(maxLog) || maxLog - minLog < 1e-9) {
    const step = n / maxCount;
    for (let i = 0; i < maxCount; i++) kept[i] = Math.floor(i * step);
    return kept;
  }

  const bins = 4096;
  const hist = new Uint32Array(bins);
  const invRange = (bins - 1) / (maxLog - minLog);
  for (let i = 0; i < n; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor((logScores[i] - minLog) * invRange)));
    hist[b]++;
  }

  let acc = 0;
  let cutoffBin = 0;
  for (let b = bins - 1; b >= 0; b--) {
    acc += hist[b];
    if (acc >= maxCount) {
      cutoffBin = b;
      break;
    }
  }

  let write = 0;
  for (let i = 0; i < n && write < maxCount; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor((logScores[i] - minLog) * invRange)));
    if (b > cutoffBin) {
      kept[write++] = i;
    }
  }
  if (write < maxCount) {
    const border: number[] = [];
    for (let i = 0; i < n; i++) {
      const b = Math.min(bins - 1, Math.max(0, Math.floor((logScores[i] - minLog) * invRange)));
      if (b === cutoffBin) border.push(i);
    }
    border.sort((a, b) => logScores[b] - logScores[a]);
    for (let k = 0; k < border.length && write < maxCount; k++) {
      kept[write++] = border[k];
    }
  }
  return kept;
}

export function decimateSplats(
  arrays: SplatArrays,
  maxCount: number = MAX_SPLATS,
): { arrays: SplatArrays; originalCount: number; decimated: boolean } {
  const n = arrays.count;
  if (n <= maxCount) {
    return { arrays, originalCount: n, decimated: false };
  }

  const scores = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const op = safeFinite(arrays.opacities[i], 0);
    const sx = Math.max(1e-6, safeFinite(arrays.scales[i * 3 + 0], 1e-6));
    const sy = Math.max(1e-6, safeFinite(arrays.scales[i * 3 + 1], 1e-6));
    const sz = Math.max(1e-6, safeFinite(arrays.scales[i * 3 + 2], 1e-6));
    scores[i] = Math.max(0, op) * Math.cbrt(sx * sy * sz);
  }

  const kept = selectTopIndicesLogSpace(scores, maxCount);

  const outCount = maxCount;
  const positions = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const sh0 = new Float32Array(outCount * 3);
  const semanticIds = new Uint32Array(outCount);

  const restFloats = arrays.shRest ? Math.floor(arrays.shRest.length / n) : 0;
  const shRest = restFloats > 0 ? new Float32Array(outCount * restFloats) : undefined;
  const packedWords = arrays.shRestPacked ? Math.floor(arrays.shRestPacked.length / n) : 0;
  const shRestPacked = packedWords > 0 ? new Uint32Array(outCount * packedWords) : undefined;

  for (let i = 0; i < outCount; i++) {
    const src = kept[i];
    positions[i * 3 + 0] = safeFinite(arrays.positions[src * 3 + 0], 0);
    positions[i * 3 + 1] = safeFinite(arrays.positions[src * 3 + 1], 0);
    positions[i * 3 + 2] = safeFinite(arrays.positions[src * 3 + 2], 0);
    scales[i * 3 + 0] = Math.max(1e-5, safeFinite(arrays.scales[src * 3 + 0], 0.01));
    scales[i * 3 + 1] = Math.max(1e-5, safeFinite(arrays.scales[src * 3 + 1], 0.01));
    scales[i * 3 + 2] = Math.max(1e-5, safeFinite(arrays.scales[src * 3 + 2], 0.01));
    rotations[i * 4 + 0] = safeFinite(arrays.rotations[src * 4 + 0], 0);
    rotations[i * 4 + 1] = safeFinite(arrays.rotations[src * 4 + 1], 0);
    rotations[i * 4 + 2] = safeFinite(arrays.rotations[src * 4 + 2], 0);
    rotations[i * 4 + 3] = safeFinite(arrays.rotations[src * 4 + 3], 1);
    opacities[i] = Math.min(1, Math.max(0.001, safeFinite(arrays.opacities[src], 0.5)));
    sh0[i * 3 + 0] = safeFinite(arrays.sh0[src * 3 + 0], 0);
    sh0[i * 3 + 1] = safeFinite(arrays.sh0[src * 3 + 1], 0);
    sh0[i * 3 + 2] = safeFinite(arrays.sh0[src * 3 + 2], 0);
    semanticIds[i] = arrays.semanticIds[src];
    if (shRest && arrays.shRest) {
      const dstOff = i * restFloats;
      const srcOff = src * restFloats;
      for (let r = 0; r < restFloats; r++) {
        shRest[dstOff + r] = safeFinite(arrays.shRest[srcOff + r], 0);
      }
    }
    if (shRestPacked && arrays.shRestPacked) {
      const dstOff = i * packedWords;
      const srcOff = src * packedWords;
      for (let w = 0; w < packedWords; w++) {
        shRestPacked[dstOff + w] = arrays.shRestPacked[srcOff + w];
      }
    }
  }

  return {
    arrays: {
      count: outCount,
      shDegree: arrays.shDegree,
      positions,
      scales,
      rotations,
      opacities,
      sh0,
      shRest,
      shRestPacked,
      semanticIds,
      hasAuthoredSemantics: arrays.hasAuthoredSemantics,
      colorSpace: arrays.colorSpace,
    },
    originalCount: n,
    decimated: true,
  };
}

function findAsciiMarkerByteIndex(bytes: Uint8Array, marker: string, maxScan: number): number {
  const limit = Math.min(bytes.byteLength, maxScan) - marker.length;
  for (let i = 0; i <= limit; i++) {
    let match = true;
    for (let j = 0; j < marker.length; j++) {
      if (bytes[i + j] !== marker.charCodeAt(j)) {
        match = false;
        break;
      }
    }
    if (match) return i;
  }
  return -1;
}

function applyWorldTransform(arrays: SplatArrays, meta?: MetaJson): void {
  const wt = meta?.worldTransform;
  if (!wt) return;
  const scale = safeFinite(wt.scale ?? 1, 1);
  const absScale = Math.abs(scale);
  const euler = wt.rotationEulerDeg ?? [0, 0, 0];
  const trans = wt.translation ?? [0, 0, 0];
  const qRot = quatFromEulerDeg(euler[0], euler[1], euler[2]);
  const pos = arrays.positions;
  const scl = arrays.scales;
  const rot = arrays.rotations;

  for (let i = 0; i < arrays.count; i++) {
    const p3 = i * 3;
    const r4 = i * 4;
    const p: Vec3 = [pos[p3 + 0] * scale, pos[p3 + 1] * scale, pos[p3 + 2] * scale];
    const rp = quatRotateVec3(qRot, p);
    pos[p3 + 0] = rp[0] + trans[0];
    pos[p3 + 1] = rp[1] + trans[1];
    pos[p3 + 2] = rp[2] + trans[2];

    scl[p3 + 0] *= absScale;
    scl[p3 + 1] *= absScale;
    scl[p3 + 2] *= absScale;

    const q = quatNormalize(
      quatMultiply(qRot, [rot[r4 + 0], rot[r4 + 1], rot[r4 + 2], rot[r4 + 3]]),
    );
    rot[r4 + 0] = q[0];
    rot[r4 + 1] = q[1];
    rot[r4 + 2] = q[2];
    rot[r4 + 3] = q[3];
  }
}

export function parseMetaJson(text: string): MetaJson {
  const raw = JSON.parse(text) as MetaJson;
  if (typeof raw !== 'object' || raw === null) {
    throw new Error('Invalid .meta.json: expected JSON object');
  }
  return raw;
}

function parsePlyHeader(bytes: Uint8Array, totalByteLength: number): ParsedPlyHeader {
  const endMarkerByte = findAsciiMarkerByteIndex(bytes, 'end_header', 65536);
  if (endMarkerByte === -1) {
    throw new Error('Invalid PLY file: missing end_header');
  }
  let dataStart = endMarkerByte + 'end_header'.length;
  if (dataStart < bytes.byteLength && bytes[dataStart] === 13) dataStart++;
  if (dataStart < bytes.byteLength && bytes[dataStart] === 10) dataStart++;

  const headerText = new TextDecoder().decode(bytes.subarray(0, endMarkerByte));
  const headerLines = headerText.split(/\r?\n/);
  let isBinary = false;
  let vertexCount = 0;
  let inVertexElement = false;
  const props: PlyProp[] = [];
  let stride = 0;

  for (const rawLine of headerLines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('comment')) continue;
    const parts = line.split(/\s+/);
    if (parts[0] === 'format') {
      isBinary = parts[1] === 'binary_little_endian';
      if (!isBinary) {
        throw new Error(`Unsupported PLY format "${parts[1]}": expected binary_little_endian`);
      }
    } else if (parts[0] === 'element') {
      inVertexElement = parts[1] === 'vertex';
      if (inVertexElement) {
        vertexCount = parseInt(parts[2], 10);
      }
    } else if (parts[0] === 'property' && inVertexElement) {
      const type = parts[1];
      const name = parts[2];
      const size = PLY_TYPE_SIZE[type];
      if (!size) {
        throw new Error(`Unsupported PLY property type: ${type}`);
      }
      props.push({ name, type, offset: stride, size });
      stride += size;
    }
  }

  if (vertexCount <= 0 || stride <= 0) {
    throw new Error('PLY file contains no vertices');
  }
  if (dataStart + vertexCount * stride > totalByteLength) {
    throw new Error(
      `Truncated PLY file: expected ${dataStart + vertexCount * stride} bytes, got ${totalByteLength}`,
    );
  }

  const propMap = new Map<string, PlyProp>();
  for (const p of props) propMap.set(p.name, p);

  for (const r of ['x', 'y', 'z']) {
    if (!propMap.has(r)) throw new Error(`PLY missing required property "${r}"`);
  }

  let restCount = 0;
  while (propMap.has(`f_rest_${restCount}`)) restCount++;
  const shDegree: 0 | 1 | 2 | 3 =
    restCount >= 45 ? 3 : restCount >= 24 ? 2 : restCount >= 9 ? 1 : 0;
  const usedRest = shDegree === 3 ? 45 : shDegree === 2 ? 24 : shDegree === 1 ? 9 : 0;

  const semanticProp = propMap.get('semantic_id') ?? propMap.get('label') ?? propMap.get('class_id');
  const pX = propMap.get('x')!;
  const pY = propMap.get('y')!;
  const pZ = propMap.get('z')!;
  const pDc0 = propMap.get('f_dc_0');
  const pDc1 = propMap.get('f_dc_1');
  const pDc2 = propMap.get('f_dc_2');
  const pRed = propMap.get('red');
  const pGreen = propMap.get('green');
  const pBlue = propMap.get('blue');
  const pOp = propMap.get('opacity');
  const pS0 = propMap.get('scale_0');
  const pS1 = propMap.get('scale_1');
  const pS2 = propMap.get('scale_2');
  const pR0 = propMap.get('rot_0');
  const pR1 = propMap.get('rot_1');
  const pR2 = propMap.get('rot_2');
  const pR3 = propMap.get('rot_3');

  const restProps: PlyProp[] = [];
  for (let r = 0; r < usedRest; r++) {
    restProps.push(propMap.get(`f_rest_${r}`)!);
  }

  const floatCandidates: Array<PlyProp | undefined> = [
    pX, pY, pZ, pDc0, pDc1, pDc2, pOp, pS0, pS1, pS2, pR0, pR1, pR2, pR3, ...restProps,
  ];
  const allUsedAreFloat32 =
    Boolean(pDc0 && pDc1 && pDc2) &&
    !semanticProp &&
    floatCandidates.every((p) => !p || isFloat32Type(p.type));

  return {
    dataStart,
    vertexCount,
    stride,
    shDegree,
    usedRest,
    hasAuthoredSemantics: semanticProp !== undefined,
    pX,
    pY,
    pZ,
    pDc0,
    pDc1,
    pDc2,
    pRed,
    pGreen,
    pBlue,
    pOp,
    pS0,
    pS1,
    pS2,
    pR0,
    pR1,
    pR2,
    pR3,
    semanticProp,
    restProps,
    allUsedAreFloat32,
  };
}

function decodePlyVertexRange(
  view: DataView,
  header: ParsedPlyHeader,
  outStart: number,
  count: number,
  positions: Float32Array,
  scales: Float32Array,
  rotations: Float32Array,
  opacities: Float32Array,
  sh0: Float32Array,
  semanticIds: Uint32Array,
  shRest: Float32Array | undefined,
  shRestPacked: Uint32Array | undefined,
  indexMap?: Uint32Array,
  indexMapOffset = 0,
): void {
  const {
    stride,
    shDegree,
    usedRest,
    pX, pY, pZ,
    pDc0, pDc1, pDc2,
    pRed, pGreen, pBlue,
    pOp, pS0, pS1, pS2,
    pR0, pR1, pR2, pR3,
    semanticProp,
    restProps,
    allUsedAreFloat32,
  } = header;

  const wordsPerSplat = shRestWordsPerSplat(shDegree);
  const perChan = usedRest > 0 ? usedRest / 3 : 0;
  const tmpSh = wordsPerSplat > 0 ? new Float32Array(wordsPerSplat * 2) : null;

  // Fast path: 99.9% of INRIA / Polycam / Postshot / Nerfstudio binary PLY files (all float32)
  if (allUsedAreFloat32 && !indexMap && view.byteOffset % 4 === 0 && stride % 4 === 0) {
    const f32 = new Float32Array(view.buffer, view.byteOffset, Math.floor(view.byteLength / 4));
    const strideW = stride >>> 2;
    const oX = pX.offset >>> 2;
    const oY = pY.offset >>> 2;
    const oZ = pZ.offset >>> 2;
    const oDc0 = pDc0!.offset >>> 2;
    const oDc1 = pDc1!.offset >>> 2;
    const oDc2 = pDc2!.offset >>> 2;
    const oOp = pOp ? pOp.offset >>> 2 : -1;
    const oS0 = pS0 ? pS0.offset >>> 2 : -1;
    const oS1 = pS1 ? pS1.offset >>> 2 : -1;
    const oS2 = pS2 ? pS2.offset >>> 2 : -1;
    const oR0 = pR0 ? pR0.offset >>> 2 : -1;
    const oR1 = pR1 ? pR1.offset >>> 2 : -1;
    const oR2 = pR2 ? pR2.offset >>> 2 : -1;
    const oR3 = pR3 ? pR3.offset >>> 2 : -1;
    const restOffW = new Int32Array(usedRest);
    for (let r = 0; r < usedRest; r++) restOffW[r] = restProps[r].offset >>> 2;

    for (let i = 0; i < count; i++) {
      const dst = outStart + i;
      const dst3 = dst * 3;
      const dst4 = dst * 4;
      const base = i * strideW;

      const x = f32[base + oX];
      const y = f32[base + oY];
      const z = f32[base + oZ];
      positions[dst3 + 0] = Number.isFinite(x) ? x : 0;
      positions[dst3 + 1] = Number.isFinite(y) ? y : 0;
      positions[dst3 + 2] = Number.isFinite(z) ? z : 0;

      const d0 = f32[base + oDc0];
      const d1 = f32[base + oDc1];
      const d2 = f32[base + oDc2];
      sh0[dst3 + 0] = Number.isFinite(d0) ? d0 : 0;
      sh0[dst3 + 1] = Number.isFinite(d1) ? d1 : 0;
      sh0[dst3 + 2] = Number.isFinite(d2) ? d2 : 0;

      if (usedRest > 0) {
        if (shRest) {
          const sBase = dst * usedRest;
          for (let r = 0; r < usedRest; r++) {
            const rv = f32[base + restOffW[r]];
            shRest[sBase + r] = Number.isFinite(rv) ? rv : 0;
          }
        }
        if (shRestPacked && tmpSh) {
          for (let k = 0; k < perChan; k++) {
            const rv = f32[base + restOffW[k]];
            const gv = f32[base + restOffW[perChan + k]];
            const bv = f32[base + restOffW[2 * perChan + k]];
            tmpSh[k * 3 + 0] = Number.isFinite(rv) ? rv : 0;
            tmpSh[k * 3 + 1] = Number.isFinite(gv) ? gv : 0;
            tmpSh[k * 3 + 2] = Number.isFinite(bv) ? bv : 0;
          }
          if (usedRest < tmpSh.length) tmpSh[usedRest] = 0;
          const pBase = dst * wordsPerSplat;
          for (let w = 0; w < wordsPerSplat; w++) {
            shRestPacked[pBase + w] = packHalf2x16(tmpSh[w * 2], tmpSh[w * 2 + 1]);
          }
        }
      }

      const opRaw = oOp >= 0 ? f32[base + oOp] : 2.0;
      const opLogit = Number.isFinite(opRaw) ? opRaw : 0;
      opacities[dst] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, opLogit))));

      const s0Raw = oS0 >= 0 ? f32[base + oS0] : -3.5;
      const s1Raw = oS1 >= 0 ? f32[base + oS1] : -3.5;
      const s2Raw = oS2 >= 0 ? f32[base + oS2] : -3.5;
      scales[dst3 + 0] = Math.exp(Math.max(-12, Math.min(4, Number.isFinite(s0Raw) ? s0Raw : -3.5)));
      scales[dst3 + 1] = Math.exp(Math.max(-12, Math.min(4, Number.isFinite(s1Raw) ? s1Raw : -3.5)));
      scales[dst3 + 2] = Math.exp(Math.max(-12, Math.min(4, Number.isFinite(s2Raw) ? s2Raw : -3.5)));

      const rwRaw = oR0 >= 0 ? f32[base + oR0] : 1;
      const rxRaw = oR1 >= 0 ? f32[base + oR1] : 0;
      const ryRaw = oR2 >= 0 ? f32[base + oR2] : 0;
      const rzRaw = oR3 >= 0 ? f32[base + oR3] : 0;
      const rw = Number.isFinite(rwRaw) ? rwRaw : 1;
      const rx = Number.isFinite(rxRaw) ? rxRaw : 0;
      const ry = Number.isFinite(ryRaw) ? ryRaw : 0;
      const rz = Number.isFinite(rzRaw) ? rzRaw : 0;
      const len = Math.hypot(rx, ry, rz, rw);
      if (len > 1e-8) {
        const inv = 1 / len;
        rotations[dst4 + 0] = rx * inv;
        rotations[dst4 + 1] = ry * inv;
        rotations[dst4 + 2] = rz * inv;
        rotations[dst4 + 3] = rw * inv;
      } else {
        rotations[dst4 + 0] = 0;
        rotations[dst4 + 1] = 0;
        rotations[dst4 + 2] = 0;
        rotations[dst4 + 3] = 1;
      }
    }
    return;
  }

  // Generic path: supports mixed property types, semantic_id, RGB properties, and indexed selection
  for (let i = 0; i < count; i++) {
    const srcIdx = indexMap ? indexMap[indexMapOffset + i] : i;
    const dst = outStart + i;
    const dst3 = dst * 3;
    const dst4 = dst * 4;
    const base = srcIdx * stride;

    positions[dst3 + 0] = safeFinite(readPlyValue(view, base + pX.offset, pX.type), 0);
    positions[dst3 + 1] = safeFinite(readPlyValue(view, base + pY.offset, pY.type), 0);
    positions[dst3 + 2] = safeFinite(readPlyValue(view, base + pZ.offset, pZ.type), 0);

    if (pDc0 && pDc1 && pDc2) {
      sh0[dst3 + 0] = safeFinite(readPlyValue(view, base + pDc0.offset, pDc0.type), 0);
      sh0[dst3 + 1] = safeFinite(readPlyValue(view, base + pDc1.offset, pDc1.type), 0);
      sh0[dst3 + 2] = safeFinite(readPlyValue(view, base + pDc2.offset, pDc2.type), 0);
    } else if (pRed && pGreen && pBlue) {
      const div =
        pRed.type === 'float' || pRed.type === 'float32' || pRed.type === 'double' || pRed.type === 'float64'
          ? 1
          : 255;
      sh0[dst3 + 0] = (safeFinite(readPlyValue(view, base + pRed.offset, pRed.type), 0.5 * div) / div - 0.5) / SH_C0;
      sh0[dst3 + 1] = (safeFinite(readPlyValue(view, base + pGreen.offset, pGreen.type), 0.5 * div) / div - 0.5) / SH_C0;
      sh0[dst3 + 2] = (safeFinite(readPlyValue(view, base + pBlue.offset, pBlue.type), 0.5 * div) / div - 0.5) / SH_C0;
    }

    if (usedRest > 0) {
      if (shRest) {
        const sBase = dst * usedRest;
        for (let r = 0; r < usedRest; r++) {
          shRest[sBase + r] = safeFinite(readPlyValue(view, base + restProps[r].offset, restProps[r].type), 0);
        }
      }
      if (shRestPacked && tmpSh) {
        for (let k = 0; k < perChan; k++) {
          tmpSh[k * 3 + 0] = safeFinite(readPlyValue(view, base + restProps[k].offset, restProps[k].type), 0);
          tmpSh[k * 3 + 1] = safeFinite(
            readPlyValue(view, base + restProps[perChan + k].offset, restProps[perChan + k].type),
            0,
          );
          tmpSh[k * 3 + 2] = safeFinite(
            readPlyValue(view, base + restProps[2 * perChan + k].offset, restProps[2 * perChan + k].type),
            0,
          );
        }
        if (usedRest < tmpSh.length) tmpSh[usedRest] = 0;
        const pBase = dst * wordsPerSplat;
        for (let w = 0; w < wordsPerSplat; w++) {
          shRestPacked[pBase + w] = packHalf2x16(tmpSh[w * 2], tmpSh[w * 2 + 1]);
        }
      }
    }

    const opLogit = pOp ? safeFinite(readPlyValue(view, base + pOp.offset, pOp.type), 0) : 2.0;
    opacities[dst] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, opLogit))));

    const ls0 = pS0 ? safeFinite(readPlyValue(view, base + pS0.offset, pS0.type), -3.5) : -3.5;
    const ls1 = pS1 ? safeFinite(readPlyValue(view, base + pS1.offset, pS1.type), -3.5) : -3.5;
    const ls2 = pS2 ? safeFinite(readPlyValue(view, base + pS2.offset, pS2.type), -3.5) : -3.5;
    scales[dst3 + 0] = Math.exp(Math.max(-12, Math.min(4, ls0)));
    scales[dst3 + 1] = Math.exp(Math.max(-12, Math.min(4, ls1)));
    scales[dst3 + 2] = Math.exp(Math.max(-12, Math.min(4, ls2)));

    const rw = pR0 ? safeFinite(readPlyValue(view, base + pR0.offset, pR0.type), 1) : 1;
    const rx = pR1 ? safeFinite(readPlyValue(view, base + pR1.offset, pR1.type), 0) : 0;
    const ry = pR2 ? safeFinite(readPlyValue(view, base + pR2.offset, pR2.type), 0) : 0;
    const rz = pR3 ? safeFinite(readPlyValue(view, base + pR3.offset, pR3.type), 0) : 0;
    const len = Math.hypot(rx, ry, rz, rw);
    if (len > 1e-8) {
      const inv = 1 / len;
      rotations[dst4 + 0] = rx * inv;
      rotations[dst4 + 1] = ry * inv;
      rotations[dst4 + 2] = rz * inv;
      rotations[dst4 + 3] = rw * inv;
    } else {
      rotations[dst4 + 0] = 0;
      rotations[dst4 + 1] = 0;
      rotations[dst4 + 2] = 0;
      rotations[dst4 + 3] = 1;
    }

    if (semanticProp) {
      const rawSem = Math.floor(safeFinite(readPlyValue(view, base + semanticProp.offset, semanticProp.type), 0));
      semanticIds[dst] = Math.max(0, Math.min(63, rawSem));
    }
  }
}

export function parsePlyBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): SceneData {
  const bytes = new Uint8Array(buffer);
  const header = parsePlyHeader(bytes, buffer.byteLength);
  const hwMax = options?.maxBufferBytes
    ? computeHardwareMaxSplats(options.maxBufferBytes, options.maxBufferBytes, header.shDegree)
    : MAX_SPLATS;
  const maxSplats = Math.max(1, options?.maxSplats ?? hwMax);
  const view = new DataView(buffer, header.dataStart);

  let selectedIndices: Uint32Array | null = null;
  const notices: LoadNotice[] = [];
  if (header.vertexCount > maxSplats) {
    const scores = new Float32Array(header.vertexCount);
    const { stride, pOp, pS0, pS1, pS2 } = header;
    for (let i = 0; i < header.vertexCount; i++) {
      const base = i * stride;
      const opLogit = pOp ? safeFinite(readPlyValue(view, base + pOp.offset, pOp.type), -10) : 2.0;
      const op = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, opLogit))));
      const ls0 = pS0 ? safeFinite(readPlyValue(view, base + pS0.offset, pS0.type), -8) : -3.5;
      const ls1 = pS1 ? safeFinite(readPlyValue(view, base + pS1.offset, pS1.type), -8) : -3.5;
      const ls2 = pS2 ? safeFinite(readPlyValue(view, base + pS2.offset, pS2.type), -8) : -3.5;
      const s0 = Math.exp(Math.max(-12, Math.min(4, ls0)));
      const s1 = Math.exp(Math.max(-12, Math.min(4, ls1)));
      const s2 = Math.exp(Math.max(-12, Math.min(4, ls2)));
      scores[i] = op * Math.cbrt(s0 * s1 * s2);
    }
    selectedIndices = selectTopIndicesLogSpace(scores, maxSplats);
    notices.push({
      level: 'warning',
      message: `超出 GPU 缓冲上限，已按显著度抽稀：${(header.vertexCount / 10_000).toFixed(1)} 万 → ${(maxSplats / 10_000).toFixed(1)} 万高斯`,
    });
  }

  const outCount = selectedIndices ? selectedIndices.length : header.vertexCount;
  const positions = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const sh0 = new Float32Array(outCount * 3);
  const semanticIds = new Uint32Array(outCount);

  const wordsPerSplat = shRestWordsPerSplat(header.shDegree);
  const shRest =
    header.usedRest > 0 && outCount <= LEGACY_SH_FLOAT_THRESHOLD
      ? new Float32Array(outCount * header.usedRest)
      : undefined;
  const shRestPacked = wordsPerSplat > 0 ? new Uint32Array(outCount * wordsPerSplat) : undefined;

  decodePlyVertexRange(
    view,
    header,
    0,
    outCount,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    semanticIds,
    shRest,
    shRestPacked,
    selectedIndices ?? undefined,
    0,
  );

  const arrays: SplatArrays = {
    count: outCount,
    shDegree: header.shDegree,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    shRest,
    shRestPacked,
    semanticIds,
    hasAuthoredSemantics: header.hasAuthoredSemantics,
    colorSpace: 'srgb',
  };

  applyWorldTransform(arrays, meta);
  const scene = onboardRawSplats(arrays, fileName, meta);
  scene.notices.unshift(...notices);
  return scene;
}

const yieldFrame = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

/**
 * Streaming chunked binary PLY loader (32 MB slices) for 1M-3M+ ultra-large .ply files.
 * Never holds the entire raw 500MB-1.2GB file in memory alongside decoded TypedArrays.
 */
export async function parsePlyFile(
  file: File,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): Promise<SceneData> {
  const headerSlice = await file.slice(0, Math.min(file.size, 65536)).arrayBuffer();
  const header = parsePlyHeader(new Uint8Array(headerSlice), file.size);
  const hwMax = options?.maxBufferBytes
    ? computeHardwareMaxSplats(options.maxBufferBytes, options.maxBufferBytes, header.shDegree)
    : MAX_SPLATS;
  const maxSplats = Math.max(1, options?.maxSplats ?? hwMax);

  // If file fits within hardware limit (1M-3M+ default!), stream decode 100% full resolution!
  if (header.vertexCount <= maxSplats) {
    const outCount = header.vertexCount;
    const positions = new Float32Array(outCount * 3);
    const scales = new Float32Array(outCount * 3);
    const rotations = new Float32Array(outCount * 4);
    const opacities = new Float32Array(outCount);
    const sh0 = new Float32Array(outCount * 3);
    const semanticIds = new Uint32Array(outCount);

    const wordsPerSplat = shRestWordsPerSplat(header.shDegree);
    const shRest =
      header.usedRest > 0 && outCount <= LEGACY_SH_FLOAT_THRESHOLD
        ? new Float32Array(outCount * header.usedRest)
        : undefined;
    const shRestPacked = wordsPerSplat > 0 ? new Uint32Array(outCount * wordsPerSplat) : undefined;

    const targetChunkBytes = 32 * 1024 * 1024;
    const vertsPerChunk = Math.max(4096, Math.floor(targetChunkBytes / header.stride));

    for (let start = 0; start < outCount; start += vertsPerChunk) {
      const count = Math.min(vertsPerChunk, outCount - start);
      const byteStart = header.dataStart + start * header.stride;
      const byteEnd = byteStart + count * header.stride;
      const chunkBuf = await file.slice(byteStart, byteEnd).arrayBuffer();
      const chunkView = new DataView(chunkBuf);

      decodePlyVertexRange(
        chunkView,
        header,
        start,
        count,
        positions,
        scales,
        rotations,
        opacities,
        sh0,
        semanticIds,
        shRest,
        shRestPacked,
      );

      const loaded = start + count;
      options?.onProgress?.(Math.round((loaded / outCount) * 100), loaded, outCount);
      if (loaded < outCount) {
        await yieldFrame();
      }
    }

    const arrays: SplatArrays = {
      count: outCount,
      shDegree: header.shDegree,
      positions,
      scales,
      rotations,
      opacities,
      sh0,
      shRest,
      shRestPacked,
      semanticIds,
      hasAuthoredSemantics: header.hasAuthoredSemantics,
      colorSpace: 'srgb',
    };

    applyWorldTransform(arrays, meta);
    return onboardRawSplats(arrays, file.name, meta);
  }

  // Only if strictly exceeding GPU hardware limit, fall back to importance decimation
  const buf = await file.arrayBuffer();
  return parsePlyBuffer(buf, file.name, meta, options);
}

function decodeSplatRange(
  view: DataView,
  outStart: number,
  count: number,
  positions: Float32Array,
  scales: Float32Array,
  rotations: Float32Array,
  opacities: Float32Array,
  sh0: Float32Array,
  indexMap?: Uint32Array,
): void {
  for (let i = 0; i < count; i++) {
    const srcIdx = indexMap ? indexMap[i] : i;
    const dst = outStart + i;
    const dst3 = dst * 3;
    const dst4 = dst * 4;
    const o = srcIdx * 32;

    positions[dst3 + 0] = safeFinite(view.getFloat32(o + 0, true), 0);
    positions[dst3 + 1] = safeFinite(view.getFloat32(o + 4, true), 0);
    positions[dst3 + 2] = safeFinite(view.getFloat32(o + 8, true), 0);

    scales[dst3 + 0] = Math.max(1e-5, safeFinite(view.getFloat32(o + 12, true), 0.01));
    scales[dst3 + 1] = Math.max(1e-5, safeFinite(view.getFloat32(o + 16, true), 0.01));
    scales[dst3 + 2] = Math.max(1e-5, safeFinite(view.getFloat32(o + 20, true), 0.01));

    const r = view.getUint8(o + 24) / 255;
    const g = view.getUint8(o + 25) / 255;
    const b = view.getUint8(o + 26) / 255;
    const a = view.getUint8(o + 27) / 255;
    sh0[dst3 + 0] = (r - 0.5) / SH_C0;
    sh0[dst3 + 1] = (g - 0.5) / SH_C0;
    sh0[dst3 + 2] = (b - 0.5) / SH_C0;
    opacities[dst] = Math.max(0.001, a);

    const rw = (view.getUint8(o + 28) - 128) / 128;
    const rx = (view.getUint8(o + 29) - 128) / 128;
    const ry = (view.getUint8(o + 30) - 128) / 128;
    const rz = (view.getUint8(o + 31) - 128) / 128;
    const len = Math.hypot(rx, ry, rz, rw);
    if (len > 1e-8) {
      const inv = 1 / len;
      rotations[dst4 + 0] = rx * inv;
      rotations[dst4 + 1] = ry * inv;
      rotations[dst4 + 2] = rz * inv;
      rotations[dst4 + 3] = rw * inv;
    } else {
      rotations[dst4 + 0] = 0;
      rotations[dst4 + 1] = 0;
      rotations[dst4 + 2] = 0;
      rotations[dst4 + 3] = 1;
    }
  }
}

export function parseSplatBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): SceneData {
  const totalCount = Math.floor(buffer.byteLength / 32);
  if (totalCount <= 0) {
    throw new Error('Invalid .splat file: too small');
  }
  const hwMax = options?.maxBufferBytes
    ? computeHardwareMaxSplats(options.maxBufferBytes, options.maxBufferBytes, 0)
    : MAX_SPLATS;
  const maxSplats = Math.max(1, options?.maxSplats ?? hwMax);
  const view = new DataView(buffer);

  let selectedIndices: Uint32Array | null = null;
  const notices: LoadNotice[] = [];
  if (totalCount > maxSplats) {
    const scores = new Float32Array(totalCount);
    for (let i = 0; i < totalCount; i++) {
      const o = i * 32;
      const sx = Math.max(1e-5, safeFinite(view.getFloat32(o + 12, true), 0.01));
      const sy = Math.max(1e-5, safeFinite(view.getFloat32(o + 16, true), 0.01));
      const sz = Math.max(1e-5, safeFinite(view.getFloat32(o + 20, true), 0.01));
      const a = Math.max(0.001, view.getUint8(o + 27) / 255);
      scores[i] = a * Math.cbrt(sx * sy * sz);
    }
    selectedIndices = selectTopIndicesLogSpace(scores, maxSplats);
    notices.push({
      level: 'warning',
      message: `超出 GPU 缓冲上限，已按显著度抽稀：${(totalCount / 10_000).toFixed(1)} 万 → ${(maxSplats / 10_000).toFixed(1)} 万高斯`,
    });
  }

  const outCount = selectedIndices ? selectedIndices.length : totalCount;
  const positions = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const sh0 = new Float32Array(outCount * 3);
  const semanticIds = new Uint32Array(outCount);

  decodeSplatRange(
    view,
    0,
    outCount,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    selectedIndices ?? undefined,
  );

  const arrays: SplatArrays = {
    count: outCount,
    shDegree: 0,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    semanticIds,
    hasAuthoredSemantics: false,
    colorSpace: 'srgb',
  };

  applyWorldTransform(arrays, meta);
  const scene = onboardRawSplats(arrays, fileName, meta);
  scene.notices.unshift(...notices);
  return scene;
}

export async function parseSplatFile(
  file: File,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): Promise<SceneData> {
  const totalCount = Math.floor(file.size / 32);
  if (totalCount <= 0) {
    throw new Error('Invalid .splat file: too small');
  }
  const hwMax = options?.maxBufferBytes
    ? computeHardwareMaxSplats(options.maxBufferBytes, options.maxBufferBytes, 0)
    : MAX_SPLATS;
  const maxSplats = Math.max(1, options?.maxSplats ?? hwMax);
  if (totalCount > maxSplats) {
    const buf = await file.arrayBuffer();
    return parseSplatBuffer(buf, file.name, meta, options);
  }

  const positions = new Float32Array(totalCount * 3);
  const scales = new Float32Array(totalCount * 3);
  const rotations = new Float32Array(totalCount * 4);
  const opacities = new Float32Array(totalCount);
  const sh0 = new Float32Array(totalCount * 3);
  const semanticIds = new Uint32Array(totalCount);

  const vertsPerChunk = 1_048_576; // 32 MB per slice
  for (let start = 0; start < totalCount; start += vertsPerChunk) {
    const count = Math.min(vertsPerChunk, totalCount - start);
    const chunkBuf = await file.slice(start * 32, (start + count) * 32).arrayBuffer();
    decodeSplatRange(
      new DataView(chunkBuf),
      start,
      count,
      positions,
      scales,
      rotations,
      opacities,
      sh0,
    );
    const loaded = start + count;
    options?.onProgress?.(Math.round((loaded / totalCount) * 100), loaded, totalCount);
    if (loaded < totalCount) {
      await yieldFrame();
    }
  }

  const arrays: SplatArrays = {
    count: totalCount,
    shDegree: 0,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    semanticIds,
    hasAuthoredSemantics: false,
    colorSpace: 'srgb',
  };
  applyWorldTransform(arrays, meta);
  return onboardRawSplats(arrays, file.name, meta);
}
