import { SH_C0 } from '../math/sh';
import { quatFromEulerDeg, quatMultiply, quatNormalize, quatRotateVec3, type Vec3 } from '../math/vec';
import { onboardRawSplats } from './autoOnboarding';
import type { LoadNotice, MetaJson, SceneData, SplatArrays } from './types';

export const MAX_SPLATS = 300_000;

interface PlyProp {
  name: string;
  type: string;
  offset: number;
  size: number;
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
      semanticIds,
      hasAuthoredSemantics: arrays.hasAuthoredSemantics,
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
  const euler = wt.rotationEulerDeg ?? [0, 0, 0];
  const trans = wt.translation ?? [0, 0, 0];
  const qRot = quatFromEulerDeg(euler[0], euler[1], euler[2]);

  for (let i = 0; i < arrays.count; i++) {
    const p: Vec3 = [
      arrays.positions[i * 3 + 0] * scale,
      arrays.positions[i * 3 + 1] * scale,
      arrays.positions[i * 3 + 2] * scale,
    ];
    const rp = quatRotateVec3(qRot, p);
    arrays.positions[i * 3 + 0] = rp[0] + trans[0];
    arrays.positions[i * 3 + 1] = rp[1] + trans[1];
    arrays.positions[i * 3 + 2] = rp[2] + trans[2];

    arrays.scales[i * 3 + 0] *= Math.abs(scale);
    arrays.scales[i * 3 + 1] *= Math.abs(scale);
    arrays.scales[i * 3 + 2] *= Math.abs(scale);

    const q = quatNormalize(
      quatMultiply(qRot, [
        arrays.rotations[i * 4 + 0],
        arrays.rotations[i * 4 + 1],
        arrays.rotations[i * 4 + 2],
        arrays.rotations[i * 4 + 3],
      ]),
    );
    arrays.rotations[i * 4 + 0] = q[0];
    arrays.rotations[i * 4 + 1] = q[1];
    arrays.rotations[i * 4 + 2] = q[2];
    arrays.rotations[i * 4 + 3] = q[3];
  }
}

export function parseMetaJson(text: string): MetaJson {
  const raw = JSON.parse(text) as MetaJson;
  if (typeof raw !== 'object' || raw === null) {
    throw new Error('Invalid .meta.json: expected JSON object');
  }
  return raw;
}

export function parsePlyBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
): SceneData {
  const bytes = new Uint8Array(buffer);
  const endMarkerByte = findAsciiMarkerByteIndex(bytes, 'end_header', 32768);
  if (endMarkerByte === -1) {
    throw new Error('Invalid PLY file: missing end_header');
  }
  let dataStart = endMarkerByte + 'end_header'.length;
  if (dataStart < bytes.byteLength && bytes[dataStart] === 13) dataStart++; // \r
  if (dataStart < bytes.byteLength && bytes[dataStart] === 10) dataStart++; // \n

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
  if (dataStart + vertexCount * stride > buffer.byteLength) {
    throw new Error(
      `Truncated PLY file: expected ${dataStart + vertexCount * stride} bytes, got ${buffer.byteLength}`,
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
  const hasAuthoredSemantics = semanticProp !== undefined;

  const view = new DataView(buffer, dataStart);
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

  // Pre-select indices directly from DataView when > MAX_SPLATS to avoid 500MB+ SH3 OOM spikes
  let selectedIndices: Uint32Array | null = null;
  const notices: LoadNotice[] = [];
  if (vertexCount > MAX_SPLATS) {
    const scores = new Float32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) {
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
    selectedIndices = selectTopIndicesLogSpace(scores, MAX_SPLATS);
    notices.push({
      level: 'warning',
      message: `已自动抽稀：${(vertexCount / 10000).toFixed(1)} 万 → ${(MAX_SPLATS / 10000).toFixed(0)} 万高斯（保障 WebGPU 60 FPS 与默认 128 MB 缓冲兼容）`,
    });
  }

  const outCount = selectedIndices ? selectedIndices.length : vertexCount;
  const positions = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const sh0 = new Float32Array(outCount * 3);
  const shRest = usedRest > 0 ? new Float32Array(outCount * usedRest) : undefined;
  const semanticIds = new Uint32Array(outCount);

  for (let i = 0; i < outCount; i++) {
    const srcIdx = selectedIndices ? selectedIndices[i] : i;
    const base = srcIdx * stride;
    positions[i * 3 + 0] = safeFinite(readPlyValue(view, base + pX.offset, pX.type), 0);
    positions[i * 3 + 1] = safeFinite(readPlyValue(view, base + pY.offset, pY.type), 0);
    positions[i * 3 + 2] = safeFinite(readPlyValue(view, base + pZ.offset, pZ.type), 0);

    if (pDc0 && pDc1 && pDc2) {
      sh0[i * 3 + 0] = safeFinite(readPlyValue(view, base + pDc0.offset, pDc0.type), 0);
      sh0[i * 3 + 1] = safeFinite(readPlyValue(view, base + pDc1.offset, pDc1.type), 0);
      sh0[i * 3 + 2] = safeFinite(readPlyValue(view, base + pDc2.offset, pDc2.type), 0);
    } else if (pRed && pGreen && pBlue) {
      const div = pRed.type === 'float' || pRed.type === 'float32' || pRed.type === 'double' || pRed.type === 'float64' ? 1 : 255;
      sh0[i * 3 + 0] = (safeFinite(readPlyValue(view, base + pRed.offset, pRed.type), 0.5 * div) / div - 0.5) / SH_C0;
      sh0[i * 3 + 1] = (safeFinite(readPlyValue(view, base + pGreen.offset, pGreen.type), 0.5 * div) / div - 0.5) / SH_C0;
      sh0[i * 3 + 2] = (safeFinite(readPlyValue(view, base + pBlue.offset, pBlue.type), 0.5 * div) / div - 0.5) / SH_C0;
    }

    if (shRest) {
      const dst = i * usedRest;
      for (let r = 0; r < usedRest; r++) {
        shRest[dst + r] = safeFinite(readPlyValue(view, base + restProps[r].offset, restProps[r].type), 0);
      }
    }

    const opLogit = pOp ? safeFinite(readPlyValue(view, base + pOp.offset, pOp.type), 0) : 2.0;
    opacities[i] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, opLogit))));

    const ls0 = pS0 ? safeFinite(readPlyValue(view, base + pS0.offset, pS0.type), -3.5) : -3.5;
    const ls1 = pS1 ? safeFinite(readPlyValue(view, base + pS1.offset, pS1.type), -3.5) : -3.5;
    const ls2 = pS2 ? safeFinite(readPlyValue(view, base + pS2.offset, pS2.type), -3.5) : -3.5;
    scales[i * 3 + 0] = Math.exp(Math.max(-12, Math.min(4, ls0)));
    scales[i * 3 + 1] = Math.exp(Math.max(-12, Math.min(4, ls1)));
    scales[i * 3 + 2] = Math.exp(Math.max(-12, Math.min(4, ls2)));

    // INRIA PLY stores quaternion as (rot_0=w, rot_1=x, rot_2=y, rot_3=z)
    const rw = pR0 ? safeFinite(readPlyValue(view, base + pR0.offset, pR0.type), 1) : 1;
    const rx = pR1 ? safeFinite(readPlyValue(view, base + pR1.offset, pR1.type), 0) : 0;
    const ry = pR2 ? safeFinite(readPlyValue(view, base + pR2.offset, pR2.type), 0) : 0;
    const rz = pR3 ? safeFinite(readPlyValue(view, base + pR3.offset, pR3.type), 0) : 0;
    const q = quatNormalize([rx, ry, rz, rw]);
    rotations[i * 4 + 0] = q[0];
    rotations[i * 4 + 1] = q[1];
    rotations[i * 4 + 2] = q[2];
    rotations[i * 4 + 3] = q[3];

    if (semanticProp) {
      const rawSem = Math.floor(safeFinite(readPlyValue(view, base + semanticProp.offset, semanticProp.type), 0));
      semanticIds[i] = Math.max(0, Math.min(63, rawSem));
    }
  }

  const arrays: SplatArrays = {
    count: outCount,
    shDegree,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    shRest,
    semanticIds,
    hasAuthoredSemantics,
  };

  applyWorldTransform(arrays, meta);
  const scene = onboardRawSplats(arrays, fileName, meta);
  scene.notices.unshift(...notices);
  return scene;
}

export function parseSplatBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  meta?: MetaJson,
): SceneData {
  const totalCount = Math.floor(buffer.byteLength / 32);
  if (totalCount <= 0) {
    throw new Error('Invalid .splat file: too small');
  }
  const view = new DataView(buffer);

  let selectedIndices: Uint32Array | null = null;
  const notices: LoadNotice[] = [];
  if (totalCount > MAX_SPLATS) {
    const scores = new Float32Array(totalCount);
    for (let i = 0; i < totalCount; i++) {
      const o = i * 32;
      const sx = Math.max(1e-5, safeFinite(view.getFloat32(o + 12, true), 0.01));
      const sy = Math.max(1e-5, safeFinite(view.getFloat32(o + 16, true), 0.01));
      const sz = Math.max(1e-5, safeFinite(view.getFloat32(o + 20, true), 0.01));
      const a = Math.max(0.001, view.getUint8(o + 27) / 255);
      scores[i] = a * Math.cbrt(sx * sy * sz);
    }
    selectedIndices = selectTopIndicesLogSpace(scores, MAX_SPLATS);
    notices.push({
      level: 'warning',
      message: `已自动抽稀：${(totalCount / 10000).toFixed(1)} 万 → ${(MAX_SPLATS / 10000).toFixed(0)} 万高斯（保障 WebGPU 60 FPS 与默认 128 MB 缓冲兼容）`,
    });
  }

  const outCount = selectedIndices ? selectedIndices.length : totalCount;
  const positions = new Float32Array(outCount * 3);
  const scales = new Float32Array(outCount * 3);
  const rotations = new Float32Array(outCount * 4);
  const opacities = new Float32Array(outCount);
  const sh0 = new Float32Array(outCount * 3);
  const semanticIds = new Uint32Array(outCount);

  for (let i = 0; i < outCount; i++) {
    const srcIdx = selectedIndices ? selectedIndices[i] : i;
    const o = srcIdx * 32;
    positions[i * 3 + 0] = safeFinite(view.getFloat32(o + 0, true), 0);
    positions[i * 3 + 1] = safeFinite(view.getFloat32(o + 4, true), 0);
    positions[i * 3 + 2] = safeFinite(view.getFloat32(o + 8, true), 0);

    scales[i * 3 + 0] = Math.max(1e-5, safeFinite(view.getFloat32(o + 12, true), 0.01));
    scales[i * 3 + 1] = Math.max(1e-5, safeFinite(view.getFloat32(o + 16, true), 0.01));
    scales[i * 3 + 2] = Math.max(1e-5, safeFinite(view.getFloat32(o + 20, true), 0.01));

    const r = view.getUint8(o + 24) / 255;
    const g = view.getUint8(o + 25) / 255;
    const b = view.getUint8(o + 26) / 255;
    const a = view.getUint8(o + 27) / 255;
    sh0[i * 3 + 0] = (r - 0.5) / SH_C0;
    sh0[i * 3 + 1] = (g - 0.5) / SH_C0;
    sh0[i * 3 + 2] = (b - 0.5) / SH_C0;
    opacities[i] = Math.max(0.001, a);

    const rw = (view.getUint8(o + 28) - 128) / 128;
    const rx = (view.getUint8(o + 29) - 128) / 128;
    const ry = (view.getUint8(o + 30) - 128) / 128;
    const rz = (view.getUint8(o + 31) - 128) / 128;
    const q = quatNormalize([rx, ry, rz, rw]);
    rotations[i * 4 + 0] = q[0];
    rotations[i * 4 + 1] = q[1];
    rotations[i * 4 + 2] = q[2];
    rotations[i * 4 + 3] = q[3];
  }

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
  };

  applyWorldTransform(arrays, meta);
  const scene = onboardRawSplats(arrays, fileName, meta);
  scene.notices.unshift(...notices);
  return scene;
}
