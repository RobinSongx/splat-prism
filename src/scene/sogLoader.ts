import { computeHardwareMaxSplats, packHalf2x16, shRestWordsPerSplat } from '../gpu/buffers';
import { onboardRawSplats } from './autoOnboarding';
import { MAX_SPLATS, decimateSplats, type SplatLoadOptions } from './plyLoader';
import type { LoadNotice, MetaJson, SceneData, SplatArrays } from './types';

export interface DecodedRgbaImage {
  width: number;
  height: number;
  data: Uint8Array;
}

export type ImageBytesDecoder = (bytes: Uint8Array, filename: string) => Promise<DecodedRgbaImage>;

export interface SogZipEntry {
  filename: string;
  compression: 'none' | 'deflate' | 'unknown';
  data: Uint8Array;
}

interface SogMetaJson {
  version?: number;
  count: number;
  means: { mins: number[]; maxs: number[]; files: string[] };
  scales: { mins?: number[]; maxs?: number[]; codebook?: Array<number | null>; files: string[] };
  quats: { files: string[] };
  sh0: { mins?: number[]; maxs?: number[]; codebook?: Array<number | null>; files: string[] };
  shN?: {
    mins?: number;
    maxs?: number;
    codebook?: Array<number | null>;
    bands?: number;
    files: string[];
  };
}

const LEGACY_SH_FLOAT_THRESHOLD = 50_000;

/**
 * Zero-dependency ZIP central directory reader supporting stored (method 0) and deflate (method 8).
 */
export function parseZipArchive(buffer: ArrayBuffer): SogZipEntry[] {
  const dv = new DataView(buffer);
  const len = dv.byteLength;
  if (len < 22) {
    throw new Error('Invalid .sog ZIP archive: too small');
  }

  // Scan backwards for End of Central Directory (0x06054b50) to support optional ZIP comments
  const minOffset = Math.max(0, len - 65557);
  let eocdOffset = -1;
  for (let off = len - 22; off >= minOffset; off--) {
    if (dv.getUint32(off, true) === 0x06054b50) {
      eocdOffset = off;
      break;
    }
  }
  if (eocdOffset === -1) {
    throw new Error('Invalid .sog ZIP archive: EOCD signature not found');
  }

  const numFiles = dv.getUint16(eocdOffset + 8, true);
  const cdSize = dv.getUint32(eocdOffset + 12, true);
  const cdOffset = dv.getUint32(eocdOffset + 16, true);
  if (cdOffset === 0xffffffff || cdSize === 0xffffffff) {
    throw new Error('Unsupported .sog archive: Zip64 is not supported');
  }

  const decoder = new TextDecoder();
  const entries: SogZipEntry[] = [];
  let off = cdOffset;
  for (let i = 0; i < numFiles; i++) {
    if (off + 46 > len || dv.getUint32(off, true) !== 0x02014b50) {
      throw new Error('Invalid .sog ZIP archive: corrupt central directory record');
    }
    const compressionMethod = dv.getUint16(off + 10, true);
    const compressedSize = dv.getUint32(off + 20, true);
    const nameLen = dv.getUint16(off + 28, true);
    const extraLen = dv.getUint16(off + 30, true);
    const commentLen = dv.getUint16(off + 32, true);
    const lfhOffset = dv.getUint32(off + 42, true);
    const filename = decoder.decode(new Uint8Array(buffer, off + 46, nameLen));

    if (lfhOffset + 30 > len || dv.getUint32(lfhOffset, true) !== 0x04034b50) {
      throw new Error(`Invalid .sog ZIP archive: corrupt local file header for "${filename}"`);
    }
    const lfhNameLen = dv.getUint16(lfhOffset + 26, true);
    const lfhExtraLen = dv.getUint16(lfhOffset + 28, true);
    const dataOffset = lfhOffset + 30 + lfhNameLen + lfhExtraLen;
    if (dataOffset + compressedSize > len) {
      throw new Error(`Truncated .sog ZIP entry "${filename}"`);
    }

    entries.push({
      filename,
      compression:
        compressionMethod === 0 ? 'none' : compressionMethod === 8 ? 'deflate' : 'unknown',
      data: new Uint8Array(buffer, dataOffset, compressedSize),
    });

    off += 46 + nameLen + extraLen + commentLen;
  }

  return entries;
}

async function extractZipEntryBytes(entry: SogZipEntry): Promise<Uint8Array> {
  if (entry.compression === 'none') {
    return entry.data;
  }
  if (entry.compression === 'deflate') {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('当前环境不支持 DecompressionStream("deflate-raw") 解压 .sog');
    }
    const ds = new DecompressionStream('deflate-raw');
    const copy = new Uint8Array(entry.data.byteLength);
    copy.set(entry.data);
    const out = new Blob([copy]).stream().pipeThrough(ds);
    const ab = await new Response(out).arrayBuffer();
    return new Uint8Array(ab);
  }
  throw new Error(`Unsupported ZIP compression method in .sog entry "${entry.filename}"`);
}

/**
 * Browser bit-exact lossless RGBA decoder for SOG WebP/PNG images.
 * Uses WebGL `texImage2D` (`UNPACK_PREMULTIPLY_ALPHA_WEBGL = false`, `UNPACK_COLORSPACE_CONVERSION_WEBGL = NONE`)
 * + `readPixels` so Canvas 2D alpha premultiplication never corrupts quantized `quats.webp` (a=252..255)
 * or semi-transparent `sh0.webp` payloads. Falls back to Canvas 2D if WebGL is unavailable.
 */
function createBrowserLosslessDecoder(): {
  decode: ImageBytesDecoder;
  dispose: () => void;
} {
  let gl: WebGLRenderingContext | null = null;
  let glAttempted = false;

  const ensureGl = (): WebGLRenderingContext | null => {
    if (glAttempted) return gl;
    glAttempted = true;
    try {
      const surface =
        typeof OffscreenCanvas !== 'undefined'
          ? new OffscreenCanvas(1, 1)
          : document.createElement('canvas');
      const ctx = (surface.getContext('webgl2', { premultipliedAlpha: false }) ??
        surface.getContext('webgl', { premultipliedAlpha: false })) as WebGLRenderingContext | null;
      if (ctx) {
        ctx.pixelStorei(ctx.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
        ctx.pixelStorei(ctx.UNPACK_COLORSPACE_CONVERSION_WEBGL, ctx.NONE);
        ctx.pixelStorei(ctx.UNPACK_FLIP_Y_WEBGL, 0);
        gl = ctx;
      }
    } catch {
      gl = null;
    }
    return gl;
  };

  const decode: ImageBytesDecoder = async (bytes, filename) => {
    const mime = /\.png$/i.test(filename) ? 'image/png' : 'image/webp';
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const blob = new Blob([copy], { type: mime });
    const bitmap = await createImageBitmap(blob, {
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    });
    try {
      const w = bitmap.width;
      const h = bitmap.height;

      const ctxGl = ensureGl();
      if (ctxGl) {
        const tex = ctxGl.createTexture();
        const fb = ctxGl.createFramebuffer();
        try {
          ctxGl.bindTexture(ctxGl.TEXTURE_2D, tex);
          ctxGl.texParameteri(ctxGl.TEXTURE_2D, ctxGl.TEXTURE_MIN_FILTER, ctxGl.NEAREST);
          ctxGl.texParameteri(ctxGl.TEXTURE_2D, ctxGl.TEXTURE_MAG_FILTER, ctxGl.NEAREST);
          ctxGl.texParameteri(ctxGl.TEXTURE_2D, ctxGl.TEXTURE_WRAP_S, ctxGl.CLAMP_TO_EDGE);
          ctxGl.texParameteri(ctxGl.TEXTURE_2D, ctxGl.TEXTURE_WRAP_T, ctxGl.CLAMP_TO_EDGE);
          ctxGl.texImage2D(ctxGl.TEXTURE_2D, 0, ctxGl.RGBA, ctxGl.RGBA, ctxGl.UNSIGNED_BYTE, bitmap);
          ctxGl.bindFramebuffer(ctxGl.FRAMEBUFFER, fb);
          ctxGl.framebufferTexture2D(
            ctxGl.FRAMEBUFFER,
            ctxGl.COLOR_ATTACHMENT0,
            ctxGl.TEXTURE_2D,
            tex,
            0,
          );
          if (ctxGl.checkFramebufferStatus(ctxGl.FRAMEBUFFER) === ctxGl.FRAMEBUFFER_COMPLETE) {
            const out = new Uint8Array(w * h * 4);
            ctxGl.readPixels(0, 0, w, h, ctxGl.RGBA, ctxGl.UNSIGNED_BYTE, out);
            return { width: w, height: h, data: out };
          }
        } finally {
          ctxGl.bindFramebuffer(ctxGl.FRAMEBUFFER, null);
          ctxGl.bindTexture(ctxGl.TEXTURE_2D, null);
          if (fb) ctxGl.deleteFramebuffer(fb);
          if (tex) ctxGl.deleteTexture(tex);
        }
      }

      let ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null;
      if (typeof OffscreenCanvas !== 'undefined') {
        const oc = new OffscreenCanvas(w, h);
        ctx = oc.getContext('2d', { willReadFrequently: true });
      } else {
        const c = document.createElement('canvas');
        c.width = w;
        c.height = h;
        ctx = c.getContext('2d', { willReadFrequently: true });
      }
      if (!ctx) {
        throw new Error('Failed to acquire 2D canvas context to decode .sog texture');
      }
      ctx.drawImage(bitmap, 0, 0);
      const img = ctx.getImageData(0, 0, w, h);
      return {
        width: w,
        height: h,
        data: new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength),
      };
    } finally {
      bitmap.close();
    }
  };

  const dispose = () => {
    if (gl) {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      gl = null;
    }
  };

  return { decode, dispose };
}

function patchSogCodebook(cb?: Array<number | null>): Float32Array | null {
  if (!cb || cb.length === 0) return null;
  const out = new Float32Array(256);
  for (let i = 0; i < Math.min(256, cb.length); i++) {
    const v = cb[i];
    out[i] = typeof v === 'number' && Number.isFinite(v) ? v : 0;
  }
  if (cb[0] === null && cb.length >= 256) {
    out[0] = out[1] + (out[1] - out[255]) / 255;
  }
  return out;
}

function calcSogShBands(centroidsWidth: number, metaBands?: number): number {
  if (centroidsWidth === 192) return 1;
  if (centroidsWidth === 512) return 2;
  if (centroidsWidth === 960) return 3;
  if (centroidsWidth === 1536) return 4;
  return metaBands ?? 0;
}

function sogCoeffsForBands(bands: number): number {
  if (bands === 1) return 3;
  if (bands === 2) return 8;
  if (bands === 3) return 15;
  if (bands >= 4) return 24;
  return 0;
}

/**
 * Parses a PlayCanvas SuperSplat `.sog` ZIP archive (v1, v2, or v3) into full-resolution SceneData.
 * Accepts an optional `imageDecoder` hook for headless unit testing.
 */
export async function parseSogBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  metaOverride?: MetaJson,
  options?: SplatLoadOptions & { imageDecoder?: ImageBytesDecoder },
): Promise<SceneData> {
  const entries = parseZipArchive(buffer);
  const entryMap = new Map<string, SogZipEntry>();
  for (const e of entries) {
    const normalized = e.filename.replace(/^\.\//, '');
    entryMap.set(normalized, e);
    const baseName = normalized.split('/').pop();
    if (baseName && !entryMap.has(baseName)) {
      entryMap.set(baseName, e);
    }
  }

  const metaEntry = entryMap.get('meta.json');
  if (!metaEntry) {
    throw new Error('Invalid .sog archive: missing meta.json');
  }
  const metaBytes = await extractZipEntryBytes(metaEntry);
  const sogMeta = JSON.parse(new TextDecoder().decode(metaBytes)) as SogMetaJson;

  const count = sogMeta.count;
  if (!Number.isFinite(count) || count <= 0) {
    throw new Error('Invalid .sog archive: missing or zero count in meta.json');
  }

  const browserDecoder = options?.imageDecoder ? null : createBrowserLosslessDecoder();
  const decodeImg = options?.imageDecoder ?? browserDecoder!.decode;
  const loadTexture = async (name: string): Promise<DecodedRgbaImage> => {
    const clean = name.replace(/^\.\//, '');
    const entry = entryMap.get(clean) ?? entryMap.get(clean.split('/').pop() ?? clean);
    if (!entry) {
      throw new Error(`Invalid .sog archive: missing texture "${name}"`);
    }
    const raw = await extractZipEntryBytes(entry);
    return decodeImg(raw, entry.filename);
  };

  options?.onProgress?.(25, 0, count);

  let meansL: DecodedRgbaImage;
  let meansU: DecodedRgbaImage;
  let quatsImg: DecodedRgbaImage;
  let scalesImg: DecodedRgbaImage;
  let sh0Img: DecodedRgbaImage;
  let shCentroidsImg: DecodedRgbaImage | null;
  let shLabelsImg: DecodedRgbaImage | null;
  try {
    [meansL, meansU, quatsImg, scalesImg, sh0Img, shCentroidsImg, shLabelsImg] = await Promise.all([
      loadTexture(sogMeta.means.files[0]),
      loadTexture(sogMeta.means.files[1]),
      loadTexture(sogMeta.quats.files[0]),
      loadTexture(sogMeta.scales.files[0]),
      loadTexture(sogMeta.sh0.files[0]),
      sogMeta.shN?.files?.[0] ? loadTexture(sogMeta.shN.files[0]) : Promise.resolve(null),
      sogMeta.shN?.files?.[1] ? loadTexture(sogMeta.shN.files[1]) : Promise.resolve(null),
    ]);
  } finally {
    browserDecoder?.dispose();
  }

  options?.onProgress?.(65, 0, count);

  const version = sogMeta.version ?? (sogMeta.scales.codebook ? 2 : 1);
  const v3 = version === 3;
  const useCodebooks = version >= 2;

  const scalesCb = useCodebooks ? patchSogCodebook(sogMeta.scales.codebook) : null;
  const sh0Cb = useCodebooks ? patchSogCodebook(sogMeta.sh0.codebook) : null;
  const shNCb = useCodebooks ? patchSogCodebook(sogMeta.shN?.codebook) : null;

  const rawBands =
    shCentroidsImg && shLabelsImg
      ? calcSogShBands(shCentroidsImg.width, sogMeta.shN?.bands)
      : 0;
  const shDegree: 0 | 1 | 2 | 3 =
    rawBands >= 3 ? 3 : rawBands === 2 ? 2 : rawBands === 1 ? 1 : 0;
  const srcCoeffs = sogCoeffsForBands(rawBands);
  const usedCoeffs = sogCoeffsForBands(shDegree);
  const wordsPerSplat = shRestWordsPerSplat(shDegree);

  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const sh0 = new Float32Array(count * 3);
  const semanticIds = new Uint32Array(count);

  const shRest =
    usedCoeffs > 0 && count <= LEGACY_SH_FLOAT_THRESHOLD
      ? new Float32Array(count * usedCoeffs * 3)
      : undefined;
  const shRestPacked = wordsPerSplat > 0 ? new Uint32Array(count * wordsPerSplat) : undefined;
  const tmpSh = wordsPerSplat > 0 ? new Float32Array(wordsPerSplat * 2) : null;

  const mMin0 = sogMeta.means.mins[0];
  const mMin1 = sogMeta.means.mins[1];
  const mMin2 = sogMeta.means.mins[2];
  const mSpan0 = sogMeta.means.maxs[0] - mMin0;
  const mSpan1 = sogMeta.means.maxs[1] - mMin1;
  const mSpan2 = sogMeta.means.maxs[2] - mMin2;

  const sMins = sogMeta.scales.mins;
  const sMaxs = sogMeta.scales.maxs;
  const cMins = sogMeta.sh0.mins;
  const cMaxs = sogMeta.sh0.maxs;
  const shNMin = sogMeta.shN?.mins ?? -1;
  const shNSpan = (sogMeta.shN?.maxs ?? 1) - shNMin;

  const mlData = meansL.data;
  const muData = meansU.data;
  const qData = quatsImg.data;
  const sData = scalesImg.data;
  const cData = sh0Img.data;
  const shLData = shLabelsImg?.data;
  const shCData = shCentroidsImg?.data;
  const shCWidth = shCentroidsImg?.width ?? 0;

  const SQRT2 = Math.SQRT2;
  const HALF_PI = Math.PI * 0.5;
  const inv65535 = 1 / 65535;
  const inv255 = 1 / 255;

  for (let i = 0; i < count; i++) {
    const i4 = i * 4;
    const i3 = i * 3;

    // 1. Positions (16-bit log-signed dequantization)
    const nx = mMin0 + mSpan0 * (((muData[i4 + 0] << 8) + mlData[i4 + 0]) * inv65535);
    const ny = mMin1 + mSpan1 * (((muData[i4 + 1] << 8) + mlData[i4 + 1]) * inv65535);
    const nz = mMin2 + mSpan2 * (((muData[i4 + 2] << 8) + mlData[i4 + 2]) * inv65535);
    positions[i3 + 0] = Math.sign(nx) * (Math.exp(Math.abs(nx)) - 1);
    positions[i3 + 1] = Math.sign(ny) * (Math.exp(Math.abs(ny)) - 1);
    positions[i3 + 2] = Math.sign(nz) * (Math.exp(Math.abs(nz)) - 1);

    // 2. Rotations (v3 exponential map vs v1/v2 smallest-three mode in alpha channel)
    if (v3) {
      const px = (qData[i4 + 0] - 128) / 127;
      const py = (qData[i4 + 1] - 128) / 127;
      const pz = (qData[i4 + 2] - 128) / 127;
      const len = Math.sqrt(px * px + py * py + pz * pz);
      const t = len * HALF_PI;
      const k = len > 1e-12 ? Math.sin(t) / len : HALF_PI;
      rotations[i4 + 0] = px * k;
      rotations[i4 + 1] = py * k;
      rotations[i4 + 2] = pz * k;
      rotations[i4 + 3] = Math.cos(t);
    } else {
      const a = (qData[i4 + 0] * inv255 - 0.5) * SQRT2;
      const b = (qData[i4 + 1] * inv255 - 0.5) * SQRT2;
      const c = (qData[i4 + 2] * inv255 - 0.5) * SQRT2;
      const d = Math.sqrt(Math.max(0, 1 - (a * a + b * b + c * c)));
      const mode = qData[i4 + 3] - 252;
      if (mode === 1) {
        rotations[i4 + 0] = d; rotations[i4 + 1] = b; rotations[i4 + 2] = c; rotations[i4 + 3] = a;
      } else if (mode === 2) {
        rotations[i4 + 0] = b; rotations[i4 + 1] = d; rotations[i4 + 2] = c; rotations[i4 + 3] = a;
      } else if (mode === 3) {
        rotations[i4 + 0] = b; rotations[i4 + 1] = c; rotations[i4 + 2] = d; rotations[i4 + 3] = a;
      } else {
        rotations[i4 + 0] = a; rotations[i4 + 1] = b; rotations[i4 + 2] = c; rotations[i4 + 3] = d;
      }
    }

    // 3. Scales (log scale -> linear scale)
    let ls0: number, ls1: number, ls2: number;
    if (scalesCb) {
      ls0 = scalesCb[sData[i4 + 0]];
      ls1 = scalesCb[sData[i4 + 1]];
      ls2 = scalesCb[sData[i4 + 2]];
    } else if (sMins && sMaxs) {
      ls0 = sMins[0] + (sMaxs[0] - sMins[0]) * (sData[i4 + 0] * inv255);
      ls1 = sMins[1] + (sMaxs[1] - sMins[1]) * (sData[i4 + 1] * inv255);
      ls2 = sMins[2] + (sMaxs[2] - sMins[2]) * (sData[i4 + 2] * inv255);
    } else {
      ls0 = ls1 = ls2 = -3.5;
    }
    scales[i3 + 0] = Math.exp(Math.max(-12, Math.min(4, ls0)));
    scales[i3 + 1] = Math.exp(Math.max(-12, Math.min(4, ls1)));
    scales[i3 + 2] = Math.exp(Math.max(-12, Math.min(4, ls2)));

    // 4. SH0 DC & linear opacity
    if (sh0Cb) {
      sh0[i3 + 0] = sh0Cb[cData[i4 + 0]];
      sh0[i3 + 1] = sh0Cb[cData[i4 + 1]];
      sh0[i3 + 2] = sh0Cb[cData[i4 + 2]];
      const rawA = v3 ? Math.pow(cData[i4 + 3] / 204, 2) : cData[i4 + 3] * inv255;
      opacities[i] = Math.max(0.001, Math.min(1.0, rawA));
    } else if (cMins && cMaxs) {
      sh0[i3 + 0] = cMins[0] + (cMaxs[0] - cMins[0]) * (cData[i4 + 0] * inv255);
      sh0[i3 + 1] = cMins[1] + (cMaxs[1] - cMins[1]) * (cData[i4 + 1] * inv255);
      sh0[i3 + 2] = cMins[2] + (cMaxs[2] - cMins[2]) * (cData[i4 + 2] * inv255);
      const aLogit = cMins[3] + (cMaxs[3] - cMins[3]) * (cData[i4 + 3] * inv255);
      opacities[i] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, aLogit))));
    } else {
      opacities[i] = 0.85;
    }

    // 5. Higher-order SH1-3 palette lookup -> direct f16 RGB-interleaved packing
    if (usedCoeffs > 0 && shLData && shCData && shRestPacked && tmpSh) {
      const label =
        shLData[i4 + 0] + (shLData[i4 + 1] << 8) + (v3 ? shLData[i4 + 2] << 16 : 0);
      const u = (label % 64) * srcCoeffs;
      const v = Math.floor(label / 64);
      const rowBase = v * shCWidth * 4;
      const usedFloats = usedCoeffs * 3;

      for (let k = 0; k < usedCoeffs; k++) {
        const pxBase = rowBase + (u + k) * 4;
        const r = shNCb
          ? shNCb[shCData[pxBase + 0]]
          : shNMin + shNSpan * (shCData[pxBase + 0] * inv255);
        const g = shNCb
          ? shNCb[shCData[pxBase + 1]]
          : shNMin + shNSpan * (shCData[pxBase + 1] * inv255);
        const b = shNCb
          ? shNCb[shCData[pxBase + 2]]
          : shNMin + shNSpan * (shCData[pxBase + 2] * inv255);
        tmpSh[k * 3 + 0] = r;
        tmpSh[k * 3 + 1] = g;
        tmpSh[k * 3 + 2] = b;
        if (shRest) {
          const dBase = i * usedFloats;
          shRest[dBase + k] = r;
          shRest[dBase + usedCoeffs + k] = g;
          shRest[dBase + 2 * usedCoeffs + k] = b;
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
    count,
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

  options?.onProgress?.(100, arrays.count, arrays.count);
  const scene = onboardRawSplats(arrays, fileName.replace(/\.sog$/i, ''), metaOverride);
  scene.notices.unshift(...notices);
  return scene;
}

export async function parseSogFile(
  file: File,
  meta?: MetaJson,
  options?: SplatLoadOptions,
): Promise<SceneData> {
  options?.onProgress?.(10, 0, 1);
  const buf = await file.arrayBuffer();
  return parseSogBuffer(buf, file.name, meta, options);
}
