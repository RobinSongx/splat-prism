import { describe, expect, it } from 'vitest';
import { packHalf2x16 } from '../src/gpu/buffers';
import { flipSplatsVerticalInPlace } from '../src/scene/autoOnboarding';
import { parseSogBuffer, parseZipArchive, type DecodedRgbaImage } from '../src/scene/sogLoader';
import { parseSpzBuffer, parseSpzUncompressedBuffer } from '../src/scene/spzLoader';
import type { SplatArrays } from '../src/scene/types';

async function gzipBuffer(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const cs = new CompressionStream('gzip');
  const writer = cs.writable.getWriter();
  await writer.write(new Uint8Array(buf));
  await writer.close();
  return new Response(cs.readable).arrayBuffer();
}

function makeMinimalZip(files: Array<{ name: string; bytes: Uint8Array }>): ArrayBuffer {
  const enc = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const cdParts: Uint8Array[] = [];
  let offset = 0;

  for (const f of files) {
    const nameBytes = enc.encode(f.name);
    const lfh = new Uint8Array(30 + nameBytes.length);
    const ldv = new DataView(lfh.buffer);
    ldv.setUint32(0, 0x04034b50, true);
    ldv.setUint16(4, 20, true);
    ldv.setUint16(8, 0, true); // stored
    ldv.setUint32(18, f.bytes.length, true);
    ldv.setUint32(22, f.bytes.length, true);
    ldv.setUint16(26, nameBytes.length, true);
    lfh.set(nameBytes, 30);

    const cdr = new Uint8Array(46 + nameBytes.length);
    const cdv = new DataView(cdr.buffer);
    cdv.setUint32(0, 0x02014b50, true);
    cdv.setUint16(4, 20, true);
    cdv.setUint16(6, 20, true);
    cdv.setUint16(10, 0, true); // stored
    cdv.setUint32(20, f.bytes.length, true);
    cdv.setUint32(24, f.bytes.length, true);
    cdv.setUint16(28, nameBytes.length, true);
    cdv.setUint32(42, offset, true);
    cdr.set(nameBytes, 46);

    localParts.push(lfh, f.bytes);
    cdParts.push(cdr);
    offset += lfh.length + f.bytes.length;
  }

  const cdOffset = offset;
  let cdSize = 0;
  for (const p of cdParts) cdSize += p.length;

  const eocd = new Uint8Array(22);
  const edv = new DataView(eocd.buffer);
  edv.setUint32(0, 0x06054b50, true);
  edv.setUint16(8, files.length, true);
  edv.setUint16(10, files.length, true);
  edv.setUint32(12, cdSize, true);
  edv.setUint32(16, cdOffset, true);

  const total = cdOffset + cdSize + eocd.length;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of [...localParts, ...cdParts, eocd]) {
    out.set(p, pos);
    pos += p.length;
  }
  return out.buffer;
}

function makeSpzBinary(version: 2 | 3, count: number, shDegree: 0 | 1 | 3): ArrayBuffer {
  const shDim = shDegree === 3 ? 15 : shDegree === 1 ? 3 : 0;
  const rotStride = version === 3 ? 4 : 3;
  const totalBytes =
    16 +
    count * 3 * 3 + // 24-bit fixed positions
    count + // alphas
    count * 3 + // colors
    count * 3 + // scales
    count * rotStride + // rotations
    count * shDim * 3; // sh

  const buf = new ArrayBuffer(totalBytes);
  const dv = new DataView(buf);
  const u8 = new Uint8Array(buf);
  dv.setUint32(0, 0x5053474e, true); // NGSP
  dv.setUint32(4, version, true);
  dv.setUint32(8, count, true);
  dv.setUint8(12, shDegree);
  dv.setUint8(13, 12); // fractionalBits = 12 (1/4096)

  let off = 16;
  // Positions: (0.25, -0.5, 1.0) * 4096 = (1024, -2048, 4096)
  const coords = [1024, -2048, 4096];
  for (let i = 0; i < count; i++) {
    for (let c = 0; c < 3; c++) {
      const v = (coords[c] + i * 16) | 0;
      u8[off++] = v & 0xff;
      u8[off++] = (v >> 8) & 0xff;
      u8[off++] = (v >> 16) & 0xff;
    }
  }
  // Alphas: 230/255
  for (let i = 0; i < count; i++) u8[off++] = 230;
  // Colors: (204, 128, 51)
  for (let i = 0; i < count; i++) {
    u8[off++] = 204;
    u8[off++] = 128;
    u8[off++] = 51;
  }
  // Scales: byte 112 -> 112/16 - 10 = -3.0 -> exp(-3)
  for (let i = 0; i < count * 3; i++) u8[off++] = 112;
  // Rotations: identity quaternion (0, 0, 0, 1)
  for (let i = 0; i < count; i++) {
    if (version === 3) {
      // iLargest = 3 (w), other three = 0 -> comp = 3 << 30
      const comp = (3 << 30) >>> 0;
      u8[off++] = comp & 0xff;
      u8[off++] = (comp >>> 8) & 0xff;
      u8[off++] = (comp >>> 16) & 0xff;
      u8[off++] = (comp >>> 24) & 0xff;
    } else {
      // First three = (0, 0, 0) -> (128, 128, 128) -> w ~ 1
      u8[off++] = 128;
      u8[off++] = 128;
      u8[off++] = 128;
    }
  }
  // SH coeffs: 192 -> (192-128)/128 = +0.5
  for (let i = 0; i < count * shDim * 3; i++) {
    u8[off++] = i % 3 === 0 ? 192 : 128;
  }
  return buf;
}

describe('Zero-dependency SPZ & SOG compressed 3DGS decoders + vertical flip', () => {
  it('decodes SPZ v2 (first-three quat) and gzipped SPZ v3 (smallest-three quat + SH3)', async () => {
    const rawV2 = makeSpzBinary(2, 16, 1);
    const sceneV2 = parseSpzUncompressedBuffer(rawV2, 'scan_v2.spz', {
      worldTransform: { scale: 1 },
    });
    expect(sceneV2.splats.count).toBe(16);
    expect(sceneV2.splats.shDegree).toBe(1);
    expect(sceneV2.splats.positions[0]).toBeCloseTo(0.25, 3);
    expect(sceneV2.splats.positions[1]).toBeCloseTo(-0.5, 3);
    expect(sceneV2.splats.positions[2]).toBeCloseTo(1.0, 3);
    expect(sceneV2.splats.scales[0]).toBeCloseTo(Math.exp(-3.0), 4);
    expect(sceneV2.splats.rotations[3]).toBeGreaterThan(0.99);
    expect(sceneV2.splats.opacities[0]).toBeCloseTo(230 / 255, 3);
    expect(sceneV2.splats.colorSpace).toBe('srgb');

    // Gzipped SPZ v3 with full SH3
    const rawV3 = makeSpzBinary(3, 20, 3);
    const gzBuf = await gzipBuffer(rawV3);
    const sceneV3 = await parseSpzBuffer(gzBuf, 'scan_v3.spz', {
      worldTransform: { scale: 1 },
    });
    expect(sceneV3.splats.count).toBe(20);
    expect(sceneV3.splats.shDegree).toBe(3);
    expect(sceneV3.splats.rotations[3]).toBeCloseTo(1.0, 4);
    expect(sceneV3.splats.shRestPacked?.length).toBe(20 * 23);
    expect(sceneV3.splats.shRest?.[0]).toBeCloseTo(0.5, 3);
  });

  it('parses PlayCanvas SOG v2 ZIP archive (codebooks + null patch + SH1 palette) and SOG v3 exp-map quats', async () => {
    const count = 8;
    const codebook: Array<number | null> = Array.from({ length: 256 }, (_, i) => -5 + (i / 255) * 6);
    codebook[0] = null; // Test PlayCanvas legacy null codebook[0] patch!
    const sh0Cb = Array.from({ length: 256 }, (_, i) => -1 + (i / 255) * 2);
    const shNCb = Array.from({ length: 256 }, (_, i) => -1 + (i / 255) * 2);

    const makeMeta = (version: 2 | 3) => ({
      version,
      count,
      means: { mins: [-1, -1, -1], maxs: [1, 1, 1], files: ['means_l.webp', 'means_u.webp'] },
      scales: { codebook, files: ['scales.webp'] },
      quats: { files: ['quats.webp'] },
      sh0: { codebook: sh0Cb, files: ['sh0.webp'] },
      shN: { codebook: shNCb, bands: 1, files: ['shN_centroids.webp', 'shN_labels.webp'] },
    });

    const texMap = new Map<string, DecodedRgbaImage>();
    const fillTex = (name: string, w: number, h: number, fn: (i: number) => [number, number, number, number]) => {
      const data = new Uint8Array(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        const [r, g, b, a] = fn(i);
        data[i * 4 + 0] = r;
        data[i * 4 + 1] = g;
        data[i * 4 + 2] = b;
        data[i * 4 + 3] = a;
      }
      texMap.set(name, { width: w, height: h, data });
    };

    // High byte 128, low byte 0 => ~0.502 -> near center 0
    fillTex('means_l.webp', 4, 2, (i) => [i * 10, 0, 0, 255]);
    fillTex('means_u.webp', 4, 2, () => [128, 128, 128, 255]);
    // v2 identity quat (mode 0 -> alpha 252, a=b=c=0 -> byte 128)
    fillTex('quats.webp', 4, 2, () => [128, 128, 128, 252]);
    // scales index 0 exercises null codebook[0] patch
    fillTex('scales.webp', 4, 2, () => [0, 85, 85, 255]);
    // sh0 byte 204 -> opacity 204/255 in v2, (204/204)^2 = 1.0 in v3
    fillTex('sh0.webp', 4, 2, () => [192, 128, 64, 204]);
    // 192 width = 1 SH band (64 entries * 3 coeffs)
    fillTex('shN_centroids.webp', 192, 1, () => [192, 128, 64, 255]);
    fillTex('shN_labels.webp', 4, 2, () => [0, 0, 0, 255]);

    const enc = new TextEncoder();
    const dummy = new Uint8Array([1, 2, 3, 4]);
    const zipV2 = makeMinimalZip([
      { name: 'meta.json', bytes: enc.encode(JSON.stringify(makeMeta(2))) },
      { name: 'means_l.webp', bytes: dummy },
      { name: 'means_u.webp', bytes: dummy },
      { name: 'quats.webp', bytes: dummy },
      { name: 'scales.webp', bytes: dummy },
      { name: 'sh0.webp', bytes: dummy },
      { name: 'shN_centroids.webp', bytes: dummy },
      { name: 'shN_labels.webp', bytes: dummy },
    ]);

    expect(parseZipArchive(zipV2).length).toBe(8);
    const sceneV2 = await parseSogBuffer(
      zipV2,
      'cafe.sog',
      { worldTransform: { scale: 1 } },
      { imageDecoder: async (_b, name) => texMap.get(name)! },
    );
    expect(sceneV2.splats.count).toBe(count);
    expect(sceneV2.splats.shDegree).toBe(1);
    expect(Number.isFinite(sceneV2.splats.scales[0])).toBe(true);
    expect(sceneV2.splats.rotations[3]).toBeGreaterThan(0.99);
    expect(sceneV2.splats.opacities[0]).toBeCloseTo(204 / 255, 3);
    expect(sceneV2.splats.shRestPacked?.length).toBe(count * 5);

    // Verify SOG v3 exponential map quat + quadratic opacity decode (byte 204 -> 1.0)
    const zipV3 = makeMinimalZip([
      { name: 'meta.json', bytes: enc.encode(JSON.stringify(makeMeta(3))) },
      { name: 'means_l.webp', bytes: dummy },
      { name: 'means_u.webp', bytes: dummy },
      { name: 'quats.webp', bytes: dummy },
      { name: 'scales.webp', bytes: dummy },
      { name: 'sh0.webp', bytes: dummy },
      { name: 'shN_centroids.webp', bytes: dummy },
      { name: 'shN_labels.webp', bytes: dummy },
    ]);
    const sceneV3 = await parseSogBuffer(
      zipV3,
      'cafe_v3.sog',
      { worldTransform: { scale: 1 } },
      { imageDecoder: async (_b, name) => texMap.get(name)! },
    );
    expect(sceneV3.splats.rotations[3]).toBeCloseTo(1.0, 4);
    expect(sceneV3.splats.opacities[0]).toBeCloseTo(1.0, 4);
  });

  it('flips splats 180 degrees around X axis (positions, quats, and SH f16 sign bits) and is involutive', () => {
    const shRest = new Float32Array(9);
    shRest[0] = 0.5; // SH1 y (flips sign)
    shRest[1] = 0.25; // SH1 z (flips sign)
    shRest[2] = 0.75; // SH1 x (keeps sign)
    const shRestPacked = new Uint32Array(5);
    shRestPacked[0] = packHalf2x16(0.5, 0.0);
    shRestPacked[1] = packHalf2x16(0.0, 0.25);
    shRestPacked[3] = packHalf2x16(0.75, 0.0);

    const arrays: SplatArrays = {
      count: 1,
      shDegree: 1,
      positions: new Float32Array([1.0, 2.0, -3.0]),
      scales: new Float32Array([0.1, 0.2, 0.3]),
      rotations: new Float32Array([0, 0, 0, 1]),
      opacities: new Float32Array([0.9]),
      sh0: new Float32Array([0.2, 0.3, 0.4]),
      shRest,
      shRestPacked,
      semanticIds: new Uint32Array([0]),
    };

    const origW0 = shRestPacked[0];
    const origW1 = shRestPacked[1];
    const origW3 = shRestPacked[3];

    flipSplatsVerticalInPlace(arrays);
    expect(Array.from(arrays.positions)).toEqual([1.0, -2.0, 3.0]);
    expect(Array.from(arrays.rotations)).toEqual([1, -0, 0, -0]);
    expect(arrays.shRest![0]).toBeCloseTo(-0.5, 5);
    expect(arrays.shRest![1]).toBeCloseTo(-0.25, 5);
    expect(arrays.shRest![2]).toBeCloseTo(0.75, 5);
    // Low f16 sign bit toggled on w0, high f16 sign bit toggled on w1, w3 unchanged!
    expect(arrays.shRestPacked![0]).toBe(((origW0 ^ 0x00008000) ^ 0x80000000) >>> 0);
    expect(arrays.shRestPacked![1]).toBe(((origW1 ^ 0x00008000) ^ 0x80000000) >>> 0);
    expect(arrays.shRestPacked![3]).toBe(origW3);

    // Double flip returns exact original coordinates and packed SH words
    flipSplatsVerticalInPlace(arrays);
    expect(Array.from(arrays.positions)).toEqual([1.0, 2.0, -3.0]);
    expect(arrays.shRestPacked![0]).toBe(origW0);
    expect(arrays.shRestPacked![1]).toBe(origW1);
    expect(arrays.shRestPacked![3]).toBe(origW3);
  });
});
