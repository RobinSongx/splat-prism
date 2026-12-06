import { describe, expect, it } from 'vitest';
import {
  MAX_SPLATS,
  decimateSplats,
  parseMetaJson,
  parsePlyBuffer,
  parseSplatBuffer,
} from '../src/scene/plyLoader';
import type { SplatArrays } from '../src/scene/types';

function makeBinaryPly(
  count: number,
  options: { shRest?: number; withSemantic?: boolean } = {},
): ArrayBuffer {
  const shRest = options.shRest ?? 0;
  const withSemantic = options.withSemantic ?? false;
  const props: string[] = [
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
  ];
  for (let i = 0; i < shRest; i++) {
    props.push(`property float f_rest_${i}`);
  }
  props.push(
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
  );
  if (withSemantic) {
    props.push('property int semantic_id');
  }

  const header = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${count}`,
    ...props,
    'end_header\n',
  ].join('\n');

  const headerBytes = new TextEncoder().encode(header);
  const floatsPerVertex = 6 + shRest + 8;
  const stride = floatsPerVertex * 4 + (withSemantic ? 4 : 0);
  const buf = new ArrayBuffer(headerBytes.byteLength + count * stride);
  new Uint8Array(buf, 0, headerBytes.byteLength).set(headerBytes);
  const view = new DataView(buf, headerBytes.byteLength);

  for (let i = 0; i < count; i++) {
    let off = i * stride;
    view.setFloat32(off, (i % 5) * 0.2 - 0.4, true); off += 4;
    view.setFloat32(off, i < count / 2 ? 0.0 : 0.35, true); off += 4;
    view.setFloat32(off, Math.floor(i / 5) * 0.1 - 0.3, true); off += 4;
    // f_dc
    view.setFloat32(off, 0.5, true); off += 4;
    view.setFloat32(off, -0.2, true); off += 4;
    view.setFloat32(off, 0.1, true); off += 4;
    for (let r = 0; r < shRest; r++) {
      view.setFloat32(off, 0.02 * (r % 3), true); off += 4;
    }
    // opacity logit 2.0 -> sigmoid ~ 0.8808
    view.setFloat32(off, 2.0, true); off += 4;
    // log scales -3.0 -> exp(-3) ~ 0.04979
    view.setFloat32(off, -3.0, true); off += 4;
    view.setFloat32(off, -3.0, true); off += 4;
    view.setFloat32(off, -3.5, true); off += 4;
    // INRIA ply rot order: w, x, y, z
    view.setFloat32(off, 1.0, true); off += 4;
    view.setFloat32(off, 0.0, true); off += 4;
    view.setFloat32(off, 0.0, true); off += 4;
    view.setFloat32(off, 0.0, true); off += 4;
    if (withSemantic) {
      view.setInt32(off, i < count / 2 ? 0 : 2, true); off += 4;
    }
  }
  return buf;
}

describe('PLY / Splat loader and native 3M+ full-resolution support', () => {
  it('parses binary INRIA PLY with SH0 + semantic_id and decodes sigmoid/exp/quat', () => {
    const buf = makeBinaryPly(40, { shRest: 0, withSemantic: true });
    const scene = parsePlyBuffer(buf, 'test_sh0.ply');
    expect(scene.splats.count).toBe(40);
    expect(scene.splats.shDegree).toBe(0);
    expect(scene.splats.opacities[0]).toBeCloseTo(1 / (1 + Math.exp(-2.0)), 4);
    expect(scene.splats.scales[0]).toBeGreaterThan(0);
    // Quaternion converted to xyzw with w=1
    expect(scene.splats.rotations[3]).toBeCloseTo(1, 4);
    expect(scene.splats.semanticIds[0]).toBe(0);
    expect(scene.splats.semanticIds[30]).toBe(2);
  });

  it('parses binary INRIA PLY with full SH3 (45 rest floats)', () => {
    const buf = makeBinaryPly(24, { shRest: 45 });
    const scene = parsePlyBuffer(buf, 'test_sh3.ply');
    expect(scene.splats.count).toBe(24);
    expect(scene.splats.shDegree).toBe(3);
    expect(scene.splats.shRest).toBeDefined();
    expect(scene.splats.shRest!.length).toBe(24 * 45);
    expect(scene.splats.shRestPacked).toBeDefined();
    expect(scene.splats.shRestPacked!.length).toBe(24 * 23);
    expect(scene.splats.colorSpace).toBe('srgb');
  });

  it('parses standard 32-byte .splat format', () => {
    const count = 16;
    const buf = new ArrayBuffer(count * 32);
    const dv = new DataView(buf);
    for (let i = 0; i < count; i++) {
      const o = i * 32;
      dv.setFloat32(o + 0, i * 0.05, true);
      dv.setFloat32(o + 4, 0, true);
      dv.setFloat32(o + 8, 0, true);
      dv.setFloat32(o + 12, 0.03, true);
      dv.setFloat32(o + 16, 0.03, true);
      dv.setFloat32(o + 20, 0.03, true);
      dv.setUint8(o + 24, 200);
      dv.setUint8(o + 25, 128);
      dv.setUint8(o + 26, 64);
      dv.setUint8(o + 27, 230);
      dv.setUint8(o + 28, 255); // w
      dv.setUint8(o + 29, 128); // x
      dv.setUint8(o + 30, 128); // y
      dv.setUint8(o + 31, 128); // z
    }
    const scene = parseSplatBuffer(buf, 'sample.splat');
    expect(scene.splats.count).toBe(count);
    expect(scene.splats.opacities[0]).toBeCloseTo(230 / 255, 3);
  });

  it('decimates splat arrays exceeding maxCount by visual importance (opacity * scale volume)', () => {
    const n = 200;
    const arrays: SplatArrays = {
      count: n,
      shDegree: 0,
      positions: new Float32Array(n * 3),
      scales: new Float32Array(n * 3),
      rotations: new Float32Array(n * 4),
      opacities: new Float32Array(n),
      sh0: new Float32Array(n * 3),
      semanticIds: new Uint32Array(n),
    };
    for (let i = 0; i < n; i++) {
      arrays.positions[i * 3] = i;
      const high = i >= 150;
      const s = high ? 0.2 : 0.01;
      arrays.scales[i * 3 + 0] = s;
      arrays.scales[i * 3 + 1] = s;
      arrays.scales[i * 3 + 2] = s;
      arrays.rotations[i * 4 + 3] = 1;
      arrays.opacities[i] = high ? 0.95 : 0.05;
      arrays.semanticIds[i] = high ? 1 : 0;
    }

    const res = decimateSplats(arrays, 50);
    expect(res.decimated).toBe(true);
    expect(res.originalCount).toBe(200);
    expect(res.arrays.count).toBe(50);
    // All 50 retained splats should come from the high-importance tail (semanticId === 1)
    let highCount = 0;
    for (let i = 0; i < 50; i++) {
      if (res.arrays.semanticIds[i] === 1) highCount++;
    }
    expect(highCount).toBe(50);
    expect(MAX_SPLATS).toBeGreaterThanOrEqual(2_000_000);
  });

  it('loads 350K+ splat scenes at 100% full resolution without decimation via fast zero-GC onboarding', () => {
    const count = 350_000;
    const buf = new ArrayBuffer(count * 32);
    const dv = new DataView(buf);
    for (let i = 0; i < count; i++) {
      const o = i * 32;
      dv.setFloat32(o + 0, ((i % 700) / 700 - 0.5) * 2.0, true);
      dv.setFloat32(o + 4, i < 200_000 ? 0.0 : 0.35, true);
      dv.setFloat32(o + 8, ((Math.floor(i / 700) % 500) / 500 - 0.5) * 2.0, true);
      dv.setFloat32(o + 12, 0.02, true);
      dv.setFloat32(o + 16, 0.02, true);
      dv.setFloat32(o + 20, 0.02, true);
      dv.setUint8(o + 24, 180);
      dv.setUint8(o + 25, 160);
      dv.setUint8(o + 26, 140);
      dv.setUint8(o + 27, 230);
      dv.setUint8(o + 28, 255);
      dv.setUint8(o + 29, 128);
      dv.setUint8(o + 30, 128);
      dv.setUint8(o + 31, 128);
    }
    const scene = parseSplatBuffer(buf, 'large_350k.splat');
    expect(scene.splats.count).toBe(count);
    expect(scene.splats.colorSpace).toBe('srgb');
    expect(scene.notices.some((n) => n.level === 'warning')).toBe(false);
  });

  it('parses optional greenfield .meta.json schema', () => {
    const meta = parseMetaJson(
      JSON.stringify({
        worldTransform: { scale: 1.5, rotationEulerDeg: [180, 0, 0], translation: [0, 0.2, 0] },
        defaultCamera: { target: [0, 0.2, 0], yaw: 0.5, pitch: 0.4, distance: 2.0 },
        defaultLightProbe: [0.1, 0.6, 0.1],
        semantics: [
          { id: 0, name: 'Table', color: '#8899aa' },
          { id: 1, name: 'Cup', color: '#ff8844' },
        ],
        proxyColliders: {
          planes: [{ semanticId: 0, point: [0, 0, 0], normal: [0, 1, 0], halfExtents: [1.5, 1.5] }],
          boxes: [{ semanticId: 1, center: [0.2, 0.1, 0], halfExtents: [0.06, 0.1, 0.06] }],
        },
      }),
    );
    expect(meta.semantics?.length).toBe(2);
    expect(meta.proxyColliders?.boxes?.length).toBe(1);
    expect(meta.defaultLightProbe).toEqual([0.1, 0.6, 0.1]);
  });

  it('handles UTF-8 comments in PLY header, rejects truncated buffers, and clamps out-of-range meta semanticIds', () => {
    // Build PLY with multi-byte UTF-8 Chinese comment before end_header
    const header = [
      'ply',
      'format binary_little_endian 1.0',
      'comment 析光测试场景中文注释',
      'element vertex 4',
      'property float x',
      'property float y',
      'property float z',
      'property float f_dc_0',
      'property float f_dc_1',
      'property float f_dc_2',
      'property float opacity',
      'property float scale_0',
      'property float scale_1',
      'property float scale_2',
      'property float rot_0',
      'property float rot_1',
      'property float rot_2',
      'property float rot_3',
      'end_header\n',
    ].join('\n');
    const hb = new TextEncoder().encode(header);
    const stride = 14 * 4;
    const buf = new ArrayBuffer(hb.byteLength + 4 * stride);
    new Uint8Array(buf, 0, hb.byteLength).set(hb);
    const dv = new DataView(buf, hb.byteLength);
    for (let i = 0; i < 4; i++) {
      const o = i * stride;
      dv.setFloat32(o + 0, i * 0.2, true);
      dv.setFloat32(o + 4, 0, true);
      dv.setFloat32(o + 8, 0, true);
      dv.setFloat32(o + 12, 0.2, true);
      dv.setFloat32(o + 16, 0.2, true);
      dv.setFloat32(o + 20, 0.2, true);
      dv.setFloat32(o + 24, i === 0 ? NaN : 2.0, true); // NaN opacity must sanitize safely
      dv.setFloat32(o + 28, i === 0 ? NaN : -3.0, true);
      dv.setFloat32(o + 32, -3.0, true);
      dv.setFloat32(o + 36, -3.0, true);
      dv.setFloat32(o + 40, 1.0, true);
    }

    const meta = parseMetaJson(
      JSON.stringify({
        semantics: [
          { id: -5, name: 'BadNeg' },
          { id: 999, name: 'BadHigh' },
        ],
        proxyColliders: {
          boxes: [{ semanticId: 999, center: [0, 0, 0], halfExtents: [0.1, 0.1, 0.1] }],
        },
      }),
    );

    const scene = parsePlyBuffer(buf, 'utf8.ply', meta);
    expect(scene.splats.count).toBe(4);
    expect(Number.isFinite(scene.splats.opacities[0])).toBe(true);
    expect(Number.isFinite(scene.splats.scales[0])).toBe(true);
    for (const s of scene.semantics) {
      expect(s.id).toBeGreaterThanOrEqual(0);
      expect(s.id).toBeLessThan(64);
    }
    for (const g of scene.proxyGroups) {
      expect(g.semanticId).toBeGreaterThanOrEqual(0);
      expect(g.semanticId).toBeLessThan(64);
    }

    // Truncated PLY payload must throw a clear error instead of RangeError crash
    const truncated = buf.slice(0, hb.byteLength + 12);
    expect(() => parsePlyBuffer(truncated, 'truncated.ply')).toThrow(/truncated|incomplete/i);
  });

  it('decimates accurately in log-space even with extreme giant floater outliers and NaN inputs', () => {
    const n = 200;
    const arrays: SplatArrays = {
      count: n,
      shDegree: 0,
      positions: new Float32Array(n * 3),
      scales: new Float32Array(n * 3),
      rotations: new Float32Array(n * 4),
      opacities: new Float32Array(n),
      sh0: new Float32Array(n * 3),
      semanticIds: new Uint32Array(n),
    };
    for (let i = 0; i < n; i++) {
      arrays.rotations[i * 4 + 3] = 1;
      if (i === 0) {
        // Extreme outlier floater 10,000x larger than rest
        arrays.scales[0] = 50; arrays.scales[1] = 50; arrays.scales[2] = 50;
        arrays.opacities[0] = 0.99;
        arrays.semanticIds[0] = 2;
      } else if (i === 1) {
        arrays.scales[3] = NaN; arrays.scales[4] = NaN; arrays.scales[5] = NaN;
        arrays.opacities[1] = NaN;
        arrays.semanticIds[1] = 3;
      } else {
        const high = i >= 160;
        const s = high ? 0.08 : 0.01;
        arrays.scales[i * 3 + 0] = s;
        arrays.scales[i * 3 + 1] = s;
        arrays.scales[i * 3 + 2] = s;
        arrays.opacities[i] = high ? 0.9 : 0.08;
        arrays.semanticIds[i] = high ? 1 : 0;
      }
    }
    const res = decimateSplats(arrays, 41);
    expect(res.arrays.count).toBe(41);
    let keptHigh = 0;
    for (let i = 0; i < 41; i++) {
      expect(Number.isFinite(res.arrays.opacities[i])).toBe(true);
      if (res.arrays.semanticIds[i] === 1 || res.arrays.semanticIds[i] === 2) keptHigh++;
    }
    expect(keptHigh).toBe(41);
  });
});
