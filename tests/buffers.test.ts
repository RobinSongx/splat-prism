import { describe, expect, it } from 'vitest';
import {
  CAMERA_UNIFORM_BYTES,
  LIGHTING_UNIFORM_BYTES,
  SEMANTIC_STATE_STRIDE_BYTES,
  SLICE_UNIFORM_BYTES,
  packCameraUniform,
  packLightingUniform,
  packSemanticStates,
  packSliceUniform,
  quantizeDepthKey16,
} from '../src/gpu/buffers';
import { createNeutralDefaultLighting } from '../src/math/sh';
import { mat4Identity } from '../src/math/vec';
import { createDefaultSliceParams, createInitialSemanticStates } from '../src/scene/types';

describe('16-byte aligned WGSL buffer packers and depth quantization', () => {
  it('enforces 16-byte alignment for all uniform/storage structs', () => {
    expect(CAMERA_UNIFORM_BYTES % 16).toBe(0);
    expect(SLICE_UNIFORM_BYTES % 16).toBe(0);
    expect(LIGHTING_UNIFORM_BYTES % 16).toBe(0);
    expect(SEMANTIC_STATE_STRIDE_BYTES % 16).toBe(0);
  });

  it('quantizes viewZ monotonically so farther splats produce smaller keys for back-to-front sort', () => {
    const near = 0.05;
    const far = 45.0;
    const kFar = quantizeDepthKey16(20.0, near, far);
    const kMid = quantizeDepthKey16(2.0, near, far);
    const kNear = quantizeDepthKey16(0.2, near, far);

    expect(kFar).toBeGreaterThanOrEqual(0);
    expect(kNear).toBeLessThanOrEqual(65535);
    expect(kFar).toBeLessThan(kMid);
    expect(kMid).toBeLessThan(kNear);
  });

  it('packs semantic flags (visible, highlighted, isolated, cutExempt) and offsets cleanly', () => {
    const states = createInitialSemanticStates([]);
    states[1].visible = false;
    states[2].highlighted = true;
    states[2].cutExempt = true;
    states[2].offset = [0.1, 0.25, -0.05];

    const buf = packSemanticStates(states);
    expect(buf.byteLength).toBe(64 * SEMANTIC_STATE_STRIDE_BYTES);

    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);
    const strideU32 = SEMANTIC_STATE_STRIDE_BYTES / 4;

    // Class 0: visible bit (1)
    expect(u32[0 * strideU32] & 1).toBe(1);
    // Class 1: visible bit cleared
    expect(u32[1 * strideU32] & 1).toBe(0);
    // Class 2: visible(1) | highlighted(2) | cutExempt(8) = 11
    expect(u32[2 * strideU32] & 11).toBe(11);
    // Offset stored at float slot 8..10
    expect(f32[2 * strideU32 + 8]).toBeCloseTo(0.1, 5);
    expect(f32[2 * strideU32 + 9]).toBeCloseTo(0.25, 5);
    expect(f32[2 * strideU32 + 10]).toBeCloseTo(-0.05, 5);
  });

  it('packs slice uniform with normalized plane normal and exact byte size', () => {
    const slice = createDefaultSliceParams();
    slice.mode = 'plane';
    slice.planeNormal = [3, 4, 0];
    const buf = packSliceUniform(slice);
    expect(buf.byteLength).toBe(SLICE_UNIFORM_BYTES);
    const f32 = new Float32Array(buf);
    // Normal normalized to [0.6, 0.8, 0] at float offsets 4..6
    expect(f32[4]).toBeCloseTo(0.6, 5);
    expect(f32[5]).toBeCloseTo(0.8, 5);
    expect(f32[6]).toBeCloseTo(0, 5);
  });

  it('packs camera and lighting uniforms to exact expected byte sizes', () => {
    const camBuf = packCameraUniform({
      view: mat4Identity(),
      proj: mat4Identity(),
      viewProj: mat4Identity(),
      invViewProj: mat4Identity(),
      cameraPos: [0, 1, 2],
      viewport: [1280, 720],
      near: 0.05,
      far: 45.0,
      focal: [900, 900],
      splatCount: 110000,
    });
    expect(camBuf.byteLength).toBe(CAMERA_UNIFORM_BYTES);

    const lightBuf = packLightingUniform(createNeutralDefaultLighting(), mat4Identity(), true, [0, 0.25, 0]);
    expect(lightBuf.byteLength).toBe(LIGHTING_UNIFORM_BYTES);
  });
});
