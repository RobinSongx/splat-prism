import { describe, expect, it } from 'vitest';
import {
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4OrthoZeroToOne,
  mat4PerspectiveZeroToOne,
  quatNormalize,
  quatToMat3,
  screenRayFromPointer,
  transformPointMat4,
  unprojectNdcToWorld,
  vec3Length,
  vec3Normalize,
} from '../src/math/vec';
import {
  SH_C0,
  evalShBasisL2,
  evalShIrradiance,
  projectCubemapToShL2AndKeyLight,
} from '../src/math/sh';
import { OrbitCamera } from '../src/camera/orbitCamera';

describe('RH Y-up WebGPU [0,1] math', () => {
  it('maps perspective near plane to ndcZ=0 and far plane to ndcZ=1', () => {
    const near = 0.1;
    const far = 50.0;
    const proj = mat4PerspectiveZeroToOne(Math.PI / 3, 16 / 9, near, far);
    const pNear = transformPointMat4(proj, [0, 0, -near]);
    const pFar = transformPointMat4(proj, [0, 0, -far]);
    const pMid = transformPointMat4(proj, [0, 0, -5.0]);

    expect(pNear[2]).toBeCloseTo(0, 5);
    expect(pFar[2]).toBeCloseTo(1, 5);
    expect(pMid[2]).toBeGreaterThan(0);
    expect(pMid[2]).toBeLessThan(1);
  });

  it('maps orthographic near plane to ndcZ=0 and far plane to ndcZ=1', () => {
    const ortho = mat4OrthoZeroToOne(-2, 2, -2, 2, 0.5, 20.5);
    expect(transformPointMat4(ortho, [0, 0, -0.5])[2]).toBeCloseTo(0, 5);
    expect(transformPointMat4(ortho, [0, 0, -20.5])[2]).toBeCloseTo(1, 5);
    expect(transformPointMat4(ortho, [0, 0, -10.5])[2]).toBeCloseTo(0.5, 5);
  });

  it('round-trips world -> NDC [0,1] -> world via unprojectNdcToWorld', () => {
    const view = mat4LookAt([1.5, 1.2, 2.4], [0, 0.2, 0], [0, 1, 0]);
    const proj = mat4PerspectiveZeroToOne(Math.PI / 4, 1.6, 0.05, 40.0);
    const vp = mat4Multiply(proj, view);
    const invVp = mat4Invert(vp);
    expect(invVp).not.toBeNull();

    const worldPt: [number, number, number] = [-0.35, 0.42, 0.18];
    const ndc = transformPointMat4(vp, worldPt);
    expect(ndc[2]).toBeGreaterThan(0);
    expect(ndc[2]).toBeLessThan(1);

    const recovered = unprojectNdcToWorld(invVp!, ndc[0], ndc[1], ndc[2]);
    expect(recovered[0]).toBeCloseTo(worldPt[0], 4);
    expect(recovered[1]).toBeCloseTo(worldPt[1], 4);
    expect(recovered[2]).toBeCloseTo(worldPt[2], 4);
  });

  it('produces an orthonormal rotation matrix from a quaternion', () => {
    const q = quatNormalize([0.2, -0.4, 0.3, 0.85]);
    const m = quatToMat3(q);
    // Column lengths should be 1
    expect(Math.hypot(m[0], m[1], m[2])).toBeCloseTo(1, 5);
    expect(Math.hypot(m[3], m[4], m[5])).toBeCloseTo(1, 5);
    expect(Math.hypot(m[6], m[7], m[8])).toBeCloseTo(1, 5);
    // Columns orthogonal
    expect(m[0] * m[3] + m[1] * m[4] + m[2] * m[5]).toBeCloseTo(0, 5);
  });

  it('generates screen ray passing through target at canvas center', () => {
    const view = mat4LookAt([0, 1, 3], [0, 0, 0], [0, 1, 0]);
    const proj = mat4PerspectiveZeroToOne(Math.PI / 3, 1.0, 0.1, 100);
    const invVp = mat4Invert(mat4Multiply(proj, view))!;
    const ray = screenRayFromPointer(invVp, 0.5, 0.5);
    expect(vec3Length(ray.direction)).toBeCloseTo(1, 5);
    const expectedDir = vec3Normalize([0, -1, -3]);
    expect(ray.direction[0]).toBeCloseTo(expectedDir[0], 4);
    expect(ray.direction[1]).toBeCloseTo(expectedDir[1], 4);
    expect(ray.direction[2]).toBeCloseTo(expectedDir[2], 4);
  });
});

describe('L2 Spherical Harmonics & cubemap lighting estimation', () => {
  it('evaluates SH_C0 and L2 basis cleanly', () => {
    expect(SH_C0).toBeCloseTo(0.28209479, 5);
    const b = evalShBasisL2([0, 1, 0]);
    expect(b.length).toBe(9);
    expect(b[0]).toBeCloseTo(SH_C0, 5);
  });

  it('recovers constant radiance ambient irradiance from uniform cubemap', () => {
    const size = 16;
    const faces: Float32Array[] = [];
    for (let f = 0; f < 6; f++) {
      const data = new Float32Array(size * size * 4);
      for (let i = 0; i < size * size; i++) {
        data[i * 4 + 0] = 0.6;
        data[i * 4 + 1] = 0.4;
        data[i * 4 + 2] = 0.2;
        data[i * 4 + 3] = 1.0;
      }
      faces.push(data);
    }

    const est = projectCubemapToShL2AndKeyLight(faces, size);
    // Irradiance of uniform radiance L over hemisphere is pi * L;
    // evalShIrradiance returns diffuse irradiance / pi = L (albedo-ready)
    const irrUp = evalShIrradiance(est.shCoefficients, [0, 1, 0]);
    const irrSide = evalShIrradiance(est.shCoefficients, [1, 0, 0]);
    expect(irrUp[0]).toBeCloseTo(0.6, 2);
    expect(irrUp[1]).toBeCloseTo(0.4, 2);
    expect(irrUp[2]).toBeCloseTo(0.2, 2);
    expect(irrSide[0]).toBeCloseTo(0.6, 2);
  });

  it('estimates dominant key light direction from a bright directional spot in cubemap', () => {
    const size = 16;
    const targetDir = vec3Normalize([-0.6, 0.7, 0.35]);
    const faces: Float32Array[] = [];

    const faceDir = (face: number, u: number, v: number): [number, number, number] => {
      switch (face) {
        case 0: return vec3Normalize([1, -v, -u]);   // +X
        case 1: return vec3Normalize([-1, -v, u]);   // -X
        case 2: return vec3Normalize([u, 1, v]);     // +Y
        case 3: return vec3Normalize([u, -1, -v]);   // -Y
        case 4: return vec3Normalize([u, -v, 1]);    // +Z
        default: return vec3Normalize([-u, -v, -1]); // -Z
      }
    };

    for (let f = 0; f < 6; f++) {
      const data = new Float32Array(size * size * 4);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const u = ((x + 0.5) / size) * 2 - 1;
          const v = ((y + 0.5) / size) * 2 - 1;
          const d = faceDir(f, u, v);
          const dot = d[0] * targetDir[0] + d[1] * targetDir[1] + d[2] * targetDir[2];
          const spot = dot > 0.92 ? Math.pow((dot - 0.92) / 0.08, 2) * 18.0 : 0.0;
          const idx = (y * size + x) * 4;
          data[idx + 0] = 0.15 + spot * 1.0;
          data[idx + 1] = 0.16 + spot * 0.85;
          data[idx + 2] = 0.2 + spot * 0.55;
          data[idx + 3] = 1.0;
        }
      }
      faces.push(data);
    }

    const est = projectCubemapToShL2AndKeyLight(faces, size);
    const alignment =
      est.keyLightDir[0] * targetDir[0] +
      est.keyLightDir[1] * targetDir[1] +
      est.keyLightDir[2] * targetDir[2];
    expect(alignment).toBeGreaterThan(0.95);
    expect(est.keyLightColor[0]).toBeGreaterThan(est.keyLightColor[2]); // warm key light
  });
});

describe('OrbitCamera', () => {
  it('converges smoothly toward preset target and produces valid viewProj/invViewProj', () => {
    const cam = new OrbitCamera({
      target: [0, 0.3, 0],
      yaw: 0.4,
      pitch: 0.35,
      distance: 2.2,
    });
    cam.setPose([0.1, 0.4, -0.1], -0.5, 0.45, 1.8, false);
    for (let i = 0; i < 120; i++) {
      cam.update(1 / 60);
    }
    const pos = cam.getPosition();
    expect(Number.isFinite(pos[0])).toBe(true);
    const vp = cam.getViewProj(16 / 9);
    const invVp = cam.getInvViewProj(16 / 9);
    const originNdc = transformPointMat4(vp, [0.1, 0.4, -0.1]);
    expect(originNdc[0]).toBeCloseTo(0, 2);
    expect(originNdc[1]).toBeCloseTo(0, 2);
    const back = unprojectNdcToWorld(invVp, originNdc[0], originNdc[1], originNdc[2]);
    expect(back[0]).toBeCloseTo(0.1, 2);
  });
});
