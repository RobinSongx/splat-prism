import { type Vec3, vec3Normalize } from './vec';

export const SH_C0 = 0.28209479177387814;
export const SH_C1 = 0.4886025119029199;
export const SH_C2_0 = 1.0925484305920792;
export const SH_C2_2 = 0.31539156525252005;
export const SH_C2_4 = 0.5462742152960396;

// Lambertian convolution coefficients divided by PI so evaluating SH * Y(N)
// directly yields albedo-ready diffuse irradiance E(N)/pi.
export const SH_LAMBERT_BAND0 = 1.0;
export const SH_LAMBERT_BAND1 = 2.0 / 3.0;
export const SH_LAMBERT_BAND2 = 0.25;

export interface EstimatedLighting {
  /** 9 RGB L2 irradiance coefficients (27 floats: [c0r, c0g, c0b, ... c8r, c8g, c8b]) */
  shCoefficients: Float32Array;
  /** Unit direction pointing FROM the scene TOWARD the dominant key light */
  keyLightDir: Vec3;
  /** Linear RGB intensity of the estimated key light */
  keyLightColor: Vec3;
  /** Linear RGB average ambient irradiance */
  ambientColor: Vec3;
  /** Estimated shadow darkness/strength ratio in [0.15, 0.85] */
  shadowStrength: number;
}

export function evalShBasisL2(dir: Vec3): Float32Array {
  const [x, y, z] = vec3Normalize(dir);
  const b = new Float32Array(9);
  b[0] = SH_C0;
  b[1] = SH_C1 * y;
  b[2] = SH_C1 * z;
  b[3] = SH_C1 * x;
  b[4] = SH_C2_0 * x * y;
  b[5] = SH_C2_0 * y * z;
  b[6] = SH_C2_2 * (3 * z * z - 1);
  b[7] = SH_C2_0 * x * z;
  b[8] = SH_C2_4 * (x * x - y * y);
  return b;
}

export function evalShIrradiance(shCoefficients: Float32Array, normal: Vec3): Vec3 {
  const b = evalShBasisL2(normal);
  let r = 0;
  let g = 0;
  let bl = 0;
  for (let i = 0; i < 9; i++) {
    const w = b[i];
    r += shCoefficients[i * 3 + 0] * w;
    g += shCoefficients[i * 3 + 1] * w;
    bl += shCoefficients[i * 3 + 2] * w;
  }
  return [Math.max(0, r), Math.max(0, g), Math.max(0, bl)];
}

export function cubemapFaceDirection(face: number, u: number, v: number): Vec3 {
  switch (face) {
    case 0:
      return vec3Normalize([1, -v, -u]); // +X
    case 1:
      return vec3Normalize([-1, -v, u]); // -X
    case 2:
      return vec3Normalize([u, 1, v]); // +Y
    case 3:
      return vec3Normalize([u, -1, -v]); // -Y
    case 4:
      return vec3Normalize([u, -v, 1]); // +Z
    default:
      return vec3Normalize([-u, -v, -1]); // -Z
  }
}

export function cubemapTexelSolidAngle(u: number, v: number, size: number): number {
  const r2 = 1 + u * u + v * v;
  return 4.0 / (size * size * r2 * Math.sqrt(r2));
}

/**
 * Reference CPU implementation of Pass 0 solid-angle L2 SH projection and peak Key Light estimation.
 * Matches `src/gpu/shaders/lightReduce.wgsl`.
 */
export function projectCubemapToShL2AndKeyLight(
  faces: Float32Array[],
  size: number,
): EstimatedLighting {
  const rawSh = new Float32Array(27);
  let weightSum = 0;
  let totalR = 0;
  let totalG = 0;
  let totalB = 0;

  let maxLum = 0;
  const dirs: Vec3[] = [];
  const lums: number[] = [];
  const rgbList: Vec3[] = [];
  const dOmegas: number[] = [];

  for (let f = 0; f < 6; f++) {
    const data = faces[f];
    for (let y = 0; y < size; y++) {
      const v = ((y + 0.5) / size) * 2 - 1;
      for (let x = 0; x < size; x++) {
        const u = ((x + 0.5) / size) * 2 - 1;
        const dOmega = cubemapTexelSolidAngle(u, v, size);
        const dir = cubemapFaceDirection(f, u, v);
        const idx = (y * size + x) * 4;
        const r = Math.max(0, data[idx + 0]);
        const g = Math.max(0, data[idx + 1]);
        const b = Math.max(0, data[idx + 2]);
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        const basis = evalShBasisL2(dir);
        for (let k = 0; k < 9; k++) {
          const w = basis[k] * dOmega;
          rawSh[k * 3 + 0] += r * w;
          rawSh[k * 3 + 1] += g * w;
          rawSh[k * 3 + 2] += b * w;
        }

        weightSum += dOmega;
        totalR += r * dOmega;
        totalG += g * dOmega;
        totalB += b * dOmega;

        if (lum > maxLum) maxLum = lum;
        dirs.push(dir);
        lums.push(lum);
        rgbList.push([r, g, b]);
        dOmegas.push(dOmega);
      }
    }
  }

  // Normalize exact sphere solid angle (4*PI) to eliminate discrete cubemap sum drift
  const normScale = weightSum > 1e-6 ? (4 * Math.PI) / weightSum : 1;
  const shCoefficients = new Float32Array(27);
  for (let k = 0; k < 9; k++) {
    const bandMul =
      k === 0 ? SH_LAMBERT_BAND0 : k < 4 ? SH_LAMBERT_BAND1 : SH_LAMBERT_BAND2;
    const scale = normScale * bandMul;
    shCoefficients[k * 3 + 0] = rawSh[k * 3 + 0] * scale;
    shCoefficients[k * 3 + 1] = rawSh[k * 3 + 1] * scale;
    shCoefficients[k * 3 + 2] = rawSh[k * 3 + 2] * scale;
  }

  const avgR = weightSum > 1e-6 ? totalR / weightSum : 0.25;
  const avgG = weightSum > 1e-6 ? totalG / weightSum : 0.25;
  const avgB = weightSum > 1e-6 ? totalB / weightSum : 0.25;
  const avgLum = 0.2126 * avgR + 0.7152 * avgG + 0.0722 * avgB;

  // Estimate dominant key light from upper-hemisphere/peak bright cluster
  const threshold = Math.max(avgLum * 1.4, maxLum * 0.45);
  let kx = 0;
  let ky = 0;
  let kz = 0;
  let kr = 0;
  let kg = 0;
  let kb = 0;
  let kWeight = 0;
  let kEnergy = 0;

  for (let i = 0; i < lums.length; i++) {
    const lum = lums[i];
    if (lum >= threshold && lum > 1e-4) {
      const excess = lum - avgLum * 0.8;
      const w = Math.max(0, excess) * Math.max(0, excess) * dOmegas[i];
      const d = dirs[i];
      kx += d[0] * w;
      ky += d[1] * w;
      kz += d[2] * w;
      kr += rgbList[i][0] * w;
      kg += rgbList[i][1] * w;
      kb += rgbList[i][2] * w;
      kWeight += w;
      kEnergy += lum * dOmegas[i];
    }
  }

  let keyLightDir: Vec3 = vec3Normalize([-0.55, 0.72, 0.42]);
  let keyLightColor: Vec3 = [1.4, 1.32, 1.18];
  let shadowStrength = 0.55;

  if (kWeight > 1e-6) {
    const rawDir = vec3Normalize([kx, ky, kz]);
    // Keep shadow-casting key light above the horizon for stable shadow maps
    if (rawDir[1] < 0.18) {
      keyLightDir = vec3Normalize([rawDir[0], 0.35, rawDir[2]]);
    } else {
      keyLightDir = rawDir;
    }
    const meanKeyR = kr / kWeight;
    const meanKeyG = kg / kWeight;
    const meanKeyB = kb / kWeight;
    const keyLum = Math.max(0.05, 0.2126 * meanKeyR + 0.7152 * meanKeyG + 0.0722 * meanKeyB);
    const ratio = Math.min(3.2, Math.max(0.6, keyLum / Math.max(avgLum, 0.08)));
    const gain = Math.min(2.6, Math.max(0.8, 0.7 + ratio * 0.55));
    keyLightColor = [
      (meanKeyR / keyLum) * gain,
      (meanKeyG / keyLum) * gain,
      (meanKeyB / keyLum) * gain,
    ];
    const totalLumIntegral = Math.max(avgLum * weightSum, 1e-4);
    const directionalFrac = Math.min(1, kEnergy / totalLumIntegral);
    shadowStrength = Math.min(0.82, Math.max(0.28, 0.32 + directionalFrac * 0.55));
  }

  return {
    shCoefficients,
    keyLightDir,
    keyLightColor,
    ambientColor: [avgR, avgG, avgB],
    shadowStrength,
  };
}

export function createNeutralDefaultLighting(): EstimatedLighting {
  const sh = new Float32Array(27);
  // Neutral studio white ambient ~0.42
  sh[0] = 0.42 / SH_C0;
  sh[1] = 0.42 / SH_C0;
  sh[2] = 0.44 / SH_C0;
  return {
    shCoefficients: sh,
    keyLightDir: vec3Normalize([0.4, 0.85, 0.35]),
    keyLightColor: [1.25, 1.25, 1.25],
    ambientColor: [0.42, 0.42, 0.44],
    shadowStrength: 0.42,
  };
}
