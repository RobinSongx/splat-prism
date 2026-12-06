import { SH_C0 } from '../math/sh';
import {
  type Quat,
  type Vec3,
  quatFromAxisAngle,
  quatNormalize,
  vec3Cross,
  vec3Dot,
  vec3Length,
  vec3Normalize,
  vec3Sub,
} from '../math/vec';
import type { ProxyGroup, SceneBounds, SceneData, SemanticClassDef } from './types';

// Deterministic xorshift32 PRNG for reproducible instant-load scene generation
function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

function quatFromNormal(normal: Vec3): Quat {
  const n = vec3Normalize(normal);
  const up: Vec3 = [0, 1, 0];
  const d = vec3Dot(up, n);
  if (d > 0.9999) return [0, 0, 0, 1];
  if (d < -0.9999) return [1, 0, 0, 0];
  const axis = vec3Normalize(vec3Cross(up, n));
  const angle = Math.acos(Math.max(-1, Math.min(1, d)));
  return quatNormalize(quatFromAxisAngle(axis, angle));
}

function linearToSh0(c: number): number {
  return (c - 0.5) / SH_C0;
}

// Warm desk lamp position (ID 2 bulb) and studio ambient lighting model baked into the 3DGS
const LAMP_POS: Vec3 = [-0.54, 0.62, -0.22];
const LAMP_COLOR: Vec3 = [1.28, 0.96, 0.62];
const COOL_FILL_DIR: Vec3 = vec3Normalize([0.75, 0.55, 0.5]);
const COOL_FILL_COLOR: Vec3 = [0.24, 0.31, 0.42];

function bakeStudioRadiance(
  pos: Vec3,
  normal: Vec3,
  albedo: Vec3,
  ao = 1.0,
  emissive: Vec3 = [0, 0, 0],
): Vec3 {
  const toLamp = vec3Sub(LAMP_POS, pos);
  const dist = Math.max(0.18, vec3Length(toLamp));
  const lDir = [toLamp[0] / dist, toLamp[1] / dist, toLamp[2] / dist] as Vec3;
  const nDotL = Math.max(0, vec3Dot(normal, lDir));
  const atten = 1.0 / (0.65 + 0.85 * dist * dist);

  // Soft lamp shade directional cone pointing downward-right toward desk center
  const coneAxis = vec3Normalize([0.52, -0.78, 0.34]);
  const lampToP = [-lDir[0], -lDir[1], -lDir[2]] as Vec3;
  const coneDot = vec3Dot(coneAxis, lampToP);
  const spot = Math.max(0.18, Math.min(1.0, (coneDot - 0.05) / 0.65));

  const nDotFill = Math.max(0, vec3Dot(normal, COOL_FILL_DIR)) * 0.65 + 0.35;
  const hemi = 0.5 + 0.5 * normal[1];

  // Desk contact shadow darkening under props for realistic studio depth
  let contactAo = ao;
  if (Math.abs(pos[1]) < 0.035) {
    // Under mug [0.34, 0.24]
    const dMug = Math.hypot(pos[0] - 0.34, pos[2] - 0.24);
    if (dMug < 0.13) contactAo *= 0.42 + 0.58 * Math.min(1, Math.max(0, (dMug - 0.065) / 0.065));
    // Under books [-0.36, 0.16]
    if (Math.abs(pos[0] + 0.36) < 0.19 && Math.abs(pos[2] - 0.16) < 0.14) {
      contactAo *= 0.48;
    }
    // Under bridge [-0.32..0.36, -0.34..-0.02]
    if (pos[0] > -0.34 && pos[0] < 0.38 && pos[2] > -0.36 && pos[2] < 0.02) {
      contactAo *= 0.62;
    }
    // Under plant [0.66, -0.22]
    const dPlant = Math.hypot(pos[0] - 0.66, pos[2] + 0.22);
    if (dPlant < 0.16) contactAo *= 0.45 + 0.55 * Math.min(1, Math.max(0, (dPlant - 0.08) / 0.08));
  }

  const r =
    emissive[0] +
    albedo[0] *
      contactAo *
      (LAMP_COLOR[0] * nDotL * atten * spot + COOL_FILL_COLOR[0] * nDotFill + 0.14 * hemi);
  const g =
    emissive[1] +
    albedo[1] *
      contactAo *
      (LAMP_COLOR[1] * nDotL * atten * spot + COOL_FILL_COLOR[1] * nDotFill + 0.15 * hemi);
  const b =
    emissive[2] +
    albedo[2] *
      contactAo *
      (LAMP_COLOR[2] * nDotL * atten * spot + COOL_FILL_COLOR[2] * nDotFill + 0.18 * hemi);

  return [Math.max(0.005, r), Math.max(0.005, g), Math.max(0.005, b)];
}

class SplatBuilder {
  private positions: number[] = [];
  private scales: number[] = [];
  private rotations: number[] = [];
  private opacities: number[] = [];
  private sh0: number[] = [];
  private semanticIds: number[] = [];
  private classCounts = new Map<number, number>();

  add(
    pos: Vec3,
    normal: Vec3,
    tangentScaleA: number,
    normalScale: number,
    tangentScaleB: number,
    opacity: number,
    color: Vec3,
    semanticId: number,
  ): void {
    const q = quatFromNormal(normal);
    this.positions.push(pos[0], pos[1], pos[2]);
    this.scales.push(tangentScaleA, normalScale, tangentScaleB);
    this.rotations.push(q[0], q[1], q[2], q[3]);
    this.opacities.push(opacity);
    this.sh0.push(linearToSh0(color[0]), linearToSh0(color[1]), linearToSh0(color[2]));
    this.semanticIds.push(semanticId);
    this.classCounts.set(semanticId, (this.classCounts.get(semanticId) ?? 0) + 1);
  }

  addBoxSurface(
    center: Vec3,
    half: Vec3,
    count: number,
    rng: () => number,
    semanticId: number,
    albedoFn: (p: Vec3, n: Vec3) => Vec3,
    scaleFactor = 1.0,
    opacity = 0.94,
  ): void {
    const areaX = 4 * half[1] * half[2];
    const areaY = 4 * half[0] * half[2];
    const areaZ = 4 * half[0] * half[1];
    const totalArea = 2 * (areaX + areaY + areaZ);
    const avgSplatArea = totalArea / Math.max(1, count);
    const baseRadius = Math.sqrt(avgSplatArea) * 0.78 * scaleFactor;
    const thin = Math.max(0.0025, baseRadius * 0.28);

    const pTop = areaY / totalArea;
    const pBot = (2 * areaY) / totalArea;
    const pPosX = (2 * areaY + areaX) / totalArea;
    const pNegX = (2 * areaY + 2 * areaX) / totalArea;
    const pPosZ = (2 * areaY + 2 * areaX + areaZ) / totalArea;

    for (let i = 0; i < count; i++) {
      const f = rng();
      const u = rng() * 2 - 1;
      const v = rng() * 2 - 1;
      let p: Vec3;
      let n: Vec3;
      if (f < pTop) {
        p = [center[0] + u * half[0], center[1] + half[1], center[2] + v * half[2]];
        n = [0, 1, 0];
      } else if (f < pBot) {
        p = [center[0] + u * half[0], center[1] - half[1], center[2] + v * half[2]];
        n = [0, -1, 0];
      } else if (f < pPosX) {
        p = [center[0] + half[0], center[1] + u * half[1], center[2] + v * half[2]];
        n = [1, 0, 0];
      } else if (f < pNegX) {
        p = [center[0] - half[0], center[1] + u * half[1], center[2] + v * half[2]];
        n = [-1, 0, 0];
      } else if (f < pPosZ) {
        p = [center[0] + u * half[0], center[1] + v * half[1], center[2] + half[2]];
        n = [0, 0, 1];
      } else {
        p = [center[0] + u * half[0], center[1] + v * half[1], center[2] - half[2]];
        n = [0, 0, -1];
      }
      const jitter = 0.85 + rng() * 0.3;
      const albedo = albedoFn(p, n);
      const col = bakeStudioRadiance(p, n, albedo);
      this.add(p, n, baseRadius * jitter, thin, baseRadius * jitter, opacity, col, semanticId);
    }
  }

  build() {
    const count = this.opacities.length;
    const positions = new Float32Array(this.positions);
    const scales = new Float32Array(this.scales);
    const rotations = new Float32Array(this.rotations);
    const opacities = new Float32Array(this.opacities);
    const sh0 = new Float32Array(this.sh0);
    const semanticIds = new Uint32Array(this.semanticIds);

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < count; i++) {
      const x = positions[i * 3 + 0];
      const y = positions[i * 3 + 1];
      const z = positions[i * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    const center: Vec3 = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
    const radius = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5;
    const bounds: SceneBounds = {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      center,
      radius,
    };

    return {
      splats: {
        count,
        shDegree: 0 as const,
        positions,
        scales,
        rotations,
        opacities,
        sh0,
        semanticIds,
        hasAuthoredSemantics: true,
        colorSpace: 'linear' as const,
      },
      classCounts: this.classCounts,
      bounds,
    };
  }
}

/**
 * Generates the curated ~110K anisotropic surface-aligned Studio Desk 3DGS scene
 * with 6 semantic objects, directional warm desk lamp radiance, and 1:1 proxy colliders.
 */
export function generateStudioDeskScene(): SceneData {
  const rng = createRng(20261206);
  const b = new SplatBuilder();

  // =========================================================================
  // ID 0: Walnut Desk Surface + Studio Corner Walls (~39,000 splats)
  // =========================================================================
  const woodColor = (p: Vec3, _n: Vec3): Vec3 => {
    const grain =
      Math.sin(p[0] * 18.0 + Math.sin(p[2] * 9.0) * 1.4) * 0.5 +
      0.5 +
      Math.sin(p[0] * 55.0 + p[2] * 6.0) * 0.15;
    const g = Math.max(0, Math.min(1, grain));
    return [0.32 + g * 0.14, 0.21 + g * 0.095, 0.13 + g * 0.055];
  };

  // Top surface dense stratified grid with tight radii for razor-clean tabletop at y = 0.0
  const deskCols = 180;
  const deskRows = 120;
  for (let r = 0; r < deskRows; r++) {
    for (let c = 0; c < deskCols; c++) {
      const x = -1.15 + ((c + 0.35 + rng() * 0.3) / deskCols) * 2.3;
      const z = -0.74 + ((r + 0.35 + rng() * 0.3) / deskRows) * 1.48;
      const p: Vec3 = [x, -0.0015 + (rng() - 0.5) * 0.001, z];
      const n: Vec3 = [0, 1, 0];
      const col = bakeStudioRadiance(p, n, woodColor(p, n));
      b.add(p, n, 0.0086, 0.0022, 0.0086, 0.97, col, 0);
    }
  }
  // Desk slab sides & front thickness
  b.addBoxSurface([0, -0.03, 0], [1.15, 0.03, 0.74], 4200, rng, 0, woodColor, 0.84, 0.96);

  // Studio back wall (z = -0.78) & left accent wall (x = -1.18): stratified grid for razor-clean edges
  const wallColor = (p: Vec3): Vec3 => {
    const tex = Math.sin(p[0] * 14 + p[1] * 21) * 0.015;
    return [0.22 + tex, 0.24 + tex, 0.28 + tex];
  };
  const bwCols = 150;
  const bwRows = 85;
  for (let r = 0; r < bwRows; r++) {
    for (let c = 0; c < bwCols; c++) {
      const x = -1.18 + ((c + 0.35 + rng() * 0.3) / bwCols) * 2.36;
      const y = -0.06 + ((r + 0.35 + rng() * 0.3) / bwRows) * 1.18;
      const p: Vec3 = [x, y, -0.78];
      const n: Vec3 = [0, 0, 1];
      const col = bakeStudioRadiance(p, n, wallColor(p));
      b.add(p, n, 0.0108, 0.0028, 0.0108, 0.96, col, 0);
    }
  }
  const lwCols = 100;
  const lwRows = 85;
  for (let r = 0; r < lwRows; r++) {
    for (let c = 0; c < lwCols; c++) {
      const z = -0.78 + ((c + 0.35 + rng() * 0.3) / lwCols) * 1.54;
      const y = -0.06 + ((r + 0.35 + rng() * 0.3) / lwRows) * 1.18;
      const p: Vec3 = [-1.18, y, z];
      const n: Vec3 = [1, 0, 0];
      const col = bakeStudioRadiance(p, n, wallColor(p));
      b.add(p, n, 0.0108, 0.0028, 0.0108, 0.96, col, 0);
    }
  }

  // =========================================================================
  // ID 1: Ceramic Mug with Hollow Handle at [0.34, 0, 0.24] (~13,000 splats)
  // =========================================================================
  const mugCx = 0.34;
  const mugCz = 0.24;
  const mugR = 0.072;
  const mugH = 0.155;
  // Outer + inner cylindrical ceramic wall
  for (let i = 0; i < 8200; i++) {
    const theta = rng() * Math.PI * 2;
    const y = rng() * mugH;
    const isOuter = rng() < 0.72;
    const r = isOuter ? mugR : mugR - 0.008;
    const nx = Math.cos(theta) * (isOuter ? 1 : -1);
    const nz = Math.sin(theta) * (isOuter ? 1 : -1);
    const p: Vec3 = [mugCx + Math.cos(theta) * r, y, mugCz + Math.sin(theta) * r];
    const n: Vec3 = [nx, 0, nz];
    // Cream stoneware with terracotta lower glaze band and indigo lip rim
    let albedo: Vec3 = [0.84, 0.80, 0.73];
    if (y < 0.042) albedo = [0.72, 0.42, 0.28];
    else if (y > mugH - 0.012) albedo = [0.24, 0.36, 0.56];
    const col = bakeStudioRadiance(p, n, albedo, isOuter ? 1.0 : 0.55);
    b.add(p, n, 0.0075, 0.0028, 0.0075, 0.96, col, 1);
  }
  // Rim + coffee liquid surface
  for (let i = 0; i < 1600; i++) {
    const theta = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng()) * (mugR - 0.006);
    const p: Vec3 = [mugCx + Math.cos(theta) * rad, mugH - 0.028, mugCz + Math.sin(theta) * rad];
    const col = bakeStudioRadiance(p, [0, 1, 0], [0.16, 0.09, 0.05], 0.7);
    b.add(p, [0, 1, 0], 0.008, 0.0025, 0.008, 0.96, col, 1);
  }
  // C-shaped hollow ceramic handle along +X
  const handleCenterX = mugCx + mugR + 0.006;
  const handleCenterY = mugH * 0.52;
  const handleR = 0.046;
  const tubeR = 0.0105;
  for (let i = 0; i < 3200; i++) {
    const phi = -Math.PI * 0.55 + rng() * Math.PI * 1.1; // right half C-arc
    const psi = rng() * Math.PI * 2;
    const cx = handleCenterX + Math.cos(phi) * handleR;
    const cy = handleCenterY + Math.sin(phi) * handleR;
    const rx = Math.cos(phi) * Math.cos(psi);
    const ry = Math.sin(phi) * Math.cos(psi);
    const rz = Math.sin(psi);
    const p: Vec3 = [cx + rx * tubeR, cy + ry * tubeR, mugCz + rz * tubeR];
    const n: Vec3 = vec3Normalize([rx, ry, rz]);
    const col = bakeStudioRadiance(p, n, [0.82, 0.77, 0.70]);
    b.add(p, n, 0.0055, 0.0035, 0.0055, 0.95, col, 1);
  }

  // =========================================================================
  // ID 2: Warm Studio Desk Lamp at [-0.72, 0, -0.34] (~14,000 splats)
  // =========================================================================
  const lampBx = -0.72;
  const lampBz = -0.34;
  // Weighted matte charcoal cylindrical base
  for (let i = 0; i < 2800; i++) {
    const theta = rng() * Math.PI * 2;
    const onTop = rng() < 0.55;
    const r = onTop ? Math.sqrt(rng()) * 0.115 : 0.115;
    const y = onTop ? 0.032 : rng() * 0.032;
    const p: Vec3 = [lampBx + Math.cos(theta) * r, y, lampBz + Math.sin(theta) * r];
    const n: Vec3 = onTop ? [0, 1, 0] : [Math.cos(theta), 0, Math.sin(theta)];
    const col = bakeStudioRadiance(p, n, [0.16, 0.17, 0.19]);
    b.add(p, n, 0.009, 0.0035, 0.009, 0.96, col, 2);
  }
  // Articulated brass stem from base -> elbow -> shade
  const pBase: Vec3 = [lampBx, 0.03, lampBz];
  const pElbow: Vec3 = [lampBx - 0.08, 0.42, lampBz - 0.05];
  const pHead: Vec3 = [-0.57, 0.67, -0.24];
  const addRod = (a: Vec3, c: Vec3, radius: number, count: number) => {
    const axis = vec3Sub(c, a);
    const dir = vec3Normalize(axis);
    const tmp: Vec3 = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const uVec = vec3Normalize(vec3Cross(dir, tmp));
    const vVec = vec3Cross(dir, uVec);
    for (let i = 0; i < count; i++) {
      const t = rng();
      const ang = rng() * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const n: Vec3 = [
        uVec[0] * ca + vVec[0] * sa,
        uVec[1] * ca + vVec[1] * sa,
        uVec[2] * ca + vVec[2] * sa,
      ];
      const p: Vec3 = [
        a[0] + axis[0] * t + n[0] * radius,
        a[1] + axis[1] * t + n[1] * radius,
        a[2] + axis[2] * t + n[2] * radius,
      ];
      const col = bakeStudioRadiance(p, n, [0.76, 0.58, 0.28]);
      b.add(p, n, 0.007, 0.004, 0.007, 0.96, col, 2);
    }
  };
  addRod(pBase, pElbow, 0.012, 1800);
  addRod(pElbow, pHead, 0.011, 1600);

  // Conical matte charcoal/brass outer shade + glowing warm inner reflector & HDR bulb
  const shadeAxis = vec3Normalize([0.52, -0.78, 0.34]);
  const sU = vec3Normalize(vec3Cross(shadeAxis, [0, 1, 0]));
  const sV = vec3Cross(shadeAxis, sU);
  for (let i = 0; i < 4600; i++) {
    const t = rng(); // 0 at apex (pHead), 1 at wide rim
    const ang = rng() * Math.PI * 2;
    const rad = 0.032 + t * 0.11;
    const isInner = rng() < 0.42;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    const radial: Vec3 = [
      sU[0] * ca + sV[0] * sa,
      sU[1] * ca + sV[1] * sa,
      sU[2] * ca + sV[2] * sa,
    ];
    const p: Vec3 = [
      pHead[0] + shadeAxis[0] * (t * 0.16) + radial[0] * (isInner ? rad - 0.004 : rad),
      pHead[1] + shadeAxis[1] * (t * 0.16) + radial[1] * (isInner ? rad - 0.004 : rad),
      pHead[2] + shadeAxis[2] * (t * 0.16) + radial[2] * (isInner ? rad - 0.004 : rad),
    ];
    const n: Vec3 = isInner ? [-radial[0], -radial[1], -radial[2]] : radial;
    const col: Vec3 = isInner
      ? [2.4 - t * 0.6, 1.85 - t * 0.5, 0.95 - t * 0.3]
      : bakeStudioRadiance(p, n, t > 0.88 ? [0.78, 0.60, 0.30] : [0.15, 0.16, 0.19]);
    b.add(p, n, 0.009, 0.0035, 0.009, 0.97, col, 2);
  }
  // Luminous warm HDR bulb core at LAMP_POS (drives Pass 0 Key Light cubemap peak!)
  for (let i = 0; i < 3200; i++) {
    const u = rng() * 2 - 1;
    const phi = rng() * Math.PI * 2;
    const sr = Math.sqrt(Math.max(0, 1 - u * u));
    const n: Vec3 = [sr * Math.cos(phi), u, sr * Math.sin(phi)];
    const r = 0.042 + rng() * 0.01;
    const p: Vec3 = [LAMP_POS[0] + n[0] * r, LAMP_POS[1] + n[1] * r, LAMP_POS[2] + n[2] * r];
    b.add(p, n, 0.011, 0.011, 0.011, 0.96, [4.6, 3.45, 1.85], 2);
  }

  // =========================================================================
  // ID 3: Hardcover Book Stack at [-0.36, 0, 0.16] (~14,000 splats)
  // =========================================================================
  const books: Array<{
    center: Vec3;
    half: Vec3;
    cover: Vec3;
    count: number;
  }> = [
    { center: [-0.36, 0.025, 0.16], half: [0.155, 0.025, 0.115], cover: [0.15, 0.34, 0.24], count: 5200 },
    { center: [-0.34, 0.072, 0.15], half: [0.140, 0.022, 0.105], cover: [0.68, 0.24, 0.18], count: 4600 },
    { center: [-0.37, 0.116, 0.17], half: [0.125, 0.022, 0.095], cover: [0.18, 0.27, 0.46], count: 4200 },
  ];
  for (const bk of books) {
    b.addBoxSurface(
      bk.center,
      bk.half,
      bk.count,
      rng,
      3,
      (p, n) => {
        // Cream stacked paper pages on +X and +Z edges
        if (n[0] > 0.5 || n[2] > 0.5) {
          const pageStripe = 0.85 + 0.08 * Math.sin(p[1] * 480);
          return [0.90 * pageStripe, 0.86 * pageStripe, 0.76 * pageStripe];
        }
        return bk.cover;
      },
      0.84,
      0.97,
    );
  }

  // =========================================================================
  // ID 4: Potted Botanical Plant at [0.66, 0, -0.22] (~16,000 splats)
  // =========================================================================
  const plantX = 0.66;
  const plantZ = -0.22;
  const potH = 0.15;
  // Tapered terracotta pot
  for (let i = 0; i < 4600; i++) {
    const theta = rng() * Math.PI * 2;
    const y = rng() * potH;
    const r = 0.068 + (y / potH) * 0.028;
    const rib = Math.sin(theta * 24) * 0.002;
    const p: Vec3 = [plantX + Math.cos(theta) * (r + rib), y, plantZ + Math.sin(theta) * (r + rib)];
    const n: Vec3 = vec3Normalize([Math.cos(theta), -0.15, Math.sin(theta)]);
    const col = bakeStudioRadiance(p, n, [0.72, 0.37, 0.23]);
    b.add(p, n, 0.0085, 0.0032, 0.0085, 0.96, col, 4);
  }
  // Dark potting soil disc
  for (let i = 0; i < 1100; i++) {
    const theta = rng() * Math.PI * 2;
    const rad = Math.sqrt(rng()) * 0.088;
    const p: Vec3 = [plantX + Math.cos(theta) * rad, potH - 0.012 + rng() * 0.006, plantZ + Math.sin(theta) * rad];
    const col = bakeStudioRadiance(p, [0, 1, 0], [0.16, 0.11, 0.08], 0.75);
    b.add(p, [0, 1, 0], 0.009, 0.004, 0.009, 0.96, col, 4);
  }
  // 18 arching botanical leaves (varied length, azimuth, lush emerald/olive palette)
  const leafCount = 18;
  const splatsPerLeaf = 580;
  for (let l = 0; l < leafCount; l++) {
    const az = (l / leafCount) * Math.PI * 2 + (rng() - 0.5) * 0.25;
    const tier = l % 3;
    const reach = 0.11 + tier * 0.048 + rng() * 0.02;
    const archH = 0.13 + (2 - tier) * 0.065 + rng() * 0.025;
    const ca = Math.cos(az);
    const sa = Math.sin(az);
    const tx = -sa;
    const tz = ca;
    const greenShift = (l % 4) * 0.04;

    for (let s = 0; s < splatsPerLeaf; s++) {
      const t = rng(); // 0 stem -> 1 tip
      const wHalf = Math.sin(Math.pow(t, 0.72) * Math.PI) * 0.036;
      const across = (rng() * 2 - 1) * wHalf;
      const dist = t * reach;
      const y = potH + archH * Math.sin(t * Math.PI * 0.78) - Math.abs(across) * 0.15;
      const p: Vec3 = [
        plantX + ca * dist + tx * across,
        y,
        plantZ + sa * dist + tz * across,
      ];
      const n: Vec3 = vec3Normalize([ca * 0.25, 0.92, sa * 0.25]);
      const albedo: Vec3 = [
        0.14 + t * 0.12 + greenShift * 0.5,
        0.38 + t * 0.22 + greenShift,
        0.15 + t * 0.08,
      ];
      const col = bakeStudioRadiance(p, n, albedo, 0.8 + t * 0.2);
      b.add(p, n, 0.0085, 0.0022, 0.0065, 0.94, col, 4);
    }
  }

  // =========================================================================
  // ID 5: Walnut Wooden Monitor Bridge Riser at [0.02, 0, -0.18] (~14,500 splats)
  // Leaves a clear pass-through span (x in [-0.24, 0.28], y in [0, 0.16]) for virtual balls!
  // =========================================================================
  const riserWood = (p: Vec3): Vec3 => {
    const grain = 0.5 + 0.5 * Math.sin(p[0] * 26 + p[2] * 12);
    return [0.46 + grain * 0.12, 0.32 + grain * 0.08, 0.20 + grain * 0.05];
  };
  // Elevated bridge top deck
  b.addBoxSurface([0.02, 0.178, -0.18], [0.34, 0.018, 0.155], 8500, rng, 5, riserWood, 0.84, 0.97);
  // Left leg
  b.addBoxSurface([-0.285, 0.08, -0.18], [0.032, 0.08, 0.145], 3000, rng, 5, riserWood, 0.84, 0.97);
  // Right leg
  b.addBoxSurface([0.325, 0.08, -0.18], [0.032, 0.08, 0.145], 3000, rng, 5, riserWood, 0.84, 0.97);

  const built = b.build();

  const semantics: SemanticClassDef[] = [
    { id: 0, name: '桌面与背景', color: [0.42, 0.56, 0.72], splatCount: built.classCounts.get(0) ?? 0 },
    { id: 1, name: '马克杯', color: [0.95, 0.52, 0.28], splatCount: built.classCounts.get(1) ?? 0 },
    { id: 2, name: '台灯', color: [0.98, 0.82, 0.25], splatCount: built.classCounts.get(2) ?? 0 },
    { id: 3, name: '书堆', color: [0.34, 0.78, 0.56], splatCount: built.classCounts.get(3) ?? 0 },
    { id: 4, name: '盆栽', color: [0.62, 0.46, 0.96], splatCount: built.classCounts.get(4) ?? 0 },
    { id: 5, name: '木质支架', color: [0.94, 0.36, 0.62], splatCount: built.classCounts.get(5) ?? 0 },
  ];

  // Exact 1:1 per-semantic proxy colliders aligned with generated geometry
  const proxyGroups: ProxyGroup[] = [
    {
      semanticId: 0,
      planes: [
        { semanticId: 0, point: [0, 0, 0], normal: [0, 1, 0], halfExtents: [1.15, 0.74] },
      ],
      boxes: [
        // Back wall & left wall containment proxies
        { semanticId: 0, center: [0, 0.55, -0.79], halfExtents: [1.18, 0.6, 0.02] },
        { semanticId: 0, center: [-1.19, 0.55, 0], halfExtents: [0.02, 0.6, 0.78] },
      ],
    },
    {
      semanticId: 1,
      planes: [],
      boxes: [
        { semanticId: 1, center: [0.34, 0.078, 0.24], halfExtents: [0.074, 0.078, 0.074] },
        { semanticId: 1, center: [0.435, 0.08, 0.24], halfExtents: [0.028, 0.048, 0.015] },
      ],
    },
    {
      semanticId: 2,
      planes: [],
      boxes: [
        { semanticId: 2, center: [-0.72, 0.018, -0.34], halfExtents: [0.115, 0.018, 0.115] },
        { semanticId: 2, center: [-0.62, 0.60, -0.26], halfExtents: [0.12, 0.11, 0.12] },
      ],
    },
    {
      semanticId: 3,
      planes: [],
      boxes: [
        { semanticId: 3, center: [-0.36, 0.025, 0.16], halfExtents: [0.155, 0.025, 0.115] },
        { semanticId: 3, center: [-0.34, 0.072, 0.15], halfExtents: [0.140, 0.022, 0.105] },
        { semanticId: 3, center: [-0.37, 0.116, 0.17], halfExtents: [0.125, 0.022, 0.095] },
      ],
    },
    {
      semanticId: 4,
      planes: [],
      boxes: [
        { semanticId: 4, center: [0.66, 0.075, -0.22], halfExtents: [0.092, 0.075, 0.092] },
        { semanticId: 4, center: [0.66, 0.24, -0.22], halfExtents: [0.14, 0.09, 0.14] },
      ],
    },
    {
      semanticId: 5,
      planes: [],
      boxes: [
        { semanticId: 5, center: [0.02, 0.178, -0.18], halfExtents: [0.34, 0.018, 0.155] },
        { semanticId: 5, center: [-0.285, 0.08, -0.18], halfExtents: [0.032, 0.08, 0.145] },
        { semanticId: 5, center: [0.325, 0.08, -0.18], halfExtents: [0.032, 0.08, 0.145] },
      ],
    },
  ];

  return {
    name: 'Studio Desk',
    splats: built.splats,
    semantics,
    proxyGroups,
    bounds: built.bounds,
    defaultCamera: {
      target: [0.02, 0.17, 0.0],
      yaw: 0.34,
      pitch: 0.36,
      distance: 1.72,
    },
    defaultLightProbe: [0.02, 0.24, 0.06],
    notices: [],
  };
}
