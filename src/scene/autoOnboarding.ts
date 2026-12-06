import {
  type Vec3,
  vec3Cross,
  vec3Length,
  vec3Normalize,
  vec3Sub,
} from '../math/vec';
import {
  MAX_SEMANTIC_CLASSES,
  SEMANTIC_PALETTE,
  type MetaJson,
  type ProxyBox,
  type ProxyGroup,
  type ProxyPlane,
  type SceneBounds,
  type SceneData,
  type SemanticClassDef,
  type SplatArrays,
} from './types';

function clampSemanticId(raw: number): number | null {
  if (!Number.isFinite(raw)) return null;
  const id = Math.floor(raw);
  if (id < 0 || id >= MAX_SEMANTIC_CLASSES) return null;
  return id;
}

function hexToRgb(hex: string): Vec3 {
  const clean = hex.replace('#', '');
  if (clean.length !== 6) return [0.5, 0.7, 0.9];
  return [
    parseInt(clean.slice(0, 2), 16) / 255,
    parseInt(clean.slice(2, 4), 16) / 255,
    parseInt(clean.slice(4, 6), 16) / 255,
  ];
}

function computeExactBounds(positions: Float32Array, count: number): SceneBounds {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const p3 = i * 3;
    const x = positions[p3 + 0];
    const y = positions[p3 + 1];
    const z = positions[p3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  if (!Number.isFinite(minX)) {
    return { min: [-1, 0, -1], max: [1, 1, 1], center: [0, 0.5, 0], radius: 1.5 };
  }
  const center: Vec3 = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  const radius = Math.max(0.1, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5);
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], center, radius };
}

/**
 * Outlier-resistant bounds (2nd-98th percentile over sampled opaque splats) for large real-world
 * 1M-2M+ scans where a handful of distant sky/floater splats would otherwise crush the hero subject.
 */
function computeRobustBounds(arrays: SplatArrays): SceneBounds {
  const n = arrays.count;
  if (n < 2000) {
    return computeExactBounds(arrays.positions, n);
  }

  const maxSamples = 16_384;
  const stride = Math.max(1, Math.floor(n / maxSamples));
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  const pos = arrays.positions;
  const ops = arrays.opacities;

  for (let i = 0; i < n; i += stride) {
    if (ops[i] < 0.2) continue;
    const p3 = i * 3;
    const x = pos[p3 + 0];
    const y = pos[p3 + 1];
    const z = pos[p3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    xs.push(x);
    ys.push(y);
    zs.push(z);
  }
  if (xs.length < 32) {
    return computeExactBounds(pos, n);
  }

  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  zs.sort((a, b) => a - b);

  const lo = Math.floor(xs.length * 0.02);
  const hi = Math.min(xs.length - 1, Math.ceil(xs.length * 0.98) - 1);
  const minX = xs[lo];
  const maxX = xs[hi];
  const minY = ys[lo];
  const maxY = ys[hi];
  const minZ = zs[lo];
  const maxZ = zs[hi];

  const center: Vec3 = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  const radius = Math.max(0.1, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5);
  return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ], center, radius };
}

function normalizeSceneInPlace(arrays: SplatArrays, preserveTransform: boolean): SceneBounds {
  const bounds = computeRobustBounds(arrays);
  if (preserveTransform) return bounds;

  // Normalize so core scene fits comfortably around radius ~1.4m with lower surface near y=0
  const targetRadius = 1.4;
  const scale = bounds.radius > 0.01 ? targetRadius / bounds.radius : 1;
  const cx = bounds.center[0];
  const baseY = bounds.min[1];
  const cz = bounds.center[2];

  const pos = arrays.positions;
  const scl = arrays.scales;
  const n = arrays.count;
  for (let i = 0; i < n; i++) {
    const p3 = i * 3;
    pos[p3 + 0] = (pos[p3 + 0] - cx) * scale;
    pos[p3 + 1] = (pos[p3 + 1] - baseY) * scale;
    pos[p3 + 2] = (pos[p3 + 2] - cz) * scale;
    scl[p3 + 0] *= scale;
    scl[p3 + 1] *= scale;
    scl[p3 + 2] *= scale;
  }
  return {
    min: [
      (bounds.min[0] - cx) * scale,
      0,
      (bounds.min[2] - cz) * scale,
    ],
    max: [
      (bounds.max[0] - cx) * scale,
      (bounds.max[1] - baseY) * scale,
      (bounds.max[2] - cz) * scale,
    ],
    center: [0, (bounds.center[1] - baseY) * scale, 0],
    radius: bounds.radius * scale,
  };
}

interface DetectedPlane {
  point: Vec3;
  normal: Vec3;
  threshold: number;
}

/**
 * Deterministic RANSAC dominant floor/tabletop plane detector biased toward low-Y horizontal planes.
 */
function detectDominantFloorPlane(arrays: SplatArrays, bounds: SceneBounds): DetectedPlane {
  const n = arrays.count;
  const heightSpan = Math.max(0.05, bounds.max[1] - bounds.min[1]);
  const lowBandY = bounds.min[1] + heightSpan * 0.42;
  const pos = arrays.positions;
  const ops = arrays.opacities;

  const candidates: number[] = [];
  const stride = Math.max(1, Math.floor(n / 2000));
  for (let i = 0; i < n; i += stride) {
    const p3 = i * 3;
    const py = pos[p3 + 1];
    if (
      ops[i] > 0.25 &&
      py >= bounds.min[1] - heightSpan * 0.1 &&
      py <= lowBandY &&
      pos[p3 + 0] >= bounds.min[0] &&
      pos[p3 + 0] <= bounds.max[0] &&
      pos[p3 + 2] >= bounds.min[2] &&
      pos[p3 + 2] <= bounds.max[2]
    ) {
      candidates.push(i);
    }
  }
  if (candidates.length < 12) {
    return {
      point: [bounds.center[0], bounds.min[1], bounds.center[2]],
      normal: [0, 1, 0],
      threshold: Math.max(0.03, heightSpan * 0.06),
    };
  }

  let seed = 1337;
  const randInt = (max: number) => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed % max;
  };

  const tol = Math.max(0.025, heightSpan * 0.045);
  let bestScore = -1;
  let bestNormal: Vec3 = [0, 1, 0];
  let bestPoint: Vec3 = [bounds.center[0], bounds.min[1], bounds.center[2]];

  const iters = 90;
  for (let it = 0; it < iters; it++) {
    const i0 = candidates[randInt(candidates.length)];
    const i1 = candidates[randInt(candidates.length)];
    const i2 = candidates[randInt(candidates.length)];
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;

    const p0: Vec3 = [pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]];
    const p1: Vec3 = [pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]];
    const p2: Vec3 = [pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]];

    const cross = vec3Cross(vec3Sub(p1, p0), vec3Sub(p2, p0));
    if (vec3Length(cross) < 1e-5) continue;
    let normal = vec3Normalize(cross);
    if (normal[1] < 0) normal = [-normal[0], -normal[1], -normal[2]];
    if (normal[1] < 0.8) continue;

    const nx = normal[0];
    const ny = normal[1];
    const nz = normal[2];
    const p0x = p0[0];
    const p0y = p0[1];
    const p0z = p0[2];

    let inliers = 0;
    let sumY = 0;
    for (let k = 0; k < candidates.length; k++) {
      const idx3 = candidates[k] * 3;
      const dist = Math.abs(
        (pos[idx3 + 0] - p0x) * nx +
          (pos[idx3 + 1] - p0y) * ny +
          (pos[idx3 + 2] - p0z) * nz,
      );
      if (dist <= tol) {
        inliers++;
        sumY += pos[idx3 + 1];
      }
    }
    if (inliers > bestScore) {
      bestScore = inliers;
      bestNormal = normal;
      bestPoint = [bounds.center[0], sumY / Math.max(1, inliers), bounds.center[2]];
    }
  }

  return { point: bestPoint, normal: bestNormal, threshold: tol * 1.4 };
}

interface VoxelCell {
  gx: number;
  gy: number;
  gz: number;
  totalCount: number;
  opaqueCount: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  opMinX: number;
  opMinY: number;
  opMinZ: number;
  opMaxX: number;
  opMaxY: number;
  opMaxZ: number;
  semId: number;
}

const VOXEL_HALF_RANGE = 1023;
const VOXEL_OFFSET = 1024;
const VOXEL_STRIDE_Y = 2048;
const VOXEL_STRIDE_X = 2048 * 2048; // 4,194,304 (max key ~8.58e9 << 2^53)

function packVoxelKey(gx: number, gy: number, gz: number): number {
  return (gx + VOXEL_OFFSET) * VOXEL_STRIDE_X + (gy + VOXEL_OFFSET) * VOXEL_STRIDE_Y + (gz + VOXEL_OFFSET);
}

// Exact SH1..SH3 sign flips under 180-degree rotation around X axis: (x, y, z) -> (x, -y, -z)
const SH_X180_SIGNS = [
  // Band 1: y, z, x
  -1, -1, 1,
  // Band 2: xy, yz, 2zz-xx-yy, xz, xx-yy
  -1, 1, 1, -1, 1,
  // Band 3: y(3xx-yy), xyz, y(4zz-xx-yy), z(2zz-3xx-3yy), x(4zz-xx-yy), z(xx-yy), x(xx-3yy)
  -1, 1, -1, -1, 1, -1, 1,
];

/**
 * Rotates all splats 180 degrees around the X axis (fixing upside-down Y-down COLMAP/INRIA scans):
 * - Positions: (x, y, z) -> (x, -y, -z)
 * - Quaternions: q_rotX180 * q = (qw, -qz, qy, -qx)
 * - SH1-3: exact sign flip on odd-(y,z) basis functions via IEEE-754 sign-bit XOR on f16 packed words.
 */
export function flipSplatsVerticalInPlace(arrays: SplatArrays): void {
  const n = arrays.count;
  const pos = arrays.positions;
  const rot = arrays.rotations;

  for (let i = 0; i < n; i++) {
    const p3 = i * 3;
    pos[p3 + 1] = -pos[p3 + 1];
    pos[p3 + 2] = -pos[p3 + 2];

    const r4 = i * 4;
    const qx = rot[r4 + 0];
    const qy = rot[r4 + 1];
    const qz = rot[r4 + 2];
    const qw = rot[r4 + 3];
    rot[r4 + 0] = qw;
    rot[r4 + 1] = -qz;
    rot[r4 + 2] = qy;
    rot[r4 + 3] = -qx;
  }

  if (arrays.shDegree > 0) {
    const coeffs = arrays.shDegree === 3 ? 15 : arrays.shDegree === 2 ? 8 : 3;
    if (arrays.shRest) {
      const stride = coeffs * 3;
      const shRest = arrays.shRest;
      for (let i = 0; i < n; i++) {
        const base = i * stride;
        for (let k = 0; k < coeffs; k++) {
          if (SH_X180_SIGNS[k] < 0) {
            shRest[base + k] = -shRest[base + k];
            shRest[base + coeffs + k] = -shRest[base + coeffs + k];
            shRest[base + 2 * coeffs + k] = -shRest[base + 2 * coeffs + k];
          }
        }
      }
    }
    if (arrays.shRestPacked) {
      const wordsPerSplat = arrays.shDegree === 3 ? 23 : arrays.shDegree === 2 ? 12 : 5;
      const xorMask = new Uint32Array(wordsPerSplat);
      for (let k = 0; k < coeffs; k++) {
        if (SH_X180_SIGNS[k] < 0) {
          for (let c = 0; c < 3; c++) {
            const elem = k * 3 + c;
            const w = elem >>> 1;
            xorMask[w] |= (elem & 1) === 0 ? 0x00008000 : 0x80000000;
          }
        }
      }
      const packed = arrays.shRestPacked;
      for (let i = 0; i < n; i++) {
        const base = i * wordsPerSplat;
        for (let w = 0; w < wordsPerSplat; w++) {
          if (xorMask[w] !== 0) {
            packed[base + w] = (packed[base + w] ^ xorMask[w]) >>> 0;
          }
        }
      }
    }
  }
}

/**
 * Unifies external scan onboarding (Zero-GC O(N) path tuned for 1M-3M+ splats):
 * 1. Outlier-resistant scale/center normalization (unless meta.worldTransform already aligned it)
 * 2. RANSAC floor plane extraction (semantic 0)
 * 3. Unified 1:1 foreground voxel connected-component clustering <-> ProxyGroup box generation
 *    (honoring authored PLY `semantic_id` or `.meta.json` colliders when provided)
 */
export function onboardRawSplats(
  arrays: SplatArrays,
  fileName: string,
  meta?: MetaJson,
): SceneData {
  const preserveTransform = Boolean(meta?.worldTransform || meta?.proxyColliders);
  const bounds = normalizeSceneInPlace(arrays, preserveTransform);
  const plane = detectDominantFloorPlane(arrays, bounds);

  const halfW = Math.max(0.8, (bounds.max[0] - bounds.min[0]) * 0.55);
  const halfD = Math.max(0.8, (bounds.max[2] - bounds.min[2]) * 0.55);

  const proxyByClass = new Map<number, ProxyGroup>();
  const ensureGroup = (id: number): ProxyGroup => {
    let g = proxyByClass.get(id);
    if (!g) {
      g = { semanticId: id, planes: [], boxes: [] };
      proxyByClass.set(id, g);
    }
    return g;
  };

  if (meta?.proxyColliders) {
    for (const pl of meta.proxyColliders.planes ?? []) {
      const id = clampSemanticId(pl.semanticId);
      if (id !== null) ensureGroup(id).planes.push({ ...pl, semanticId: id });
    }
    for (const bx of meta.proxyColliders.boxes ?? []) {
      const id = clampSemanticId(bx.semanticId);
      if (id !== null) ensureGroup(id).boxes.push({ ...bx, semanticId: id });
    }
  } else {
    const defaultPlane: ProxyPlane = {
      semanticId: 0,
      point: plane.point,
      normal: plane.normal,
      halfExtents: [halfW, halfD],
    };
    ensureGroup(0).planes.push(defaultPlane);
  }

  const n = arrays.count;
  const pos = arrays.positions;
  const ops = arrays.opacities;
  const semIds = arrays.semanticIds;

  // Case A: Authored semantic_id already present in PLY (Zero-GC single-pass AABB accumulator)
  if (arrays.hasAuthoredSemantics) {
    const clsCount = new Uint32Array(MAX_SEMANTIC_CLASSES);
    const minX = new Float32Array(MAX_SEMANTIC_CLASSES).fill(Infinity);
    const minY = new Float32Array(MAX_SEMANTIC_CLASSES).fill(Infinity);
    const minZ = new Float32Array(MAX_SEMANTIC_CLASSES).fill(Infinity);
    const maxX = new Float32Array(MAX_SEMANTIC_CLASSES).fill(-Infinity);
    const maxY = new Float32Array(MAX_SEMANTIC_CLASSES).fill(-Infinity);
    const maxZ = new Float32Array(MAX_SEMANTIC_CLASSES).fill(-Infinity);

    for (let i = 0; i < n; i++) {
      const id = Math.min(MAX_SEMANTIC_CLASSES - 1, semIds[i]);
      semIds[i] = id;
      if (ops[i] <= 0.25) continue;
      const p3 = i * 3;
      const x = pos[p3 + 0];
      const y = pos[p3 + 1];
      const z = pos[p3 + 2];
      clsCount[id]++;
      if (x < minX[id]) minX[id] = x;
      if (y < minY[id]) minY[id] = y;
      if (z < minZ[id]) minZ[id] = z;
      if (x > maxX[id]) maxX[id] = x;
      if (y > maxY[id]) maxY[id] = y;
      if (z > maxZ[id]) maxZ[id] = z;
    }

    for (let id = 1; id < MAX_SEMANTIC_CLASSES; id++) {
      if (clsCount[id] < 4) continue;
      const grp = ensureGroup(id);
      if (grp.boxes.length === 0 && Number.isFinite(minX[id])) {
        const bx: ProxyBox = {
          semanticId: id,
          center: [
            (minX[id] + maxX[id]) * 0.5,
            (minY[id] + maxY[id]) * 0.5,
            (minZ[id] + maxZ[id]) * 0.5,
          ],
          halfExtents: [
            Math.max(0.025, (maxX[id] - minX[id]) * 0.5),
            Math.max(0.025, (maxY[id] - minY[id]) * 0.5),
            Math.max(0.025, (maxZ[id] - minZ[id]) * 0.5),
          ],
        };
        grp.boxes.push(bx);
      }
    }
  } else {
    // Case B: Unified 1:1 Zero-GC voxel connected-component clustering above the RANSAC floor plane
    const cellSize = Math.max(0.08, bounds.radius * 0.14);
    const invCell = 1.0 / cellSize;
    const ppx = plane.point[0];
    const ppy = plane.point[1];
    const ppz = plane.point[2];
    const pnx = plane.normal[0];
    const pny = plane.normal[1];
    const pnz = plane.normal[2];
    const thresh = plane.threshold;
    const bcx = bounds.center[0];
    const bcy = bounds.center[1];
    const bcz = bounds.center[2];
    const fgLimitR = bounds.radius * 2.2;

    const cellMap = new Map<number, VoxelCell>();

    // Pass 1: Aggregate occupied voxels + incremental AABBs (zero per-splat array allocation)
    for (let i = 0; i < n; i++) {
      const p3 = i * 3;
      const px = pos[p3 + 0];
      const py = pos[p3 + 1];
      const pz = pos[p3 + 2];
      const signedH = (px - ppx) * pnx + (py - ppy) * pny + (pz - ppz) * pnz;
      if (signedH <= thresh) {
        semIds[i] = 0;
        continue;
      }
      // Distant background/sky splats stay in semantic 0 (background)
      if (
        Math.abs(px - bcx) > fgLimitR ||
        Math.abs(py - bcy) > fgLimitR ||
        Math.abs(pz - bcz) > fgLimitR
      ) {
        semIds[i] = 0;
        continue;
      }
      const gx = Math.floor((px - bcx) * invCell);
      const gy = Math.floor((py - bcy) * invCell);
      const gz = Math.floor((pz - bcz) * invCell);
      if (
        gx < -VOXEL_HALF_RANGE || gx > VOXEL_HALF_RANGE ||
        gy < -VOXEL_HALF_RANGE || gy > VOXEL_HALF_RANGE ||
        gz < -VOXEL_HALF_RANGE || gz > VOXEL_HALF_RANGE
      ) {
        semIds[i] = 0;
        continue;
      }

      const key = packVoxelKey(gx, gy, gz);
      let cell = cellMap.get(key);
      const isOpaque = ops[i] > 0.25;
      if (!cell) {
        cell = {
          gx,
          gy,
          gz,
          totalCount: 1,
          opaqueCount: isOpaque ? 1 : 0,
          minX: px,
          minY: py,
          minZ: pz,
          maxX: px,
          maxY: py,
          maxZ: pz,
          opMinX: isOpaque ? px : Infinity,
          opMinY: isOpaque ? py : Infinity,
          opMinZ: isOpaque ? pz : Infinity,
          opMaxX: isOpaque ? px : -Infinity,
          opMaxY: isOpaque ? py : -Infinity,
          opMaxZ: isOpaque ? pz : -Infinity,
          semId: 0,
        };
        cellMap.set(key, cell);
      } else {
        cell.totalCount++;
        if (px < cell.minX) cell.minX = px;
        if (py < cell.minY) cell.minY = py;
        if (pz < cell.minZ) cell.minZ = pz;
        if (px > cell.maxX) cell.maxX = px;
        if (py > cell.maxY) cell.maxY = py;
        if (pz > cell.maxZ) cell.maxZ = pz;
        if (isOpaque) {
          cell.opaqueCount++;
          if (px < cell.opMinX) cell.opMinX = px;
          if (py < cell.opMinY) cell.opMinY = py;
          if (pz < cell.opMinZ) cell.opMinZ = pz;
          if (px > cell.opMaxX) cell.opMaxX = px;
          if (py > cell.opMaxY) cell.opMaxY = py;
          if (pz > cell.opMaxZ) cell.opMaxZ = pz;
        }
      }
    }

    // Pass 2: 26-neighbor connected components over occupied voxels only (sub-millisecond)
    const visited = new Set<number>();
    const components: Array<{
      cells: VoxelCell[];
      totalCount: number;
      opaqueCount: number;
      minX: number;
      minY: number;
      minZ: number;
      maxX: number;
      maxY: number;
      maxZ: number;
      opMinX: number;
      opMinY: number;
      opMinZ: number;
      opMaxX: number;
      opMaxY: number;
      opMaxZ: number;
    }> = [];

    for (const [key, startCell] of cellMap.entries()) {
      if (visited.has(key)) continue;
      visited.add(key);
      const queue: VoxelCell[] = [startCell];
      const cells: VoxelCell[] = [];
      let totalCount = 0;
      let opaqueCount = 0;
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      let opMinX = Infinity, opMinY = Infinity, opMinZ = Infinity;
      let opMaxX = -Infinity, opMaxY = -Infinity, opMaxZ = -Infinity;

      while (queue.length > 0) {
        const cur = queue.pop()!;
        cells.push(cur);
        totalCount += cur.totalCount;
        opaqueCount += cur.opaqueCount;
        if (cur.minX < minX) minX = cur.minX;
        if (cur.minY < minY) minY = cur.minY;
        if (cur.minZ < minZ) minZ = cur.minZ;
        if (cur.maxX > maxX) maxX = cur.maxX;
        if (cur.maxY > maxY) maxY = cur.maxY;
        if (cur.maxZ > maxZ) maxZ = cur.maxZ;
        if (cur.opaqueCount > 0) {
          if (cur.opMinX < opMinX) opMinX = cur.opMinX;
          if (cur.opMinY < opMinY) opMinY = cur.opMinY;
          if (cur.opMinZ < opMinZ) opMinZ = cur.opMinZ;
          if (cur.opMaxX > opMaxX) opMaxX = cur.opMaxX;
          if (cur.opMaxY > opMaxY) opMaxY = cur.opMaxY;
          if (cur.opMaxZ > opMaxZ) opMaxZ = cur.opMaxZ;
        }

        for (let dx = -1; dx <= 1; dx++) {
          const nx = cur.gx + dx;
          if (nx < -VOXEL_HALF_RANGE || nx > VOXEL_HALF_RANGE) continue;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = cur.gy + dy;
            if (ny < -VOXEL_HALF_RANGE || ny > VOXEL_HALF_RANGE) continue;
            for (let dz = -1; dz <= 1; dz++) {
              if (dx === 0 && dy === 0 && dz === 0) continue;
              const nz = cur.gz + dz;
              if (nz < -VOXEL_HALF_RANGE || nz > VOXEL_HALF_RANGE) continue;
              const nKey = packVoxelKey(nx, ny, nz);
              if (visited.has(nKey)) continue;
              const nCell = cellMap.get(nKey);
              if (nCell) {
                visited.add(nKey);
                queue.push(nCell);
              }
            }
          }
        }
      }

      if (totalCount >= 6) {
        components.push({
          cells,
          totalCount,
          opaqueCount,
          minX,
          minY,
          minZ,
          maxX,
          maxY,
          maxZ,
          opMinX,
          opMinY,
          opMinZ,
          opMaxX,
          opMaxY,
          opMaxZ,
        });
      }
    }

    components.sort((a, b) => b.totalCount - a.totalCount);
    const maxGroups = 10;
    for (let gIdx = 0; gIdx < Math.min(components.length, maxGroups); gIdx++) {
      const semId = gIdx + 1;
      const comp = components[gIdx];
      for (let c = 0; c < comp.cells.length; c++) {
        comp.cells[c].semId = semId;
      }
      const grp = ensureGroup(semId);
      if (grp.boxes.length === 0) {
        const useOp = comp.opaqueCount >= 4 && Number.isFinite(comp.opMinX);
        const x0 = useOp ? comp.opMinX : comp.minX;
        const y0 = useOp ? comp.opMinY : comp.minY;
        const z0 = useOp ? comp.opMinZ : comp.minZ;
        const x1 = useOp ? comp.opMaxX : comp.maxX;
        const y1 = useOp ? comp.opMaxY : comp.maxY;
        const z1 = useOp ? comp.opMaxZ : comp.maxZ;
        grp.boxes.push({
          semanticId: semId,
          center: [(x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5],
          halfExtents: [
            Math.max(0.025, (x1 - x0) * 0.5),
            Math.max(0.025, (y1 - y0) * 0.5),
            Math.max(0.025, (z1 - z0) * 0.5),
          ],
        });
      }
    }

    // Pass 3: Write semantic IDs back linearly with zero allocations
    for (let i = 0; i < n; i++) {
      const p3 = i * 3;
      const px = pos[p3 + 0];
      const py = pos[p3 + 1];
      const pz = pos[p3 + 2];
      const signedH = (px - ppx) * pnx + (py - ppy) * pny + (pz - ppz) * pnz;
      if (signedH <= thresh) {
        semIds[i] = 0;
        continue;
      }
      if (
        Math.abs(px - bcx) > fgLimitR ||
        Math.abs(py - bcy) > fgLimitR ||
        Math.abs(pz - bcz) > fgLimitR
      ) {
        semIds[i] = 0;
        continue;
      }
      const gx = Math.floor((px - bcx) * invCell);
      const gy = Math.floor((py - bcy) * invCell);
      const gz = Math.floor((pz - bcz) * invCell);
      if (
        gx < -VOXEL_HALF_RANGE || gx > VOXEL_HALF_RANGE ||
        gy < -VOXEL_HALF_RANGE || gy > VOXEL_HALF_RANGE ||
        gz < -VOXEL_HALF_RANGE || gz > VOXEL_HALF_RANGE
      ) {
        semIds[i] = 0;
        continue;
      }
      semIds[i] = cellMap.get(packVoxelKey(gx, gy, gz))?.semId ?? 0;
    }
  }

  // Count splats per semantic class using flat Uint32Array (zero Map overhead)
  const counts = new Uint32Array(MAX_SEMANTIC_CLASSES);
  for (let i = 0; i < n; i++) {
    const id = Math.min(MAX_SEMANTIC_CLASSES - 1, semIds[i]);
    semIds[i] = id;
    counts[id]++;
  }

  const metaSemMap = new Map<number, { name: string; color?: string }>();
  for (const s of meta?.semantics ?? []) {
    const id = clampSemanticId(s.id);
    if (id !== null) metaSemMap.set(id, s);
  }

  const allIds: number[] = [];
  for (let id = 0; id < MAX_SEMANTIC_CLASSES; id++) {
    if (counts[id] > 0 || proxyByClass.has(id)) {
      allIds.push(id);
    }
  }

  const semantics: SemanticClassDef[] = allIds.map((id) => {
    const metaDef = metaSemMap.get(id);
    const defaultName = id === 0 ? '背景与地面' : `前景对象 #${id}`;
    return {
      id,
      name: metaDef?.name ?? defaultName,
      color: metaDef?.color
        ? hexToRgb(metaDef.color)
        : SEMANTIC_PALETTE[id % SEMANTIC_PALETTE.length],
      splatCount: counts[id],
    };
  });

  const proxyGroups = allIds.map((id) => ensureGroup(id));

  const defaultCamera = meta?.defaultCamera ?? {
    target: [bounds.center[0], plane.point[1] + bounds.radius * 0.22, bounds.center[2]],
    yaw: 0.4,
    pitch: 0.35,
    distance: Math.max(1.2, bounds.radius * 1.9),
  };

  const defaultLightProbe: Vec3 = meta?.defaultLightProbe ?? [
    bounds.center[0],
    plane.point[1] + Math.max(0.25, bounds.radius * 0.35),
    bounds.center[2],
  ];

  const countStr =
    n >= 100_000
      ? `${(n / 10_000).toFixed(1)} 万`
      : n.toLocaleString();

  return {
    name: fileName.replace(/\.(ply|splat)$/i, ''),
    splats: arrays,
    semantics,
    proxyGroups,
    bounds,
    defaultCamera,
    defaultLightProbe,
    notices: [
      {
        level: 'info',
        message: `已加载 ${fileName}（${countStr} 高斯 · SH${arrays.shDegree} · ${semantics.length} 个分组）`,
      },
    ],
  };
}
