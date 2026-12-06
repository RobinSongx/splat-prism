import {
  type Vec3,
  vec3Cross,
  vec3Dot,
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

function computeBounds(positions: Float32Array, count: number): SceneBounds {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3 + 0];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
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

function normalizeSceneInPlace(arrays: SplatArrays, preserveTransform: boolean): SceneBounds {
  const bounds = computeBounds(arrays.positions, arrays.count);
  if (preserveTransform) return bounds;

  // Normalize so scene fits comfortably around radius ~1.3m with lower surface near y=0
  const targetRadius = 1.35;
  const scale = bounds.radius > 0.01 ? targetRadius / bounds.radius : 1;
  const cx = bounds.center[0];
  const baseY = bounds.min[1];
  const cz = bounds.center[2];

  for (let i = 0; i < arrays.count; i++) {
    arrays.positions[i * 3 + 0] = (arrays.positions[i * 3 + 0] - cx) * scale;
    arrays.positions[i * 3 + 1] = (arrays.positions[i * 3 + 1] - baseY) * scale;
    arrays.positions[i * 3 + 2] = (arrays.positions[i * 3 + 2] - cz) * scale;
    arrays.scales[i * 3 + 0] *= scale;
    arrays.scales[i * 3 + 1] *= scale;
    arrays.scales[i * 3 + 2] *= scale;
  }
  return computeBounds(arrays.positions, arrays.count);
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

  const candidates: number[] = [];
  const stride = Math.max(1, Math.floor(n / 1800));
  for (let i = 0; i < n; i += stride) {
    if (arrays.opacities[i] > 0.25 && arrays.positions[i * 3 + 1] <= lowBandY) {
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

    const p0: Vec3 = [
      arrays.positions[i0 * 3 + 0],
      arrays.positions[i0 * 3 + 1],
      arrays.positions[i0 * 3 + 2],
    ];
    const p1: Vec3 = [
      arrays.positions[i1 * 3 + 0],
      arrays.positions[i1 * 3 + 1],
      arrays.positions[i1 * 3 + 2],
    ];
    const p2: Vec3 = [
      arrays.positions[i2 * 3 + 0],
      arrays.positions[i2 * 3 + 1],
      arrays.positions[i2 * 3 + 2],
    ];

    const cross = vec3Cross(vec3Sub(p1, p0), vec3Sub(p2, p0));
    if (vec3Length(cross) < 1e-5) continue;
    let normal = vec3Normalize(cross);
    if (normal[1] < 0) normal = [-normal[0], -normal[1], -normal[2]];
    // Prefer mostly horizontal supporting surfaces (tilt < ~35 deg)
    if (normal[1] < 0.8) continue;

    let inliers = 0;
    let sumY = 0;
    for (let k = 0; k < candidates.length; k++) {
      const idx = candidates[k];
      const dx = arrays.positions[idx * 3 + 0] - p0[0];
      const dy = arrays.positions[idx * 3 + 1] - p0[1];
      const dz = arrays.positions[idx * 3 + 2] - p0[2];
      const dist = Math.abs(dx * normal[0] + dy * normal[1] + dz * normal[2]);
      if (dist <= tol) {
        inliers++;
        sumY += arrays.positions[idx * 3 + 1];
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

function fitBoundingBoxForIndices(
  positions: Float32Array,
  indices: number[],
  semanticId: number,
): ProxyBox | null {
  if (indices.length < 4) return null;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let k = 0; k < indices.length; k++) {
    const i = indices[k];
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
  const hx = Math.max(0.025, (maxX - minX) * 0.5);
  const hy = Math.max(0.025, (maxY - minY) * 0.5);
  const hz = Math.max(0.025, (maxZ - minZ) * 0.5);
  return {
    semanticId,
    center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
    halfExtents: [hx, hy, hz],
  };
}

/**
 * Unifies external scan onboarding:
 * 1. Scale/center normalization (unless meta.worldTransform already aligned it)
 * 2. RANSAC floor plane extraction (semantic 0)
 * 3. Unified 1:1 foreground semantic clustering <-> ProxyGroup box generation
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

  // Case A: Authored semantic_id already present in PLY
  if (arrays.hasAuthoredSemantics) {
    const classIndices = new Map<number, number[]>();
    for (let i = 0; i < arrays.count; i++) {
      const id = arrays.semanticIds[i];
      let arr = classIndices.get(id);
      if (!arr) {
        arr = [];
        classIndices.set(id, arr);
      }
      if (arrays.opacities[i] > 0.25) arr.push(i);
    }
    for (const [id, idxs] of classIndices.entries()) {
      const grp = ensureGroup(id);
      if (id > 0 && grp.boxes.length === 0) {
        const bx = fitBoundingBoxForIndices(arrays.positions, idxs, id);
        if (bx) grp.boxes.push(bx);
      }
    }
  } else {
    // Case B: Unified 1:1 spatial grid connected-component clustering above the RANSAC floor plane
    const cellSize = Math.max(0.08, bounds.radius * 0.14);
    const cellMap = new Map<string, { gx: number; gy: number; gz: number; indices: number[] }>();

    for (let i = 0; i < arrays.count; i++) {
      const px = arrays.positions[i * 3 + 0];
      const py = arrays.positions[i * 3 + 1];
      const pz = arrays.positions[i * 3 + 2];
      const signedH = vec3Dot(vec3Sub([px, py, pz], plane.point), plane.normal);
      if (signedH <= plane.threshold) {
        arrays.semanticIds[i] = 0;
        continue;
      }
      const gx = Math.floor(px / cellSize);
      const gy = Math.floor(py / cellSize);
      const gz = Math.floor(pz / cellSize);
      const key = `${gx},${gy},${gz}`;
      let cell = cellMap.get(key);
      if (!cell) {
        cell = { gx, gy, gz, indices: [] };
        cellMap.set(key, cell);
      }
      cell.indices.push(i);
    }

    // Connected components over occupied 3D grid cells (26-neighborhood)
    const visited = new Set<string>();
    const components: number[][] = [];
    for (const [key, startCell] of cellMap.entries()) {
      if (visited.has(key)) continue;
      const queue = [startCell];
      visited.add(key);
      const members: number[] = [];
      while (queue.length > 0) {
        const cur = queue.pop()!;
        for (let k = 0; k < cur.indices.length; k++) members.push(cur.indices[k]);
        for (let dx = -1; dx <= 1; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dz = -1; dz <= 1; dz++) {
              if (dx === 0 && dy === 0 && dz === 0) continue;
              const nKey = `${cur.gx + dx},${cur.gy + dy},${cur.gz + dz}`;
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
      if (members.length >= 6) {
        components.push(members);
      } else {
        for (const m of members) arrays.semanticIds[m] = 0;
      }
    }

    // Sort components largest-first and keep up to 10 foreground semantic groups
    components.sort((a, b) => b.length - a.length);
    const maxGroups = 10;
    for (let gIdx = 0; gIdx < components.length; gIdx++) {
      const semId = gIdx < maxGroups ? gIdx + 1 : 0;
      const members = components[gIdx];
      for (let k = 0; k < members.length; k++) {
        arrays.semanticIds[members[k]] = semId;
      }
      if (semId > 0) {
        const grp = ensureGroup(semId);
        if (grp.boxes.length === 0) {
          const dense = members.filter((i) => arrays.opacities[i] > 0.25);
          const bx = fitBoundingBoxForIndices(
            arrays.positions,
            dense.length >= 4 ? dense : members,
            semId,
          );
          if (bx) grp.boxes.push(bx);
        }
      }
    }
  }

  // Count splats per semantic class (strictly within 0..MAX_SEMANTIC_CLASSES-1)
  const counts = new Map<number, number>();
  for (let i = 0; i < arrays.count; i++) {
    const id = Math.min(MAX_SEMANTIC_CLASSES - 1, arrays.semanticIds[i]);
    arrays.semanticIds[i] = id;
    counts.set(id, (counts.get(id) ?? 0) + 1);
  }
  const metaSemMap = new Map<number, { name: string; color?: string }>();
  for (const s of meta?.semantics ?? []) {
    const id = clampSemanticId(s.id);
    if (id !== null) metaSemMap.set(id, s);
  }

  const allIds = Array.from(new Set([...counts.keys(), ...proxyByClass.keys()]))
    .filter((id) => id >= 0 && id < MAX_SEMANTIC_CLASSES)
    .sort((a, b) => a - b);
  const semantics: SemanticClassDef[] = allIds.map((id) => {
    const metaDef = metaSemMap.get(id);
    const defaultName = id === 0 ? '背景与支撑平面' : `前景聚簇 #${id}`;
    return {
      id,
      name: metaDef?.name ?? defaultName,
      color: metaDef?.color
        ? hexToRgb(metaDef.color)
        : SEMANTIC_PALETTE[id % SEMANTIC_PALETTE.length],
      splatCount: counts.get(id) ?? 0,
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
        message: `已加载 ${fileName}（${arrays.count.toLocaleString()} 高斯，${semantics.length} 个语义与碰撞分组）`,
      },
    ],
  };
}
