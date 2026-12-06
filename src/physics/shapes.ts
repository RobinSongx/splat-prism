import { type Vec3, vec3Cross, vec3Normalize, vec3Sub } from '../math/vec';
import type { ProxyBox, ProxyGroup, ProxyPlane } from '../scene/types';

export type VirtualObjectKind =
  | 'chrome-sphere'
  | 'ceramic-torus'
  | 'copper-cube'
  | 'prism-bot';

export interface VirtualMaterial {
  baseColor: Vec3;
  metallic: number;
  roughness: number;
  emissive: Vec3;
}

export interface MeshGeometry {
  /** Interleaved: pos(3), normal(3), uv(2) => 8 floats/vertex */
  vertices: Float32Array;
  indices: Uint32Array;
  radius: number;
  material: VirtualMaterial;
}

export interface ProxyMeshBuffers {
  /** Position-only vec3<f32> vertices for shadow/depth pre-pass */
  solidPositions: Float32Array;
  solidIndices: Uint32Array;
  /** Line-list pairs vec3<f32> for wireframe gizmo */
  wirePositions: Float32Array;
}

export const VIRTUAL_OBJECT_LABELS: Record<VirtualObjectKind, string> = {
  'chrome-sphere': '铬金属球',
  'ceramic-torus': '哑光陶瓷环结',
  'copper-cube': '拉丝铜方块',
  'prism-bot': '析光小机甲',
};

export function createUnitSphereMesh(lonSegments = 32, latSegments = 20): {
  vertices: Float32Array;
  indices: Uint32Array;
} {
  const verts: number[] = [];
  const inds: number[] = [];
  for (let lat = 0; lat <= latSegments; lat++) {
    const v = lat / latSegments;
    const theta = v * Math.PI;
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);
    for (let lon = 0; lon <= lonSegments; lon++) {
      const u = lon / lonSegments;
      const phi = u * Math.PI * 2;
      const x = sinT * Math.cos(phi);
      const y = cosT;
      const z = sinT * Math.sin(phi);
      verts.push(x, y, z, x, y, z, u, v);
    }
  }
  const ring = lonSegments + 1;
  for (let lat = 0; lat < latSegments; lat++) {
    for (let lon = 0; lon < lonSegments; lon++) {
      const a = lat * ring + lon;
      const b = a + ring;
      inds.push(a, a + 1, b);
      inds.push(b, a + 1, b + 1);
    }
  }
  return { vertices: new Float32Array(verts), indices: new Uint32Array(inds) };
}

function appendBox(
  verts: number[],
  inds: number[],
  center: Vec3,
  half: Vec3,
): void {
  const faces: Array<{ n: Vec3; corners: Vec3[] }> = [
    {
      n: [0, 0, 1],
      corners: [
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
      ],
    },
    {
      n: [0, 0, -1],
      corners: [
        [1, -1, -1],
        [-1, -1, -1],
        [-1, 1, -1],
        [1, 1, -1],
      ],
    },
    {
      n: [1, 0, 0],
      corners: [
        [1, -1, 1],
        [1, -1, -1],
        [1, 1, -1],
        [1, 1, 1],
      ],
    },
    {
      n: [-1, 0, 0],
      corners: [
        [-1, -1, -1],
        [-1, -1, 1],
        [-1, 1, 1],
        [-1, 1, -1],
      ],
    },
    {
      n: [0, 1, 0],
      corners: [
        [-1, 1, 1],
        [1, 1, 1],
        [1, 1, -1],
        [-1, 1, -1],
      ],
    },
    {
      n: [0, -1, 0],
      corners: [
        [-1, -1, -1],
        [1, -1, -1],
        [1, -1, 1],
        [-1, -1, 1],
      ],
    },
  ];
  const uvs: Array<[number, number]> = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];

  for (const face of faces) {
    const base = verts.length / 8;
    for (let k = 0; k < 4; k++) {
      const c = face.corners[k];
      verts.push(
        center[0] + c[0] * half[0],
        center[1] + c[1] * half[1],
        center[2] + c[2] * half[2],
        face.n[0],
        face.n[1],
        face.n[2],
        uvs[k][0],
        uvs[k][1],
      );
    }
    inds.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
}

function createTorusKnot(
  scale = 0.044,
  tubeRadius = 0.0155,
  p = 2,
  q = 3,
  tubularSegments = 96,
  radialSegments = 14,
): MeshGeometry {
  const knotPoint = (u: number): Vec3 => {
    const cu = Math.cos(u);
    const su = Math.sin(u);
    const quOverP = (q / p) * u;
    const cs = Math.cos(quOverP);
    const r = (1.15 + 0.45 * cs) * scale;
    return [r * cu, 0.55 * Math.sin(quOverP) * scale, r * su];
  };

  const verts: number[] = [];
  const inds: number[] = [];
  const eps = 0.002;

  for (let i = 0; i <= tubularSegments; i++) {
    const u = (i / tubularSegments) * p * Math.PI * 2;
    const p0 = knotPoint(u);
    const p1 = knotPoint(u + eps);
    const T = vec3Normalize(vec3Sub(p1, p0));
    const upHint: Vec3 = Math.abs(T[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const N = vec3Normalize(vec3Cross(T, upHint));
    const B = vec3Cross(T, N);

    for (let j = 0; j <= radialSegments; j++) {
      const v = (j / radialSegments) * Math.PI * 2;
      const cv = Math.cos(v);
      const sv = Math.sin(v);
      const nx = N[0] * cv + B[0] * sv;
      const ny = N[1] * cv + B[1] * sv;
      const nz = N[2] * cv + B[2] * sv;
      verts.push(
        p0[0] + nx * tubeRadius,
        p0[1] + ny * tubeRadius,
        p0[2] + nz * tubeRadius,
        nx,
        ny,
        nz,
        i / tubularSegments,
        j / radialSegments,
      );
    }
  }

  const ring = radialSegments + 1;
  for (let i = 0; i < tubularSegments; i++) {
    for (let j = 0; j < radialSegments; j++) {
      const a = i * ring + j;
      const b = (i + 1) * ring + j;
      // Outward CCW winding matching right-handed (T, N, B) frame where B = T x N
      inds.push(a, a + 1, b);
      inds.push(b, a + 1, b + 1);
    }
  }

  return {
    vertices: new Float32Array(verts),
    indices: new Uint32Array(inds),
    radius: 0.068,
    material: {
      baseColor: [0.91, 0.87, 0.80],
      metallic: 0.04,
      roughness: 0.62,
      emissive: [0, 0, 0],
    },
  };
}

function createPrismBot(): MeshGeometry {
  const verts: number[] = [];
  const inds: number[] = [];
  // Torso
  appendBox(verts, inds, [0, -0.008, 0], [0.036, 0.032, 0.028]);
  // Head
  appendBox(verts, inds, [0, 0.042, 0.002], [0.032, 0.024, 0.026]);
  // Visor bar protruding on +Z
  appendBox(verts, inds, [0, 0.044, 0.027], [0.025, 0.009, 0.006]);
  // Antenna ears
  appendBox(verts, inds, [-0.036, 0.045, 0], [0.006, 0.015, 0.009]);
  appendBox(verts, inds, [0.036, 0.045, 0], [0.006, 0.015, 0.009]);
  // Arms
  appendBox(verts, inds, [-0.046, -0.01, 0.004], [0.009, 0.024, 0.011]);
  appendBox(verts, inds, [0.046, -0.01, 0.004], [0.009, 0.024, 0.011]);
  // Feet (bottom at y = -0.064)
  appendBox(verts, inds, [-0.018, -0.052, 0.004], [0.013, 0.012, 0.020]);
  appendBox(verts, inds, [0.018, -0.052, 0.004], [0.013, 0.012, 0.020]);

  return {
    vertices: new Float32Array(verts),
    indices: new Uint32Array(inds),
    radius: 0.064,
    material: {
      baseColor: [0.84, 0.89, 0.94],
      metallic: 0.42,
      roughness: 0.28,
      emissive: [0.03, 0.14, 0.19],
    },
  };
}

export function createVirtualMesh(kind: VirtualObjectKind): MeshGeometry {
  switch (kind) {
    case 'chrome-sphere': {
      const r = 0.056;
      const unit = createUnitSphereMesh(36, 24);
      const scaled = new Float32Array(unit.vertices.length);
      for (let i = 0; i < unit.vertices.length; i += 8) {
        scaled[i + 0] = unit.vertices[i + 0] * r;
        scaled[i + 1] = unit.vertices[i + 1] * r;
        scaled[i + 2] = unit.vertices[i + 2] * r;
        scaled[i + 3] = unit.vertices[i + 3];
        scaled[i + 4] = unit.vertices[i + 4];
        scaled[i + 5] = unit.vertices[i + 5];
        scaled[i + 6] = unit.vertices[i + 6];
        scaled[i + 7] = unit.vertices[i + 7];
      }
      return {
        vertices: scaled,
        indices: unit.indices,
        radius: r,
        material: {
          baseColor: [0.92, 0.94, 0.97],
          metallic: 0.98,
          roughness: 0.09,
          emissive: [0, 0, 0],
        },
      };
    }
    case 'ceramic-torus':
      return createTorusKnot();
    case 'copper-cube': {
      const verts: number[] = [];
      const inds: number[] = [];
      const h = 0.047;
      appendBox(verts, inds, [0, 0, 0], [h, h, h]);
      return {
        vertices: new Float32Array(verts),
        indices: new Uint32Array(inds),
        radius: h * 1.12,
        material: {
          baseColor: [0.89, 0.56, 0.39],
          metallic: 0.88,
          roughness: 0.28,
          emissive: [0, 0, 0],
        },
      };
    }
    case 'prism-bot':
      return createPrismBot();
  }
}

function appendProxyBoxGeometry(
  box: ProxyBox,
  solidPos: number[],
  solidIdx: number[],
  wirePos: number[],
): void {
  const [cx, cy, cz] = box.center;
  const [hx, hy, hz] = box.halfExtents;
  const c: Vec3[] = [
    [cx - hx, cy - hy, cz - hz], // 0
    [cx + hx, cy - hy, cz - hz], // 1
    [cx + hx, cy + hy, cz - hz], // 2
    [cx - hx, cy + hy, cz - hz], // 3
    [cx - hx, cy - hy, cz + hz], // 4
    [cx + hx, cy - hy, cz + hz], // 5
    [cx + hx, cy + hy, cz + hz], // 6
    [cx - hx, cy + hy, cz + hz], // 7
  ];
  const base = solidPos.length / 3;
  for (const p of c) solidPos.push(p[0], p[1], p[2]);
  const tris = [
    0, 2, 1, 0, 3, 2, // -Z
    4, 5, 6, 4, 6, 7, // +Z
    0, 4, 7, 0, 7, 3, // -X
    1, 2, 6, 1, 6, 5, // +X
    3, 7, 6, 3, 6, 2, // +Y
    0, 1, 5, 0, 5, 4, // -Y
  ];
  for (const t of tris) solidIdx.push(base + t);

  const edges = [
    0, 1, 1, 2, 2, 3, 3, 0,
    4, 5, 5, 6, 6, 7, 7, 4,
    0, 4, 1, 5, 2, 6, 3, 7,
  ];
  for (let i = 0; i < edges.length; i += 2) {
    const a = c[edges[i]];
    const b = c[edges[i + 1]];
    wirePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
  }
}

function appendProxyPlaneGeometry(
  plane: ProxyPlane,
  solidPos: number[],
  solidIdx: number[],
  wirePos: number[],
): void {
  const n = vec3Normalize(plane.normal);
  // For horizontal planes (n = [0,1,0]), uAxis = +X (halfExtents[0]) and vAxis = -Z (halfExtents[1])
  const ref: Vec3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
  const uAxis = vec3Normalize(vec3Cross(n, ref));
  const vAxis = vec3Cross(uAxis, n);
  const [hw, hd] = plane.halfExtents;
  const pt = (u: number, v: number): Vec3 => [
    plane.point[0] + uAxis[0] * u + vAxis[0] * v,
    plane.point[1] + uAxis[1] * u + vAxis[1] * v,
    plane.point[2] + uAxis[2] * u + vAxis[2] * v,
  ];

  const corners = [pt(-hw, -hd), pt(hw, -hd), pt(hw, hd), pt(-hw, hd)];
  const base = solidPos.length / 3;
  for (const p of corners) solidPos.push(p[0], p[1], p[2]);
  solidIdx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  // Double-sided for depth/shadow stability
  solidIdx.push(base, base + 2, base + 1, base, base + 3, base + 2);

  // Grid wireframe on plane (8x8 subdivisions)
  const steps = 8;
  for (let i = 0; i <= steps; i++) {
    const f = (i / steps) * 2 - 1;
    const a = pt(f * hw, -hd);
    const b = pt(f * hw, hd);
    wirePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);

    const c = pt(-hw, f * hd);
    const d = pt(hw, f * hd);
    wirePos.push(c[0], c[1], c[2], d[0], d[1], d[2]);
  }
}

export function buildProxyGroupMesh(group: ProxyGroup): ProxyMeshBuffers {
  const solidPos: number[] = [];
  const solidIdx: number[] = [];
  const wirePos: number[] = [];
  for (const pl of group.planes) {
    appendProxyPlaneGeometry(pl, solidPos, solidIdx, wirePos);
  }
  for (const bx of group.boxes) {
    appendProxyBoxGeometry(bx, solidPos, solidIdx, wirePos);
  }
  return {
    solidPositions: new Float32Array(solidPos),
    solidIndices: new Uint32Array(solidIdx),
    wirePositions: new Float32Array(wirePos),
  };
}
