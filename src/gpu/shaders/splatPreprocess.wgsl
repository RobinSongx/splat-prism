// Pass 3A: 3DGS Compute Preprocess (Semantic filter/offset, Spatial Slicing, Frustum Cull,
// 3D->2D EWA Covariance, SH Eval, 16-bit Depth Key Quantization, Indirect Draw Count)
// Uses 7 total storage buffers (strictly <= WebGPU default maxStorageBuffersPerShaderStage = 8).

struct CameraUniform {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cameraPosNear: vec4<f32>,
  viewportFar: vec4<f32>,
  focalCounts: vec4<f32>,
  flagsTime: vec4<f32>,
}

struct SplatRaw {
  posSem: vec4<f32>,   // xyz = pos, w = bitcast<f32>(semanticId)
  scaleOp: vec4<f32>,  // xyz = linear scale, w = opacity
  rot: vec4<f32>,      // xyzw = unit quaternion
  sh0: vec4<f32>,      // xyz = f_dc_0..2, w = 0
}

struct SemanticClassGpu {
  info: vec4<u32>,
  tint: vec4<f32>,
  offset: vec4<f32>,
}

struct SliceUniform {
  planeOriginMode: vec4<f32>,
  planeNormalEdge: vec4<f32>,
  boxMin: vec4<f32>,
  boxMax: vec4<f32>,
  edgeColor: vec4<f32>,
  extra: vec4<u32>,
}

struct ProjectedSplat {
  centerDepth: vec4<f32>,  // xy = ndcCenter, z = viewZ, w = ndcZ
  axesPx: vec4<f32>,       // xy = major axis (px), zw = minor axis (px)
  color: vec4<f32>,        // rgb = linear color, a = opacity
  info: vec4<f32>,         // x = bitcast<f32>(semanticId), y = sliceEdge, z = highlightGlow, w = 0
}

struct DrawIndirectArgs {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> splatsRaw: array<SplatRaw>;
@group(0) @binding(2) var<storage, read> splatShRest: array<f32>;
@group(0) @binding(3) var<storage, read> semStates: array<SemanticClassGpu>;
@group(0) @binding(4) var<uniform> slice: SliceUniform;

@group(1) @binding(0) var<storage, read_write> projected: array<ProjectedSplat>;
@group(1) @binding(1) var<storage, read_write> sortKeys: array<u32>;
@group(1) @binding(2) var<storage, read_write> sortVals: array<u32>;
@group(1) @binding(3) var<storage, read_write> drawArgs: DrawIndirectArgs;

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;

fn quatToMat3(q: vec4<f32>) -> mat3x3<f32> {
  let x = q.x;
  let y = q.y;
  let z = q.z;
  let w = q.w;
  let xx = x * x;
  let yy = y * y;
  let zz = z * z;
  let xy = x * y;
  let xz = x * z;
  let yz = y * z;
  let wx = w * x;
  let wy = w * y;
  let wz = w * z;
  return mat3x3<f32>(
    vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
    vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
    vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy))
  );
}

fn evalShColor(idx: u32, sh0: vec3<f32>, dir: vec3<f32>, shDegree: u32) -> vec3<f32> {
  var c = sh0 * SH_C0 + vec3<f32>(0.5);
  if (shDegree == 0u) {
    return max(c, vec3<f32>(0.0));
  }
  let restPerSplat = select(select(9u, 24u, shDegree == 2u), 45u, shDegree >= 3u);
  let base = idx * restPerSplat;
  let perChan = restPerSplat / 3u;

  let x = dir.x;
  let y = dir.y;
  let z = dir.z;

  let sh1_0 = vec3<f32>(splatShRest[base + 0u], splatShRest[base + perChan + 0u], splatShRest[base + 2u * perChan + 0u]);
  let sh1_1 = vec3<f32>(splatShRest[base + 1u], splatShRest[base + perChan + 1u], splatShRest[base + 2u * perChan + 1u]);
  let sh1_2 = vec3<f32>(splatShRest[base + 2u], splatShRest[base + perChan + 2u], splatShRest[base + 2u * perChan + 2u]);
  c = c - SH_C1 * y * sh1_0 + SH_C1 * z * sh1_1 - SH_C1 * x * sh1_2;

  if (shDegree >= 2u) {
    let xx = x * x; let yy = y * y; let zz = z * z;
    let xy = x * y; let yz = y * z; let xz = x * z;
    let sh2_0 = vec3<f32>(splatShRest[base + 3u], splatShRest[base + perChan + 3u], splatShRest[base + 2u * perChan + 3u]);
    let sh2_1 = vec3<f32>(splatShRest[base + 4u], splatShRest[base + perChan + 4u], splatShRest[base + 2u * perChan + 4u]);
    let sh2_2 = vec3<f32>(splatShRest[base + 5u], splatShRest[base + perChan + 5u], splatShRest[base + 2u * perChan + 5u]);
    let sh2_3 = vec3<f32>(splatShRest[base + 6u], splatShRest[base + perChan + 6u], splatShRest[base + 2u * perChan + 6u]);
    let sh2_4 = vec3<f32>(splatShRest[base + 7u], splatShRest[base + perChan + 7u], splatShRest[base + 2u * perChan + 7u]);
    c = c +
      SH_C2_0 * xy * sh2_0 +
      SH_C2_1 * yz * sh2_1 +
      SH_C2_2 * (2.0 * zz - xx - yy) * sh2_2 +
      SH_C2_3 * xz * sh2_3 +
      SH_C2_4 * (xx - yy) * sh2_4;

    if (shDegree >= 3u) {
      let sh3_0 = vec3<f32>(splatShRest[base + 8u], splatShRest[base + perChan + 8u], splatShRest[base + 2u * perChan + 8u]);
      let sh3_1 = vec3<f32>(splatShRest[base + 9u], splatShRest[base + perChan + 9u], splatShRest[base + 2u * perChan + 9u]);
      let sh3_2 = vec3<f32>(splatShRest[base + 10u], splatShRest[base + perChan + 10u], splatShRest[base + 2u * perChan + 10u]);
      let sh3_3 = vec3<f32>(splatShRest[base + 11u], splatShRest[base + perChan + 11u], splatShRest[base + 2u * perChan + 11u]);
      let sh3_4 = vec3<f32>(splatShRest[base + 12u], splatShRest[base + perChan + 12u], splatShRest[base + 2u * perChan + 12u]);
      let sh3_5 = vec3<f32>(splatShRest[base + 13u], splatShRest[base + perChan + 13u], splatShRest[base + 2u * perChan + 13u]);
      let sh3_6 = vec3<f32>(splatShRest[base + 14u], splatShRest[base + perChan + 14u], splatShRest[base + 2u * perChan + 14u]);
      c = c +
        SH_C3_0 * y * (3.0 * xx - yy) * sh3_0 +
        SH_C3_1 * xy * z * sh3_1 +
        SH_C3_2 * y * (4.0 * zz - xx - yy) * sh3_2 +
        SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh3_3 +
        SH_C3_4 * x * (4.0 * zz - xx - yy) * sh3_4 +
        SH_C3_5 * z * (xx - yy) * sh3_5 +
        SH_C3_6 * x * (xx - 3.0 * yy) * sh3_6;
    }
  }
  return max(c, vec3<f32>(0.0));
}

fn quantizeDepthKey16(viewZ: f32, near: f32, far: f32) -> u32 {
  let safeNear = max(1e-4, near);
  let safeFar = max(safeNear + 1e-3, far);
  let clamped = clamp(viewZ, safeNear, safeFar);
  let t = log(clamped / safeNear) / log(safeFar / safeNear);
  return u32(clamp(round((1.0 - t) * 65535.0), 0.0, 65535.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let splatCount = u32(cam.focalCounts.z);
  if (idx >= splatCount) {
    return;
  }

  let raw = splatsRaw[idx];
  let semId = min(bitcast<u32>(raw.posSem.w), 63u);
  let sem = semStates[semId];
  let flags = sem.info.x;

  let isVisible = (flags & 1u) != 0u;
  if (!isVisible) {
    return;
  }
  let anyIsolated = cam.focalCounts.w > 0.5;
  if (anyIsolated && ((flags & 4u) == 0u)) {
    return;
  }

  let worldPos = raw.posSem.xyz + sem.offset.xyz;

  // Spatial slicing (real 3DGS layer only; respects per-class cutExempt flag & targetSemanticMask)
  var sliceEdge: f32 = 0.0;
  let sliceMode = u32(slice.planeOriginMode.w + 0.5);
  let cutExempt = (flags & 8u) != 0u;
  let maskBit = select(1u, (slice.extra.x >> (semId & 31u)) & 1u, semId < 32u);
  if (sliceMode > 0u && !cutExempt && maskBit != 0u) {
    let edgeW = max(0.002, slice.planeNormalEdge.w);
    if (sliceMode == 1u) {
      let signedDist = dot(worldPos - slice.planeOriginMode.xyz, slice.planeNormalEdge.xyz);
      if (signedDist > 0.0) {
        return;
      }
      sliceEdge = 1.0 - smoothstep(0.0, edgeW, -signedDist);
    } else if (sliceMode == 2u) {
      let dMin = worldPos - slice.boxMin.xyz;
      let dMax = slice.boxMax.xyz - worldPos;
      let minSide = min(min(min(dMin.x, dMin.y), dMin.z), min(min(dMax.x, dMax.y), dMax.z));
      if (minSide < 0.0) {
        return;
      }
      sliceEdge = 1.0 - smoothstep(0.0, edgeW, minSide);
    }
  }

  let pView = (cam.view * vec4<f32>(worldPos, 1.0)).xyz;
  let viewZ = -pView.z;
  let near = cam.cameraPosNear.w;
  let far = cam.viewportFar.z;
  if (viewZ <= near * 1.02 || viewZ >= far) {
    return;
  }

  let clip = cam.viewProj * vec4<f32>(worldPos, 1.0);
  if (clip.w <= 1e-5) {
    return;
  }
  let ndc = clip.xyz / clip.w;
  if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35 || ndc.z < 0.0 || ndc.z > 1.0) {
    return;
  }

  let scaleOp = raw.scaleOp;
  let opacity = scaleOp.w;
  if (opacity < 0.01) {
    return;
  }

  let rotM = quatToMat3(raw.rot);
  let M = mat3x3<f32>(
    rotM[0] * scaleOp.x,
    rotM[1] * scaleOp.y,
    rotM[2] * scaleOp.z
  );

  let fx = cam.focalCounts.x;
  let fy = cam.focalCounts.y;
  let vpW = cam.viewportFar.x;
  let vpH = cam.viewportFar.y;

  let tanFovX = 0.5 * vpW / max(abs(fx), 1e-4);
  let tanFovY = 0.5 * vpH / max(abs(fy), 1e-4);
  let limX = 1.3 * tanFovX;
  let limY = 1.3 * tanFovY;
  let tx = clamp(pView.x / viewZ, -limX, limX) * viewZ;
  let ty = clamp(pView.y / viewZ, -limY, limY) * viewZ;

  let invZ = 1.0 / viewZ;
  let invZ2 = invZ * invZ;
  let jRow0 = vec3<f32>(fx * invZ, 0.0, fx * tx * invZ2);
  let jRow1 = vec3<f32>(0.0, fy * invZ, fy * ty * invZ2);

  let W = mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz);
  let Wt = transpose(W);
  let tRow0 = Wt * jRow0;
  let tRow1 = Wt * jRow1;

  let Mt = transpose(M);
  let vRow0 = Mt * tRow0;
  let vRow1 = Mt * tRow1;

  let covXX = dot(vRow0, vRow0) + 0.3;
  let covXY = dot(vRow0, vRow1);
  let covYY = dot(vRow1, vRow1) + 0.3;

  let det = covXX * covYY - covXY * covXY;
  if (det <= 1e-6) {
    return;
  }

  let mid = 0.5 * (covXX + covYY);
  let diff = 0.5 * (covXX - covYY);
  let rad = sqrt(max(0.01, diff * diff + covXY * covXY));
  let lambda1 = max(0.1, mid + rad);
  let lambda2 = max(0.1, mid - rad);

  // Exact principal eigenvector of 2D covariance for tight oriented ellipse quad (~4x less overdraw)
  var eigRaw: vec2<f32>;
  if (covXX >= covYY) {
    eigRaw = vec2<f32>(lambda1 - covYY, covXY);
  } else {
    eigRaw = vec2<f32>(covXY, lambda1 - covXX);
  }
  let e1 = select(vec2<f32>(1.0, 0.0), normalize(eigRaw), dot(eigRaw, eigRaw) > 1e-8);
  let e2 = vec2<f32>(-e1.y, e1.x);

  let maxDim = max(vpW, vpH) * 0.32;
  let sigmaScale = 2.65;
  let r1 = min(sigmaScale * sqrt(lambda1), maxDim);
  let r2 = min(sigmaScale * sqrt(lambda2), maxDim);
  if (r1 < 0.5) {
    return;
  }
  let axis1 = e1 * r1;
  let axis2 = e2 * r2;

  let viewDir = normalize(worldPos - cam.cameraPosNear.xyz);
  var rgb = evalShColor(idx, raw.sh0.xyz, viewDir, u32(cam.viewportFar.w + 0.5));
  if (sem.tint.w > 0.001) {
    rgb = mix(rgb, sem.tint.xyz, sem.tint.w);
  }
  let highlighted = select(0.0, 1.0, (flags & 2u) != 0u);
  if (highlighted > 0.5) {
    rgb = rgb + sem.tint.xyz * 0.38;
  }

  let outSlot = atomicAdd(&drawArgs.instanceCount, 1u);
  projected[outSlot] = ProjectedSplat(
    vec4<f32>(ndc.x, ndc.y, viewZ, ndc.z),
    vec4<f32>(axis1.x, axis1.y, axis2.x, axis2.y),
    vec4<f32>(rgb, opacity),
    vec4<f32>(bitcast<f32>(semId), sliceEdge, highlighted, 0.0)
  );
  sortKeys[outSlot] = quantizeDepthKey16(viewZ, near, far);
  sortVals[outSlot] = outSlot;
}
