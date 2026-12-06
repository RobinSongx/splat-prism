// Pass 4A (MRT Hybrid Splat Raster), Pass 4B (Core Hard Depth + Semantic ID),
// and Pass 0 (Single-target Light Probe Cubemap Face Raster)
// Fetches compact 32-byte ProjectedSplat records for 2x lower vertex-fetch bandwidth on 1M-2M+ scenes.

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

struct ProjectedSplat {
  ndcAxis1: vec4<u32>,      // x = f32 ndc.x, y = f32 ndc.y, z = f32 ndc.z, w = f16(axis1.xy)
  axis2ColMeta: vec4<u32>,  // x = f16(axis2.xy), y = f16(r,g), z = f16(b,a), w = f16(viewZ) | (sem<<16) | (hi<<22) | (slice<<24)
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;

struct VsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) localCoord: vec2<f32>,
  @location(1) @interpolate(flat) color: vec4<f32>,
  @location(2) @interpolate(flat) viewDepth: f32,
  @location(3) @interpolate(flat) semanticId: u32,
  @location(4) @interpolate(flat) sliceAndHighlight: vec2<f32>,
}

const QUAD_CORNERS = array<vec2<f32>, 6>(
  vec2<f32>(-1.0, -1.0),
  vec2<f32>( 1.0, -1.0),
  vec2<f32>( 1.0,  1.0),
  vec2<f32>(-1.0, -1.0),
  vec2<f32>( 1.0,  1.0),
  vec2<f32>(-1.0,  1.0),
);

const SIGMA_SCALE: f32 = 2.65;

@vertex
fn vsMain(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  let splatIdx = sortedVals[iid];
  let s = projected[splatIdx];
  let corner = QUAD_CORNERS[vid];

  let ndcCenter = vec2<f32>(bitcast<f32>(s.ndcAxis1.x), bitcast<f32>(s.ndcAxis1.y));
  let ndcZ = bitcast<f32>(s.ndcAxis1.z);
  let axis1 = unpack2x16float(s.ndcAxis1.w);
  let axis2 = unpack2x16float(s.axis2ColMeta.x);
  let colRG = unpack2x16float(s.axis2ColMeta.y);
  let colBA = unpack2x16float(s.axis2ColMeta.z);
  let metaWord = s.axis2ColMeta.w;

  let viewZ = unpack2x16float(metaWord & 0xffffu).x;
  let semId = (metaWord >> 16u) & 63u;
  let highlighted = select(0.0, 1.0, ((metaWord >> 22u) & 1u) != 0u);
  let sliceEdge = f32((metaWord >> 24u) & 255u) / 255.0;

  let deltaPx = corner.x * axis1 + corner.y * axis2;
  let vp = cam.viewportFar.xy;
  let ndcOffset = vec2<f32>(deltaPx.x * 2.0 / vp.x, deltaPx.y * 2.0 / vp.y);
  let ndcPos = ndcCenter + ndcOffset;

  var out: VsOut;
  out.position = vec4<f32>(ndcPos, ndcZ, 1.0);
  out.localCoord = corner * SIGMA_SCALE;
  out.color = vec4<f32>(colRG.x, colRG.y, colBA.x, colBA.y);
  out.viewDepth = viewZ;
  out.semanticId = semId;
  out.sliceAndHighlight = vec2<f32>(sliceEdge, highlighted);
  return out;
}

struct HybridFsOut {
  @location(0) color: vec4<f32>,
  @location(1) depthMeta: vec4<f32>,
  @location(2) overdraw: vec4<f32>,
}

@fragment
fn fsHybrid(in: VsOut) -> HybridFsOut {
  let r2 = dot(in.localCoord, in.localCoord);
  if (r2 > SIGMA_SCALE * SIGMA_SCALE) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) {
    discard;
  }

  var out: HybridFsOut;
  out.color = vec4<f32>(in.color.rgb, alpha);
  out.depthMeta = vec4<f32>(in.viewDepth, in.sliceAndHighlight.x, in.sliceAndHighlight.y, alpha);
  out.overdraw = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  return out;
}

@fragment
fn fsCoreId(in: VsOut) -> @location(0) u32 {
  let r2 = dot(in.localCoord, in.localCoord);
  if (r2 > 4.0) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(-0.5 * r2));
  if (alpha < 0.30) {
    discard;
  }
  return in.semanticId + 1u;
}

@fragment
fn fsProbe(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.localCoord, in.localCoord);
  if (r2 > SIGMA_SCALE * SIGMA_SCALE) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) {
    discard;
  }
  return vec4<f32>(in.color.rgb, alpha);
}
