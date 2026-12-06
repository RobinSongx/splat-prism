// Pass 4A (MRT Hybrid Splat Raster), Pass 4B (Core Hard Depth + Semantic ID),
// and Pass 0 (Single-target Light Probe Cubemap Face Raster)
// Uses tight eigen-oriented ellipse quads for ~4x lower overdraw and exact EWA Gaussian falloff.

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
  centerDepth: vec4<f32>,  // xy = ndcCenter, z = viewZ, w = ndcZ
  axesPx: vec4<f32>,       // xy = major axis (px), zw = minor axis (px)
  color: vec4<f32>,        // rgb = linear color, a = opacity
  info: vec4<f32>,         // x = bitcast<f32>(semanticId), y = sliceEdge, z = highlightGlow, w = 0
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

  let deltaPx = corner.x * s.axesPx.xy + corner.y * s.axesPx.zw;
  let vp = cam.viewportFar.xy;
  let ndcOffset = vec2<f32>(deltaPx.x * 2.0 / vp.x, deltaPx.y * 2.0 / vp.y);
  let ndcPos = vec2<f32>(s.centerDepth.x + ndcOffset.x, s.centerDepth.y + ndcOffset.y);

  var out: VsOut;
  out.position = vec4<f32>(ndcPos, s.centerDepth.w, 1.0);
  out.localCoord = corner * SIGMA_SCALE;
  out.color = s.color;
  out.viewDepth = s.centerDepth.z;
  out.semanticId = bitcast<u32>(s.info.x);
  out.sliceAndHighlight = s.info.yz;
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
