// Pass 4A (MRT Hybrid Splat Raster), Pass 4B (Core Hard Depth + Semantic ID),
// and Pass 0 (Single-target Light Probe Cubemap Face Raster)

struct CameraUniform {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cameraPosNear: vec4<f32>,
  viewportFar: vec4<f32>,
  focalCounts: vec4<f32>,
  flagsTime: vec4<f32>,
};

struct ProjectedSplat {
  centerDepth: vec4<f32>,  // xy = ndcCenter, z = viewZ, w = ndcZ
  conicRadius: vec4<f32>,  // xyz = conic (a, b, c), w = radiusPx
  color: vec4<f32>,        // rgb = linear color, a = opacity
  meta: vec4<f32>,         // x = bitcast<f32>(semanticId), y = sliceEdge, z = highlightGlow, w = 0
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> projected: array<ProjectedSplat>;
@group(0) @binding(2) var<storage, read> sortedVals: array<u32>;

struct VsOut {
  @builtin(position) position: vec4<f32>,
  @location(0) deltaPx: vec2<f32>,
  @location(1) @interpolate(flat) conic: vec3<f32>,
  @location(2) @interpolate(flat) color: vec4<f32>,
  @location(3) @interpolate(flat) viewDepth: f32,
  @location(4) @interpolate(flat) semanticId: u32,
  @location(5) @interpolate(flat) sliceAndHighlight: vec2<f32>,
};

const QUAD_CORNERS = array<vec2<f32>, 6>(
  vec2<f32>(-1.0, -1.0),
  vec2<f32>( 1.0, -1.0),
  vec2<f32>( 1.0,  1.0),
  vec2<f32>(-1.0, -1.0),
  vec2<f32>( 1.0,  1.0),
  vec2<f32>(-1.0,  1.0),
);

@vertex
fn vsMain(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  let splatIdx = sortedVals[iid];
  let s = projected[splatIdx];
  let corner = QUAD_CORNERS[vid];
  let radiusPx = s.conicRadius.w;
  let deltaPx = corner * radiusPx;

  let vp = cam.viewportFar.xy;
  let ndcOffset = vec2<f32>(deltaPx.x * 2.0 / vp.x, deltaPx.y * 2.0 / vp.y);
  let ndcPos = vec2<f32>(s.centerDepth.x + ndcOffset.x, s.centerDepth.y + ndcOffset.y);

  var out: VsOut;
  out.position = vec4<f32>(ndcPos, s.centerDepth.w, 1.0);
  out.deltaPx = deltaPx;
  out.conic = s.conicRadius.xyz;
  out.color = s.color;
  out.viewDepth = s.centerDepth.z;
  out.semanticId = bitcast<u32>(s.meta.x);
  out.sliceAndHighlight = s.meta.yz;
  return out;
}

struct HybridFsOut {
  @location(0) color: vec4<f32>,
  @location(1) depthMeta: vec4<f32>,
  @location(2) overdraw: vec4<f32>,
};

@fragment
fn fsHybrid(in: VsOut) -> HybridFsOut {
  let d = in.deltaPx;
  let power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
  if (power > 0.0 || power < -9.0) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(power));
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
  let d = in.deltaPx;
  let power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
  if (power > 0.0 || power < -4.0) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(power));
  if (alpha < 0.28) {
    discard;
  }
  // 0u is reserved for empty background; 1u..64u encodes semanticId 0..63
  return in.semanticId + 1u;
}

@fragment
fn fsProbe(in: VsOut) -> @location(0) vec4<f32> {
  let d = in.deltaPx;
  let power = -0.5 * (in.conic.x * d.x * d.x + 2.0 * in.conic.y * d.x * d.y + in.conic.z * d.y * d.y);
  if (power > 0.0 || power < -9.0) {
    discard;
  }
  let alpha = min(0.99, in.color.a * exp(power));
  if (alpha < 1.0 / 255.0) {
    discard;
  }
  return vec4<f32>(in.color.rgb, alpha);
}
