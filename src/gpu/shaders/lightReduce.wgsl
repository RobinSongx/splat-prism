// Pass 0 Compute: Solid-angle weighted L2 Spherical Harmonics + Peak Key Light Reduction
// over the 64x64x6 rgba16float Light Probe cubemap rendered from the 3DGS scene.

@group(0) @binding(0) var probeCube: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> facePartials: array<vec4<f32>>; // 6 * 16 vec4s
@group(0) @binding(2) var<storage, read_write> finalOut: array<vec4<f32>>;     // 16 vec4s

const SIZE: u32 = 64u;
const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_4: f32 = 0.5462742152960396;
const PI: f32 = 3.14159265359;

fn faceDir(face: u32, u: f32, v: f32) -> vec3<f32> {
  switch (face) {
    case 0u: { return normalize(vec3<f32>( 1.0, -v, -u)); }
    case 1u: { return normalize(vec3<f32>(-1.0, -v,  u)); }
    case 2u: { return normalize(vec3<f32>( u,  1.0,  v)); }
    case 3u: { return normalize(vec3<f32>( u, -1.0, -v)); }
    case 4u: { return normalize(vec3<f32>( u, -v,  1.0)); }
    default: { return normalize(vec3<f32>(-u, -v, -1.0)); }
  }
}

// Per-workgroup shared reduction scratch: 64 threads per face (each processes 64 texels = 1 row)
var<workgroup> wgSh0: array<vec4<f32>, 64>;
var<workgroup> wgSh1: array<vec4<f32>, 64>;
var<workgroup> wgSh2: array<vec4<f32>, 64>;
var<workgroup> wgSh3: array<vec4<f32>, 64>;
var<workgroup> wgSh4: array<vec4<f32>, 64>;
var<workgroup> wgSh5: array<vec4<f32>, 64>;
var<workgroup> wgSh6: array<vec4<f32>, 64>;
var<workgroup> wgSh7: array<vec4<f32>, 64>;
var<workgroup> wgSh8: array<vec4<f32>, 64>;
var<workgroup> wgTot: array<vec4<f32>, 64>;    // rgb = total radiance*dw, a = dwSum
var<workgroup> wgPeakDir: array<vec4<f32>, 64>;// xyz = weighted peak dir, w = weightSum
var<workgroup> wgPeakCol: array<vec4<f32>, 64>;// rgb = weighted peak rgb, w = peakEnergy

@compute @workgroup_size(64)
fn reduceFaces(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let face = wgId.x;
  let y = lid.x;
  let v = ((f32(y) + 0.5) / f32(SIZE)) * 2.0 - 1.0;

  var s0 = vec3<f32>(0.0); var s1 = vec3<f32>(0.0); var s2 = vec3<f32>(0.0);
  var s3 = vec3<f32>(0.0); var s4 = vec3<f32>(0.0); var s5 = vec3<f32>(0.0);
  var s6 = vec3<f32>(0.0); var s7 = vec3<f32>(0.0); var s8 = vec3<f32>(0.0);
  var totRgb = vec3<f32>(0.0);
  var dwSum: f32 = 0.0;
  var pkDir = vec3<f32>(0.0);
  var pkCol = vec3<f32>(0.0);
  var pkW: f32 = 0.0;
  var pkEnergy: f32 = 0.0;

  for (var x: u32 = 0u; x < SIZE; x = x + 1u) {
    let u = ((f32(x) + 0.5) / f32(SIZE)) * 2.0 - 1.0;
    let r2 = 1.0 + u * u + v * v;
    let dw = 4.0 / (f32(SIZE * SIZE) * r2 * sqrt(r2));
    let d = faceDir(face, u, v);

    let texel = textureLoad(probeCube, vec2<i32>(i32(x), i32(y)), i32(face), 0);
    // Composite over subtle cool studio sky where cubemap alpha < 1
    let bg = mix(vec3<f32>(0.08, 0.10, 0.14), vec3<f32>(0.22, 0.25, 0.30), clamp(d.y * 0.5 + 0.5, 0.0, 1.0));
    let rgb = max(texel.rgb + bg * (1.0 - clamp(texel.a, 0.0, 1.0)), vec3<f32>(0.0));

    s0 += rgb * (SH_C0 * dw);
    s1 += rgb * (SH_C1 * d.y * dw);
    s2 += rgb * (SH_C1 * d.z * dw);
    s3 += rgb * (SH_C1 * d.x * dw);
    s4 += rgb * (SH_C2_0 * d.x * d.y * dw);
    s5 += rgb * (SH_C2_0 * d.y * d.z * dw);
    s6 += rgb * (SH_C2_2 * (3.0 * d.z * d.z - 1.0) * dw);
    s7 += rgb * (SH_C2_0 * d.x * d.z * dw);
    s8 += rgb * (SH_C2_4 * (d.x * d.x - d.y * d.y) * dw);

    totRgb += rgb * dw;
    dwSum += dw;

    // Peak directional weighting (high-luminance power 3 prioritizes actual lamps/windows cleanly)
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let upperBoost = select(0.25, 1.0, d.y > 0.05);
    let wPeak = pow(max(lum - 0.35, 0.0), 3.0) * dw * upperBoost;
    pkDir += d * wPeak;
    pkCol += rgb * wPeak;
    pkW += wPeak;
    if (lum > 0.75) {
      pkEnergy += lum * dw;
    }
  }

  wgSh0[y] = vec4<f32>(s0, 0.0); wgSh1[y] = vec4<f32>(s1, 0.0); wgSh2[y] = vec4<f32>(s2, 0.0);
  wgSh3[y] = vec4<f32>(s3, 0.0); wgSh4[y] = vec4<f32>(s4, 0.0); wgSh5[y] = vec4<f32>(s5, 0.0);
  wgSh6[y] = vec4<f32>(s6, 0.0); wgSh7[y] = vec4<f32>(s7, 0.0); wgSh8[y] = vec4<f32>(s8, 0.0);
  wgTot[y] = vec4<f32>(totRgb, dwSum);
  wgPeakDir[y] = vec4<f32>(pkDir, pkW);
  wgPeakCol[y] = vec4<f32>(pkCol, pkEnergy);
  workgroupBarrier();

  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (y < stride) {
      wgSh0[y] += wgSh0[y + stride]; wgSh1[y] += wgSh1[y + stride]; wgSh2[y] += wgSh2[y + stride];
      wgSh3[y] += wgSh3[y + stride]; wgSh4[y] += wgSh4[y + stride]; wgSh5[y] += wgSh5[y + stride];
      wgSh6[y] += wgSh6[y + stride]; wgSh7[y] += wgSh7[y + stride]; wgSh8[y] += wgSh8[y + stride];
      wgTot[y] += wgTot[y + stride];
      wgPeakDir[y] += wgPeakDir[y + stride];
      wgPeakCol[y] += wgPeakCol[y + stride];
    }
    workgroupBarrier();
  }

  if (y == 0u) {
    let base = face * 16u;
    facePartials[base + 0u] = wgSh0[0];
    facePartials[base + 1u] = wgSh1[0];
    facePartials[base + 2u] = wgSh2[0];
    facePartials[base + 3u] = wgSh3[0];
    facePartials[base + 4u] = wgSh4[0];
    facePartials[base + 5u] = wgSh5[0];
    facePartials[base + 6u] = wgSh6[0];
    facePartials[base + 7u] = wgSh7[0];
    facePartials[base + 8u] = wgSh8[0];
    facePartials[base + 9u] = wgTot[0];
    facePartials[base + 10u] = wgPeakDir[0];
    facePartials[base + 11u] = wgPeakCol[0];
  }
}

@compute @workgroup_size(1)
fn mergeFaces() {
  var sh = array<vec3<f32>, 9>();
  var tot = vec4<f32>(0.0);
  var pkDir = vec4<f32>(0.0);
  var pkCol = vec4<f32>(0.0);

  for (var f: u32 = 0u; f < 6u; f = f + 1u) {
    let base = f * 16u;
    for (var k: u32 = 0u; k < 9u; k = k + 1u) {
      sh[k] += facePartials[base + k].xyz;
    }
    tot += facePartials[base + 9u];
    pkDir += facePartials[base + 10u];
    pkCol += facePartials[base + 11u];
  }

  let normScale = select(1.0, (4.0 * PI) / tot.w, tot.w > 1e-5);
  // Pre-convolve with Lambertian irradiance factors / PI (1.0, 2/3, 1/4)
  finalOut[0] = vec4<f32>(sh[0] * (normScale * 1.0), 0.0);
  finalOut[1] = vec4<f32>(sh[1] * (normScale * (2.0 / 3.0)), 0.0);
  finalOut[2] = vec4<f32>(sh[2] * (normScale * (2.0 / 3.0)), 0.0);
  finalOut[3] = vec4<f32>(sh[3] * (normScale * (2.0 / 3.0)), 0.0);
  finalOut[4] = vec4<f32>(sh[4] * (normScale * 0.25), 0.0);
  finalOut[5] = vec4<f32>(sh[5] * (normScale * 0.25), 0.0);
  finalOut[6] = vec4<f32>(sh[6] * (normScale * 0.25), 0.0);
  finalOut[7] = vec4<f32>(sh[7] * (normScale * 0.25), 0.0);
  finalOut[8] = vec4<f32>(sh[8] * (normScale * 0.25), 0.0);

  let avgRgb = tot.rgb / max(tot.w, 1e-5);
  let avgLum = dot(avgRgb, vec3<f32>(0.2126, 0.7152, 0.0722));

  var keyDir = normalize(vec3<f32>(-0.55, 0.72, -0.35));
  var keyColor = vec3<f32>(1.45, 1.25, 0.95);
  var shadowStrength: f32 = 0.56;

  if (pkDir.w > 1e-6) {
    var rawDir = normalize(pkDir.xyz);
    if (rawDir.y < 0.22) {
      rawDir = normalize(vec3<f32>(rawDir.x, 0.38, rawDir.z));
    }
    keyDir = rawDir;
    let meanKey = pkCol.rgb / pkDir.w;
    let keyLum = max(0.05, dot(meanKey, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let ratio = clamp(keyLum / max(avgLum, 0.08), 0.6, 3.2);
    let gain = clamp(0.75 + ratio * 0.55, 0.9, 2.5);
    keyColor = (meanKey / keyLum) * gain;
    let totalLumInt = max(avgLum * tot.w, 1e-4);
    let dirFrac = clamp(pkCol.w / totalLumInt, 0.0, 1.0);
    shadowStrength = clamp(0.36 + dirFrac * 0.48, 0.34, 0.80);
  }

  finalOut[9] = vec4<f32>(keyDir, shadowStrength);
  finalOut[10] = vec4<f32>(keyColor, avgLum);
  finalOut[11] = vec4<f32>(avgRgb, tot.w);
}
