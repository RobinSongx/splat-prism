// Pure WGSL 4-Pass 4-bit Bit-Parallel POPCNT GPU Radix Sort (16 buckets, stable, zero CPU readback)
// Strictly satisfies WGSL static uniformity analysis (all barrier control flow derives solely from var<uniform>):
// - 16x smaller tileOffsets buffer (~500 KB at 2M splats, L2-resident)
// - O(1) hardware countOneBits() local rank (25x fewer scatter ops than O(256) inner loop)
// - Scales seamlessly to 2M-16M+ splats.

struct SortUniform {
  shift: u32,
  numTiles: u32,
  _pad0: u32,
  _pad1: u32,
}

struct DrawIndirectArgs {
  vertexCount: u32,
  instanceCount: u32,
  firstVertex: u32,
  firstInstance: u32,
}

@group(0) @binding(0) var<uniform> params: SortUniform;
@group(0) @binding(1) var<storage, read> drawArgs: DrawIndirectArgs;
@group(0) @binding(2) var<storage, read> keysIn: array<u32>;
@group(0) @binding(3) var<storage, read> valsIn: array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valsOut: array<u32>;
@group(0) @binding(6) var<storage, read_write> tileOffsets: array<u32>;   // [16 * numTiles]
@group(0) @binding(7) var<storage, read_write> bucketTotals: array<u32>;  // [16]

var<workgroup> wgHist: array<atomic<u32>, 16>;
var<workgroup> wgScan: array<u32, 256>;
var<workgroup> wgScan16: array<u32, 16>;
var<workgroup> wgBits: array<atomic<u32>, 128>; // 16 buckets * 8 u32 words (256-bit occupancy bitmap per bucket)

@compute @workgroup_size(256)
fn histogramPass(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tile = wgId.x;
  let numTiles = params.numTiles;
  if (tile >= numTiles) {
    return;
  }

  let tid = lid.x;
  if (tid < 16u) {
    atomicStore(&wgHist[tid], 0u);
  }
  workgroupBarrier();

  let count = drawArgs.instanceCount;
  let idx = tile * 256u + tid;
  if (idx < count) {
    let digit = (keysIn[idx] >> params.shift) & 15u;
    atomicAdd(&wgHist[digit], 1u);
  }
  workgroupBarrier();

  if (tid < 16u) {
    tileOffsets[tid * numTiles + tile] = atomicLoad(&wgHist[tid]);
  }
}

@compute @workgroup_size(256)
fn prefixBucketTiles(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let bucket = wgId.x;
  let tid = lid.x;
  let numTiles = params.numTiles;
  let base = bucket * numTiles;
  let numChunks = (numTiles + 255u) / 256u;

  var carry: u32 = 0u;
  for (var chunk: u32 = 0u; chunk < numChunks; chunk = chunk + 1u) {
    let t = chunk * 256u + tid;
    var val: u32 = 0u;
    if (t < numTiles) {
      val = tileOffsets[base + t];
    }
    wgScan[tid] = val;
    workgroupBarrier();

    // Inclusive Hillis-Steele scan in shared memory (256 threads => 8 steps)
    for (var offset: u32 = 1u; offset < 256u; offset = offset << 1u) {
      var addVal: u32 = 0u;
      if (tid >= offset) {
        addVal = wgScan[tid - offset];
      }
      workgroupBarrier();
      wgScan[tid] = wgScan[tid] + addVal;
      workgroupBarrier();
    }

    let exclusive = wgScan[tid] - val;
    if (t < numTiles) {
      tileOffsets[base + t] = carry + exclusive;
    }
    let chunkTotal = wgScan[255u];
    workgroupBarrier();
    carry = carry + chunkTotal;
  }

  if (tid == 0u) {
    bucketTotals[bucket] = carry;
  }
}

@compute @workgroup_size(16)
fn prefixBucketTotals(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let val = bucketTotals[tid];
  wgScan16[tid] = val;
  workgroupBarrier();

  for (var offset: u32 = 1u; offset < 16u; offset = offset << 1u) {
    var addVal: u32 = 0u;
    if (tid >= offset) {
      addVal = wgScan16[tid - offset];
    }
    workgroupBarrier();
    wgScan16[tid] = wgScan16[tid] + addVal;
    workgroupBarrier();
  }

  bucketTotals[tid] = wgScan16[tid] - val;
}

@compute @workgroup_size(256)
fn scatterPass(
  @builtin(workgroup_id) wgId: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tile = wgId.x;
  let numTiles = params.numTiles;
  if (tile >= numTiles) {
    return;
  }

  let tid = lid.x;
  if (tid < 128u) {
    atomicStore(&wgBits[tid], 0u);
  }
  workgroupBarrier();

  let count = drawArgs.instanceCount;
  let idx = tile * 256u + tid;
  let valid = idx < count;
  var key: u32 = 0u;
  var val: u32 = 0u;
  var digit: u32 = 0u;
  let wordIdx = tid >> 5u;
  let bitIdx = tid & 31u;

  if (valid) {
    key = keysIn[idx];
    val = valsIn[idx];
    digit = (key >> params.shift) & 15u;
    atomicOr(&wgBits[digit * 8u + wordIdx], 1u << bitIdx);
  }
  workgroupBarrier();

  if (valid) {
    let lowMask = (1u << bitIdx) - 1u;
    let bitBase = digit * 8u;
    var localRank: u32 = countOneBits(atomicLoad(&wgBits[bitBase + wordIdx]) & lowMask);
    for (var w: u32 = 0u; w < wordIdx; w = w + 1u) {
      localRank = localRank + countOneBits(atomicLoad(&wgBits[bitBase + w]));
    }
    let dst = bucketTotals[digit] + tileOffsets[digit * numTiles + tile] + localRank;
    keysOut[dst] = key;
    valsOut[dst] = val;
  }
}
