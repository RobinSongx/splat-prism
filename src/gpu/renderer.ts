import type { OrbitCamera } from '../camera/orbitCamera';
import { createNeutralDefaultLighting, type EstimatedLighting } from '../math/sh';
import {
  type Mat4,
  type Vec3,
  mat4FromTRS,
  mat4LookAt,
  mat4Multiply,
  mat4OrthoZeroToOne,
  unprojectNdcToWorld,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Normalize,
  vec3Scale,
} from '../math/vec';
import type { ContactEvent, RigidBody } from '../physics/rigidBodyWorld';
import {
  buildProxyGroupMesh,
  createUnitSphereMesh,
  createVirtualMesh,
  type VirtualObjectKind,
} from '../physics/shapes';
import {
  createDefaultSliceParams,
  createInitialSemanticStates,
  type DebugViewMode,
  type OcclusionMode,
  type SceneData,
  type SemanticClassState,
  type SliceParams,
} from '../scene/types';
import {
  CAMERA_UNIFORM_BYTES,
  LIGHTING_UNIFORM_BYTES,
  PROJECTED_SPLAT_STRIDE_BYTES,
  SEMANTIC_STATE_STRIDE_BYTES,
  SLICE_UNIFORM_BYTES,
  SPLAT_RAW_STRIDE_BYTES,
  packCameraUniform,
  packLightingUniform,
  packSemanticStates,
  packShRestInterleavedHalf,
  packSliceUniform,
  packSplatRawRange,
} from './buffers';
import { GpuPassTimer, type GpuContext, type GpuTelemetry } from './context';
import { LightProbeEstimator } from './lightProbe';
import { GpuRadixSorter } from './radixSort';
import compositeWgsl from './shaders/composite.wgsl?raw';
import gizmoWgsl from './shaders/gizmo.wgsl?raw';
import splatPreprocessWgsl from './shaders/splatPreprocess.wgsl?raw';
import splatRasterWgsl from './shaders/splatRaster.wgsl?raw';
import virtualPbrWgsl from './shaders/virtualPbr.wgsl?raw';

const VIRTUAL_SHADOW_SIZE = 1024;
const REAL_SHADOW_SIZE = 512;
const MAX_VIRTUAL_OBJECTS = 32;
const OBJECT_UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment

interface GpuMeshBuffers {
  vertexBuf: GPUBuffer;
  indexBuf: GPUBuffer;
  indexCount: number;
  material: {
    baseColor: Vec3;
    metallic: number;
    roughness: number;
    emissive: Vec3;
  };
}

interface GpuProxyBuffers {
  semanticId: number;
  solidPosBuf: GPUBuffer | null;
  solidIdxBuf: GPUBuffer | null;
  solidIdxCount: number;
  wirePositions: Float32Array;
}

export interface PickResult {
  semanticId: number | null;
  worldPos: Vec3 | null;
  viewZ: number | null;
}

function decodeFloat16(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

export class SplatPrismRenderer {
  private gpu: GpuContext;
  private device: GPUDevice;
  private timer: GpuPassTimer;
  private sorter: GpuRadixSorter;
  private lightProbe: LightProbeEstimator;

  // Scene state
  private scene: SceneData | null = null;
  private splatCount = 0;
  private shDegree = 0;
  private isSrgbScene = false;
  private coreIdValidThisFrame = false;
  private semanticStates: SemanticClassState[] = createInitialSemanticStates([]);
  private sliceParams: SliceParams = createDefaultSliceParams();
  private debugView: DebugViewMode = 'mr-final';
  private occlusionMode: OcclusionMode = 'splat-depth';
  private lightingEstimateEnabled = true;
  private probePos: Vec3 = [0.02, 0.24, 0.06];
  private depthVisMax = 3.2;

  // Shared uniform/storage buffers
  private camUniformBuf: GPUBuffer;
  private semStateBuf: GPUBuffer;
  private sliceUniformBuf: GPUBuffer;
  private zeroSliceUniformBuf: GPUBuffer;
  private lightUniformBuf: GPUBuffer;
  private objectUniformBuf: GPUBuffer;
  private proxyUniformBuf: GPUBuffer;

  // Per-scene GPU buffers (packed SplatRaw keeps total storage bindings <= 7 <= WebGPU default 8)
  private splatRawBuf: GPUBuffer | null = null;
  private splatShRestBuf: GPUBuffer | null = null;
  private projectedBuf: GPUBuffer | null = null;
  private sortKeysBuf: GPUBuffer | null = null;
  private sortValsBuf: GPUBuffer | null = null;
  private drawArgsBuf: GPUBuffer;
  private visibleReadbackBuf: GPUBuffer;
  private visibleReadbackInFlight = false;
  private hasVisibleReadback = false;
  private lastVisibleCount = 0;

  // Virtual object & proxy GPU meshes
  private virtualMeshes = new Map<VirtualObjectKind, GpuMeshBuffers>();
  private proxyMeshes: GpuProxyBuffers[] = [];
  private probeSphereVertBuf: GPUBuffer;
  private probeSphereIdxBuf: GPUBuffer;
  private probeSphereIdxCount = 0;
  private gizmoLineBuf: GPUBuffer;
  private gizmoLineCapacity = 65536; // floats (7 floats per vertex: xyz + rgba)

  // Shadow maps & offscreen render targets
  private virtualShadowTex: GPUTexture;
  private virtualShadowView: GPUTextureView;
  private realShadowTex: GPUTexture;
  private realShadowView: GPUTextureView;
  private shadowSampler: GPUSampler;
  private envSampler: GPUSampler;

  private width = 0;
  private height = 0;
  private virtualColorTex: GPUTexture | null = null;
  private virtualDepthTex: GPUTexture | null = null;
  private splatColorTex: GPUTexture | null = null;
  private splatDepthAccumTex: GPUTexture | null = null;
  private overdrawTex: GPUTexture | null = null;
  private splatCoreDepthTex: GPUTexture | null = null;
  private semanticIdTex: GPUTexture | null = null;

  // Pipelines & layouts
  private preprocessBgl0: GPUBindGroupLayout;
  private preprocessBgl1: GPUBindGroupLayout;
  private preprocessPipeline: GPUComputePipeline;
  private preprocessBg0: GPUBindGroup | null = null;
  private preprocessBg0NoSlice: GPUBindGroup | null = null;
  private preprocessBg1: GPUBindGroup | null = null;

  private splatRasterBgl: GPUBindGroupLayout;
  private splatHybridDepthLessPipeline: GPURenderPipeline;
  private splatHybridDepthAlwaysPipeline: GPURenderPipeline;
  private splatCoreIdPipeline: GPURenderPipeline;
  private splatProbePipeline: GPURenderPipeline;
  private splatRasterBg: GPUBindGroup | null = null;

  private depthOnlyBgl0: GPUBindGroupLayout;
  private depthOnlyBg0: GPUBindGroup;
  private pbrBgl0: GPUBindGroupLayout;
  private pbrBgl1: GPUBindGroupLayout;
  private pbrBg0: GPUBindGroup;
  private virtualShadowPipeline: GPURenderPipeline;
  private realProxyShadowPipeline: GPURenderPipeline;
  private proxyDepthPrePassPipeline: GPURenderPipeline;
  private virtualPbrPipeline: GPURenderPipeline;
  private pbrObjBg: GPUBindGroup;
  private proxyObjBg: GPUBindGroup;

  private compositeBgl0: GPUBindGroupLayout;
  private compositeBgl1: GPUBindGroupLayout;
  private compositeBg0: GPUBindGroup;
  private compositeBg1: GPUBindGroup | null = null;
  private compositePipeline: GPURenderPipeline;

  private gizmoBgl: GPUBindGroupLayout;
  private gizmoBg: GPUBindGroup;
  private gizmoLinePipeline: GPURenderPipeline;
  private gizmoProbeSpherePipeline: GPURenderPipeline;

  // Picking staging buffers
  private pickSemStagingBuf: GPUBuffer;
  private pickDepthStagingBuf: GPUBuffer;
  private pickInFlight = false;

  // Telemetry state
  private startTimeMs = performance.now();
  private lastFrameMs = performance.now();
  private smoothFps = 60;
  private smoothFrameMs = 16.6;
  private frameCounter = 0;

  constructor(gpu: GpuContext) {
    this.gpu = gpu;
    this.device = gpu.device;
    this.timer = new GpuPassTimer(this.device, gpu.supportsTimestampQuery);
    this.sorter = new GpuRadixSorter(this.device);
    this.lightProbe = new LightProbeEstimator(this.device);

    // Core uniform buffers
    this.camUniformBuf = this.device.createBuffer({
      label: 'camUniform',
      size: CAMERA_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.semStateBuf = this.device.createBuffer({
      label: 'semStateBuf',
      size: 64 * SEMANTIC_STATE_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.sliceUniformBuf = this.device.createBuffer({
      label: 'sliceUniform',
      size: SLICE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.zeroSliceUniformBuf = this.device.createBuffer({
      label: 'zeroSliceUniform',
      size: SLICE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.zeroSliceUniformBuf, 0, packSliceUniform(createDefaultSliceParams()));

    this.lightUniformBuf = this.device.createBuffer({
      label: 'lightUniform',
      size: LIGHTING_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.objectUniformBuf = this.device.createBuffer({
      label: 'objectUniformBuf',
      size: MAX_VIRTUAL_OBJECTS * OBJECT_UNIFORM_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.proxyUniformBuf = this.device.createBuffer({
      label: 'proxyUniformBuf',
      size: 64 * OBJECT_UNIFORM_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.drawArgsBuf = this.device.createBuffer({
      label: 'drawIndirectArgs',
      size: 16,
      usage:
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    this.visibleReadbackBuf = this.device.createBuffer({
      label: 'visibleReadback',
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.pickSemStagingBuf = this.device.createBuffer({
      label: 'pickSemStaging',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.pickDepthStagingBuf = this.device.createBuffer({
      label: 'pickDepthStaging',
      size: 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.gizmoLineBuf = this.device.createBuffer({
      label: 'gizmoLineBuf',
      size: this.gizmoLineCapacity * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // Shadow textures & samplers
    this.virtualShadowTex = this.device.createTexture({
      label: 'virtualShadowMap',
      size: [VIRTUAL_SHADOW_SIZE, VIRTUAL_SHADOW_SIZE],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.virtualShadowView = this.virtualShadowTex.createView();

    this.realShadowTex = this.device.createTexture({
      label: 'realProxyShadowMap',
      size: [REAL_SHADOW_SIZE, REAL_SHADOW_SIZE],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.realShadowView = this.realShadowTex.createView();

    this.shadowSampler = this.device.createSampler({
      compare: 'less',
      magFilter: 'linear',
      minFilter: 'linear',
    });
    this.envSampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Upload procedural virtual PBR meshes + unit probe sphere
    for (const kind of ['chrome-sphere', 'ceramic-torus', 'copper-cube', 'prism-bot'] as const) {
      const geo = createVirtualMesh(kind);
      const vertexBuf = this.device.createBuffer({
        size: geo.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(
        vertexBuf,
        0,
        geo.vertices.buffer as ArrayBuffer,
        geo.vertices.byteOffset,
        geo.vertices.byteLength,
      );
      const indexBuf = this.device.createBuffer({
        size: geo.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(
        indexBuf,
        0,
        geo.indices.buffer as ArrayBuffer,
        geo.indices.byteOffset,
        geo.indices.byteLength,
      );
      this.virtualMeshes.set(kind, {
        vertexBuf,
        indexBuf,
        indexCount: geo.indices.length,
        material: geo.material,
      });
    }

    const sphere = createUnitSphereMesh(28, 18);
    this.probeSphereVertBuf = this.device.createBuffer({
      size: sphere.vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.probeSphereVertBuf,
      0,
      sphere.vertices.buffer as ArrayBuffer,
      sphere.vertices.byteOffset,
      sphere.vertices.byteLength,
    );
    this.probeSphereIdxBuf = this.device.createBuffer({
      size: sphere.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.probeSphereIdxBuf,
      0,
      sphere.indices.buffer as ArrayBuffer,
      sphere.indices.byteOffset,
      sphere.indices.byteLength,
    );
    this.probeSphereIdxCount = sphere.indices.length;

    // -----------------------------------------------------------------------
    // Pipeline 1: Pass 3A 3DGS Compute Preprocess
    // -----------------------------------------------------------------------
    const preprocessMod = this.device.createShaderModule({
      label: 'splatPreprocess',
      code: splatPreprocessWgsl,
    });
    this.preprocessBgl0 = this.device.createBindGroupLayout({
      label: 'preprocessBgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    this.preprocessBgl1 = this.device.createBindGroupLayout({
      label: 'preprocessBgl1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.preprocessPipeline = this.device.createComputePipeline({
      label: 'splatPreprocessPipeline',
      layout: this.device.createPipelineLayout({
        bindGroupLayouts: [this.preprocessBgl0, this.preprocessBgl1],
      }),
      compute: { module: preprocessMod, entryPoint: 'main' },
    });

    // -----------------------------------------------------------------------
    // Pipeline 2: Pass 4A/4B/0 3DGS Splat Rasterization
    // -----------------------------------------------------------------------
    const rasterMod = this.device.createShaderModule({
      label: 'splatRaster',
      code: splatRasterWgsl,
    });
    this.splatRasterBgl = this.device.createBindGroupLayout({
      label: 'splatRasterBgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    const rasterLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.splatRasterBgl],
    });
    const hybridTargets: GPUColorTargetState[] = [
      {
        format: 'rgba16float',
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      },
      {
        format: 'rgba16float',
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
        },
      },
      {
        format: 'r16float',
        blend: {
          color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
          alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        },
      },
    ];
    this.splatHybridDepthLessPipeline = this.device.createRenderPipeline({
      label: 'splatHybridLess',
      layout: rasterLayout,
      vertex: { module: rasterMod, entryPoint: 'vsMain' },
      fragment: { module: rasterMod, entryPoint: 'fsHybrid', targets: hybridTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    });
    this.splatHybridDepthAlwaysPipeline = this.device.createRenderPipeline({
      label: 'splatHybridAlways',
      layout: rasterLayout,
      vertex: { module: rasterMod, entryPoint: 'vsMain' },
      fragment: { module: rasterMod, entryPoint: 'fsHybrid', targets: hybridTargets },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    this.splatCoreIdPipeline = this.device.createRenderPipeline({
      label: 'splatCoreId',
      layout: rasterLayout,
      vertex: { module: rasterMod, entryPoint: 'vsMain' },
      fragment: { module: rasterMod, entryPoint: 'fsCoreId', targets: [{ format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.splatProbePipeline = this.device.createRenderPipeline({
      label: 'splatProbeFace',
      layout: rasterLayout,
      vertex: { module: rasterMod, entryPoint: 'vsMain' },
      fragment: {
        module: rasterMod,
        entryPoint: 'fsProbe',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    // -----------------------------------------------------------------------
    // Pipeline 3: Pass 1A/1B Shadow Maps & Pass 2 Virtual PBR / Proxy Depth
    // -----------------------------------------------------------------------
    const pbrMod = this.device.createShaderModule({ label: 'virtualPbr', code: virtualPbrWgsl });
    this.depthOnlyBgl0 = this.device.createBindGroupLayout({
      label: 'depthOnlyBgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    this.pbrBgl0 = this.device.createBindGroupLayout({
      label: 'pbrBgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: 'cube' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.pbrBgl1 = this.device.createBindGroupLayout({
      label: 'pbrBgl1',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
      ],
    });
    const depthOnlyLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.depthOnlyBgl0, this.pbrBgl1],
    });
    const pbrLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.pbrBgl0, this.pbrBgl1],
    });
    this.depthOnlyBg0 = this.device.createBindGroup({
      layout: this.depthOnlyBgl0,
      entries: [
        { binding: 0, resource: { buffer: this.camUniformBuf } },
        { binding: 1, resource: { buffer: this.lightUniformBuf } },
      ],
    });
    this.pbrBg0 = this.device.createBindGroup({
      layout: this.pbrBgl0,
      entries: [
        { binding: 0, resource: { buffer: this.camUniformBuf } },
        { binding: 1, resource: { buffer: this.lightUniformBuf } },
        { binding: 2, resource: this.virtualShadowView },
        { binding: 3, resource: this.realShadowView },
        { binding: 4, resource: this.shadowSampler },
        { binding: 5, resource: this.lightProbe.cubeView },
        { binding: 6, resource: this.envSampler },
      ],
    });
    this.pbrObjBg = this.device.createBindGroup({
      layout: this.pbrBgl1,
      entries: [{ binding: 0, resource: { buffer: this.objectUniformBuf, size: 112 } }],
    });
    this.proxyObjBg = this.device.createBindGroup({
      layout: this.pbrBgl1,
      entries: [{ binding: 0, resource: { buffer: this.proxyUniformBuf, size: 112 } }],
    });

    const pbrVertexLayout: GPUVertexBufferLayout = {
      arrayStride: 32,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
      ],
    };
    const proxyPosLayout: GPUVertexBufferLayout = {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    };

    this.virtualShadowPipeline = this.device.createRenderPipeline({
      label: 'virtualShadowPipeline',
      layout: depthOnlyLayout,
      vertex: { module: pbrMod, entryPoint: 'vsShadowVirtual', buffers: [pbrVertexLayout] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 1,
        depthBiasSlopeScale: 1.5,
      },
    });
    this.realProxyShadowPipeline = this.device.createRenderPipeline({
      label: 'realProxyShadowPipeline',
      layout: depthOnlyLayout,
      vertex: { module: pbrMod, entryPoint: 'vsProxyShadow', buffers: [proxyPosLayout] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });
    this.proxyDepthPrePassPipeline = this.device.createRenderPipeline({
      label: 'proxyDepthPrePass',
      layout: depthOnlyLayout,
      vertex: { module: pbrMod, entryPoint: 'vsProxyDepth', buffers: [proxyPosLayout] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.virtualPbrPipeline = this.device.createRenderPipeline({
      label: 'virtualPbrPipeline',
      layout: pbrLayout,
      vertex: { module: pbrMod, entryPoint: 'vsMain', buffers: [pbrVertexLayout] },
      fragment: { module: pbrMod, entryPoint: 'fsPbr', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // -----------------------------------------------------------------------
    // Pipeline 4: Pass 5 Full-screen Shadow Catcher & 7-View Composite
    // -----------------------------------------------------------------------
    const compMod = this.device.createShaderModule({ label: 'composite', code: compositeWgsl });
    this.compositeBgl0 = this.device.createBindGroupLayout({
      label: 'compositeBgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.compositeBgl1 = this.device.createBindGroupLayout({
      label: 'compositeBgl1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'uint' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: 'cube' } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.compositeBg0 = this.device.createBindGroup({
      layout: this.compositeBgl0,
      entries: [
        { binding: 0, resource: { buffer: this.camUniformBuf } },
        { binding: 1, resource: { buffer: this.lightUniformBuf } },
        { binding: 2, resource: { buffer: this.sliceUniformBuf } },
        { binding: 3, resource: { buffer: this.semStateBuf } },
      ],
    });
    this.compositePipeline = this.device.createRenderPipeline({
      label: 'compositePipeline',
      layout: this.device.createPipelineLayout({
        bindGroupLayouts: [this.compositeBgl0, this.compositeBgl1],
      }),
      vertex: { module: compMod, entryPoint: 'vsFullScreen' },
      fragment: { module: compMod, entryPoint: 'fsComposite', targets: [{ format: gpu.format }] },
      primitive: { topology: 'triangle-list' },
    });

    // -----------------------------------------------------------------------
    // Pipeline 5: Pass 6 3D Debug Gizmos & L2 SH Probe Sphere
    // -----------------------------------------------------------------------
    const gizmoMod = this.device.createShaderModule({ label: 'gizmo', code: gizmoWgsl });
    this.gizmoBgl = this.device.createBindGroupLayout({
      label: 'gizmoBgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    const gizmoLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.gizmoBgl] });
    this.gizmoBg = this.device.createBindGroup({
      layout: this.gizmoBgl,
      entries: [
        { binding: 0, resource: { buffer: this.camUniformBuf } },
        { binding: 1, resource: { buffer: this.lightUniformBuf } },
      ],
    });
    this.gizmoLinePipeline = this.device.createRenderPipeline({
      label: 'gizmoLines',
      layout: gizmoLayout,
      vertex: {
        module: gizmoMod,
        entryPoint: 'vsLine',
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: gizmoMod,
        entryPoint: 'fsLine',
        targets: [
          {
            format: gpu.format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'line-list' },
    });
    this.gizmoProbeSpherePipeline = this.device.createRenderPipeline({
      label: 'gizmoProbeSphere',
      layout: gizmoLayout,
      vertex: {
        module: gizmoMod,
        entryPoint: 'vsProbeSphere',
        buffers: [
          {
            arrayStride: 32,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
        ],
      },
      fragment: { module: gizmoMod, entryPoint: 'fsProbeSphere', targets: [{ format: gpu.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
    });
  }

  resize(width: number, height: number): void {
    const w = Math.max(0, Math.floor(width));
    const h = Math.max(0, Math.floor(height));
    if (w === 0 || h === 0 || (w === this.width && h === this.height)) return;
    this.width = w;
    this.height = h;

    this.virtualColorTex?.destroy();
    this.virtualDepthTex?.destroy();
    this.splatColorTex?.destroy();
    this.splatDepthAccumTex?.destroy();
    this.overdrawTex?.destroy();
    this.splatCoreDepthTex?.destroy();
    this.semanticIdTex?.destroy();

    const makeTex = (label: string, format: GPUTextureFormat, extra: GPUTextureUsageFlags = 0) =>
      this.device.createTexture({
        label,
        size: [w, h],
        format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | extra,
      });

    this.virtualColorTex = makeTex('virtualColor', 'rgba16float');
    this.virtualDepthTex = makeTex('virtualDepth', 'depth32float');
    this.splatColorTex = makeTex('splatColor', 'rgba16float');
    this.splatDepthAccumTex = makeTex('splatDepthAccum', 'rgba16float', GPUTextureUsage.COPY_SRC);
    this.overdrawTex = makeTex('overdraw', 'r16float');
    this.splatCoreDepthTex = makeTex('splatCoreDepth', 'depth32float');
    this.semanticIdTex = makeTex('semanticId', 'r32uint', GPUTextureUsage.COPY_SRC);

    this.compositeBg1 = this.device.createBindGroup({
      layout: this.compositeBgl1,
      entries: [
        { binding: 0, resource: this.splatColorTex.createView() },
        { binding: 1, resource: this.splatDepthAccumTex.createView() },
        { binding: 2, resource: this.overdrawTex.createView() },
        { binding: 3, resource: this.virtualColorTex.createView() },
        { binding: 4, resource: this.virtualDepthTex.createView() },
        { binding: 5, resource: this.splatCoreDepthTex.createView() },
        { binding: 6, resource: this.semanticIdTex.createView() },
        { binding: 7, resource: this.virtualShadowView },
        { binding: 8, resource: this.shadowSampler },
        { binding: 9, resource: this.lightProbe.cubeView },
        { binding: 10, resource: this.envSampler },
      ],
    });
  }

  async loadScene(scene: SceneData): Promise<EstimatedLighting> {
    this.scene = scene;
    const n = scene.splats.count;
    this.splatCount = n;
    this.shDegree = scene.splats.shDegree;
    this.isSrgbScene = scene.splats.colorSpace === 'srgb';
    this.coreIdValidThisFrame = false;
    this.hasVisibleReadback = false;
    this.lastVisibleCount = n;
    this.probePos = [...scene.defaultLightProbe];
    this.semanticStates = createInitialSemanticStates(scene.semantics);
    this.sliceParams = createDefaultSliceParams();

    // Release previous per-scene buffers
    this.splatRawBuf?.destroy();
    this.splatShRestBuf?.destroy();
    this.projectedBuf?.destroy();
    this.sortKeysBuf?.destroy();
    this.sortValsBuf?.destroy();
    for (const pm of this.proxyMeshes) {
      pm.solidPosBuf?.destroy();
      pm.solidIdxBuf?.destroy();
    }
    this.proxyMeshes = [];

    // Stream-upload compact 32-byte/splat SplatRaw in 8 MB chunks (2M splats = 64 MB VRAM, minimal peak RAM)
    const rawByteSize = Math.max(32, n * SPLAT_RAW_STRIDE_BYTES);
    this.splatRawBuf = this.device.createBuffer({
      label: 'splatsRaw32B',
      size: rawByteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const CHUNK_SPLATS = 262_144; // 8 MB staging scratch
    const scratchU32 = new Uint32Array(Math.min(n, CHUNK_SPLATS) * 8);
    for (let offset = 0; offset < n; offset += CHUNK_SPLATS) {
      const batch = Math.min(CHUNK_SPLATS, n - offset);
      packSplatRawRange(
        scene.splats.positions,
        scene.splats.scales,
        scene.splats.rotations,
        scene.splats.opacities,
        scene.splats.sh0,
        scene.splats.semanticIds,
        offset,
        batch,
        scratchU32,
      );
      this.device.queue.writeBuffer(
        this.splatRawBuf,
        offset * SPLAT_RAW_STRIDE_BYTES,
        scratchU32.buffer,
        0,
        batch * SPLAT_RAW_STRIDE_BYTES,
      );
    }

    // Upload f16-packed SH1-3 rest coefficients in 16 MB chunks (2M SH3 = 184 MB vs 360 MB f32)
    const shPacked =
      scene.splats.shRestPacked && scene.splats.shRestPacked.byteLength > 0
        ? scene.splats.shRestPacked
        : scene.splats.shRest && scene.splats.shDegree > 0
          ? packShRestInterleavedHalf(scene.splats.shRest, n, scene.splats.shDegree)
          : new Uint32Array(4);

    this.splatShRestBuf = this.device.createBuffer({
      label: 'splatShRestHalf',
      size: Math.max(16, shPacked.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const WRITE_CHUNK_BYTES = 16 * 1024 * 1024;
    for (let byteOff = 0; byteOff < shPacked.byteLength; byteOff += WRITE_CHUNK_BYTES) {
      const len = Math.min(WRITE_CHUNK_BYTES, shPacked.byteLength - byteOff);
      this.device.queue.writeBuffer(
        this.splatShRestBuf,
        byteOff,
        shPacked.buffer,
        shPacked.byteOffset + byteOff,
        len,
      );
    }

    const safeCap = Math.max(256, n);
    this.projectedBuf = this.device.createBuffer({
      label: 'projectedSplats32B',
      size: safeCap * PROJECTED_SPLAT_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sortKeysBuf = this.device.createBuffer({
      label: 'sortKeys',
      size: safeCap * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sortValsBuf = this.device.createBuffer({
      label: 'sortVals',
      size: safeCap * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.sorter.ensureCapacity(safeCap);

    // Build bind groups for preprocess & raster
    const makePreprocessBg0 = (sliceBuf: GPUBuffer) =>
      this.device.createBindGroup({
        layout: this.preprocessBgl0,
        entries: [
          { binding: 0, resource: { buffer: this.camUniformBuf } },
          { binding: 1, resource: { buffer: this.splatRawBuf! } },
          { binding: 2, resource: { buffer: this.splatShRestBuf! } },
          { binding: 3, resource: { buffer: this.semStateBuf } },
          { binding: 4, resource: { buffer: sliceBuf } },
        ],
      });
    this.preprocessBg0 = makePreprocessBg0(this.sliceUniformBuf);
    this.preprocessBg0NoSlice = makePreprocessBg0(this.zeroSliceUniformBuf);
    this.preprocessBg1 = this.device.createBindGroup({
      layout: this.preprocessBgl1,
      entries: [
        { binding: 0, resource: { buffer: this.projectedBuf } },
        { binding: 1, resource: { buffer: this.sortKeysBuf } },
        { binding: 2, resource: { buffer: this.sortValsBuf } },
        { binding: 3, resource: { buffer: this.drawArgsBuf } },
      ],
    });
    this.splatRasterBg = this.device.createBindGroup({
      layout: this.splatRasterBgl,
      entries: [
        { binding: 0, resource: { buffer: this.camUniformBuf } },
        { binding: 1, resource: { buffer: this.projectedBuf } },
        { binding: 2, resource: { buffer: this.sortValsBuf } },
      ],
    });

    // Build per-semantic ProxyGroup solid & wireframe GPU buffers
    for (const grp of scene.proxyGroups) {
      const built = buildProxyGroupMesh(grp);
      let solidPosBuf: GPUBuffer | null = null;
      let solidIdxBuf: GPUBuffer | null = null;
      if (built.solidIndices.length > 0) {
        solidPosBuf = this.device.createBuffer({
          size: built.solidPositions.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(
          solidPosBuf,
          0,
          built.solidPositions.buffer as ArrayBuffer,
          built.solidPositions.byteOffset,
          built.solidPositions.byteLength,
        );
        solidIdxBuf = this.device.createBuffer({
          size: built.solidIndices.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(
          solidIdxBuf,
          0,
          built.solidIndices.buffer as ArrayBuffer,
          built.solidIndices.byteOffset,
          built.solidIndices.byteLength,
        );
      }
      this.proxyMeshes.push({
        semanticId: grp.semanticId,
        solidPosBuf,
        solidIdxBuf,
        solidIdxCount: built.solidIndices.length,
        wirePositions: built.wirePositions,
      });
    }

    this.updateSemanticStates(this.semanticStates);
    this.updateSliceParams(this.sliceParams);
    this.uploadLightingUniform();
    return this.getEstimatedLighting();
  }

  updateSemanticStates(states: SemanticClassState[]): void {
    this.semanticStates = states;
    this.device.queue.writeBuffer(this.semStateBuf, 0, packSemanticStates(states));
  }

  updateSliceParams(slice: SliceParams): void {
    this.sliceParams = slice;
    this.device.queue.writeBuffer(this.sliceUniformBuf, 0, packSliceUniform(slice));
  }

  setDebugView(mode: DebugViewMode): void {
    this.debugView = mode;
  }

  setOcclusionMode(mode: OcclusionMode): void {
    this.occlusionMode = mode;
  }

  setLightingEstimateEnabled(enabled: boolean): void {
    this.lightingEstimateEnabled = enabled;
    this.uploadLightingUniform();
  }

  setDepthVisMax(maxDepth: number): void {
    this.depthVisMax = Math.max(0.5, maxDepth);
  }

  setProbePosition(pos: Vec3): void {
    this.probePos = [...pos];
  }

  getProbePosition(): Vec3 {
    return [...this.probePos];
  }

  getEstimatedLighting(): EstimatedLighting {
    return this.lightingEstimateEnabled
      ? this.lightProbe.getLatestLighting()
      : createNeutralDefaultLighting();
  }

  async recomputeLightProbe(): Promise<EstimatedLighting> {
    if (!this.scene || !this.preprocessBg0NoSlice || !this.preprocessBg1 || !this.splatRasterBg) {
      return createNeutralDefaultLighting();
    }
    const anyIsolated = this.semanticStates.some((s) => s.isolated);
    const est = await this.lightProbe.captureAndEstimate(
      this.probePos,
      this.splatCount,
      this.shDegree,
      anyIsolated,
      this.isSrgbScene,
      (encoder, faceView, camBytes) => {
        this.device.queue.writeBuffer(this.camUniformBuf, 0, camBytes);
        this.device.queue.writeBuffer(this.drawArgsBuf, 0, new Uint32Array([6, 0, 0, 0]));

        const prePass = encoder.beginComputePass({ label: 'probePreprocess' });
        prePass.setPipeline(this.preprocessPipeline);
        prePass.setBindGroup(0, this.preprocessBg0NoSlice!);
        prePass.setBindGroup(1, this.preprocessBg1!);
        prePass.dispatchWorkgroups(Math.ceil(this.splatCount / 256));
        prePass.end();

        this.sorter.encode(
          encoder,
          this.drawArgsBuf,
          this.sortKeysBuf!,
          this.sortValsBuf!,
          this.splatCount,
        );

        // Studio ambient sky clear so upper cubemap faces reflect realistic skylight on metallic PBR
        const rPass = encoder.beginRenderPass({
          label: 'probeRaster',
          colorAttachments: [
            {
              view: faceView,
              clearValue: { r: 0.24, g: 0.27, b: 0.34, a: 1.0 },
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        });
        rPass.setPipeline(this.splatProbePipeline);
        rPass.setBindGroup(0, this.splatRasterBg!);
        rPass.drawIndirect(this.drawArgsBuf, 0);
        rPass.end();
      },
    );
    this.uploadLightingUniform();
    return est;
  }

  private computeLightViewProj(lighting: EstimatedLighting): Mat4 {
    const center: Vec3 = this.scene ? [...this.scene.bounds.center] : [0, 0.2, 0];
    const r = this.scene ? Math.max(1.2, this.scene.bounds.radius * 1.15) : 1.6;
    const eye = vec3Add(center, vec3Scale(lighting.keyLightDir, r * 2.2));
    const up: Vec3 = Math.abs(lighting.keyLightDir[1]) > 0.95 ? [0, 0, 1] : [0, 1, 0];
    const view = mat4LookAt(eye, center, up);
    const ortho = mat4OrthoZeroToOne(-r, r, -r, r, 0.1, r * 5.0);
    return mat4Multiply(ortho, view);
  }

  private uploadLightingUniform(): void {
    const active = this.getEstimatedLighting();
    const lightVp = this.computeLightViewProj(active);
    const bytes = packLightingUniform(
      active,
      lightVp,
      this.lightingEstimateEnabled,
      this.probePos,
      true,
      VIRTUAL_SHADOW_SIZE,
    );
    this.device.queue.writeBuffer(this.lightUniformBuf, 0, bytes);
  }

  private encodeCoreIdPass(encoder: GPUCommandEncoder): void {
    if (!this.semanticIdTex || !this.splatCoreDepthTex || !this.splatRasterBg) return;
    const p4b = encoder.beginRenderPass({
      label: 'pass4bSplatCoreId',
      colorAttachments: [
        {
          view: this.semanticIdTex.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.splatCoreDepthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    p4b.setPipeline(this.splatCoreIdPipeline);
    p4b.setBindGroup(0, this.splatRasterBg);
    p4b.drawIndirect(this.drawArgsBuf, 0);
    p4b.end();
  }

  /**
   * GPU O(1) pixel picking reading Pass 4B `semanticIdTex` (rendered on-demand if skipped in frame)
   * and Pass 4A `splatDepthAccumTex`.
   */
  async pickAtPixel(
    normX: number,
    normY: number,
    camera: OrbitCamera,
  ): Promise<PickResult> {
    if (
      this.pickInFlight ||
      !this.semanticIdTex ||
      !this.splatDepthAccumTex ||
      this.width === 0 ||
      this.height === 0
    ) {
      return { semanticId: null, worldPos: null, viewZ: null };
    }
    this.pickInFlight = true;
    try {
      const px = Math.max(0, Math.min(this.width - 1, Math.floor(normX * this.width)));
      const py = Math.max(0, Math.min(this.height - 1, Math.floor(normY * this.height)));

      const enc = this.device.createCommandEncoder({ label: 'pixelPick' });
      if (!this.coreIdValidThisFrame && this.splatRasterBg) {
        this.encodeCoreIdPass(enc);
        this.coreIdValidThisFrame = true;
      }
      enc.copyTextureToBuffer(
        { texture: this.semanticIdTex, origin: { x: px, y: py } },
        { buffer: this.pickSemStagingBuf, bytesPerRow: 256 },
        { width: 1, height: 1 },
      );
      enc.copyTextureToBuffer(
        { texture: this.splatDepthAccumTex, origin: { x: px, y: py } },
        { buffer: this.pickDepthStagingBuf, bytesPerRow: 256 },
        { width: 1, height: 1 },
      );
      this.device.queue.submit([enc.finish()]);

      await Promise.all([
        this.pickSemStagingBuf.mapAsync(GPUMapMode.READ),
        this.pickDepthStagingBuf.mapAsync(GPUMapMode.READ),
      ]);

      const rawSem = new Uint32Array(this.pickSemStagingBuf.getMappedRange())[0];
      const depthU16 = new Uint16Array(this.pickDepthStagingBuf.getMappedRange());
      const weightedZ = decodeFloat16(depthU16[0]);
      const accAlpha = decodeFloat16(depthU16[3]);

      this.pickSemStagingBuf.unmap();
      this.pickDepthStagingBuf.unmap();

      const semanticId = rawSem > 0 ? rawSem - 1 : null;
      if (accAlpha < 0.05 || !Number.isFinite(weightedZ)) {
        return { semanticId, worldPos: null, viewZ: null };
      }
      const viewZ = weightedZ / accAlpha;
      const aspect = this.width / this.height;
      const invVp = camera.getInvViewProj(aspect);
      const ndcX = normX * 2 - 1;
      const ndcY = 1 - normY * 2;
      const pNear = unprojectNdcToWorld(invVp, ndcX, ndcY, 0);
      const pFar = unprojectNdcToWorld(invVp, ndcX, ndcY, 1);
      const rayDir = vec3Normalize([pFar[0] - pNear[0], pFar[1] - pNear[1], pFar[2] - pNear[2]]);
      const camFwd = camera.getForward();
      const cosT = Math.max(1e-4, vec3Dot(rayDir, camFwd));
      const worldPos = vec3Add(camera.getPosition(), vec3Scale(rayDir, viewZ / cosT));

      return { semanticId, worldPos, viewZ };
    } finally {
      this.pickInFlight = false;
    }
  }

  private buildGizmoLineVertices(contacts: readonly ContactEvent[]): number {
    const out: number[] = [];
    const pushLine = (a: Vec3, b: Vec3, r: number, g: number, bl: number, al: number) => {
      out.push(a[0], a[1], a[2], r, g, bl, al, b[0], b[1], b[2], r, g, bl, al);
    };

    const anyIsolated = this.semanticStates.some((s) => s.isolated);

    // 1. Environment Proxy Collision Mesh Wireframe + Active Contact Normals
    if (this.debugView === 'env-mesh' || this.occlusionMode === 'proxy-mesh') {
      const alpha = this.debugView === 'env-mesh' ? 0.85 : 0.32;
      for (const pm of this.proxyMeshes) {
        const st = this.semanticStates[pm.semanticId];
        const active = st ? st.visible && (!anyIsolated || st.isolated) : true;
        if (!active) continue;
        const off = st ? st.offset : ([0, 0, 0] as Vec3);
        const col: Vec3 =
          pm.semanticId === 0 ? [0.22, 0.86, 0.72] : [0.35, 0.96, 0.62];
        const wp = pm.wirePositions;
        for (let i = 0; i < wp.length; i += 6) {
          pushLine(
            [wp[i + 0] + off[0], wp[i + 1] + off[1], wp[i + 2] + off[2]],
            [wp[i + 3] + off[0], wp[i + 4] + off[1], wp[i + 5] + off[2]],
            col[0],
            col[1],
            col[2],
            alpha,
          );
        }
      }

      // Draw physics contact points & upward normal arrows
      for (const c of contacts) {
        const fade = Math.max(0.25, 1.0 - c.age / 1.2);
        const tip = vec3Add(c.point, vec3Scale(c.normal, 0.14));
        pushLine(c.point, tip, 1.0, 0.42, 0.18, fade);
        // Crosshair at contact point
        const s = 0.022;
        pushLine([c.point[0] - s, c.point[1], c.point[2]], [c.point[0] + s, c.point[1], c.point[2]], 1.0, 0.85, 0.2, fade);
        pushLine([c.point[0], c.point[1], c.point[2] - s], [c.point[0], c.point[1], c.point[2] + s], 1.0, 0.85, 0.2, fade);
      }
    }

    // 2. Lighting Probe Key Light Directional Ray Arrow (bold multi-strand gold beam)
    if (this.debugView === 'lighting-probe') {
      const est = this.getEstimatedLighting();
      const start = this.probePos;
      const tip = vec3Add(start, vec3Scale(est.keyLightDir, 0.56));
      const ref: Vec3 = Math.abs(est.keyLightDir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const u = vec3Normalize(vec3Cross(est.keyLightDir, ref));
      const v = vec3Cross(est.keyLightDir, u);

      pushLine(start, tip, 1.0, 0.90, 0.40, 1.0);
      for (const side of [u, vec3Scale(u, -1), v, vec3Scale(v, -1)]) {
        const off = vec3Scale(side, 0.0045);
        pushLine(vec3Add(start, off), vec3Add(tip, off), 1.0, 0.80, 0.28, 0.92);
      }
      // Arrowhead fins
      const back = vec3Add(start, vec3Scale(est.keyLightDir, 0.45));
      for (const side of [u, vec3Scale(u, -1), v, vec3Scale(v, -1)]) {
        pushLine(tip, vec3Add(back, vec3Scale(side, 0.048)), 1.0, 0.90, 0.38, 1.0);
      }
      // Vertical drop stem down to desk so probe 3D height is crystal clear
      pushLine(start, [start[0], 0.0, start[2]], 0.32, 0.88, 1.0, 0.72);
    }

    // 3. Spatial Slicing Plane / Box Wireframe Gizmo
    if (this.sliceParams.mode === 'plane') {
      const n = vec3Normalize(this.sliceParams.planeNormal);
      const ref: Vec3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const u = vec3Normalize(vec3Cross(ref, n));
      const v = vec3Cross(n, u);
      const o = this.sliceParams.planeOrigin;
      const half = 0.72;
      const pt = (a: number, b: number): Vec3 => [
        o[0] + u[0] * a + v[0] * b,
        o[1] + u[1] * a + v[1] * b,
        o[2] + u[2] * a + v[2] * b,
      ];
      const c0 = pt(-half, -half);
      const c1 = pt(half, -half);
      const c2 = pt(half, half);
      const c3 = pt(-half, half);
      const ec = this.sliceParams.edgeColor;
      pushLine(c0, c1, ec[0], ec[1], ec[2], 0.9);
      pushLine(c1, c2, ec[0], ec[1], ec[2], 0.9);
      pushLine(c2, c3, ec[0], ec[1], ec[2], 0.9);
      pushLine(c3, c0, ec[0], ec[1], ec[2], 0.9);
      pushLine(o, vec3Add(o, vec3Scale(n, 0.22)), 1.0, 0.4, 0.7, 0.95);
    } else if (this.sliceParams.mode === 'box') {
      const [x0, y0, z0] = this.sliceParams.boxMin;
      const [x1, y1, z1] = this.sliceParams.boxMax;
      const c: Vec3[] = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
      ];
      const edges = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
      const ec = this.sliceParams.edgeColor;
      for (let i = 0; i < edges.length; i += 2) {
        pushLine(c[edges[i]], c[edges[i + 1]], ec[0], ec[1], ec[2], 0.92);
      }
    }

    const vertCount = Math.min(Math.floor(out.length / 7), Math.floor(this.gizmoLineCapacity / 7));
    if (vertCount > 0) {
      const arr = new Float32Array(out.slice(0, vertCount * 7));
      this.device.queue.writeBuffer(this.gizmoLineBuf, 0, arr);
    }
    return vertCount;
  }

  renderFrame(
    camera: OrbitCamera,
    bodies: readonly RigidBody[],
    contacts: readonly ContactEvent[],
  ): void {
    if (
      !this.scene ||
      this.width === 0 ||
      this.height === 0 ||
      !this.virtualColorTex ||
      !this.virtualDepthTex ||
      !this.splatColorTex ||
      !this.splatDepthAccumTex ||
      !this.overdrawTex ||
      !this.splatCoreDepthTex ||
      !this.semanticIdTex ||
      !this.preprocessBg0 ||
      !this.preprocessBg1 ||
      !this.splatRasterBg ||
      !this.compositeBg1
    ) {
      return;
    }

    const now = performance.now();
    const dtMs = Math.max(0.5, now - this.lastFrameMs);
    this.lastFrameMs = now;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtMs * 0.1;
    this.smoothFps = 1000 / Math.max(1, this.smoothFrameMs);

    const aspect = this.width / this.height;
    const view = camera.getViewMatrix();
    const proj = camera.getProjMatrix(aspect);
    const vp = mat4Multiply(proj, view);
    const invVp = camera.getInvViewProj(aspect);
    const fy = (this.height * 0.5) / Math.tan(camera.fovY * 0.5);
    const fx = fy;
    const anyIsolated = this.semanticStates.some((s) => s.isolated);

    const camBytes = packCameraUniform({
      view,
      proj,
      viewProj: vp,
      invViewProj: invVp,
      cameraPos: camera.getPosition(),
      viewport: [this.width, this.height],
      near: camera.near,
      far: camera.far,
      focal: [fx, fy],
      splatCount: this.splatCount,
      shDegree: this.shDegree,
      anyIsolated,
      isSrgbScene: this.isSrgbScene,
      timeSec: (now - this.startTimeMs) * 0.001,
      debugMode: this.debugView,
      occlusionMode: this.occlusionMode,
      depthVisMax: this.depthVisMax,
    });
    this.device.queue.writeBuffer(this.camUniformBuf, 0, camBytes);
    this.uploadLightingUniform();

    // Upload virtual rigid-body transforms & materials
    const activeBodies = bodies.slice(0, MAX_VIRTUAL_OBJECTS);
    for (let i = 0; i < activeBodies.length; i++) {
      const b = activeBodies[i];
      const mesh = this.virtualMeshes.get(b.kind)!;
      const model = mat4FromTRS(b.position, b.rotation, [1, 1, 1]);
      const uBuf = new Float32Array(28);
      uBuf.set(model, 0);
      uBuf[16] = mesh.material.baseColor[0];
      uBuf[17] = mesh.material.baseColor[1];
      uBuf[18] = mesh.material.baseColor[2];
      uBuf[19] = mesh.material.metallic;
      uBuf[20] = mesh.material.emissive[0];
      uBuf[21] = mesh.material.emissive[1];
      uBuf[22] = mesh.material.emissive[2];
      uBuf[23] = mesh.material.roughness;
      this.device.queue.writeBuffer(this.objectUniformBuf, i * OBJECT_UNIFORM_STRIDE, uBuf);
    }

    // Upload per-semantic proxy transforms (bounded to 64 slots matching proxyUniformBuf)
    const proxyDrawCount = Math.min(this.proxyMeshes.length, 64);
    for (let i = 0; i < proxyDrawCount; i++) {
      const pm = this.proxyMeshes[i];
      const st = this.semanticStates[pm.semanticId];
      const off = st ? st.offset : ([0, 0, 0] as Vec3);
      const model = mat4FromTRS(off, [0, 0, 0, 1], [1, 1, 1]);
      const uBuf = new Float32Array(28);
      uBuf.set(model, 0);
      this.device.queue.writeBuffer(this.proxyUniformBuf, i * OBJECT_UNIFORM_STRIDE, uBuf);
    }

    // Reset indirect draw instanceCount to 0
    this.device.queue.writeBuffer(this.drawArgsBuf, 0, new Uint32Array([6, 0, 0, 0]));

    const encoder = this.device.createCommandEncoder({ label: 'splatPrismFrame' });

    // =========================================================================
    // Pass 1A: Virtual Shadow Map (1024x1024)
    // =========================================================================
    {
      const p1a = encoder.beginRenderPass({
        label: 'pass1aVirtualShadow',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.virtualShadowView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      p1a.setPipeline(this.virtualShadowPipeline);
      p1a.setBindGroup(0, this.depthOnlyBg0);
      for (let i = 0; i < activeBodies.length; i++) {
        const mesh = this.virtualMeshes.get(activeBodies[i].kind)!;
        p1a.setBindGroup(1, this.pbrObjBg, [i * OBJECT_UNIFORM_STRIDE]);
        p1a.setVertexBuffer(0, mesh.vertexBuf);
        p1a.setIndexBuffer(mesh.indexBuf, 'uint32');
        p1a.drawIndexed(mesh.indexCount);
      }
      p1a.end();
    }

    // =========================================================================
    // Pass 1B: Real Proxy Occluder Shadow Map (512x512, feeds ONLY Pass 2 Virtual PBR)
    // =========================================================================
    {
      const p1b = encoder.beginRenderPass({
        label: 'pass1bRealProxyShadow',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.realShadowView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      p1b.setPipeline(this.realProxyShadowPipeline);
      p1b.setBindGroup(0, this.depthOnlyBg0);
      for (let i = 0; i < proxyDrawCount; i++) {
        const pm = this.proxyMeshes[i];
        // Skip ID 0 floor plane from self-occluding objects sitting on top; cast from elevated props!
        if (pm.semanticId === 0 || !pm.solidPosBuf || !pm.solidIdxBuf) continue;
        const st = this.semanticStates[pm.semanticId];
        const active = st ? st.visible && (!anyIsolated || st.isolated) : true;
        if (!active) continue;
        p1b.setBindGroup(1, this.proxyObjBg, [i * OBJECT_UNIFORM_STRIDE]);
        p1b.setVertexBuffer(0, pm.solidPosBuf);
        p1b.setIndexBuffer(pm.solidIdxBuf, 'uint32');
        p1b.drawIndexed(pm.solidIdxCount);
      }
      p1b.end();
    }

    // =========================================================================
    // Pass 2A (Optional): Environment Proxy Mesh Depth Pre-Pass for JD #1 comparison
    // Dedicated depth-only RenderPass so attachment state matches proxyDepthPrePassPipeline!
    // =========================================================================
    if (this.occlusionMode === 'proxy-mesh') {
      const p2a = encoder.beginRenderPass({
        label: 'pass2aProxyDepthPrePass',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.virtualDepthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      p2a.setPipeline(this.proxyDepthPrePassPipeline);
      p2a.setBindGroup(0, this.depthOnlyBg0);
      for (let i = 0; i < proxyDrawCount; i++) {
        const pm = this.proxyMeshes[i];
        if (!pm.solidPosBuf || !pm.solidIdxBuf) continue;
        const st = this.semanticStates[pm.semanticId];
        const active = st ? st.visible && (!anyIsolated || st.isolated) : true;
        if (!active) continue;
        p2a.setBindGroup(1, this.proxyObjBg, [i * OBJECT_UNIFORM_STRIDE]);
        p2a.setVertexBuffer(0, pm.solidPosBuf);
        p2a.setIndexBuffer(pm.solidIdxBuf, 'uint32');
        p2a.drawIndexed(pm.solidIdxCount);
      }
      p2a.end();
    }

    // =========================================================================
    // Pass 2B: Virtual PBR Geometry (loads proxy depth when in 'proxy-mesh' mode)
    // =========================================================================
    {
      const p2 = encoder.beginRenderPass({
        label: 'pass2VirtualPbr',
        timestampWrites: this.timer.timestampWritesFor(2),
        colorAttachments: [
          {
            view: this.virtualColorTex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.virtualDepthTex.createView(),
          depthClearValue: 1.0,
          depthLoadOp: this.occlusionMode === 'proxy-mesh' ? 'load' : 'clear',
          depthStoreOp: 'store',
        },
      });

      p2.setPipeline(this.virtualPbrPipeline);
      p2.setBindGroup(0, this.pbrBg0);
      for (let i = 0; i < activeBodies.length; i++) {
        const mesh = this.virtualMeshes.get(activeBodies[i].kind)!;
        p2.setBindGroup(1, this.pbrObjBg, [i * OBJECT_UNIFORM_STRIDE]);
        p2.setVertexBuffer(0, mesh.vertexBuf);
        p2.setIndexBuffer(mesh.indexBuf, 'uint32');
        p2.drawIndexed(mesh.indexCount);
      }
      p2.end();
    }

    // =========================================================================
    // Pass 3A: 3DGS Compute Preprocess
    // =========================================================================
    {
      const p3a = encoder.beginComputePass({
        label: 'pass3aPreprocess',
        timestampWrites: this.timer.timestampWritesFor(0),
      });
      p3a.setPipeline(this.preprocessPipeline);
      p3a.setBindGroup(0, this.preprocessBg0);
      p3a.setBindGroup(1, this.preprocessBg1);
      p3a.dispatchWorkgroups(Math.ceil(this.splatCount / 256));
      p3a.end();
    }

    // =========================================================================
    // Pass 3B: Pure WGSL 2-Pass 8-bit GPU Radix Sort
    // =========================================================================
    this.sorter.encode(
      encoder,
      this.drawArgsBuf,
      this.sortKeysBuf!,
      this.sortValsBuf!,
      this.splatCount,
      this.timer.timestampWritesFor(1),
    );

    // Periodically read back visible splat count (every 15 frames, zero stall)
    this.frameCounter++;
    if (this.frameCounter % 15 === 0 && !this.visibleReadbackInFlight) {
      encoder.copyBufferToBuffer(this.drawArgsBuf, 0, this.visibleReadbackBuf, 0, 16);
    }

    // =========================================================================
    // Pass 4A: 3DGS Hybrid MRT Splat Rasterization
    // =========================================================================
    {
      const p4a = encoder.beginRenderPass({
        label: 'pass4aSplatHybrid',
        timestampWrites: this.timer.timestampWritesFor(3),
        colorAttachments: [
          {
            view: this.splatColorTex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
          {
            view: this.splatDepthAccumTex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
          {
            view: this.overdrawTex.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.virtualDepthTex.createView(),
          depthReadOnly: true,
        },
      });
      p4a.setPipeline(
        this.occlusionMode === 'splat-depth' && this.debugView !== 'depth'
          ? this.splatHybridDepthLessPipeline
          : this.splatHybridDepthAlwaysPipeline,
      );
      p4a.setBindGroup(0, this.splatRasterBg);
      p4a.drawIndirect(this.drawArgsBuf, 0);
      p4a.end();
    }

    // =========================================================================
    // Pass 4B (On-Demand): 3DGS Core Hard Depth + Crisp Semantic ID (r32uint)
    // Only executed per-frame for X-Ray / Semantic Mask views; otherwise rendered
    // on-demand inside pickAtPixel() (~1.7x faster rasterization on 1M-2M+ splats!)
    // =========================================================================
    const needCoreIdPass =
      this.debugView === 'occlusion-xray' || this.debugView === 'semantic-mask';
    if (needCoreIdPass) {
      this.encodeCoreIdPass(encoder);
    }
    this.coreIdValidThisFrame = needCoreIdPass;

    // =========================================================================
    // Pass 5 + Pass 6: Shadow Catcher Composite + 3D R&D Gizmos to Swapchain
    // =========================================================================
    const swapView = this.gpu.context.getCurrentTexture().createView();
    const gizmoVertCount = this.buildGizmoLineVertices(contacts);
    {
      const p5 = encoder.beginRenderPass({
        label: 'pass5CompositeAndGizmos',
        timestampWrites: this.timer.timestampWritesFor(4),
        colorAttachments: [
          {
            view: swapView,
            clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      });
      p5.setPipeline(this.compositePipeline);
      p5.setBindGroup(0, this.compositeBg0);
      p5.setBindGroup(1, this.compositeBg1);
      p5.draw(3);

      // Pass 6A: 3D Lines (Proxy Wireframes, Contact Normals, Key Light Ray, Slice Gizmo)
      if (gizmoVertCount > 0) {
        p5.setPipeline(this.gizmoLinePipeline);
        p5.setBindGroup(0, this.gizmoBg);
        p5.setVertexBuffer(0, this.gizmoLineBuf);
        p5.draw(gizmoVertCount);
      }

      // Pass 6B: 3D L2 SH Irradiance Probe Sphere (in Lighting Probe mode)
      if (this.debugView === 'lighting-probe') {
        p5.setPipeline(this.gizmoProbeSpherePipeline);
        p5.setBindGroup(0, this.gizmoBg);
        p5.setVertexBuffer(0, this.probeSphereVertBuf);
        p5.setIndexBuffer(this.probeSphereIdxBuf, 'uint32');
        p5.drawIndexed(this.probeSphereIdxCount);
      }
      p5.end();
    }

    this.timer.resolve(encoder);
    this.device.queue.submit([encoder.finish()]);
    this.timer.triggerReadback();

    if (this.frameCounter % 15 === 0 && !this.visibleReadbackInFlight) {
      this.visibleReadbackInFlight = true;
      this.visibleReadbackBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          const raw = new Uint32Array(this.visibleReadbackBuf.getMappedRange());
          this.lastVisibleCount = raw[1];
          this.hasVisibleReadback = true;
          this.visibleReadbackBuf.unmap();
          this.visibleReadbackInFlight = false;
        })
        .catch(() => {
          this.visibleReadbackInFlight = false;
        });
    }
  }

  getTelemetry(): GpuTelemetry {
    return {
      fps: this.smoothFps,
      frameMs: this.smoothFrameMs,
      totalSplats: this.splatCount,
      visibleSplats: this.hasVisibleReadback ? this.lastVisibleCount : this.splatCount,
      gpuTimingsSupported: this.timer.supported,
      preprocessMs: this.timer.getSlotMs(0),
      sortMs: this.timer.getSlotMs(1),
      virtualShadowMs: this.timer.getSlotMs(2),
      splatRasterMs: this.timer.getSlotMs(3),
      compositeMs: this.timer.getSlotMs(4),
    };
  }

  destroy(): void {
    this.timer.destroy();
    this.sorter.destroy();
    this.lightProbe.destroy();
    this.camUniformBuf.destroy();
    this.semStateBuf.destroy();
    this.sliceUniformBuf.destroy();
    this.zeroSliceUniformBuf.destroy();
    this.lightUniformBuf.destroy();
    this.objectUniformBuf.destroy();
    this.proxyUniformBuf.destroy();
    this.drawArgsBuf.destroy();
    this.visibleReadbackBuf.destroy();
    this.pickSemStagingBuf.destroy();
    this.pickDepthStagingBuf.destroy();
    this.gizmoLineBuf.destroy();
    this.probeSphereVertBuf.destroy();
    this.probeSphereIdxBuf.destroy();
    this.splatRawBuf?.destroy();
    this.splatShRestBuf?.destroy();
    this.projectedBuf?.destroy();
    this.sortKeysBuf?.destroy();
    this.sortValsBuf?.destroy();
    for (const mesh of this.virtualMeshes.values()) {
      mesh.vertexBuf.destroy();
      mesh.indexBuf.destroy();
    }
    this.virtualMeshes.clear();
    for (const pm of this.proxyMeshes) {
      pm.solidPosBuf?.destroy();
      pm.solidIdxBuf?.destroy();
    }
    this.proxyMeshes = [];
    this.virtualShadowTex.destroy();
    this.realShadowTex.destroy();
    this.virtualColorTex?.destroy();
    this.virtualDepthTex?.destroy();
    this.splatColorTex?.destroy();
    this.splatDepthAccumTex?.destroy();
    this.overdrawTex?.destroy();
    this.splatCoreDepthTex?.destroy();
    this.semanticIdTex?.destroy();
    try {
      this.gpu.context.unconfigure();
    } catch {
      // Ignore if context already lost
    }
    try {
      this.device.destroy();
    } catch {
      // Ignore if device already destroyed
    }
  }
}
