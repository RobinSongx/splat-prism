import { createNeutralDefaultLighting, type EstimatedLighting } from '../math/sh';
import {
  type Vec3,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4PerspectiveZeroToOne,
  vec3Add,
  vec3Normalize,
} from '../math/vec';
import { packCameraUniform } from './buffers';
import lightReduceWgsl from './shaders/lightReduce.wgsl?raw';

const PROBE_SIZE = 64;

const FACE_BASES: Array<{ dir: Vec3; up: Vec3 }> = [
  { dir: [1, 0, 0], up: [0, 1, 0] },   // 0: +X
  { dir: [-1, 0, 0], up: [0, 1, 0] },  // 1: -X
  { dir: [0, 1, 0], up: [0, 0, -1] },  // 2: +Y
  { dir: [0, -1, 0], up: [0, 0, 1] },  // 3: -Y
  { dir: [0, 0, 1], up: [0, 1, 0] },   // 4: +Z
  { dir: [0, 0, -1], up: [0, 1, 0] },  // 5: -Z
];

export interface ProbeFaceRenderCallback {
  (
    encoder: GPUCommandEncoder,
    faceView: GPUTextureView,
    camUniformBytes: ArrayBuffer,
  ): void;
}

/**
 * Pass 0: On-demand 64x64x6 rgba16float 3DGS Cubemap Capture + WGSL Compute L2 SH & Key Light Reduction.
 */
export class LightProbeEstimator {
  private device: GPUDevice;
  readonly cubeTexture: GPUTexture;
  readonly cubeView: GPUTextureView;
  private cubeArrayView: GPUTextureView;
  private faceViews: GPUTextureView[] = [];

  private facePartialsBuf: GPUBuffer;
  private finalOutBuf: GPUBuffer;
  private readbackBuf: GPUBuffer;
  private reducePipeline: GPUComputePipeline;
  private mergePipeline: GPUComputePipeline;
  private reduceBindGroup: GPUBindGroup;

  private latestLighting: EstimatedLighting = createNeutralDefaultLighting();
  private readingBack = false;
  private pendingRequest: {
    probePos: Vec3;
    splatCount: number;
    shDegree: number;
    anyIsolated: boolean;
    isSrgbScene: boolean;
    renderFace: ProbeFaceRenderCallback;
  } | null = null;

  constructor(device: GPUDevice) {
    this.device = device;
    this.cubeTexture = device.createTexture({
      label: 'lightProbeCubemap',
      size: [PROBE_SIZE, PROBE_SIZE, 6],
      format: 'rgba16float',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    this.cubeView = this.cubeTexture.createView({ dimension: 'cube' });
    this.cubeArrayView = this.cubeTexture.createView({ dimension: '2d-array' });
    for (let f = 0; f < 6; f++) {
      this.faceViews.push(
        this.cubeTexture.createView({
          dimension: '2d',
          baseArrayLayer: f,
          arrayLayerCount: 1,
        }),
      );
    }

    this.facePartialsBuf = device.createBuffer({
      label: 'lightFacePartials',
      size: 6 * 16 * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this.finalOutBuf = device.createBuffer({
      label: 'lightFinalOut',
      size: 16 * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.readbackBuf = device.createBuffer({
      label: 'lightReadback',
      size: 16 * 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const mod = device.createShaderModule({ label: 'lightReduce', code: lightReduceWgsl });
    const bgl = device.createBindGroupLayout({
      label: 'lightReduceBGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' },
        },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    this.reducePipeline = device.createComputePipeline({
      label: 'lightReduceFaces',
      layout,
      compute: { module: mod, entryPoint: 'reduceFaces' },
    });
    this.mergePipeline = device.createComputePipeline({
      label: 'lightMergeFaces',
      layout,
      compute: { module: mod, entryPoint: 'mergeFaces' },
    });
    this.reduceBindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: this.cubeArrayView },
        { binding: 1, resource: { buffer: this.facePartialsBuf } },
        { binding: 2, resource: { buffer: this.finalOutBuf } },
      ],
    });
  }

  getLatestLighting(): EstimatedLighting {
    return this.latestLighting;
  }

  /**
   * Captures all 6 cubemap faces from `probePos`, runs GPU SH + Key Light reduction,
   * and reads back the compact 256-byte result to update CPU shadow matrix & HUD.
   */
  async captureAndEstimate(
    probePos: Vec3,
    splatCount: number,
    shDegree: number,
    anyIsolated: boolean,
    isSrgbScene: boolean,
    renderFace: ProbeFaceRenderCallback,
  ): Promise<EstimatedLighting> {
    if (this.readingBack) {
      this.pendingRequest = {
        probePos: [...probePos],
        splatCount,
        shDegree,
        anyIsolated,
        isSrgbScene,
        renderFace,
      };
      return this.latestLighting;
    }
    this.readingBack = true;

    try {
      let current: {
        probePos: Vec3;
        splatCount: number;
        shDegree: number;
        anyIsolated: boolean;
        isSrgbScene: boolean;
        renderFace: ProbeFaceRenderCallback;
      } | null = {
        probePos: [...probePos],
        splatCount,
        shDegree,
        anyIsolated,
        isSrgbScene,
        renderFace,
      };

      while (current) {
        this.pendingRequest = null;
        await this.runSingleCapture(current);
        current = this.pendingRequest;
      }
      return this.latestLighting;
    } finally {
      this.readingBack = false;
    }
  }

  private async runSingleCapture(req: {
    probePos: Vec3;
    splatCount: number;
    shDegree: number;
    anyIsolated: boolean;
    isSrgbScene: boolean;
    renderFace: ProbeFaceRenderCallback;
  }): Promise<void> {
    const { probePos, splatCount, shDegree, anyIsolated, isSrgbScene, renderFace } = req;
    const near = 0.04;
    const far = 25.0;
    const baseProj = mat4PerspectiveZeroToOne(Math.PI / 2, 1.0, near, far);
    // Negate proj column 0 to align RH camera view with WebGPU/Vulkan cube face UV parity
    const cubeProj = new Float32Array(baseProj);
    cubeProj[0] = -cubeProj[0];
    const focal = PROBE_SIZE * 0.5;

    for (let f = 0; f < 6; f++) {
      const face = FACE_BASES[f];
      const view = mat4LookAt(probePos, vec3Add(probePos, face.dir), face.up);
      const vp = mat4Multiply(cubeProj, view);
      const invVp = mat4Invert(vp) ?? cubeProj;

      const camBytes = packCameraUniform({
        view,
        proj: cubeProj,
        viewProj: vp,
        invViewProj: invVp,
        cameraPos: probePos,
        viewport: [PROBE_SIZE, PROBE_SIZE],
        near,
        far,
        focal: [-focal, focal],
        splatCount,
        shDegree,
        anyIsolated,
        isSrgbScene,
      });

      const encoder = this.device.createCommandEncoder({ label: `probeFace_${f}` });
      renderFace(encoder, this.faceViews[f], camBytes);
      this.device.queue.submit([encoder.finish()]);
    }

    const enc = this.device.createCommandEncoder({ label: 'probeReduce' });
    const pass = enc.beginComputePass({ label: 'lightReducePass' });
    pass.setBindGroup(0, this.reduceBindGroup);
    pass.setPipeline(this.reducePipeline);
    pass.dispatchWorkgroups(6);
    pass.setPipeline(this.mergePipeline);
    pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(this.finalOutBuf, 0, this.readbackBuf, 0, 16 * 16);
    this.device.queue.submit([enc.finish()]);

    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.readbackBuf.getMappedRange().slice(0));
    this.readbackBuf.unmap();

    const shCoefficients = new Float32Array(27);
    for (let k = 0; k < 9; k++) {
      shCoefficients[k * 3 + 0] = out[k * 4 + 0];
      shCoefficients[k * 3 + 1] = out[k * 4 + 1];
      shCoefficients[k * 3 + 2] = out[k * 4 + 2];
    }

    const keyLightDir = vec3Normalize([out[36], out[37], out[38]]);
    const shadowStrength = out[39];
    const keyLightColor: Vec3 = [out[40], out[41], out[42]];
    const ambientColor: Vec3 = [out[44], out[45], out[46]];

    this.latestLighting = {
      shCoefficients,
      keyLightDir,
      keyLightColor,
      ambientColor,
      shadowStrength,
    };
  }

  destroy(): void {
    this.cubeTexture.destroy();
    this.facePartialsBuf.destroy();
    this.finalOutBuf.destroy();
    this.readbackBuf.destroy();
  }
}
