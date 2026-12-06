import radixSortWgsl from './shaders/radixSort.wgsl?raw';

export class GpuRadixSorter {
  private device: GPUDevice;
  private bindGroupLayout: GPUBindGroupLayout;
  private histogramPipeline: GPUComputePipeline;
  private prefixTilesPipeline: GPUComputePipeline;
  private prefixTotalsPipeline: GPUComputePipeline;
  private scatterPipeline: GPUComputePipeline;

  private pass0Uniform: GPUBuffer;
  private pass1Uniform: GPUBuffer;
  private tileOffsetsBuf: GPUBuffer | null = null;
  private bucketTotalsBuf: GPUBuffer;
  private keysTmpBuf: GPUBuffer | null = null;
  private valsTmpBuf: GPUBuffer | null = null;

  private capacity = 0;
  private numTiles = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    const module = device.createShaderModule({ label: 'radixSort', code: radixSortWgsl });

    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'radixSortBGL',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });
    this.histogramPipeline = device.createComputePipeline({
      label: 'radixHistogram',
      layout,
      compute: { module, entryPoint: 'histogramPass' },
    });
    this.prefixTilesPipeline = device.createComputePipeline({
      label: 'radixPrefixTiles',
      layout,
      compute: { module, entryPoint: 'prefixBucketTiles' },
    });
    this.prefixTotalsPipeline = device.createComputePipeline({
      label: 'radixPrefixTotals',
      layout,
      compute: { module, entryPoint: 'prefixBucketTotals' },
    });
    this.scatterPipeline = device.createComputePipeline({
      label: 'radixScatter',
      layout,
      compute: { module, entryPoint: 'scatterPass' },
    });

    this.pass0Uniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.pass1Uniform = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.bucketTotalsBuf = device.createBuffer({
      size: 256 * 4,
      usage: GPUBufferUsage.STORAGE,
    });
  }

  ensureCapacity(maxSplats: number): void {
    const safeMax = Math.max(256, maxSplats);
    const tiles = Math.max(1, Math.ceil(safeMax / 256));
    if (safeMax <= this.capacity && tiles === this.numTiles) {
      return;
    }

    this.tileOffsetsBuf?.destroy();
    this.keysTmpBuf?.destroy();
    this.valsTmpBuf?.destroy();

    this.capacity = safeMax;
    this.numTiles = tiles;

    this.tileOffsetsBuf = this.device.createBuffer({
      label: 'radixTileOffsets',
      size: 256 * tiles * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.keysTmpBuf = this.device.createBuffer({
      label: 'radixKeysTmp',
      size: safeMax * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.valsTmpBuf = this.device.createBuffer({
      label: 'radixValsTmp',
      size: safeMax * 4,
      usage: GPUBufferUsage.STORAGE,
    });

    this.device.queue.writeBuffer(this.pass0Uniform, 0, new Uint32Array([0, tiles, 0, 0]));
    this.device.queue.writeBuffer(this.pass1Uniform, 0, new Uint32Array([8, tiles, 0, 0]));
  }

  /**
   * Executes 2-pass 8-bit GPU Radix Sort in place:
   * Pass 0 (bits 0..7): keysBuf/valsBuf -> tmp
   * Pass 1 (bits 8..15): tmp -> keysBuf/valsBuf
   */
  encode(
    encoder: GPUCommandEncoder,
    drawArgsBuf: GPUBuffer,
    keysBuf: GPUBuffer,
    valsBuf: GPUBuffer,
    maxSplats: number,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): void {
    this.ensureCapacity(maxSplats);
    if (!this.tileOffsetsBuf || !this.keysTmpBuf || !this.valsTmpBuf) return;

    const bg0 = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.pass0Uniform } },
        { binding: 1, resource: { buffer: drawArgsBuf } },
        { binding: 2, resource: { buffer: keysBuf } },
        { binding: 3, resource: { buffer: valsBuf } },
        { binding: 4, resource: { buffer: this.keysTmpBuf } },
        { binding: 5, resource: { buffer: this.valsTmpBuf } },
        { binding: 6, resource: { buffer: this.tileOffsetsBuf } },
        { binding: 7, resource: { buffer: this.bucketTotalsBuf } },
      ],
    });

    const bg1 = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.pass1Uniform } },
        { binding: 1, resource: { buffer: drawArgsBuf } },
        { binding: 2, resource: { buffer: this.keysTmpBuf } },
        { binding: 3, resource: { buffer: this.valsTmpBuf } },
        { binding: 4, resource: { buffer: keysBuf } },
        { binding: 5, resource: { buffer: valsBuf } },
        { binding: 6, resource: { buffer: this.tileOffsetsBuf } },
        { binding: 7, resource: { buffer: this.bucketTotalsBuf } },
      ],
    });

    const pass = encoder.beginComputePass({
      label: 'gpuRadixSort2Pass',
      timestampWrites,
    });

    // Pass 0: low 8 bits
    pass.setBindGroup(0, bg0);
    pass.setPipeline(this.histogramPipeline);
    pass.dispatchWorkgroups(this.numTiles);
    pass.setPipeline(this.prefixTilesPipeline);
    pass.dispatchWorkgroups(256);
    pass.setPipeline(this.prefixTotalsPipeline);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.scatterPipeline);
    pass.dispatchWorkgroups(this.numTiles);

    // Pass 1: high 8 bits
    pass.setBindGroup(0, bg1);
    pass.setPipeline(this.histogramPipeline);
    pass.dispatchWorkgroups(this.numTiles);
    pass.setPipeline(this.prefixTilesPipeline);
    pass.dispatchWorkgroups(256);
    pass.setPipeline(this.prefixTotalsPipeline);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.scatterPipeline);
    pass.dispatchWorkgroups(this.numTiles);

    pass.end();
  }

  destroy(): void {
    this.pass0Uniform.destroy();
    this.pass1Uniform.destroy();
    this.tileOffsetsBuf?.destroy();
    this.bucketTotalsBuf.destroy();
    this.keysTmpBuf?.destroy();
    this.valsTmpBuf?.destroy();
  }
}
