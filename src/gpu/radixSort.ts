import radixSortWgsl from './shaders/radixSort.wgsl?raw';

export class GpuRadixSorter {
  private device: GPUDevice;
  private bindGroupLayout: GPUBindGroupLayout;
  private histogramPipeline: GPUComputePipeline;
  private prefixTilesPipeline: GPUComputePipeline;
  private prefixTotalsPipeline: GPUComputePipeline;
  private scatterPipeline: GPUComputePipeline;

  private passUniforms: GPUBuffer[];
  private tileOffsetsBuf: GPUBuffer | null = null;
  private bucketTotalsBuf: GPUBuffer;
  private keysTmpBuf: GPUBuffer | null = null;
  private valsTmpBuf: GPUBuffer | null = null;

  private cachedBgs: GPUBindGroup[] | null = null;
  private cachedDrawArgs: GPUBuffer | null = null;
  private cachedKeys: GPUBuffer | null = null;
  private cachedVals: GPUBuffer | null = null;

  private capacity = 0;
  private numTiles = 1;

  constructor(device: GPUDevice) {
    this.device = device;
    const module = device.createShaderModule({ label: 'radixSort4BitPopcnt', code: radixSortWgsl });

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

    this.passUniforms = [0, 4, 8, 12].map(() =>
      device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
    );
    this.bucketTotalsBuf = device.createBuffer({
      size: 16 * 4,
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
    this.cachedBgs = null;

    this.capacity = safeMax;
    this.numTiles = tiles;

    // Only 16 buckets -> 16 * tiles * 4 bytes (~500 KB at 2M splats, L2-resident)
    this.tileOffsetsBuf = this.device.createBuffer({
      label: 'radixTileOffsets',
      size: 16 * tiles * 4,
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

    const shifts = [0, 4, 8, 12];
    for (let i = 0; i < 4; i++) {
      this.device.queue.writeBuffer(this.passUniforms[i], 0, new Uint32Array([shifts[i], tiles, 0, 0]));
    }
  }

  private getBindGroups(
    drawArgsBuf: GPUBuffer,
    keysBuf: GPUBuffer,
    valsBuf: GPUBuffer,
  ): GPUBindGroup[] {
    if (
      this.cachedBgs &&
      this.cachedDrawArgs === drawArgsBuf &&
      this.cachedKeys === keysBuf &&
      this.cachedVals === valsBuf
    ) {
      return this.cachedBgs;
    }

    const makeBg = (
      passIdx: number,
      kIn: GPUBuffer,
      vIn: GPUBuffer,
      kOut: GPUBuffer,
      vOut: GPUBuffer,
    ) =>
      this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.passUniforms[passIdx] } },
          { binding: 1, resource: { buffer: drawArgsBuf } },
          { binding: 2, resource: { buffer: kIn } },
          { binding: 3, resource: { buffer: vIn } },
          { binding: 4, resource: { buffer: kOut } },
          { binding: 5, resource: { buffer: vOut } },
          { binding: 6, resource: { buffer: this.tileOffsetsBuf! } },
          { binding: 7, resource: { buffer: this.bucketTotalsBuf } },
        ],
      });

    const kt = this.keysTmpBuf!;
    const vt = this.valsTmpBuf!;
    this.cachedBgs = [
      makeBg(0, keysBuf, valsBuf, kt, vt),
      makeBg(1, kt, vt, keysBuf, valsBuf),
      makeBg(2, keysBuf, valsBuf, kt, vt),
      makeBg(3, kt, vt, keysBuf, valsBuf),
    ];
    this.cachedDrawArgs = drawArgsBuf;
    this.cachedKeys = keysBuf;
    this.cachedVals = valsBuf;
    return this.cachedBgs;
  }

  /**
   * Executes 4-pass 4-bit POPCNT GPU Radix Sort in place:
   * Pass 0 (bits 0..3):   in  -> tmp
   * Pass 1 (bits 4..7):   tmp -> in
   * Pass 2 (bits 8..11):  in  -> tmp
   * Pass 3 (bits 12..15): tmp -> in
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

    const bgs = this.getBindGroups(drawArgsBuf, keysBuf, valsBuf);
    const pass = encoder.beginComputePass({
      label: 'gpuRadixSort4PassPopcnt',
      timestampWrites,
    });

    for (let i = 0; i < 4; i++) {
      pass.setBindGroup(0, bgs[i]);
      pass.setPipeline(this.histogramPipeline);
      pass.dispatchWorkgroups(this.numTiles);
      pass.setPipeline(this.prefixTilesPipeline);
      pass.dispatchWorkgroups(16);
      pass.setPipeline(this.prefixTotalsPipeline);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(this.scatterPipeline);
      pass.dispatchWorkgroups(this.numTiles);
    }

    pass.end();
  }

  destroy(): void {
    for (const u of this.passUniforms) u.destroy();
    this.tileOffsetsBuf?.destroy();
    this.bucketTotalsBuf.destroy();
    this.keysTmpBuf?.destroy();
    this.valsTmpBuf?.destroy();
    this.cachedBgs = null;
  }
}
