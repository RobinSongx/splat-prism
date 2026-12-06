export interface GpuTelemetry {
  fps: number;
  frameMs: number;
  totalSplats: number;
  visibleSplats: number;
  gpuTimingsSupported: boolean;
  preprocessMs: number;
  sortMs: number;
  virtualShadowMs: number;
  splatRasterMs: number;
  compositeMs: number;
}

export interface GpuContext {
  adapter: GPUAdapter;
  device: GPUDevice;
  context: GPUCanvasContext;
  format: GPUTextureFormat;
  supportsTimestampQuery: boolean;
  supportsShaderF16: boolean;
  adapterName: string;
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
}

function withTimeout<T>(promise: Promise<T>, ms: number, message: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => reject(new Error(message)), ms);
    promise.then(
      (val) => {
        window.clearTimeout(timer);
        resolve(val);
      },
      (err) => {
        window.clearTimeout(timer);
        reject(err);
      },
    );
  });
}

export async function initWebGPU(canvas: HTMLCanvasElement): Promise<GpuContext> {
  if (!navigator.gpu) {
    throw new Error('当前浏览器不支持 WebGPU（navigator.gpu 不可用）。请使用最新版 Chrome / Edge 或开启 WebGPU 的 Safari。');
  }

  const adapter = await withTimeout(
    navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }),
    12000,
    'WebGPU 适配器请求超时（浏览器 GPU 进程无响应，请关闭旧标签页或重启浏览器后重试）。',
  );
  if (!adapter) {
    throw new Error('未找到可用的 WebGPU 图形适配器，请检查浏览器硬件加速设置。');
  }

  const requiredFeatures: GPUFeatureName[] = [];
  const supportsTimestampQuery = adapter.features.has('timestamp-query');
  if (supportsTimestampQuery) {
    requiredFeatures.push('timestamp-query');
  }
  const supportsShaderF16 = adapter.features.has('shader-f16');
  if (supportsShaderF16) {
    requiredFeatures.push('shader-f16');
  }

  const targetStorageLimit = Math.min(
    adapter.limits.maxStorageBufferBindingSize,
    1024 * 1024 * 1024,
  );
  const targetBufferLimit = Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024);

  const device = await withTimeout(
    adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxStorageBufferBindingSize: targetStorageLimit,
        maxBufferSize: targetBufferLimit,
      },
    }),
    12000,
    'WebGPU 设备初始化超时（浏览器 GPU 进程资源未释放，请刷新或重开页面）。',
  );

  const capturedErrors: string[] = [];
  (window as unknown as { __WEBGPU_ERRORS__?: string[] }).__WEBGPU_ERRORS__ = capturedErrors;
  device.addEventListener('uncapturederror', (event) => {
    const err = (event as GPUUncapturedErrorEvent).error;
    const msg = err?.message ?? String(err);
    if (capturedErrors.length < 8) {
      capturedErrors.push(msg);
      console.error(`[WebGPU Error #${capturedErrors.length}]`, msg);
    }
  });

  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('无法初始化 canvas WebGPU 上下文。');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    alphaMode: 'opaque',
  });

  const info = (adapter as unknown as { info?: { device?: string; description?: string; vendor?: string } }).info;
  const adapterName =
    info?.description || info?.device || info?.vendor || 'WebGPU Hardware Adapter';

  return {
    adapter,
    device,
    context,
    format,
    supportsTimestampQuery,
    supportsShaderF16,
    adapterName,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxBufferSize: device.limits.maxBufferSize,
  };
}

/**
 * Lightweight optional WebGPU timestamp-query helper (5 timed pass slots = 10 timestamps).
 * Falls back cleanly to zeros when timestamp-query is unavailable or readback is busy.
 */
export class GpuPassTimer {
  readonly supported: boolean;
  private querySet: GPUQuerySet | null = null;
  private resolveBuf: GPUBuffer | null = null;
  private readBuf: GPUBuffer | null = null;
  private mappingInFlight = false;
  private latestMs = new Float64Array(5);

  constructor(device: GPUDevice, supported: boolean) {
    this.supported = supported;
    if (supported) {
      this.querySet = device.createQuerySet({ type: 'timestamp', count: 10 });
      this.resolveBuf = device.createBuffer({
        size: 10 * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.readBuf = device.createBuffer({
        size: 10 * 8,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }
  }

  timestampWritesFor(slot: 0 | 1 | 2 | 3 | 4): GPUComputePassTimestampWrites | GPURenderPassTimestampWrites | undefined {
    if (!this.supported || !this.querySet || this.mappingInFlight) return undefined;
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: slot * 2,
      endOfPassWriteIndex: slot * 2 + 1,
    };
  }

  resolve(encoder: GPUCommandEncoder): void {
    if (!this.supported || !this.querySet || !this.resolveBuf || !this.readBuf || this.mappingInFlight) {
      return;
    }
    encoder.resolveQuerySet(this.querySet, 0, 10, this.resolveBuf, 0);
    encoder.copyBufferToBuffer(this.resolveBuf, 0, this.readBuf, 0, 10 * 8);
  }

  triggerReadback(): void {
    if (!this.supported || !this.readBuf || this.mappingInFlight) return;
    this.mappingInFlight = true;
    this.readBuf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (!this.readBuf) return;
        const raw = new BigUint64Array(this.readBuf.getMappedRange());
        for (let i = 0; i < 5; i++) {
          const t0 = raw[i * 2];
          const t1 = raw[i * 2 + 1];
          if (t1 >= t0) {
            const ms = Number(t1 - t0) / 1e6;
            if (ms < 500) {
              this.latestMs[i] = this.latestMs[i] * 0.8 + ms * 0.2;
            }
          }
        }
        this.readBuf.unmap();
        this.mappingInFlight = false;
      })
      .catch(() => {
        this.mappingInFlight = false;
      });
  }

  getSlotMs(slot: 0 | 1 | 2 | 3 | 4): number {
    return this.latestMs[slot];
  }

  destroy(): void {
    this.querySet?.destroy();
    this.resolveBuf?.destroy();
    this.readBuf?.destroy();
    this.querySet = null;
    this.resolveBuf = null;
    this.readBuf = null;
  }
}
