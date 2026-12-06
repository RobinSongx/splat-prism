import './styles/app.css';
import { AppController } from './app/controller';
import { SplatPrismHud, escapeHtml } from './app/hud';
import { initWebGPU } from './gpu/context';

function showFallback(reason: string): void {
  const root = document.getElementById('fallback-root');
  if (!root) return;
  root.classList.remove('hidden');
  root.innerHTML = `
    <div class="fallback-card">
      <h1>◆ 析光 · SplatPrism（需要 WebGPU）</h1>
      <p>${escapeHtml(reason)}</p>
      <p><strong>SplatPrism</strong> 是纯手写 Native WebGPU + WGSL 的混合现实（MR）3D Gaussian Splatting 融合沙盒，依赖 GPU Compute Shader 执行 3DGS 投影、2-Pass 8-bit Radix Sort、在线 Cubemap → L2 球谐光照估计与混合深度光栅化。</p>
      <ul>
        <li>推荐使用桌面端 <strong>Chrome / Edge 113+</strong> 或 <strong>Safari 26+</strong>（开启 WebGPU）</li>
        <li>确认浏览器设置中已开启硬件加速</li>
      </ul>
    </div>
  `;
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement | null;
  const hudRoot = document.getElementById('hud-root');
  if (!canvas || !hudRoot) return;

  try {
    const gpu = await initWebGPU(canvas);
    let hud!: SplatPrismHud;

    const controller = new AppController(canvas, gpu, {
      onStateChange: (snap) => hud.render(snap),
      onTelemetry: (t) => hud.updateTelemetry(t),
      onToast: (msg, level) => hud.showToast(msg, level),
    });
    hud = new SplatPrismHud(hudRoot, controller);

    await controller.start();

    // Expose controller on window for automated verification & developer console inspection
    (window as unknown as { __SPLAT_PRISM__?: AppController }).__SPLAT_PRISM__ = controller;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    showFallback(msg);
  }
}

void bootstrap();
