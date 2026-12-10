import './styles/app.css';
import { AppController } from './app/controller';
import { SplatPrismHud, escapeHtml } from './app/hud';
import { detectInitialLocale, getStrings } from './app/i18n';
import { initWebGPU } from './gpu/context';

function showFallback(reason: string): void {
  const root = document.getElementById('fallback-root');
  if (!root) return;
  const s = getStrings(detectInitialLocale());
  root.classList.remove('hidden');
  root.innerHTML = `
    <div class="fallback-card">
      <h1>${s.fallbackHeading}</h1>
      <p>${escapeHtml(reason)}</p>
      <p>${s.fallbackDesc}</p>
      <ul>
        <li>${s.fallbackTip1}</li>
        <li>${s.fallbackTip2}</li>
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
      onCameraChange: (yaw, pitch) => hud.updateAxisGizmo(yaw, pitch),
    });
    hud = new SplatPrismHud(hudRoot, controller);
    hud.render(controller.getSnapshot());
    const initAngles = controller.getCameraAngles();
    hud.updateAxisGizmo(initAngles.yaw, initAngles.pitch);
    let cleanedUp = false;
    const cleanup = () => {
      if (cleanedUp) return;
      cleanedUp = true;
      controller.destroy();
    };
    window.addEventListener('pagehide', cleanup, { once: true });
    window.addEventListener('beforeunload', cleanup, { once: true });
    if (import.meta.hot) {
      import.meta.hot.dispose(cleanup);
    }

    await controller.start();

    // Expose controller on window for automated verification & developer console inspection
    (window as unknown as { __SPLAT_PRISM__?: AppController }).__SPLAT_PRISM__ = controller;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    showFallback(msg);
  }
}

void bootstrap();
