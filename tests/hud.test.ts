import { describe, expect, it } from 'vitest';
import { getAxisSnapAngles, projectGizmoAxes } from '../src/app/gizmo';
import { escapeHtml } from '../src/app/hud';
import { getStrings, localizeSemanticName } from '../src/app/i18n';
import { ICONS } from '../src/app/icons';
import { DEMO_PRESETS } from '../src/app/presets';
import { VIRTUAL_OBJECT_LABELS } from '../src/physics/shapes';
import { generateStudioDeskScene } from '../src/scene/studioDeskGenerator';

describe('HUD HTML escaping safety and copy hygiene', () => {
  it('escapes HTML special characters from untrusted .meta.json and runtime strings', () => {
    const payload = `<img src=x onerror="alert('xss')">&"test"`;
    const escaped = escapeHtml(payload);
    expect(escaped).not.toContain('<img');
    expect(escaped).not.toContain('"alert');
    expect(escaped).toBe('&lt;img src=x onerror=&quot;alert(&#39;xss&#39;)&quot;&gt;&amp;&quot;test&quot;');
  });

  it('keeps preset, virtual object, and semantic labels concise and free of internal spec jargon', () => {
    const forbidden = /JD\s*#|弹跳|借光|点消|小机甲|护眼|剧本/;
    for (const p of DEMO_PRESETS) {
      expect(p.label).not.toMatch(forbidden);
      expect(p.description).not.toMatch(forbidden);
    }
    for (const label of Object.values(VIRTUAL_OBJECT_LABELS)) {
      expect(label).not.toMatch(forbidden);
      expect(label.length).toBeLessThanOrEqual(4);
    }
    const desk = generateStudioDeskScene();
    for (const s of desk.semantics) {
      expect(s.name).not.toMatch(forbidden);
      expect(s.name.length).toBeLessThanOrEqual(6);
    }
  });

  it('provides accessible inline SVG icons for all HUD actions', () => {
    for (const fn of Object.values(ICONS)) {
      const markup = fn();
      expect(markup).toContain('<svg');
      expect(markup).toContain('viewBox="0 0 24 24"');
      expect(markup).toContain('aria-hidden="true"');
    }
  });

  it('provides complete ZH/EN localization strings and localizes semantic class names', () => {
    const zh = getStrings('zh');
    const en = getStrings('en');
    expect(zh.langSwitchLabel).toBe('EN');
    expect(en.langSwitchLabel).toBe('中');
    expect(Object.keys(zh.views)).toEqual(Object.keys(en.views));
    expect(Object.keys(zh.presets)).toEqual(Object.keys(en.presets));
    expect(localizeSemanticName('Studio Desk', 1, '马克杯', 'en')).toBe('Ceramic Mug');
    expect(localizeSemanticName('Studio Desk', 1, '马克杯', 'zh')).toBe('马克杯');
    expect(localizeSemanticName('external.ply', 0, '背景与地面', 'en')).toBe('Floor & Backdrop');
    expect(localizeSemanticName('external.ply', 2, '前景对象 #2', 'en')).toBe('Object #2');
  });

  it('projects 3D XYZ orientation gizmo axes back-to-front matching OrbitCamera basis', () => {
    const nodes = projectGizmoAxes(0, 0, 36, 22);
    expect(nodes.length).toBe(6);
    // Back-to-front depth sort: -z farthest (-1), +z closest (+1)
    expect(nodes[0].id).toBe('-z');
    expect(nodes[5].id).toBe('z');
    const posX = nodes.find((n) => n.id === 'x')!;
    const posY = nodes.find((n) => n.id === 'y')!;
    expect(posX.x).toBeCloseTo(58, 3);
    expect(posX.y).toBeCloseTo(36, 3);
    expect(posY.x).toBeCloseTo(36, 3);
    expect(posY.y).toBeCloseTo(14, 3);
    expect(getAxisSnapAngles('x').yaw).toBeCloseTo(Math.PI * 0.5, 4);
    expect(getAxisSnapAngles('y').pitch).toBeGreaterThan(1.3);
  });
});
