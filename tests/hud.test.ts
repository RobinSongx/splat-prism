import { describe, expect, it } from 'vitest';
import { escapeHtml } from '../src/app/hud';

describe('HUD HTML escaping safety', () => {
  it('escapes HTML special characters from untrusted .meta.json and runtime strings', () => {
    const payload = `<img src=x onerror="alert('xss')">&"test"`;
    const escaped = escapeHtml(payload);
    expect(escaped).not.toContain('<img');
    expect(escaped).not.toContain('"alert');
    expect(escaped).toBe('&lt;img src=x onerror=&quot;alert(&#39;xss&#39;)&quot;&gt;&amp;&quot;test&quot;');
  });
});
