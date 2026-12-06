import { describe, expect, it } from 'vitest';
import { generateStudioDeskScene } from '../src/scene/studioDeskGenerator';

describe('Studio Desk 3DGS generator', () => {
  it('generates a deterministic ~110K splat scene with valid parameters and 6 semantic classes', () => {
    const scene = generateStudioDeskScene();
    expect(scene.name).toBe('Studio Desk');
    expect(scene.splats.count).toBeGreaterThanOrEqual(95_000);
    expect(scene.splats.count).toBeLessThanOrEqual(130_000);
    expect(scene.semantics.length).toBe(6);

    const seenSemantics = new Set<number>();
    for (let i = 0; i < scene.splats.count; i += 97) {
      const sem = scene.splats.semanticIds[i];
      seenSemantics.add(sem);
      expect(sem).toBeGreaterThanOrEqual(0);
      expect(sem).toBeLessThan(6);

      const op = scene.splats.opacities[i];
      expect(op).toBeGreaterThan(0);
      expect(op).toBeLessThanOrEqual(1);

      const qx = scene.splats.rotations[i * 4 + 0];
      const qy = scene.splats.rotations[i * 4 + 1];
      const qz = scene.splats.rotations[i * 4 + 2];
      const qw = scene.splats.rotations[i * 4 + 3];
      expect(Math.hypot(qx, qy, qz, qw)).toBeCloseTo(1, 3);

      expect(scene.splats.scales[i * 3 + 0]).toBeGreaterThan(0);
      expect(scene.splats.scales[i * 3 + 1]).toBeGreaterThan(0);
      expect(scene.splats.scales[i * 3 + 2]).toBeGreaterThan(0);
    }
    expect(seenSemantics.size).toBe(6);
  });

  it('produces per-semantic proxy groups aligned with the desk surface and bridge riser', () => {
    const scene = generateStudioDeskScene();
    expect(scene.proxyGroups.length).toBe(6);

    const deskGroup = scene.proxyGroups.find((g) => g.semanticId === 0);
    expect(deskGroup).toBeDefined();
    expect(deskGroup!.planes.length).toBeGreaterThanOrEqual(1);
    expect(deskGroup!.planes[0].normal[1]).toBeCloseTo(1, 4);

    // Bridge riser (ID 5) has legs + raised top deck leaving a pass-through gap
    const bridgeGroup = scene.proxyGroups.find((g) => g.semanticId === 5);
    expect(bridgeGroup).toBeDefined();
    expect(bridgeGroup!.boxes.length).toBeGreaterThanOrEqual(3);

    // Ceramic mug (ID 1) and Book Stack (ID 3) have non-empty boxes
    expect(scene.proxyGroups.find((g) => g.semanticId === 1)!.boxes.length).toBeGreaterThanOrEqual(1);
    expect(scene.proxyGroups.find((g) => g.semanticId === 3)!.boxes.length).toBeGreaterThanOrEqual(1);
  });
});
