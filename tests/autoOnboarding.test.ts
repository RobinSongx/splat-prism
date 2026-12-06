import { describe, expect, it } from 'vitest';
import { onboardRawSplats } from '../src/scene/autoOnboarding';
import type { SplatArrays } from '../src/scene/types';

function makeSyntheticRoomSplats(withPredefinedSemantics: boolean): SplatArrays {
  const floorN = 300;
  const clusterAN = 120;
  const clusterBN = 120;
  const count = floorN + clusterAN + clusterBN;
  const positions = new Float32Array(count * 3);
  const scales = new Float32Array(count * 3);
  const rotations = new Float32Array(count * 4);
  const opacities = new Float32Array(count);
  const sh0 = new Float32Array(count * 3);
  const semanticIds = new Uint32Array(count);

  let idx = 0;
  // Floor at y = -0.2
  for (let i = 0; i < floorN; i++, idx++) {
    const gx = ((i % 20) / 19 - 0.5) * 2.0;
    const gz = (Math.floor(i / 20) / 14 - 0.5) * 2.0;
    positions[idx * 3 + 0] = gx;
    positions[idx * 3 + 1] = -0.2 + ((i % 3) - 1) * 0.002;
    positions[idx * 3 + 2] = gz;
    scales[idx * 3 + 0] = 0.05;
    scales[idx * 3 + 1] = 0.01;
    scales[idx * 3 + 2] = 0.05;
    rotations[idx * 4 + 3] = 1;
    opacities[idx] = 0.9;
    semanticIds[idx] = 0;
  }
  // Cluster A centered at (-0.5, 0.15, 0.1)
  for (let i = 0; i < clusterAN; i++, idx++) {
    positions[idx * 3 + 0] = -0.5 + ((i % 5) - 2) * 0.03;
    positions[idx * 3 + 1] = 0.05 + (Math.floor(i / 25) % 5) * 0.05;
    positions[idx * 3 + 2] = 0.1 + ((Math.floor(i / 5) % 5) - 2) * 0.03;
    scales[idx * 3 + 0] = 0.03;
    scales[idx * 3 + 1] = 0.03;
    scales[idx * 3 + 2] = 0.03;
    rotations[idx * 4 + 3] = 1;
    opacities[idx] = 0.95;
    semanticIds[idx] = withPredefinedSemantics ? 3 : 0;
  }
  // Cluster B centered at (0.55, 0.15, -0.2)
  for (let i = 0; i < clusterBN; i++, idx++) {
    positions[idx * 3 + 0] = 0.55 + ((i % 5) - 2) * 0.03;
    positions[idx * 3 + 1] = 0.05 + (Math.floor(i / 25) % 5) * 0.05;
    positions[idx * 3 + 2] = -0.2 + ((Math.floor(i / 5) % 5) - 2) * 0.03;
    scales[idx * 3 + 0] = 0.03;
    scales[idx * 3 + 1] = 0.03;
    scales[idx * 3 + 2] = 0.03;
    rotations[idx * 4 + 3] = 1;
    opacities[idx] = 0.95;
    semanticIds[idx] = withPredefinedSemantics ? 5 : 0;
  }

  return {
    count,
    shDegree: 0,
    positions,
    scales,
    rotations,
    opacities,
    sh0,
    semanticIds,
    hasAuthoredSemantics: withPredefinedSemantics,
  };
}

describe('Zero-metadata external scan auto-onboarding (1:1 semantic & proxy)', () => {
  it('detects floor plane via RANSAC and generates unified 1:1 foreground semantic clusters and proxy boxes', () => {
    const raw = makeSyntheticRoomSplats(false);
    const scene = onboardRawSplats(raw, 'raw_room.ply');

    // Ground plane semantic 0 exists with an upward normal
    const groundGroup = scene.proxyGroups.find((g) => g.semanticId === 0);
    expect(groundGroup).toBeDefined();
    expect(groundGroup!.planes.length).toBeGreaterThanOrEqual(1);
    expect(groundGroup!.planes[0].normal[1]).toBeGreaterThan(0.95);

    // At least 2 distinct foreground clusters above floor, each having a 1:1 ProxyGroup box
    const fgGroups = scene.proxyGroups.filter((g) => g.semanticId > 0);
    expect(fgGroups.length).toBeGreaterThanOrEqual(2);
    for (const fg of fgGroups) {
      expect(fg.boxes.length).toBeGreaterThanOrEqual(1);
      expect(scene.semantics.some((s) => s.id === fg.semanticId)).toBe(true);
    }
  });

  it('preserves authored semantic_id from PLY and fits 1:1 proxy boxes per authored class', () => {
    const raw = makeSyntheticRoomSplats(true);
    const scene = onboardRawSplats(raw, 'labeled_room.ply');
    const ids = new Set(scene.semantics.map((s) => s.id));
    expect(ids.has(0)).toBe(true);
    expect(ids.has(3)).toBe(true);
    expect(ids.has(5)).toBe(true);
    expect(scene.proxyGroups.find((g) => g.semanticId === 3)!.boxes.length).toBeGreaterThanOrEqual(1);
    expect(scene.proxyGroups.find((g) => g.semanticId === 5)!.boxes.length).toBeGreaterThanOrEqual(1);
  });
});
