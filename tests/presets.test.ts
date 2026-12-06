import { describe, expect, it } from 'vitest';
import { DEMO_PRESETS, applyDemoPreset } from '../src/app/presets';
import { OrbitCamera } from '../src/camera/orbitCamera';
import { RigidBodyWorld } from '../src/physics/rigidBodyWorld';
import { generateStudioDeskScene } from '../src/scene/studioDeskGenerator';
import { createDefaultSliceParams, createInitialSemanticStates } from '../src/scene/types';

describe('One-click Demo Presets', () => {
  it('defines 3 distinct presets covering occlusion-bounce, lighting-probe, and semantic-slice', () => {
    expect(DEMO_PRESETS.length).toBe(3);
    expect(DEMO_PRESETS.map((p) => p.id)).toEqual([
      'occlusion-bounce',
      'lighting-probe',
      'semantic-slice',
    ]);
  });

  it('Preset 1 (occlusion-bounce) spawns balls with velocity under bridge & behind mug with splat-depth occlusion', () => {
    const scene = generateStudioDeskScene();
    const camera = new OrbitCamera(scene.defaultCamera);
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    const semantics = createInitialSemanticStates(scene.semantics);
    const slice = createDefaultSliceParams();

    const result = applyDemoPreset('occlusion-bounce', scene, camera, world, semantics, slice);
    expect(result.debugView).toBe('mr-final');
    expect(result.occlusionMode).toBe('splat-depth');
    expect(result.lightingEstimateEnabled).toBe(true);
    expect(world.getBodies().length).toBeGreaterThanOrEqual(3);
    expect(semantics.every((s) => s.visible)).toBe(true);
  });

  it('Preset 2 (lighting-probe) enables lighting-probe view with mixed-roughness PBR showcase objects', () => {
    const scene = generateStudioDeskScene();
    const camera = new OrbitCamera(scene.defaultCamera);
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    const semantics = createInitialSemanticStates(scene.semantics);
    const slice = createDefaultSliceParams();

    const result = applyDemoPreset('lighting-probe', scene, camera, world, semantics, slice);
    expect(result.debugView).toBe('lighting-probe');
    expect(result.lightingEstimateEnabled).toBe(true);
    const kinds = new Set(world.getBodies().map((b) => b.kind));
    expect(kinds.has('chrome-sphere')).toBe(true);
    expect(kinds.has('ceramic-torus')).toBe(true);
  });

  it('Preset 3 (semantic-slice) hides mug ID 1, spawns virtual replacement at mug position, and enables sweeping clip plane', () => {
    const scene = generateStudioDeskScene();
    const camera = new OrbitCamera(scene.defaultCamera);
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    const semantics = createInitialSemanticStates(scene.semantics);
    const slice = createDefaultSliceParams();

    const result = applyDemoPreset('semantic-slice', scene, camera, world, semantics, slice);
    expect(semantics[1].visible).toBe(false);
    expect(result.slice.mode).toBe('plane');
    expect(result.autoSweepSlice).toBe(true);
    // Replacement object spawned near mug coordinates [0.34, y, 0.24]
    const mugRepl = world
      .getBodies()
      .find((b) => Math.hypot(b.position[0] - 0.34, b.position[2] - 0.24) < 0.08);
    expect(mugRepl).toBeDefined();
    // Mug proxy collider must be disabled in physics world
    expect(world.getActiveProxyState(1).active).toBe(false);
  });
});
