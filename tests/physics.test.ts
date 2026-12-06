import { describe, expect, it } from 'vitest';
import { generateStudioDeskScene } from '../src/scene/studioDeskGenerator';
import { createInitialSemanticStates } from '../src/scene/types';
import { RigidBodyWorld } from '../src/physics/rigidBodyWorld';
import { createVirtualMesh } from '../src/physics/shapes';

describe('Procedural PBR virtual meshes', () => {
  it('generates valid indexed vertex buffers with positions, normals, and UVs for all 4 kinds', () => {
    const kinds = ['chrome-sphere', 'ceramic-torus', 'copper-cube', 'prism-bot'] as const;
    for (const kind of kinds) {
      const mesh = createVirtualMesh(kind);
      expect(mesh.vertices.length).toBeGreaterThan(0);
      expect(mesh.vertices.length % 8).toBe(0); // pos(3) + normal(3) + uv(2)
      expect(mesh.indices.length).toBeGreaterThan(0);
      expect(mesh.indices.length % 3).toBe(0);
      expect(mesh.radius).toBeGreaterThan(0.02);
    }
  });
});

describe('120 Hz RigidBodyWorld coupled to per-semantic proxy colliders', () => {
  it('settles a dropped sphere cleanly on the y=0 desk surface and records contact normals', () => {
    const scene = generateStudioDeskScene();
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    world.syncSemanticStates(createInitialSemanticStates(scene.semantics));

    const body = world.spawnObject('chrome-sphere', [0.0, 0.35, 0.25]);
    for (let i = 0; i < 180; i++) {
      world.step(1 / 60);
    }

    expect(body.position[1]).toBeCloseTo(body.radius, 2);
    expect(world.getRecentContacts().length).toBeGreaterThan(0);
    expect(world.getRecentContacts()[0].normal[1]).toBeGreaterThan(0.9);
  });

  it('wakes a resting sphere on the book stack and drops it to desk when book stack (ID 3) is hidden', () => {
    const scene = generateStudioDeskScene();
    const states = createInitialSemanticStates(scene.semantics);
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    world.syncSemanticStates(states);

    // Book stack top is around y = 0.138 at [-0.36, 0.16]
    const body = world.spawnObject('chrome-sphere', [-0.36, 0.28, 0.16]);
    for (let i = 0; i < 180; i++) world.step(1 / 60);
    expect(body.position[1]).toBeGreaterThan(0.13); // resting on top of books

    // Hide semantic ID 3 (Book Stack) -> collider disabled + resting body immediately wakes
    states[3].visible = false;
    world.syncSemanticStates(states);
    for (let i = 0; i < 180; i++) world.step(1 / 60);

    // Sphere should have fallen cleanly onto the desk at y = radius
    expect(body.position[1]).toBeCloseTo(body.radius, 2);
  });

  it('leaves zero ghost collisions when mug (ID 1) is hidden and a replacement drops at mug coordinates', () => {
    const scene = generateStudioDeskScene();
    const states = createInitialSemanticStates(scene.semantics);
    states[1].visible = false; // hide ceramic mug at [0.34, 0, 0.24]

    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    world.syncSemanticStates(states);

    const replacement = world.spawnObject('ceramic-torus', [0.34, 0.28, 0.24]);
    for (let i = 0; i < 180; i++) world.step(1 / 60);

    // Must land directly on the desk surface, not hover on an invisible mug collider
    expect(replacement.position[1]).toBeCloseTo(replacement.radius, 2);
  });

  it('resolves inter-body collision between two overlapping spheres', () => {
    const scene = generateStudioDeskScene();
    const world = new RigidBodyWorld();
    world.setProxyGroups(scene.proxyGroups);
    world.syncSemanticStates(createInitialSemanticStates(scene.semantics));

    const a = world.spawnObject('chrome-sphere', [-0.02, 0.12, 0.2]);
    const b = world.spawnObject('chrome-sphere', [0.02, 0.12, 0.2]);
    for (let i = 0; i < 60; i++) world.step(1 / 60);

    const dist = Math.hypot(
      a.position[0] - b.position[0],
      a.position[1] - b.position[1],
      a.position[2] - b.position[2],
    );
    expect(dist).toBeGreaterThanOrEqual(a.radius + b.radius - 0.005);
  });
});
