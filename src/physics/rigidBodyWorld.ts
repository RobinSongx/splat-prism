import {
  type Quat,
  type Vec3,
  quatFromAxisAngle,
  quatMultiply,
  quatNormalize,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Length,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
} from '../math/vec';
import type { ProxyBox, ProxyGroup, ProxyPlane, SemanticClassState } from '../scene/types';
import { createVirtualMesh, type VirtualObjectKind } from './shapes';

export interface RigidBody {
  id: number;
  kind: VirtualObjectKind;
  position: Vec3;
  velocity: Vec3;
  rotation: Quat;
  angularVelocity: Vec3;
  radius: number;
  restitution: number;
  friction: number;
  sleeping: boolean;
  sleepTimer: number;
  restingContact?: { point: Vec3; normal: Vec3; semanticId: number };
}

export interface ContactEvent {
  point: Vec3;
  normal: Vec3;
  semanticId: number;
  age: number;
}

interface ActiveProxyState {
  active: boolean;
  offset: Vec3;
}

const FIXED_DT = 1 / 120;
const GRAVITY: Vec3 = [0, -9.81, 0];
const MAX_BODIES = 32;

export class RigidBodyWorld {
  private bodies: RigidBody[] = [];
  private proxyGroups: ProxyGroup[] = [];
  private proxyStates = new Map<number, ActiveProxyState>();
  private recentContacts: ContactEvent[] = [];
  private accumulator = 0;
  private nextId = 1;

  setProxyGroups(groups: ProxyGroup[]): void {
    this.proxyGroups = groups;
    this.proxyStates.clear();
    for (const g of groups) {
      this.proxyStates.set(g.semanticId, { active: true, offset: [0, 0, 0] });
    }
    this.wakeAll();
  }

  /**
   * Synchronizes per-semantic active flags and translation offsets with the semantic editor.
   * Any change immediately wakes resting rigid bodies so hiding/moving support props takes effect at once.
   */
  syncSemanticStates(states: SemanticClassState[]): void {
    const anyIsolated = states.some((s) => s.isolated);
    let changed = false;

    for (const group of this.proxyGroups) {
      const s = states[group.semanticId];
      const nextActive = s ? s.visible && (!anyIsolated || s.isolated) : true;
      const nextOffset: Vec3 = s ? [...s.offset] : [0, 0, 0];

      const prev = this.proxyStates.get(group.semanticId);
      if (
        !prev ||
        prev.active !== nextActive ||
        Math.abs(prev.offset[0] - nextOffset[0]) > 1e-5 ||
        Math.abs(prev.offset[1] - nextOffset[1]) > 1e-5 ||
        Math.abs(prev.offset[2] - nextOffset[2]) > 1e-5
      ) {
        this.proxyStates.set(group.semanticId, { active: nextActive, offset: nextOffset });
        changed = true;
      }
    }

    if (changed) {
      this.wakeAll();
    }
  }

  wakeAll(): void {
    for (const b of this.bodies) {
      b.sleeping = false;
      b.sleepTimer = 0;
      b.restingContact = undefined;
    }
  }

  spawnObject(
    kind: VirtualObjectKind,
    position: Vec3,
    initialVelocity: Vec3 = [0, 0, 0],
  ): RigidBody {
    if (this.bodies.length >= MAX_BODIES) {
      this.bodies.shift();
    }
    const mesh = createVirtualMesh(kind);
    const body: RigidBody = {
      id: this.nextId++,
      kind,
      position: [...position],
      velocity: [...initialVelocity],
      rotation: [0, 0, 0, 1],
      angularVelocity: [0, 0, 0],
      radius: mesh.radius,
      restitution: kind === 'chrome-sphere' ? 0.58 : kind === 'copper-cube' ? 0.32 : 0.42,
      friction: kind === 'chrome-sphere' ? 0.22 : 0.45,
      sleeping: false,
      sleepTimer: 0,
    };
    this.bodies.push(body);
    return body;
  }

  clearObjects(): void {
    this.bodies = [];
    this.recentContacts = [];
  }

  getBodies(): readonly RigidBody[] {
    return this.bodies;
  }

  getRecentContacts(): readonly ContactEvent[] {
    const out: ContactEvent[] = [...this.recentContacts];
    for (const b of this.bodies) {
      if (b.sleeping && b.restingContact) {
        out.push({
          point: b.restingContact.point,
          normal: b.restingContact.normal,
          semanticId: b.restingContact.semanticId,
          age: 0,
        });
      }
    }
    return out;
  }

  getActiveProxyState(semanticId: number): ActiveProxyState {
    return this.proxyStates.get(semanticId) ?? { active: true, offset: [0, 0, 0] };
  }

  step(dt: number): void {
    const clampedDt = Math.min(Math.max(dt, 0), 0.05);
    this.accumulator += clampedDt;

    // Age and expire contact markers (~1.2s visibility in debug view)
    for (let i = this.recentContacts.length - 1; i >= 0; i--) {
      this.recentContacts[i].age += clampedDt;
      if (this.recentContacts[i].age > 1.2) {
        this.recentContacts.splice(i, 1);
      }
    }

    let substeps = 0;
    while (this.accumulator >= FIXED_DT && substeps < 8) {
      this.substep(FIXED_DT);
      this.accumulator -= FIXED_DT;
      substeps++;
    }
  }

  private recordContact(point: Vec3, normal: Vec3, semanticId: number): void {
    // Coalesce near-identical contact markers so debug buffer stays crisp
    for (let i = 0; i < this.recentContacts.length; i++) {
      const c = this.recentContacts[i];
      if (
        c.semanticId === semanticId &&
        Math.hypot(
          c.point[0] - point[0],
          c.point[1] - point[1],
          c.point[2] - point[2],
        ) < 0.03
      ) {
        c.point = [...point];
        c.normal = [...normal];
        c.age = 0;
        return;
      }
    }
    this.recentContacts.push({ point: [...point], normal: [...normal], semanticId, age: 0 });
    if (this.recentContacts.length > 48) {
      this.recentContacts.shift();
    }
  }

  private substep(dt: number): void {
    for (const body of this.bodies) {
      if (body.sleeping) continue;

      // Integrate gravity and linear drag
      body.velocity[0] += GRAVITY[0] * dt;
      body.velocity[1] += GRAVITY[1] * dt;
      body.velocity[2] += GRAVITY[2] * dt;

      const linDrag = Math.exp(-0.25 * dt);
      body.velocity[0] *= linDrag;
      body.velocity[1] *= linDrag;
      body.velocity[2] *= linDrag;

      body.position[0] += body.velocity[0] * dt;
      body.position[1] += body.velocity[1] * dt;
      body.position[2] += body.velocity[2] * dt;

      // Integrate rotation from angularVelocity
      const omegaMag = vec3Length(body.angularVelocity);
      if (omegaMag > 1e-4) {
        const dq = quatFromAxisAngle(vec3Scale(body.angularVelocity, 1 / omegaMag), omegaMag * dt);
        body.rotation = quatNormalize(quatMultiply(dq, body.rotation));
        const angDrag = Math.exp(-1.4 * dt);
        body.angularVelocity[0] *= angDrag;
        body.angularVelocity[1] *= angDrag;
        body.angularVelocity[2] *= angDrag;
      }

      let supported = false;
      for (const group of this.proxyGroups) {
        const state = this.proxyStates.get(group.semanticId);
        if (state && !state.active) continue;
        const off = state ? state.offset : ([0, 0, 0] as Vec3);

        for (const pl of group.planes) {
          if (this.collideSpherePlane(body, pl, off, group.semanticId)) {
            supported = true;
          }
        }
        for (const bx of group.boxes) {
          if (this.collideSphereBox(body, bx, off, group.semanticId)) {
            supported = true;
          }
        }
      }

      const speed = vec3Length(body.velocity);
      if (supported && speed < 0.025 && vec3Length(body.angularVelocity) < 0.08) {
        body.sleepTimer += dt;
        if (body.sleepTimer > 0.35) {
          body.sleeping = true;
          body.velocity = [0, 0, 0];
          body.angularVelocity = [0, 0, 0];
        }
      } else {
        body.sleepTimer = 0;
      }
    }

    // Inter-body sphere-sphere collisions
    for (let i = 0; i < this.bodies.length; i++) {
      for (let j = i + 1; j < this.bodies.length; j++) {
        this.collideBodies(this.bodies[i], this.bodies[j]);
      }
    }

    // Clean up bodies that fell well below desk bounds
    for (let i = this.bodies.length - 1; i >= 0; i--) {
      if (this.bodies[i].position[1] < -2.0) {
        this.bodies.splice(i, 1);
      }
    }
  }

  private resolveImpulse(
    body: RigidBody,
    normal: Vec3,
    penetration: number,
    contactPoint: Vec3,
    semanticId: number,
  ): void {
    body.position[0] += normal[0] * penetration;
    body.position[1] += normal[1] * penetration;
    body.position[2] += normal[2] * penetration;

    const vn = vec3Dot(body.velocity, normal);
    if (vn < 0) {
      const bounce = -vn > 0.25 ? body.restitution : 0;
      const jn = -(1 + bounce) * vn;
      body.velocity[0] += normal[0] * jn;
      body.velocity[1] += normal[1] * jn;
      body.velocity[2] += normal[2] * jn;

      // Tangential friction + rolling spin
      const vNormal = vec3Scale(normal, vec3Dot(body.velocity, normal));
      const vTan = vec3Sub(body.velocity, vNormal);
      const tanSpeed = vec3Length(vTan);
      if (tanSpeed > 1e-4) {
        const frictionScale = Math.max(0, 1 - body.friction * 0.08);
        body.velocity[0] = vNormal[0] + vTan[0] * frictionScale;
        body.velocity[1] = vNormal[1] + vTan[1] * frictionScale;
        body.velocity[2] = vNormal[2] + vTan[2] * frictionScale;

        // Rolling angular velocity: omega = (n x vTan) / r
        const targetOmega = vec3Scale(vec3Cross(normal, vTan), 1 / Math.max(0.02, body.radius));
        body.angularVelocity[0] += (targetOmega[0] - body.angularVelocity[0]) * 0.35;
        body.angularVelocity[1] += (targetOmega[1] - body.angularVelocity[1]) * 0.35;
        body.angularVelocity[2] += (targetOmega[2] - body.angularVelocity[2]) * 0.35;
      }
    }

    this.recordContact(contactPoint, normal, semanticId);
    if (normal[1] > 0.5) {
      body.restingContact = { point: [...contactPoint], normal: [...normal], semanticId };
    }
  }

  private collideSpherePlane(
    body: RigidBody,
    plane: ProxyPlane,
    offset: Vec3,
    semanticId: number,
  ): boolean {
    const n = vec3Normalize(plane.normal);
    const p0 = vec3Add(plane.point, offset);
    const rel = vec3Sub(body.position, p0);
    const dist = vec3Dot(rel, n);

    // Only collide from top side down to modest slab thickness so objects can fall off table edge
    if (dist > body.radius || dist < -0.15) return false;

    // Check lateral plane bounds: uAxis = +X (halfExtents[0]), vAxis = -Z (halfExtents[1]) when n = +Y
    const ref: Vec3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
    const uAxis = vec3Normalize(vec3Cross(n, ref));
    const vAxis = vec3Cross(uAxis, n);
    const u = Math.abs(vec3Dot(rel, uAxis));
    const v = Math.abs(vec3Dot(rel, vAxis));
    if (u > plane.halfExtents[0] + body.radius * 0.5 || v > plane.halfExtents[1] + body.radius * 0.5) {
      return false;
    }

    const penetration = body.radius - dist;
    const contactPt = vec3Sub(body.position, vec3Scale(n, dist));
    this.resolveImpulse(body, n, penetration, contactPt, semanticId);
    return n[1] > 0.5;
  }

  private collideSphereBox(
    body: RigidBody,
    box: ProxyBox,
    offset: Vec3,
    semanticId: number,
  ): boolean {
    const cx = box.center[0] + offset[0];
    const cy = box.center[1] + offset[1];
    const cz = box.center[2] + offset[2];
    const [hx, hy, hz] = box.halfExtents;

    const qx = Math.max(cx - hx, Math.min(body.position[0], cx + hx));
    const qy = Math.max(cy - hy, Math.min(body.position[1], cy + hy));
    const qz = Math.max(cz - hz, Math.min(body.position[2], cz + hz));

    const dx = body.position[0] - qx;
    const dy = body.position[1] - qy;
    const dz = body.position[2] - qz;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (distSq >= body.radius * body.radius) return false;

    let normal: Vec3;
    let penetration: number;
    let contactPt: Vec3 = [qx, qy, qz];

    if (distSq > 1e-10) {
      const dist = Math.sqrt(distSq);
      normal = [dx / dist, dy / dist, dz / dist];
      penetration = body.radius - dist;
    } else {
      // Center is inside box: push out along shallowest axis
      const ox = hx - Math.abs(body.position[0] - cx);
      const oy = hy - Math.abs(body.position[1] - cy);
      const oz = hz - Math.abs(body.position[2] - cz);
      if (oy <= ox && oy <= oz) {
        const s = body.position[1] >= cy ? 1 : -1;
        normal = [0, s, 0];
        penetration = oy + body.radius;
        contactPt = [body.position[0], cy + s * hy, body.position[2]];
      } else if (ox <= oz) {
        const s = body.position[0] >= cx ? 1 : -1;
        normal = [s, 0, 0];
        penetration = ox + body.radius;
        contactPt = [cx + s * hx, body.position[1], body.position[2]];
      } else {
        const s = body.position[2] >= cz ? 1 : -1;
        normal = [0, 0, s];
        penetration = oz + body.radius;
        contactPt = [body.position[0], body.position[1], cz + s * hz];
      }
    }

    this.resolveImpulse(body, normal, penetration, contactPt, semanticId);
    return normal[1] > 0.5;
  }

  private collideBodies(a: RigidBody, b: RigidBody): void {
    if (a.sleeping && b.sleeping) return;
    const diff = vec3Sub(b.position, a.position);
    const distSq = vec3Dot(diff, diff);
    const minDist = a.radius + b.radius;
    if (distSq >= minDist * minDist) return;

    const dist = Math.sqrt(Math.max(distSq, 1e-10));
    const n: Vec3 = dist > 1e-5 ? [diff[0] / dist, diff[1] / dist, diff[2] / dist] : [1, 0, 0];
    const pen = (minDist - dist) * 0.5;

    a.sleeping = false;
    b.sleeping = false;
    a.sleepTimer = 0;
    b.sleepTimer = 0;

    a.position[0] -= n[0] * pen;
    a.position[1] -= n[1] * pen;
    a.position[2] -= n[2] * pen;
    b.position[0] += n[0] * pen;
    b.position[1] += n[1] * pen;
    b.position[2] += n[2] * pen;

    const rv = vec3Sub(b.velocity, a.velocity);
    const vn = vec3Dot(rv, n);
    if (vn < 0) {
      const e = Math.min(a.restitution, b.restitution);
      const j = -(1 + e) * vn * 0.5;
      a.velocity[0] -= n[0] * j;
      a.velocity[1] -= n[1] * j;
      a.velocity[2] -= n[2] * j;
      b.velocity[0] += n[0] * j;
      b.velocity[1] += n[1] * j;
      b.velocity[2] += n[2] * j;
    }
  }
}
