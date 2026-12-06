import {
  type Mat4,
  type Vec3,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4PerspectiveZeroToOne,
  vec3Add,
  vec3Cross,
  vec3Lerp,
  vec3Normalize,
  vec3Scale,
} from '../math/vec';

export interface CameraPose {
  target: Vec3;
  yaw: number;
  pitch: number;
  distance: number;
}

export class OrbitCamera {
  target: Vec3;
  yaw: number;
  pitch: number;
  distance: number;

  private goalTarget: Vec3;
  private goalYaw: number;
  private goalPitch: number;
  private goalDistance: number;

  fovY = (50 * Math.PI) / 180;
  near = 0.05;
  far = 45.0;

  private defaultPose: CameraPose;
  private keys = new Set<string>();

  constructor(initial: CameraPose) {
    this.target = [...initial.target];
    this.yaw = initial.yaw;
    this.pitch = initial.pitch;
    this.distance = initial.distance;

    this.goalTarget = [...initial.target];
    this.goalYaw = initial.yaw;
    this.goalPitch = initial.pitch;
    this.goalDistance = initial.distance;
    this.defaultPose = {
      target: [...initial.target],
      yaw: initial.yaw,
      pitch: initial.pitch,
      distance: initial.distance,
    };
  }

  setDefaultPose(pose: CameraPose, snap = true): void {
    this.defaultPose = {
      target: [...pose.target],
      yaw: pose.yaw,
      pitch: pose.pitch,
      distance: pose.distance,
    };
    this.setPose(pose.target, pose.yaw, pose.pitch, pose.distance, snap);
  }

  reset(snap = false): void {
    this.setPose(
      this.defaultPose.target,
      this.defaultPose.yaw,
      this.defaultPose.pitch,
      this.defaultPose.distance,
      snap,
    );
  }

  setPose(target: Vec3, yaw: number, pitch: number, distance: number, snap = false): void {
    this.goalTarget = [...target];
    this.goalYaw = yaw;
    this.goalPitch = Math.max(-1.42, Math.min(1.42, pitch));
    this.goalDistance = Math.max(0.3, Math.min(18.0, distance));
    if (snap) {
      this.target = [...this.goalTarget];
      this.yaw = this.goalYaw;
      this.pitch = this.goalPitch;
      this.distance = this.goalDistance;
    }
  }

  orbit(deltaX: number, deltaY: number): void {
    this.goalYaw -= deltaX * 0.0065;
    this.goalPitch = Math.max(-1.42, Math.min(1.42, this.goalPitch + deltaY * 0.0065));
  }

  pan(deltaX: number, deltaY: number): void {
    const forward = this.getForward();
    const right = vec3Normalize(vec3Cross(forward, [0, 1, 0]));
    const up = vec3Normalize(vec3Cross(right, forward));
    const scale = this.goalDistance * 0.0014;
    this.goalTarget = vec3Add(
      this.goalTarget,
      vec3Add(vec3Scale(right, -deltaX * scale), vec3Scale(up, deltaY * scale)),
    );
  }

  zoom(deltaWheel: number): void {
    const factor = Math.exp(deltaWheel * 0.0012);
    this.goalDistance = Math.max(0.35, Math.min(16.0, this.goalDistance * factor));
  }

  setKey(code: string, down: boolean): void {
    if (down) this.keys.add(code);
    else this.keys.delete(code);
  }

  update(dt: number): void {
    const clampedDt = Math.min(dt, 0.05);

    // Optional WASD camera translation
    if (this.keys.size > 0) {
      const speed = 1.6 * clampedDt;
      const forward = this.getForward();
      const flatForward = vec3Normalize([forward[0], 0, forward[2]]);
      const right = vec3Normalize(vec3Cross(flatForward, [0, 1, 0]));
      let move: Vec3 = [0, 0, 0];
      if (this.keys.has('KeyW')) move = vec3Add(move, flatForward);
      if (this.keys.has('KeyS')) move = vec3Add(move, vec3Scale(flatForward, -1));
      if (this.keys.has('KeyD')) move = vec3Add(move, right);
      if (this.keys.has('KeyA')) move = vec3Add(move, vec3Scale(right, -1));
      if (this.keys.has('KeyE')) move = vec3Add(move, [0, 1, 0]);
      if (this.keys.has('KeyQ')) move = vec3Add(move, [0, -1, 0]);
      this.goalTarget = vec3Add(this.goalTarget, vec3Scale(move, speed));
    }

    const alpha = 1 - Math.exp(-12 * clampedDt);
    this.target = vec3Lerp(this.target, this.goalTarget, alpha);
    this.yaw += (this.goalYaw - this.yaw) * alpha;
    this.pitch += (this.goalPitch - this.pitch) * alpha;
    this.distance += (this.goalDistance - this.distance) * alpha;
  }

  getPosition(): Vec3 {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);
    return [
      this.target[0] + this.distance * cp * sy,
      this.target[1] + this.distance * sp,
      this.target[2] + this.distance * cp * cy,
    ];
  }

  getForward(): Vec3 {
    const pos = this.getPosition();
    return vec3Normalize([
      this.target[0] - pos[0],
      this.target[1] - pos[1],
      this.target[2] - pos[2],
    ]);
  }

  getViewMatrix(): Mat4 {
    return mat4LookAt(this.getPosition(), this.target, [0, 1, 0]);
  }

  getProjMatrix(aspect: number): Mat4 {
    return mat4PerspectiveZeroToOne(this.fovY, aspect, this.near, this.far);
  }

  getViewProj(aspect: number): Mat4 {
    return mat4Multiply(this.getProjMatrix(aspect), this.getViewMatrix());
  }

  getInvViewProj(aspect: number): Mat4 {
    const inv = mat4Invert(this.getViewProj(aspect));
    if (!inv) {
      throw new Error('Singular camera view-projection matrix');
    }
    return inv;
  }
}
