export type AxisSnapId = 'x' | '-x' | 'y' | '-y' | 'z' | '-z';

export interface GizmoNode {
  id: AxisSnapId;
  label: string;
  positive: boolean;
  color: string;
  x: number;
  y: number;
  depth: number;
}

const AXES: Array<{
  id: AxisSnapId;
  label: string;
  positive: boolean;
  color: string;
  dir: [number, number, number];
}> = [
  { id: 'x', label: 'X', positive: true, color: '#ef4444', dir: [1, 0, 0] },
  { id: '-x', label: '-X', positive: false, color: '#ef4444', dir: [-1, 0, 0] },
  { id: 'y', label: 'Y', positive: true, color: '#22c55e', dir: [0, 1, 0] },
  { id: '-y', label: '-Y', positive: false, color: '#22c55e', dir: [0, -1, 0] },
  { id: 'z', label: 'Z', positive: true, color: '#3b82f6', dir: [0, 0, 1] },
  { id: '-z', label: '-Z', positive: false, color: '#3b82f6', dir: [0, 0, -1] },
];

/**
 * Projects world XYZ axes into 2D SVG coordinates matching OrbitCamera's view basis,
 * sorted back-to-front by view depth for clean overlapping circles.
 */
export function projectGizmoAxes(
  yaw: number,
  pitch: number,
  center = 32,
  radius = 21,
): GizmoNode[] {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);

  const nodes: GizmoNode[] = AXES.map((a) => {
    const [ax, ay, az] = a.dir;
    const sx = ax * cy - az * sy;
    const syUp = -ax * sp * sy + ay * cp - az * sp * cy;
    const depth = ax * cp * sy + ay * sp + az * cp * cy;
    return {
      id: a.id,
      label: a.label,
      positive: a.positive,
      color: a.color,
      x: center + sx * radius,
      y: center - syUp * radius,
      depth,
    };
  });

  nodes.sort((a, b) => a.depth - b.depth);
  return nodes;
}

export function getAxisSnapAngles(axis: AxisSnapId): { yaw: number; pitch: number } {
  switch (axis) {
    case 'x':
      return { yaw: Math.PI * 0.5, pitch: 0.08 };
    case '-x':
      return { yaw: -Math.PI * 0.5, pitch: 0.08 };
    case 'y':
      return { yaw: 0, pitch: 1.38 };
    case '-y':
      return { yaw: 0, pitch: -1.38 };
    case 'z':
      return { yaw: 0, pitch: 0.08 };
    case '-z':
      return { yaw: Math.PI, pitch: 0.08 };
  }
}
