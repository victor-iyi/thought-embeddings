// The pure maths of the 3D views: column-major 4x4 matrices, the orbit camera's eye, projecting points to the screen,
// a grid that finds the nearest projected point under the pointer, and the test of a point inside a lasso. Nothing here
// touches the page, so every function is checked by hand in the kit and by the views that call it.

/** The 4x4 identity, column-major as WebGL reads it. */
export function identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

/** `a * b`, both column-major 4x4. */
export function multiply(a, b) {
  const out = new Float32Array(16);

  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;

      for (let k = 0; k < 4; k += 1) {
        sum += a[k * 4 + row] * b[column * 4 + k];
      }

      out[column * 4 + row] = sum;
    }
  }

  return out;
}

/** A perspective projection: vertical field of view `fov` (radians), `aspect` width over height, near and far planes. */
export function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2);
  const depth = 1 / (near - far);

  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * depth, -1, 0, 0, 2 * far * near * depth, 0]);
}

/** The view matrix of an eye at `eye` looking at `target` with `up` up. */
export function lookAt(eye, target, up) {
  let [zx, zy, zz] = [eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]];
  const zl = Math.hypot(zx, zy, zz) || 1;
  [zx, zy, zz] = [zx / zl, zy / zl, zz / zl];

  let [xx, xy, xz] = [up[1] * zz - up[2] * zy, up[2] * zx - up[0] * zz, up[0] * zy - up[1] * zx];
  const xl = Math.hypot(xx, xy, xz) || 1;
  [xx, xy, xz] = [xx / xl, xy / xl, xz / xl];

  const [yx, yy, yz] = [zy * xz - zz * xy, zz * xx - zx * xz, zx * xy - zy * xx];

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

/**
 * The eye of an orbit camera: `yaw` turns about the up axis, `pitch` lifts it (radians), at `distance` from `target`.
 * `up` names the world's up axis: `'y'` (the point cloud) or `'z'` (a head, whose montage stands on z).
 */
export function orbitEye({ target, yaw, pitch, distance }, up = 'y') {
  const c = Math.cos(pitch);
  const [a, b, h] = [Math.sin(yaw) * c * distance, Math.cos(yaw) * c * distance, Math.sin(pitch) * distance];

  return up === 'z' ? [target[0] + a, target[1] - b, target[2] + h] : [target[0] + a, target[1] + h, target[2] + b];
}

/** The camera's right and up directions on screen, in world space: what a pan moves the target along. */
export function screenAxes(view) {
  return { right: [view[0], view[4], view[8]], up: [view[1], view[5], view[9]] };
}

/** The centre and the radius that holds every point of `positions` (flat `x, y, z`), skipping non-finite ones. */
export function bounds(positions) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];

  for (let i = 0; i + 2 < positions.length; i += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[i + axis];

      if (Number.isFinite(value)) {
        low[axis] = Math.min(low[axis], value);
        high[axis] = Math.max(high[axis], value);
      }
    }
  }

  if (!Number.isFinite(low[0])) {
    return { centre: [0, 0, 0], radius: 1 };
  }

  const centre = low.map((value, axis) => (value + high[axis]) / 2);
  let radius = 0;

  for (let i = 0; i + 2 < positions.length; i += 3) {
    const d = Math.hypot(positions[i] - centre[0], positions[i + 1] - centre[1], positions[i + 2] - centre[2]);

    if (Number.isFinite(d)) {
      radius = Math.max(radius, d);
    }
  }

  return { centre, radius: radius || 1 };
}

/**
 * Every point of `positions` on the screen through `matrix` (projection times view), in CSS pixels of a `width` by
 * `height` canvas: `{ x, y, depth }` as typed arrays, `depth` NaN for a point behind the eye or not drawn.
 */
export function project(positions, matrix, width, height) {
  const n = Math.floor(positions.length / 3);
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const depth = new Float32Array(n);
  const m = matrix;

  for (let i = 0; i < n; i += 1) {
    const [px, py, pz] = [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]];
    const w = m[3] * px + m[7] * py + m[11] * pz + m[15];

    if (!(w > 1e-6)) {
      depth[i] = NaN;
      continue;
    }

    x[i] = ((m[0] * px + m[4] * py + m[8] * pz + m[12]) / w * 0.5 + 0.5) * width;
    y[i] = (0.5 - (m[1] * px + m[5] * py + m[9] * pz + m[13]) / w * 0.5) * height;
    depth[i] = (m[2] * px + m[6] * py + m[10] * pz + m[14]) / w;
  }

  return { x, y, depth };
}

/** The side of one cell of a pick grid, in CSS pixels. */
export const PICK_CELL = 24;

/**
 * A grid over projected points (`project`'s answer) for nearest-point queries; `shown(i)` says whether point `i` is
 * drawn, so a hidden category is never picked.
 */
export function pickGrid(projected, width, height, shown = () => true) {
  const columns = Math.max(1, Math.ceil(width / PICK_CELL));
  const rows = Math.max(1, Math.ceil(height / PICK_CELL));
  const counts = new Uint32Array(columns * rows + 1);
  const { x, y, depth } = projected;
  const n = x.length;
  const cell = new Int32Array(n).fill(-1);

  for (let i = 0; i < n; i += 1) {
    if (Number.isNaN(depth[i]) || x[i] < 0 || y[i] < 0 || x[i] >= width || y[i] >= height || !shown(i)) {
      continue;
    }

    cell[i] = Math.floor(y[i] / PICK_CELL) * columns + Math.floor(x[i] / PICK_CELL);
    counts[cell[i] + 1] += 1;
  }

  for (let c = 1; c < counts.length; c += 1) {
    counts[c] += counts[c - 1];
  }

  const items = new Uint32Array(counts[counts.length - 1]);
  const fill = counts.slice(0, -1);

  for (let i = 0; i < n; i += 1) {
    if (cell[i] >= 0) {
      items[fill[cell[i]]] = i;
      fill[cell[i]] += 1;
    }
  }

  return { columns, rows, starts: counts, items, projected };
}

/** The point of `grid` nearest `(px, py)` within `radius` CSS pixels, the nearer to the eye on a tie; -1 when none. */
export function nearest(grid, px, py, radius) {
  const { columns, rows, starts, items, projected } = grid;
  const reach = Math.ceil(radius / PICK_CELL);
  const [cx, cy] = [Math.floor(px / PICK_CELL), Math.floor(py / PICK_CELL)];
  let best = -1;
  let bestDistance = radius * radius;
  let bestDepth = Infinity;

  for (let row = Math.max(0, cy - reach); row <= Math.min(rows - 1, cy + reach); row += 1) {
    for (let column = Math.max(0, cx - reach); column <= Math.min(columns - 1, cx + reach); column += 1) {
      const c = row * columns + column;

      for (let k = starts[c]; k < starts[c + 1]; k += 1) {
        const i = items[k];
        const d = (projected.x[i] - px) ** 2 + (projected.y[i] - py) ** 2;

        if (d < bestDistance - 1e-6 || (Math.abs(d - bestDistance) <= 1e-6 && projected.depth[i] < bestDepth)) {
          best = i;
          bestDistance = d;
          bestDepth = projected.depth[i];
        }
      }
    }
  }

  return best;
}

/** Whether `(px, py)` lies inside the closed polygon `points` (`[[x, y], ...]`), by the even-odd rule. */
export function inside(points, px, py) {
  let odd = false;

  for (let i = 0, j = points.length - 1; i < points.length; j = i, i += 1) {
    const [xi, yi] = points[i];
    const [xj, yj] = points[j];

    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
      odd = !odd;
    }
  }

  return odd;
}

/** The indices of the points of `grid` inside the lasso `points` (screen pixels), in rising order. */
export function lassoed(grid, points) {
  if (points.length < 3) {
    return [];
  }

  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const { columns, rows, starts, items, projected } = grid;
  const found = [];

  for (let row = Math.max(0, Math.floor(y0 / PICK_CELL)); row <= Math.min(rows - 1, Math.floor(y1 / PICK_CELL)); row += 1) {
    for (let column = Math.max(0, Math.floor(x0 / PICK_CELL)); column <= Math.min(columns - 1, Math.floor(x1 / PICK_CELL)); column += 1) {
      const c = row * columns + column;

      for (let k = starts[c]; k < starts[c + 1]; k += 1) {
        const i = items[k];

        if (inside(points, projected.x[i], projected.y[i])) {
          found.push(i);
        }
      }
    }
  }

  return found.sort((a, b) => a - b);
}
