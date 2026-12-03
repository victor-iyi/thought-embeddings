// The maths of the head view: a sphere fitted to a montage, an icosphere to draw it, and spherical-spline
// interpolation (Perrin and others, 1989) from the electrodes to every vertex. The interpolation matrix is built once
// per montage and set of usable channels; a change of values is then one matrix-vector product.

/** The spline's order `m`: 4 gives the smooth maps EEG software draws. */
const ORDER = 4;

/** Legendre terms summed in the spline's kernel. */
const TERMS = 24;

/** Solves `a x = b` in place by Gaussian elimination with partial pivoting; `a` is `n` x `n` row-major. */
export function solve(a, b, n) {
  const m = a.slice();
  const x = b.slice();

  for (let col = 0; col < n; col += 1) {
    let pivot = col;

    for (let row = col + 1; row < n; row += 1) {
      if (Math.abs(m[row * n + col]) > Math.abs(m[pivot * n + col])) {
        pivot = row;
      }
    }

    if (pivot !== col) {
      for (let k = 0; k < n; k += 1) {
        [m[col * n + k], m[pivot * n + k]] = [m[pivot * n + k], m[col * n + k]];
      }

      [x[col], x[pivot]] = [x[pivot], x[col]];
    }

    const p = m[col * n + col] || 1e-12;

    for (let row = col + 1; row < n; row += 1) {
      const f = m[row * n + col] / p;

      if (f !== 0) {
        for (let k = col; k < n; k += 1) {
          m[row * n + k] -= f * m[col * n + k];
        }

        x[row] -= f * x[col];
      }
    }
  }

  for (let row = n - 1; row >= 0; row -= 1) {
    let sum = x[row];

    for (let k = row + 1; k < n; k += 1) {
      sum -= m[row * n + k] * x[k];
    }

    x[row] = sum / (m[row * n + row] || 1e-12);
  }

  return x;
}

/** The sphere through `points` (`[[x, y, z], ...]`) in the least-squares sense: `{ centre, radius }`. */
export function fitSphere(points) {
  // x² + y² + z² = 2ax + 2by + 2cz + d is linear in (a, b, c, d): its normal equations are 4 x 4.
  const ata = new Float64Array(16);
  const atb = new Float64Array(4);

  for (const [x, y, z] of points) {
    const row = [2 * x, 2 * y, 2 * z, 1];
    const rhs = x * x + y * y + z * z;

    for (let i = 0; i < 4; i += 1) {
      atb[i] += row[i] * rhs;

      for (let j = 0; j < 4; j += 1) {
        ata[i * 4 + j] += row[i] * row[j];
      }
    }
  }

  const [a, b, c, d] = solve(Array.from(ata), Array.from(atb), 4);
  const radius = Math.sqrt(Math.max(0, d + a * a + b * b + c * c));

  if (points.length < 4 || !Number.isFinite(radius) || radius === 0) {
    const centre = [0, 1, 2].map((axis) => points.reduce((sum, p) => sum + p[axis], 0) / Math.max(1, points.length));
    const spread = points.reduce((sum, p) => sum + Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]), 0) / Math.max(1, points.length);

    return { centre, radius: spread || 1 };
  }

  return { centre: [a, b, c], radius };
}

/** An icosphere of unit radius subdivided `levels` times: `{ positions: Float32Array, indices: Uint32Array }`. */
export function icosphere(levels = 4) {
  const t = (1 + Math.sqrt(5)) / 2;
  const vertices = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map(([x, y, z]) => {
    const l = Math.hypot(x, y, z);
    return [x / l, y / l, z / l];
  });
  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];

  for (let level = 0; level < levels; level += 1) {
    const middles = new Map();
    const middle = (a, b) => {
      const key = a < b ? `${a},${b}` : `${b},${a}`;

      if (!middles.has(key)) {
        const [p, q] = [vertices[a], vertices[b]];
        const m = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
        const l = Math.hypot(...m);
        vertices.push(m.map((v) => v / l));
        middles.set(key, vertices.length - 1);
      }

      return middles.get(key);
    };

    faces = faces.flatMap(([a, b, c]) => {
      const [ab, bc, ca] = [middle(a, b), middle(b, c), middle(c, a)];
      return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
    });
  }

  return { positions: Float32Array.from(vertices.flat()), indices: Uint32Array.from(faces.flat()) };
}

/** The spline kernel `g(x)` at the cosine `x` of the angle between two points of the unit sphere. */
export function kernel(x) {
  // Legendre polynomials by their recurrence: (n + 1) P(n+1) = (2n + 1) x P(n) - n P(n-1).
  let [previous, current] = [1, x];
  let sum = 0;

  for (let n = 1; n <= TERMS; n += 1) {
    sum += ((2 * n + 1) / (n * (n + 1)) ** ORDER) * current;
    [previous, current] = [current, ((2 * n + 1) * x * current - n * previous) / (n + 1)];
  }

  return sum / (4 * Math.PI);
}

/** The dot product of two unit vectors, held to `[-1, 1]`. */
function cosine(a, b) {
  return Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
}

/**
 * The matrix (`targets` x `sources`, row-major) that maps values at `sources` to values at `targets`, every point a
 * unit vector from the sphere's centre: `value(target) = sum_j M[target, j] * value(source j)`.
 */
export function splineMatrix(sources, targets) {
  const n = sources.length;
  const size = n + 1;
  // The system [G 1; 1ᵀ 0] [C; c0] = [V; 0], inverted once column by column so any values can follow.
  const g = new Array(size * size).fill(0);

  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) {
      g[i * size + j] = kernel(cosine(sources[i], sources[j]));
    }

    g[i * size + n] = 1;
    g[n * size + i] = 1;
  }

  const inverse = new Float64Array(size * n);

  for (let j = 0; j < n; j += 1) {
    const e = new Array(size).fill(0);
    e[j] = 1;
    const column = solve(g, e, size);

    for (let i = 0; i < size; i += 1) {
      inverse[i * n + j] = column[i];
    }
  }

  const out = new Float32Array(targets.length * n);
  const row = new Float64Array(size);

  for (let t = 0; t < targets.length; t += 1) {
    for (let i = 0; i < n; i += 1) {
      row[i] = kernel(cosine(targets[t], sources[i]));
    }

    row[n] = 1;

    for (let j = 0; j < n; j += 1) {
      let sum = 0;

      for (let i = 0; i < size; i += 1) {
        sum += row[i] * inverse[i * n + j];
      }

      out[t * n + j] = sum;
    }
  }

  return out;
}
