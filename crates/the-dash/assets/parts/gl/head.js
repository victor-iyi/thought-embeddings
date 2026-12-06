// A head in 3D: a dome fitted to the montage, coloured by spherical-spline interpolation of one value per channel,
// lit softly with faint contour lines, the electrodes as dots that name themselves on hover, and a nose that says
// which way is front. The world's up is z and its front +y, as a montage's head coordinates are.
//
//   mountHead(el, { positions, values, names, colormap, range, format, label }) -> { update(options), destroy() }
//
// `positions` is `[[x, y, z], ...]` or a flat array of them (a flat montage, all z equal, is laid on the dome);
// `values` one number per channel (`null` or NaN: not drawn, not used); `colormap` `'viridis'` or `'diverging'`
// (`'diverging'` is centred on zero); `range` `[low, high]` fixes the scale. Without WebGL2 it shows a table.

import { el, onTheme } from '../dom.js';
import { isDark, lut, LUT_SIZE } from './colormap.js';
import { orbitCamera } from './camera.js';
import { attribute, glCanvas, program, texture } from './context.js';
import { adoptGlStyles, colorbar, tooltip } from './overlay.js';
import { nearest, pickGrid, project } from './math.js';
import { fitSphere, icosphere, splineMatrix } from './spline.js';

/** How far below the lowest electrode the dome reaches, on the unit sphere's up axis. */
const SKIRT = 0.28;

/** How many times the icosahedron is split: 2562 vertices on the whole sphere. */
const LEVELS = 4;

/** The pointer's reach to an electrode, CSS pixels. */
const REACH = 14;

const MESH_VERTEX = `#version 300 es
in vec3 a_position;
in float a_value;
uniform mat4 u_matrix;
out vec3 v_normal;
out float v_value;
void main() {
  v_normal = normalize(a_position);
  v_value = a_value;
  gl_Position = u_matrix * vec4(a_position, 1.0);
}`;

const MESH_FRAGMENT = `#version 300 es
precision highp float;
in vec3 v_normal;
in float v_value;
uniform sampler2D u_lut;
uniform vec3 u_eye;
uniform vec3 u_neutral;
uniform float u_dark;
out vec4 colour;
void main() {
  vec3 n = normalize(v_normal);
  vec3 toEye = normalize(u_eye);
  float diffuse = max(dot(n, normalize(vec3(0.35, -0.5, 0.8))), 0.0);
  float facing = max(dot(n, toEye), 0.0);
  vec3 base = v_value < 0.0 ? u_neutral : texture(u_lut, vec2(clamp(v_value, 0.0, 1.0) * 0.996 + 0.002, 0.5)).rgb;
  // Faint contour lines every tenth of the scale, as wide as a pixel whatever the zoom.
  float level = v_value * 10.0;
  float line = v_value < 0.0 ? 0.0 : 1.0 - smoothstep(0.0, fwidth(level) * 1.2, abs(fract(level + 0.5) - 0.5));
  vec3 lit = base * (0.62 + 0.38 * diffuse) + vec3(0.07) * pow(1.0 - facing, 3.0);
  lit = mix(lit, lit * (u_dark > 0.5 ? 1.35 : 0.72), line * 0.35);
  colour = vec4(lit, 1.0);
}`;

const DOT_VERTEX = `#version 300 es
in vec3 a_position;
uniform mat4 u_matrix;
uniform float u_size;
uniform int u_hover;
out float v_hover;
void main() {
  v_hover = gl_VertexID == u_hover ? 1.0 : 0.0;
  gl_Position = u_matrix * vec4(a_position, 1.0);
  gl_PointSize = u_size * (v_hover > 0.5 ? 1.6 : 1.0);
}`;

const DOT_FRAGMENT = `#version 300 es
precision highp float;
in float v_hover;
uniform vec3 u_ring;
out vec4 colour;
void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  float edge = smoothstep(1.0, 0.82, r);
  vec3 fill = mix(vec3(1.0), vec3(1.0, 0.85, 0.3), v_hover);
  vec3 rgb = r > 0.62 ? u_ring : fill;
  colour = vec4(rgb * edge, edge);
}`;

/** `positions` as `[[x, y, z], ...]`, whichever of the two shapes it came in. */
function triples(positions) {
  if (positions.length && Array.isArray(positions[0])) {
    return positions.map((p) => [Number(p[0]), Number(p[1]), Number(p[2] ?? 0)]);
  }

  const out = [];

  for (let i = 0; i + 2 < positions.length; i += 3) {
    out.push([positions[i], positions[i + 1], positions[i + 2]]);
  }

  return out;
}

/** Each electrode as a unit vector from the head's centre; a flat montage is laid on the upper half of the sphere. */
function directions(points) {
  const zs = points.map((p) => p[2]);
  const flat = Math.max(...zs) - Math.min(...zs) < 1e-9;

  if (flat) {
    // The azimuthal equidistant layout read backwards: distance from the centre is the angle from the vertex.
    const reach = Math.max(...points.map(([x, y]) => Math.hypot(x, y))) || 1;

    return points.map(([x, y]) => {
      const r = Math.hypot(x, y) / reach;
      const angle = r * (Math.PI / 2) * 0.92;
      const s = r > 0 ? Math.sin(angle) / r : 0;

      return [x / reach * s, y / reach * s, Math.cos(angle)];
    });
  }

  const { centre } = fitSphere(points);

  return points.map((p) => {
    const d = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
    const l = Math.hypot(...d) || 1;

    return d.map((v) => v / l);
  });
}

/** The dome: the icosphere's vertices down to `SKIRT` below the lowest electrode, and the triangles among them. */
function dome(units) {
  const sphere = icosphere(LEVELS);
  const lowest = Math.min(...units.map((u) => u[2]));
  const cut = Math.max(-1, lowest - SKIRT);
  const n = sphere.positions.length / 3;
  const keep = new Int32Array(n).fill(-1);
  const kept = [];

  for (let i = 0; i < n; i += 1) {
    if (sphere.positions[i * 3 + 2] >= cut - 0.08) {
      keep[i] = kept.length / 3;
      kept.push(sphere.positions[i * 3], sphere.positions[i * 3 + 1], sphere.positions[i * 3 + 2]);
    }
  }

  const indices = [];

  for (let f = 0; f < sphere.indices.length; f += 3) {
    const [a, b, c] = [sphere.indices[f], sphere.indices[f + 1], sphere.indices[f + 2]];

    if (keep[a] >= 0 && keep[b] >= 0 && keep[c] >= 0) {
      indices.push(keep[a], keep[b], keep[c]);
    }
  }

  return { positions: Float32Array.from(kept), indices: Uint32Array.from(indices) };
}

/** A small nose at the front (+y): three faces of a pyramid, drawn neutral. */
function nose(height) {
  const z = Math.min(0.35, Math.max(-0.1, height));
  const apex = [0, 1.13, z];
  const base = [[-0.1, 0.96, z - 0.04], [0.1, 0.96, z - 0.04], [0, 0.96, z + 0.12]];
  const positions = [];

  for (let i = 0; i < 3; i += 1) {
    positions.push(...apex, ...base[i], ...base[(i + 1) % 3]);
  }

  return Float32Array.from(positions);
}

/** The scale's ends: `range` when given, symmetric about zero for a diverging map, else the values' extent. */
function scale(values, colormap, range) {
  if (range) {
    return range;
  }

  const finite = values.filter(Number.isFinite);

  if (!finite.length) {
    return [0, 1];
  }

  if (colormap === 'diverging') {
    const reach = Math.max(...finite.map(Math.abs)) || 1;
    return [-reach, reach];
  }

  const [low, high] = [Math.min(...finite), Math.max(...finite)];

  return low === high ? [low - 1, high + 1] : [low, high];
}

/** The table a browser without WebGL2 shows instead of the head. */
function fallback(names, values, format) {
  return el(
    'table',
    { class: 'table gl-fallback' },
    el('caption', { text: 'Value per channel (this browser cannot draw the 3D head)' }),
    el('thead', null, el('tr', null, el('th', { text: 'channel' }), el('th', { text: 'value' }))),
    el('tbody', null, names.map((name, i) => el('tr', null, el('td', { text: name }), el('td', { class: 'mono', text: Number.isFinite(values[i]) ? format(values[i]) : '—' })))),
  );
}

/** Mounts a 3D head into `host`; see the file's head for the options. */
export function mountHead(host, options) {
  adoptGlStyles();

  const names = options.names ?? [];
  const points = triples(options.positions ?? []);
  const format = options.format ?? ((v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3)));
  const state = { values: (options.values ?? []).map(Number), colormap: options.colormap ?? 'viridis', range: options.range ?? null, hover: -1, matrixKey: '', matrix: null };
  const stage = el('div', { class: 'gl-stage', style: { 'aspect-ratio': '1 / 1', 'min-height': '260px' } });
  const bar = el('div');
  const wrap = el('div', { class: 'stack', style: { gap: 'var(--space-2)' } }, stage, bar);
  host.append(wrap);

  const units = directions(points);
  const mesh = dome(units);
  const vertices = [];

  for (let i = 0; i < mesh.positions.length; i += 3) {
    vertices.push([mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]]);
  }

  const dots = Float32Array.from(units.flatMap((u) => u.map((v) => v * 1.012)));
  const noseFaces = nose(units.reduce((sum, u) => sum + u[2], 0) / Math.max(1, units.length) - 0.35);
  const meshValues = new Float32Array(vertices.length);
  const tip = tooltip(stage);
  const gpu = {};

  /** The vertex values for the values now: the spline over the usable channels, built again only when they change. */
  const interpolate = () => {
    const usable = state.values.map((v, i) => (Number.isFinite(v) && i < units.length ? i : -1)).filter((i) => i >= 0);
    const key = usable.join(',');

    if (key !== state.matrixKey) {
      state.matrix = usable.length >= 2 ? splineMatrix(usable.map((i) => units[i]), vertices) : null;
      state.matrixKey = key;
    }

    const [low, high] = scale(state.values, state.colormap, state.range);
    const span = high - low || 1;

    for (let v = 0; v < vertices.length; v += 1) {
      if (!state.matrix) {
        meshValues[v] = -1;
        continue;
      }

      let sum = 0;

      for (let j = 0; j < usable.length; j += 1) {
        sum += state.matrix[v * usable.length + j] * state.values[usable[j]];
      }

      meshValues[v] = Math.min(1, Math.max(0, (sum - low) / span));
    }

    state.dark = isDark();
    bar.replaceChildren(colorbar(state.colormap, low, high, { format, label: options.label ?? 'value per channel' }));
  };

  const setup = (gl) => {
    gpu.mesh = program(gl, MESH_VERTEX, MESH_FRAGMENT, ['u_matrix', 'u_lut', 'u_eye', 'u_neutral', 'u_dark']);
    gpu.dot = program(gl, DOT_VERTEX, DOT_FRAGMENT, ['u_matrix', 'u_size', 'u_hover', 'u_ring']);

    gpu.meshVao = gl.createVertexArray();
    gl.bindVertexArray(gpu.meshVao);
    attribute(gl, gl.getAttribLocation(gpu.mesh.program, 'a_position'), mesh.positions, 3);
    gpu.valueBuffer = attribute(gl, gl.getAttribLocation(gpu.mesh.program, 'a_value'), meshValues, 1);
    gpu.indices = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gpu.indices);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

    gpu.noseVao = gl.createVertexArray();
    gl.bindVertexArray(gpu.noseVao);
    attribute(gl, gl.getAttribLocation(gpu.mesh.program, 'a_position'), noseFaces, 3);
    attribute(gl, gl.getAttribLocation(gpu.mesh.program, 'a_value'), new Float32Array(noseFaces.length / 3).fill(-1), 1);

    gpu.dotVao = gl.createVertexArray();
    gl.bindVertexArray(gpu.dotVao);
    attribute(gl, gl.getAttribLocation(gpu.dot.program, 'a_position'), dots, 3);
    gl.bindVertexArray(null);

    gpu.lut = texture(gl, lut(state.colormap), LUT_SIZE);
    gpu.lutName = state.colormap;
  };

  const draw = (gl, { width, height, ratio }) => {
    const matrix = camera.matrix(width / height);
    const view = camera.view();
    // The eye's direction in world space is the view's third row.
    const eye = [view[2], view[6], view[10]];
    const dark = state.dark ? 1 : 0;

    if (gpu.lutName !== state.colormap) {
      gl.deleteTexture(gpu.lut);
      gpu.lut = texture(gl, lut(state.colormap), LUT_SIZE);
      gpu.lutName = state.colormap;
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.valueBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, meshValues);

    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(gpu.mesh.program);
    gl.uniformMatrix4fv(gpu.mesh.at.u_matrix, false, matrix);
    gl.uniform3fv(gpu.mesh.at.u_eye, eye);
    gl.uniform3fv(gpu.mesh.at.u_neutral, dark ? [0.42, 0.45, 0.52] : [0.78, 0.8, 0.85]);
    gl.uniform1f(gpu.mesh.at.u_dark, dark);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, gpu.lut);
    gl.uniform1i(gpu.mesh.at.u_lut, 0);
    gl.bindVertexArray(gpu.meshVao);
    gl.drawElements(gl.TRIANGLES, mesh.indices.length, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(gpu.noseVao);
    gl.drawArrays(gl.TRIANGLES, 0, noseFaces.length / 3);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(gpu.dot.program);
    gl.uniformMatrix4fv(gpu.dot.at.u_matrix, false, matrix);
    gl.uniform1f(gpu.dot.at.u_size, Math.max(5, Math.min(12, 260 / camera.distance() / 40 * ratio * 2.2)));
    gl.uniform1i(gpu.dot.at.u_hover, state.hover);
    gl.uniform3fv(gpu.dot.at.u_ring, dark ? [0.08, 0.09, 0.12] : [0.18, 0.2, 0.26]);
    gl.bindVertexArray(gpu.dotVao);
    gl.drawArrays(gl.POINTS, 0, dots.length / 3);
    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
  };

  interpolate();
  const surface = glCanvas(stage, { setup, draw, label: options.label ?? 'Head with the value of each channel' });

  if (!surface) {
    stage.replaceWith(fallback(names, state.values, format));
    return { update() {}, destroy: () => wrap.remove() };
  }

  surface.canvas.tabIndex = 0;
  // The dome is the unit sphere, nose included within 1.3: the camera frames that much, so the whole head shows at home.
  const camera = orbitCamera(surface.canvas, { centre: [0, 0, 0.15], radius: 1.3, up: 'z', yaw: Math.PI * 0.82, pitch: 0.62, onMove: () => {
    surface.request();
    tip.hide();
  } });
  stage.append(el('p', { class: 'gl-hint', text: 'drag to turn · scroll to zoom · 0 to reset' }));

  const onHover = (event) => {
    if (camera.held()) {
      return;
    }

    const box = surface.canvas.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const view = camera.view();
    const eye = [view[2], view[6], view[10]];
    // Only the electrodes on the side facing the eye can be pointed at.
    const facing = (i) => units[i][0] * eye[0] + units[i][1] * eye[1] + units[i][2] * eye[2] > 0.05;
    const grid = pickGrid(project(dots, camera.matrix(box.width / box.height), box.width, box.height), box.width, box.height, facing);
    const found = nearest(grid, x, y, REACH);

    if (found !== state.hover) {
      state.hover = found;
      surface.request();
    }

    if (found < 0) {
      tip.hide();
      return;
    }

    const value = state.values[found];
    tip.show(x, y, el('b', { text: names[found] ?? `channel ${found + 1}` }), el('span', { class: 'gl-tip-text mono', text: Number.isFinite(value) ? format(value) : 'no value' }));
  };
  const onLeave = () => {
    tip.hide();
    state.hover = -1;
    surface.request();
  };

  surface.canvas.addEventListener('pointermove', onHover);
  surface.canvas.addEventListener('pointerleave', onLeave);

  // A theme change moves the diverging map's middle and the ink of the dots: both are read again.
  const offTheme = onTheme(() => {
    gpu.lutName = null;
    interpolate();
    surface.request();
  });

  return {
    /** Changes the values, the colormap or the range, and draws again. */
    update(change = {}) {
      if (change.values) {
        state.values = change.values.map(Number);
      }

      if (change.colormap) {
        state.colormap = change.colormap;
      }

      if ('range' in change) {
        state.range = change.range;
      }

      interpolate();
      surface.request();
    },
    destroy() {
      offTheme();
      surface.canvas.removeEventListener('pointermove', onHover);
      surface.canvas.removeEventListener('pointerleave', onLeave);
      camera.destroy();
      surface.destroy();
      wrap.remove();
    },
  };
}
