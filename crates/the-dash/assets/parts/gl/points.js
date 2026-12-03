// A cloud of points in 3D, drawn as round sprites in one call: each point's colour is its code looked up in a
// palette texture (so recolouring is a texture of a few hundred texels, and hiding a class is its alpha), each point's
// flag marks it picked, a neighbour or dimmed. Hover names a point, a click picks it, Shift-drag lassoes. 200k points
// stay smooth: the GPU draws them and the CPU projects them only when the pointer asks after the camera moved.
//
//   mountPoints(stage, { positions, codes, colours, label, onHover(i, x, y), onPick(i), onLasso(indices) })
//     -> { setColours(colours), setCodes(codes), setFlags(flags), focus(i), reset(), request(), destroy() }
//
// `codes` a Uint16Array or Uint32Array with one code per point; `colours` `[[r, g, b, a], ...]` in `[0, 1]` by code.

import { svg } from '../dom.js';
import { orbitCamera } from './camera.js';
import { attribute, glCanvas, program, texture } from './context.js';
import { bounds, lassoed, nearest, pickGrid, project } from './math.js';

/** The palette texture's width: codes past it wrap onto further rows. */
const PALETTE_WIDTH = 1024;

/** The pointer's reach to a point, CSS pixels. */
const REACH = 10;

/** A point's flag: drawn as it is. */
export const PLAIN = 0;

/** A point's flag: the picked point. */
export const PICKED = 1;

/** A point's flag: a neighbour of the picked point. */
export const NEIGHBOUR = 2;

/** A point's flag: faded, outside a selection. */
export const DIMMED = 3;

const VERTEX = `#version 300 es
in vec3 a_position;
in uint a_code;
in uint a_flag;
uniform mat4 u_matrix;
uniform sampler2D u_palette;
uniform float u_size;
uniform float u_near;
uniform float u_far;
uniform int u_hover;
out vec4 v_colour;
flat out uint v_flag;
out float v_hover;
void main() {
  int code = int(a_code);
  v_colour = texelFetch(u_palette, ivec2(code % ${PALETTE_WIDTH}, code / ${PALETTE_WIDTH}), 0);
  v_flag = a_flag;
  v_hover = gl_VertexID == u_hover ? 1.0 : 0.0;
  vec4 clip = u_matrix * vec4(a_position, 1.0);
  gl_Position = clip;
  // Nearer points are a little larger and brighter, so depth reads without a second cue.
  float depth = clamp((clip.w - u_near) / max(u_far - u_near, 1e-6), 0.0, 1.0);
  float grow = a_flag == 1u ? 2.4 : (a_flag == 2u ? 1.7 : 1.0);
  gl_PointSize = v_colour.a <= 0.0 ? 0.0 : u_size * grow * mix(1.25, 0.7, depth) * (v_hover > 0.5 ? 1.8 : 1.0);
  v_colour.rgb *= mix(1.08, 0.78, depth);
  if (a_flag == 3u) v_colour.a *= 0.12;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec4 v_colour;
flat in uint v_flag;
in float v_hover;
uniform vec3 u_ring;
out vec4 colour;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r = dot(p, p);
  if (r > 1.0) discard;
  float edge = 1.0 - smoothstep(0.72, 1.0, r);
  // A soft sheen at the upper left gives each sprite a little body.
  vec3 rgb = v_colour.rgb * (1.0 + 0.18 * (1.0 - smoothstep(0.0, 0.5, dot(p + vec2(0.35, 0.35), p + vec2(0.35, 0.35)))));
  if (v_flag == 1u || v_flag == 2u || v_hover > 0.5) {
    rgb = r > 0.55 ? u_ring : rgb;
  }
  float a = v_colour.a * edge;
  colour = vec4(rgb * a, a);
}`;

/** `colours` as the RGBA bytes of the palette texture, rows of {@link PALETTE_WIDTH}. */
function paletteBytes(colours) {
  const rows = Math.max(1, Math.ceil(colours.length / PALETTE_WIDTH));
  const bytes = new Uint8Array(PALETTE_WIDTH * rows * 4);

  colours.forEach(([r, g, b, a = 1], i) => bytes.set([r, g, b, a].map((c) => Math.round(Math.min(1, Math.max(0, c)) * 255)), i * 4));

  return { bytes, rows };
}

/** Mounts a point cloud into `stage` (an element with the `gl-stage` class); see the file's head. */
export function mountPoints(stage, options) {
  const positions = options.positions;
  const n = Math.floor(positions.length / 3);
  const state = { codes: options.codes, colours: options.colours, flags: new Uint8Array(n), hover: -1, grid: null, gridAt: '', lasso: null, dirty: { codes: false, colours: false, flags: false } };
  const { centre, radius } = bounds(positions);
  const gpu = {};

  const setup = (gl) => {
    gpu.program = program(gl, VERTEX, FRAGMENT, ['u_matrix', 'u_palette', 'u_size', 'u_near', 'u_far', 'u_hover', 'u_ring']);
    gpu.vao = gl.createVertexArray();
    gl.bindVertexArray(gpu.vao);
    attribute(gl, gl.getAttribLocation(gpu.program.program, 'a_position'), positions instanceof Float32Array ? positions : Float32Array.from(positions), 3);
    gpu.codes = attribute(gl, gl.getAttribLocation(gpu.program.program, 'a_code'), Uint32Array.from(state.codes), 1, { integer: true });
    gpu.flags = attribute(gl, gl.getAttribLocation(gpu.program.program, 'a_flag'), state.flags, 1, { integer: true });
    gl.bindVertexArray(null);
    const { bytes, rows } = paletteBytes(state.colours);
    gpu.palette = texture(gl, bytes, PALETTE_WIDTH, rows);
    state.dirty = { codes: false, colours: false, flags: false };
  };

  const draw = (gl, { width, height, ratio }) => {
    if (state.dirty.codes) {
      gl.bindBuffer(gl.ARRAY_BUFFER, gpu.codes);
      gl.bufferData(gl.ARRAY_BUFFER, Uint32Array.from(state.codes), gl.STATIC_DRAW);
    }

    if (state.dirty.flags) {
      gl.bindBuffer(gl.ARRAY_BUFFER, gpu.flags);
      gl.bufferData(gl.ARRAY_BUFFER, state.flags, gl.STATIC_DRAW);
    }

    if (state.dirty.colours) {
      gl.deleteTexture(gpu.palette);
      const { bytes, rows } = paletteBytes(state.colours);
      gpu.palette = texture(gl, bytes, PALETTE_WIDTH, rows);
    }

    state.dirty = { codes: false, colours: false, flags: false };

    const distance = camera.distance();
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(gpu.program.program);
    gl.uniformMatrix4fv(gpu.program.at.u_matrix, false, camera.matrix(width / height));
    // Sprites shrink as the cloud fills: a few hundred points are large, 200k are fine grains.
    const base = Math.max(1.6, Math.min(9, 26 / Math.sqrt(Math.max(1, n) / 40))) * ratio;
    gl.uniform1f(gpu.program.at.u_size, base * Math.min(2.2, Math.max(0.7, (radius * 2.6) / distance) ** 0.5));
    gl.uniform1f(gpu.program.at.u_near, Math.max(0, distance - radius));
    gl.uniform1f(gpu.program.at.u_far, distance + radius);
    gl.uniform1i(gpu.program.at.u_hover, state.hover);
    gl.uniform3fv(gpu.program.at.u_ring, options.ring?.() ?? [1, 1, 1]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, gpu.palette);
    gl.uniform1i(gpu.program.at.u_palette, 0);
    gl.bindVertexArray(gpu.vao);
    gl.drawArrays(gl.POINTS, 0, n);
    gl.bindVertexArray(null);
  };

  const surface = glCanvas(stage, { setup, draw, label: options.label ?? 'Points in three dimensions' });

  if (!surface) {
    return null;
  }

  surface.canvas.tabIndex = 0;
  const camera = orbitCamera(surface.canvas, {
    centre,
    radius,
    drag: (event) => !event.shiftKey,
    onMove: () => {
      state.grid = null;
      surface.request();
    },
  });

  /** Whether point `i` is drawn: a code whose colour has no alpha is a hidden class. */
  const shown = (i) => (state.colours[state.codes[i]]?.[3] ?? 1) > 0 && state.flags[i] !== DIMMED;

  /** The pick grid of the view now, made again only after the camera or the canvas moved. */
  const grid = () => {
    const box = surface.canvas.getBoundingClientRect();
    const at = `${box.width}x${box.height}`;

    if (!state.grid || state.gridAt !== at) {
      state.grid = pickGrid(project(positions, camera.matrix(box.width / box.height), box.width, box.height), box.width, box.height, shown);
      state.gridAt = at;
    }

    return state.grid;
  };

  const local = (event) => {
    const box = surface.canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };

  const lassoLayer = svg('svg', { class: 'gl-lasso', 'aria-hidden': 'true' });
  const lassoPath = svg('path', { d: '' });
  lassoLayer.append(lassoPath);
  stage.append(lassoLayer);

  const onDown = (event) => {
    if (event.button === 0 && event.shiftKey) {
      surface.canvas.setPointerCapture(event.pointerId);
      state.lasso = [local(event)];
      stage.dataset.lasso = 'true';
    }
  };

  const onMove = (event) => {
    const [x, y] = local(event);

    if (state.lasso) {
      state.lasso.push([x, y]);
      lassoPath.setAttribute('d', `M${state.lasso.map(([a, b]) => `${a.toFixed(1)},${b.toFixed(1)}`).join('L')}Z`);
      return;
    }

    if (camera.held()) {
      return;
    }

    const found = nearest(grid(), x, y, REACH);

    if (found !== state.hover) {
      state.hover = found;
      surface.request();
    }

    options.onHover?.(found, x, y);
  };

  const onUp = (event) => {
    if (state.lasso) {
      const polygon = state.lasso;
      state.lasso = null;
      stage.dataset.lasso = 'false';
      lassoPath.setAttribute('d', '');

      if (polygon.length > 2) {
        options.onLasso?.(lassoed(grid(), polygon));
      }

      return;
    }

    if (event.button === 0 && !camera.dragged()) {
      const [x, y] = local(event);
      options.onPick?.(nearest(grid(), x, y, REACH));
    }
  };

  const onLeave = () => {
    if (state.hover !== -1) {
      state.hover = -1;
      surface.request();
    }

    options.onHover?.(-1, 0, 0);
  };

  surface.canvas.addEventListener('pointerdown', onDown);
  surface.canvas.addEventListener('pointermove', onMove);
  surface.canvas.addEventListener('pointerup', onUp);
  surface.canvas.addEventListener('pointerleave', onLeave);

  return {
    canvas: surface.canvas,
    /** The palette by code, `[[r, g, b, a], ...]`; an alpha of 0 hides that code's points. */
    setColours(colours) {
      state.colours = colours;
      state.dirty.colours = true;
      state.grid = null;
      surface.request();
    },
    /** One code per point. */
    setCodes(codes) {
      state.codes = codes;
      state.dirty.codes = true;
      state.grid = null;
      surface.request();
    },
    /** One flag per point: {@link PLAIN}, {@link PICKED}, {@link NEIGHBOUR} or {@link DIMMED}. */
    setFlags(flags) {
      state.flags = flags;
      state.dirty.flags = true;
      state.grid = null;
      surface.request();
    },
    /** Turns the camera to point `i`. */
    focus(i) {
      camera.focus([positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]]);
    },
    reset: () => camera.reset(),
    request: () => surface.request(),
    destroy() {
      surface.canvas.removeEventListener('pointerdown', onDown);
      surface.canvas.removeEventListener('pointermove', onMove);
      surface.canvas.removeEventListener('pointerup', onUp);
      surface.canvas.removeEventListener('pointerleave', onLeave);
      camera.destroy();
      surface.destroy();
      lassoLayer.remove();
    },
  };
}
