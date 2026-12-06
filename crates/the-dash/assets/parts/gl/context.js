// A WebGL2 canvas that looks after itself: sized to its box at the screen's pixel ratio (and again whenever the box
// changes), drawn only when asked and at most once a frame, rebuilt after a lost context, and refused politely where
// the browser has no WebGL2. The views give it a `setup(gl)` that makes their buffers and a `draw(gl, frame)`.

/** The largest pixel ratio drawn: past it a retina laptop pays four times the fill for nothing it can see. */
export const MAX_RATIO = 2;

/** Whether this browser can draw WebGL2 at all. */
export function hasWebGl2() {
  try {
    return Boolean(document.createElement('canvas').getContext('webgl2'));
  } catch {
    return false;
  }
}

/** Compiles one shader of `type`, throwing with its log when it does not compile. */
function shader(gl, type, source) {
  const made = gl.createShader(type);
  gl.shaderSource(made, source);
  gl.compileShader(made);

  if (!gl.getShaderParameter(made, gl.COMPILE_STATUS) && !gl.isContextLost()) {
    const log = gl.getShaderInfoLog(made);
    gl.deleteShader(made);
    throw new Error(`a shader did not compile: ${log}`);
  }

  return made;
}

/** Links a program of a vertex and a fragment source; returns it with its uniform locations by name. */
export function program(gl, vertex, fragment, uniforms = []) {
  const made = gl.createProgram();
  const parts = [shader(gl, gl.VERTEX_SHADER, vertex), shader(gl, gl.FRAGMENT_SHADER, fragment)];

  for (const part of parts) {
    gl.attachShader(made, part);
  }

  gl.linkProgram(made);

  if (!gl.getProgramParameter(made, gl.LINK_STATUS) && !gl.isContextLost()) {
    throw new Error(`a program did not link: ${gl.getProgramInfoLog(made)}`);
  }

  for (const part of parts) {
    gl.deleteShader(part);
  }

  return { program: made, at: Object.fromEntries(uniforms.map((name) => [name, gl.getUniformLocation(made, name)])) };
}

/** A buffer bound to attribute `location` of `size` components of `data` (a typed array); integer types stay integers. */
export function attribute(gl, location, data, size, { integer = false, divisor = 0 } = {}) {
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(location);

  const type = {
    Float32Array: gl.FLOAT,
    Uint8Array: gl.UNSIGNED_BYTE,
    Uint16Array: gl.UNSIGNED_SHORT,
    Uint32Array: gl.UNSIGNED_INT,
  }[data.constructor.name];

  if (integer) {
    gl.vertexAttribIPointer(location, size, type, 0, 0);
  } else {
    gl.vertexAttribPointer(location, size, type, type !== gl.FLOAT, 0, 0);
  }

  gl.vertexAttribDivisor(location, divisor);

  return buffer;
}

/** A `width` x `height` RGBA byte texture of `bytes`, sampled nearest, for a palette or a colormap. */
export function texture(gl, bytes, width, height = 1) {
  const made = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, made);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, bytes);

  for (const [name, value] of [
    [gl.TEXTURE_MIN_FILTER, gl.NEAREST],
    [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ]) {
    gl.texParameteri(gl.TEXTURE_2D, name, value);
  }

  return made;
}

/**
 * A canvas in `host` that draws with WebGL2. `setup(gl)` runs once the context exists (and again after it is lost and
 * restored); `draw(gl, { width, height, ratio })` runs at most once per frame after `request()`. Returns
 * `{ canvas, request, size, destroy }`, or `null` where WebGL2 is missing.
 */
export function glCanvas(host, { setup, draw, label }) {
  const canvas = document.createElement('canvas');
  canvas.className = 'gl-canvas';
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', label);
  const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: true, alpha: true, powerPreference: 'high-performance' });

  if (!gl) {
    return null;
  }

  host.append(canvas);

  const state = { frame: 0, ready: false, lost: false, width: 1, height: 1, ratio: 1, destroyed: false };

  const resize = () => {
    const box = canvas.getBoundingClientRect();
    state.ratio = Math.min(MAX_RATIO, window.devicePixelRatio || 1);
    state.width = Math.max(1, box.width);
    state.height = Math.max(1, box.height);
    const [w, h] = [Math.round(state.width * state.ratio), Math.round(state.height * state.ratio)];

    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  };

  const frame = () => {
    state.frame = 0;

    if (!state.ready || state.lost || state.destroyed) {
      return;
    }

    resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    draw(gl, { width: state.width, height: state.height, ratio: state.ratio });
  };

  const request = () => {
    if (!state.frame && !state.destroyed) {
      state.frame = requestAnimationFrame(frame);
    }
  };

  const start = () => {
    setup(gl);
    state.ready = true;
    request();
  };

  // A lost context (a driver reset, too many tabs) is waited out: its default would be never to come back.
  const onLost = (event) => {
    event.preventDefault();
    state.lost = true;
    state.ready = false;
  };
  const onRestored = () => {
    state.lost = false;
    start();
  };

  canvas.addEventListener('webglcontextlost', onLost);
  canvas.addEventListener('webglcontextrestored', onRestored);

  const observer = new ResizeObserver(request);
  observer.observe(canvas);

  // A pixel ratio changes when the window moves to another screen; the canvas is sized again then.
  let media = null;
  const onRatio = () => {
    media?.removeEventListener('change', onRatio);
    media = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    media.addEventListener('change', onRatio);
    request();
  };
  onRatio();

  start();

  return {
    canvas,
    gl,
    request,
    size: () => ({ width: state.width, height: state.height, ratio: state.ratio }),
    destroy() {
      state.destroyed = true;
      cancelAnimationFrame(state.frame);
      observer.disconnect();
      media?.removeEventListener('change', onRatio);
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      canvas.remove();
    },
  };
}
