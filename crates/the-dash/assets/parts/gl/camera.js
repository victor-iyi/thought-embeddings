// The orbit camera of the 3D views: drag to turn, right-drag or Shift-drag to pan, wheel or pinch to zoom, each with a
// little inertia that dies away; arrow keys turn, `+` and `-` zoom, `0` goes home. It moves only while something moves
// it, and asks its canvas for a frame each step, so a still view costs nothing.

import { lookAt, multiply, orbitEye, perspective, screenAxes } from './math.js';

/** The field of view across the canvas's shorter side, radians. */
const FOV = (40 * Math.PI) / 180;

/** The vertical field of view for a canvas of `aspect`: wider on a tall canvas, so its width keeps `FOV`. */
function verticalFov(aspect) {
  return aspect >= 1 ? FOV : 2 * Math.atan(Math.tan(FOV / 2) / Math.max(aspect, 0.1));
}

/** How much of its speed a turn keeps each frame once let go. */
const DAMPING = 0.88;

/** The speed below which a coasting camera stops. */
const REST = 1e-4;

/** Radians a pixel of drag turns. */
const TURN = 0.006;

/** Radians a key press turns. */
const KEY_TURN = 0.12;

/** How far the pitch may lift or drop, short of the poles where the turn flips. */
const PITCH_LIMIT = Math.PI / 2 - 0.05;

/**
 * An orbit camera over a scene of `radius` around `centre`, steered by events on `canvas`; `onMove()` is called each
 * time it moves. `up` is the world's up axis (`'y'` or `'z'`). `drag` decides who owns a plain drag: a view that
 * lassoes on Shift passes `(event) => !event.shiftKey`.
 */
export function orbitCamera(canvas, { centre, radius, up = 'y', yaw = 0.6, pitch = 0.35, onMove, drag = () => true }) {
  const home = { target: [...centre], yaw, pitch, distance: radius * 2.6 };
  const state = { ...home, target: [...home.target], spin: [0, 0], frame: 0, pointers: new Map(), pinch: 0, moved: false };

  const step = () => {
    state.frame = 0;
    state.yaw += state.spin[0];
    state.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, state.pitch + state.spin[1]));
    state.spin = state.spin.map((v) => v * DAMPING);
    onMove?.();

    if (Math.abs(state.spin[0]) + Math.abs(state.spin[1]) > REST && !state.pointers.size) {
      state.frame = requestAnimationFrame(step);
    }
  };

  const coast = () => {
    if (!state.frame) {
      state.frame = requestAnimationFrame(step);
    }
  };

  const turn = (dx, dy) => {
    state.yaw -= dx * TURN;
    state.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, state.pitch + dy * TURN));
    state.spin = [-dx * TURN * 0.5, dy * TURN * 0.5];
    onMove?.();
  };

  const pan = (dx, dy) => {
    const { right, up: screenUp } = screenAxes(camera.view());
    const height = Math.max(1, canvas.clientHeight);
    const scale = (state.distance * Math.tan(verticalFov(canvas.clientWidth / height) / 2) * 2) / height;

    for (let axis = 0; axis < 3; axis += 1) {
      state.target[axis] += (-dx * right[axis] + dy * screenUp[axis]) * scale;
    }

    onMove?.();
  };

  const zoom = (factor) => {
    state.distance = Math.max(radius * 0.05, Math.min(radius * 20, state.distance * factor));
    onMove?.();
  };

  const onDown = (event) => {
    if (event.button !== 0 && event.button !== 2) {
      return;
    }

    if (event.button === 0 && !drag(event)) {
      return;
    }

    canvas.setPointerCapture(event.pointerId);
    state.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, pan: event.button === 2 || event.altKey });
    state.spin = [0, 0];
    state.moved = false;
  };

  const onMovePointer = (event) => {
    const last = state.pointers.get(event.pointerId);

    if (!last) {
      return;
    }

    const [dx, dy] = [event.clientX - last.x, event.clientY - last.y];
    last.x = event.clientX;
    last.y = event.clientY;
    state.moved ||= Math.abs(dx) + Math.abs(dy) > 2;

    if (state.pointers.size === 2) {
      const [a, b] = [...state.pointers.values()];
      const spread = Math.hypot(a.x - b.x, a.y - b.y);

      if (state.pinch) {
        zoom(state.pinch / Math.max(1, spread));
      }

      state.pinch = spread;
      return;
    }

    if (last.pan) {
      pan(dx, dy);
    } else {
      turn(dx, dy);
    }
  };

  const onUp = (event) => {
    if (!state.pointers.delete(event.pointerId)) {
      return;
    }

    state.pinch = 0;

    if (!state.pointers.size) {
      coast();
    }
  };

  const onWheel = (event) => {
    event.preventDefault();
    zoom(Math.exp(event.deltaY * (event.deltaMode === 1 ? 0.05 : 0.0015)));
  };

  const onKey = (event) => {
    const keys = {
      ArrowLeft: () => turn(-KEY_TURN / TURN, 0),
      ArrowRight: () => turn(KEY_TURN / TURN, 0),
      ArrowUp: () => turn(0, -KEY_TURN / TURN),
      ArrowDown: () => turn(0, KEY_TURN / TURN),
      '+': () => zoom(0.85),
      '=': () => zoom(0.85),
      '-': () => zoom(1 / 0.85),
      0: () => camera.reset(),
    };
    const action = keys[event.key];

    if (action && !event.metaKey && !event.ctrlKey) {
      event.preventDefault();
      state.spin = [0, 0];
      action();
    }
  };

  const onMenu = (event) => event.preventDefault();

  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointermove', onMovePointer);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onUp);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  canvas.addEventListener('keydown', onKey);
  canvas.addEventListener('contextmenu', onMenu);

  const camera = {
    /** The view matrix now. */
    view: () => lookAt(orbitEye(state, up), state.target, up === 'z' ? [0, 0, 1] : [0, 1, 0]),
    /** The projection matrix for a canvas of `aspect`. */
    projection: (aspect) => perspective(verticalFov(aspect), aspect, state.distance / 100, state.distance + radius * 40),
    /** Projection times view for a canvas of `aspect`. */
    matrix: (aspect) => multiply(camera.projection(aspect), camera.view()),
    /** The distance from the eye to the target, for sizing points. */
    distance: () => state.distance,
    /** Whether the last press moved the camera, so a click is not taken for a pick. */
    dragged: () => state.moved,
    /** Whether a button is held on the canvas. */
    held: () => state.pointers.size > 0,
    /** Back to where the camera started. */
    reset() {
      Object.assign(state, { ...home, target: [...home.target], spin: [0, 0] });
      onMove?.();
    },
    /** Moves the target to `point` and zooms in close, smoothly enough to follow. */
    focus(point, closeness = 0.6) {
      const from = { target: [...state.target], distance: state.distance };
      const to = { target: [...point], distance: Math.max(radius * 0.08, radius * closeness) };
      const start = performance.now();
      const ease = (t) => 1 - (1 - t) ** 3;
      const tween = (now) => {
        const t = ease(Math.min(1, (now - start) / 450));
        state.target = from.target.map((v, i) => v + (to.target[i] - v) * t);
        state.distance = from.distance + (to.distance - from.distance) * t;
        onMove?.();

        if (t < 1) {
          requestAnimationFrame(tween);
        }
      };
      requestAnimationFrame(tween);
    },
    /** Pans by a screen offset, for the keyboard's Shift-arrows. */
    pan,
    /** Zooms by a factor. */
    zoom,
    destroy() {
      cancelAnimationFrame(state.frame);
      canvas.removeEventListener('pointerdown', onDown);
      canvas.removeEventListener('pointermove', onMovePointer);
      canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointercancel', onUp);
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('keydown', onKey);
      canvas.removeEventListener('contextmenu', onMenu);
    },
  };

  return camera;
}
