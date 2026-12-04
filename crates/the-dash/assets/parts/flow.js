// How one page gives way to the next: a short cross-fade where the browser offers view transitions (the rail and the
// top bar hold still while the page area turns), and each address's scroll position, so a new page opens at its top
// and going back returns to where the reader was.

/** How long a page turn waits for the new page's first drawing before it fades to whatever is there. */
const PAINT_WAIT_MS = 160;

/** How long a page turn may wait for the browser to start it before the page is swapped without one. */
const START_WAIT_MS = 120;

/** How many addresses keep their scroll position; the oldest is forgotten first. */
const REMEMBERED = 64;

/** How many frames a return waits for its page to grow tall enough to scroll back to where it was. */
const SETTLE_FRAMES = 30;

/** Scroll positions by address, oldest first. */
const positions = new Map();

/** Whether pages should turn with motion: the browser can, and the reader has not asked for less motion. */
export function turns() {
  return typeof document.startViewTransition === 'function' && !matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/**
 * Runs `swap` (which replaces the page and returns when the new one has opened) as a page turn where `turns()`, else
 * at once. The turn waits for the new page at most `PAINT_WAIT_MS`, so a page that reads slowly is never held back.
 *
 * A browser starts a turn only when it next paints, so a tab that is not painting (hidden, or throttled) would wait
 * forever: past `START_WAIT_MS` the turn is skipped and the page swapped without it. `swap` runs once either way.
 */
export function pageTurn(swap) {
  if (!turns() || document.visibilityState !== 'visible') {
    return swap();
  }

  return new Promise((done) => {
    let opened = null;
    const once = () => {
      if (opened === null) {
        opened = Promise.resolve().then(swap);
        opened.then(done, done);
      }

      return opened;
    };
    const turn = document.startViewTransition(() => Promise.race([once(), new Promise((wait) => setTimeout(wait, PAINT_WAIT_MS))]));

    // A turn skipped (by the next one, by the fallback, or because the tab hid) is not an error: the swap still ran.
    turn.ready.catch(() => {});
    turn.finished.catch(() => {});
    turn.updateCallbackDone.catch(() => {});

    setTimeout(() => {
      if (opened === null) {
        turn.skipTransition();
        once();
      }
    }, START_WAIT_MS);
  });
}

/** Remembers where the reader was on `address` before leaving it. */
export function leave(address) {
  positions.delete(address);
  positions.set(address, scrollY);

  if (positions.size > REMEMBERED) {
    positions.delete(positions.keys().next().value);
  }
}

/** Scrolls to where the reader last was on `address`, once the page is tall enough, or to the top of a new one. */
export function arrive(address) {
  const target = positions.get(address) ?? 0;
  let frames = 0;

  const settle = () => {
    if (target <= 0 || document.documentElement.scrollHeight - innerHeight >= target || frames >= SETTLE_FRAMES) {
      scrollTo({ top: target, behavior: 'instant' });
      return;
    }

    frames += 1;
    requestAnimationFrame(settle);
  };

  settle();
}
