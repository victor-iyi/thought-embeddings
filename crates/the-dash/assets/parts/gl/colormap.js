// Colour for the 3D views, as numbers a texture or a vertex takes: two perceptual colormaps (a sequential one close to
// viridis, and a diverging one whose middle is the page's own surface so a zero disappears into the background in
// light and dark alike), and categorical colours for any number of classes, the first eight the theme's series.

import { colour } from '../dom.js';

/** Entries in a colormap's lookup table. */
export const LUT_SIZE = 256;

/** The series tokens, the first categorical colours: the same eight Matrix and Compare use. */
const SERIES = ['--series-1', '--series-2', '--series-3', '--series-4', '--series-5', '--series-6', '--series-7', '--series-8'];

// A polynomial fit of viridis (sixth order per channel): close to the published table, and no table to ship.
/** Viridis's red, green and blue as polynomials in `t`, lowest order first. */
const VIRIDIS = [
  [0.2777273272234177, 0.1050930431085774, -0.3308618287255563, -4.634230498983486, 6.228269936347081, 4.776384997670288, -5.435455855934631],
  [0.005407344544966578, 1.404613529898575, 0.214847559468213, -5.799100973351585, 14.17993336680509, -13.74514537774601, 4.645852612178535],
  [0.3340998053353061, 1.384590162594685, 0.09509516302823659, -19.33244095627987, 56.69055260068105, -65.35303263337234, 26.3124352495832],
];

/** `value` held to `[0, 1]`. */
function unit(value) {
  return Math.min(1, Math.max(0, value));
}

/** Viridis at `t` in `[0, 1]`, as `[r, g, b]` in `[0, 1]`. */
export function viridis(t) {
  const x = unit(t);

  return VIRIDIS.map((coefficients) => unit(coefficients.reduceRight((sum, c) => sum * x + c, 0)));
}

/** An `rgb(...)` or `rgba(...)` string as `[r, g, b]` in `[0, 1]`. */
export function parseRgb(text) {
  const parts = (String(text).match(/[\d.]+/g) ?? ['0', '0', '0']).slice(0, 3).map(Number);

  return parts.map((part) => unit(part / 255));
}

/** The diverging map's two ends: a cool blue for the low side and a warm red for the high side. */
const COOL = [0.13, 0.4, 0.75];
const WARM = [0.8, 0.2, 0.2];

/** The page's surface colour, the diverging map's middle, read from the theme each time it is asked for. */
function middle() {
  return parseRgb(colour('--surface'));
}

/** The diverging map at `t` in `[0, 1]` (0.5 the middle), as `[r, g, b]`, its middle the page's surface. */
export function diverging(t, centre = middle()) {
  const x = unit(t) * 2 - 1;
  const end = x < 0 ? COOL : WARM;
  // An eased blend keeps small values faint and large ones saturated, as a perceptual diverging map does.
  const w = Math.abs(x) ** 0.8;

  return centre.map((c, i) => c + (end[i] - c) * w);
}

/** The colormaps by name. */
export const COLORMAPS = { viridis, diverging };

/** `name`'s table: {@link LUT_SIZE} RGBA bytes per entry, for a texture or a CPU lookup. */
export function lut(name = 'viridis') {
  const map = COLORMAPS[name] ?? viridis;
  const centre = name === 'diverging' ? middle() : null;
  const out = new Uint8Array(LUT_SIZE * 4);

  for (let i = 0; i < LUT_SIZE; i += 1) {
    const rgb = centre ? map(i / (LUT_SIZE - 1), centre) : map(i / (LUT_SIZE - 1));
    out.set([...rgb.map((c) => Math.round(c * 255)), 255], i * 4);
  }

  return out;
}

/** OKLCH (lightness, chroma, hue in degrees) as sRGB `[r, g, b]` in `[0, 1]`, clipped into gamut. */
export function oklch(l, c, h) {
  const a = c * Math.cos((h * Math.PI) / 180);
  const b = c * Math.sin((h * Math.PI) / 180);
  const l1 = (l + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m1 = (l - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s1 = (l - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const linear = [
    4.0767416621 * l1 - 3.3077115913 * m1 + 0.2309699292 * s1,
    -1.2684380046 * l1 + 2.6097574011 * m1 - 0.3413193965 * s1,
    -0.0041960863 * l1 - 0.7034186147 * m1 + 1.707614701 * s1,
  ];

  return linear.map((v) => unit(v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055));
}

/** Whether the page is dark now: its text is lighter than its surface. */
export function isDark() {
  const [text, surface] = [parseRgb(colour('--text')), parseRgb(colour('--surface'))];

  return text[0] + text[1] + text[2] > surface[0] + surface[1] + surface[2];
}

// Past the eight series colours, hues step by the golden angle so neighbours in code order never look alike; the
// lightness and chroma are the theme's, so every class reads on the page.
/** `n` categorical colours as `[r, g, b]`: the eight series tokens first, then golden-angle hues. */
export function categorical(n) {
  const dark = isDark();
  const out = [];

  for (let i = 0; i < n; i += 1) {
    if (i < SERIES.length) {
      out.push(parseRgb(colour(SERIES[i])));
    } else {
      const k = i - SERIES.length;
      out.push(oklch(dark ? 0.74 - (k % 3) * 0.06 : 0.6 - (k % 3) * 0.06, dark ? 0.13 : 0.14, (k * 137.508 + 20) % 360));
    }
  }

  return out;
}

/** `colours` (`[r, g, b]` each) as an `rgb(...)` CSS string each, for a legend swatch. */
export function cssOf([r, g, b], alpha = 1) {
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${alpha})`;
}
