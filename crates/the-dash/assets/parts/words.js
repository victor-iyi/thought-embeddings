// Verdict's words for a score: the metric's name, the gallery, the floors, the model's fit and the fit, each written
// as Verdict's `Display` writes it, so the page and the reports say the same thing.

import { count, isNumber } from './dom.js';

/** Fixed digits per metric. */
const DIGITS = { rank_percentile: 3, mrr: 3, top: 3 };

/** The metric's name in Verdict's words, its digits, and its K for a top-K metric. */
export function metricName(name) {
  const id = name?.metric ?? 'unknown';
  const k = isNumber(name?.k) ? name.k : null;
  const label = { top: `top-${k}`, mrr: 'MRR', rank_percentile: 'rank percentile' }[id] ?? String(id);

  return { id, k, label, digits: DIGITS[id] ?? 3 };
}

// The word functions below mirror Verdict's `Display` impls, case by serde tag; edit the two together. A test of this
// crate fails when a tag of those enums has no `case` here. Verdict writes a tolerance as `+-`; the page prints the
// plus-minus sign in its place and changes nothing else.

/** The sign a tolerance is printed with. */
const PLUS_MINUS = '\u00B1';

/** The gallery in Verdict's words: `GallerySpec`'s `Display`. */
function galleryWords(gallery) {
  switch (gallery?.kind) {
    case 'cross_reader':
      return 'cross-reader';
    case 'cross_reader_length_band':
      return `cross-reader, length band ${PLUS_MINUS}${gallery.tol}`;
    case 'text':
      return 'text';
    case 'text_length_band':
      return `text, length band ${PLUS_MINUS}${gallery.tol}`;
    default:
      return gallery?.kind === undefined ? 'gallery unknown' : `gallery ${gallery.kind}`;
  }
}

/** A piece signature's kind in Verdict's words: `SignatureKind`'s `Display`. */
function signatureWords(kind) {
  switch (kind) {
    case 'total':
      return 'total';
    case 'multiset':
      return 'multiset';
    case 'profile':
      return 'profile';
    default:
      return String(kind ?? 'unknown');
  }
}

/** A ridge in thousandths as Verdict prints it: whole part, a point, three digits. */
function ridgeWords(ridge) {
  if (!Number.isInteger(ridge) || ridge < 0) {
    return 'unknown';
  }

  return `${Math.floor(ridge / 1000)}.${String(ridge % 1000).padStart(3, '0')}`;
}

/** A floor's name in Verdict's words: `FloorSpec`'s `Display`. */
export function floorWords(floor) {
  switch (floor?.floor) {
    case 'length':
      return `length ${PLUS_MINUS}${floor.tol}`;
    case 'signature':
      return `piece signature (${signatureWords(floor.kind)})`;
    case 'features':
      return `features \`${floor.name}\``;
    case 'features_to_text':
      return `features \`${floor.name}\` mapped to text (ridge ${ridgeWords(floor.ridge)})`;
    default:
      return String(floor?.floor ?? 'floor');
  }
}

/** What was trained on, in Verdict's words: `ModelFit`'s `Display`, its warning shortened when `short`. */
function modelWords(model, short) {
  switch (model?.kind) {
    case 'declared':
      return `trained on ${count(model.trained_on?.length)} subjects`;
    case 'undeclared':
    default:
      return short ? 'model fit undeclared' : UNDECLARED;
  }
}

/** What was fitted before scoring, in Verdict's words: `FitBasis`'s `Display`. */
function fitWords(fit) {
  switch (fit?.kind) {
    case 'train_split':
      return `fitted on a train split of ${count(fit.rows)} readings`;
    case 'enrollment':
      return `fitted with ${count(fit.calibration)} enrollment readings`;
    case 'none':
    default:
      return 'no fit';
  }
}

/**
 * A median of counts as Verdict writes it: whole when it is, else with its one decimal (numpy's median of an even
 * count can fall halfway between two counts).
 */
function medianWords(value) {
  if (!isNumber(value)) {
    return 'unknown';
  }

  return Number.isInteger(value) ? count(value) : value.toLocaleString('en-GB', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

/** The basis line, field by field in Verdict's words: gallery, queries, candidates, dataset, the model's fit, the fit. */
export function basisWords(basis) {
  const queries = basis?.queries ?? {};

  return [
    galleryWords(basis?.gallery),
    `${count(queries.scored)} of ${count(queries.total)} queries`,
    `${medianWords(basis?.candidates?.median)} candidates (median)`,
    String(basis?.dataset ?? 'dataset unknown'),
    modelWords(basis?.model, true),
    fitWords(basis?.fit),
  ];
}

/** The longer form of the basis for a tooltip: what each short field leaves out. */
export function basisDetail(basis) {
  const queries = basis?.queries ?? {};
  const lines = [
    `gallery key ${basis?.gallery_key ?? 'unknown'}`,
    `positives: ${basis?.positives === 'other_readers' ? 'other readers of the same stimulus' : 'the one text read'}`,
    `${count(queries.excluded_no_positive)} excluded for no positive, ${count(queries.unlabelled)} unlabelled`,
    `denominator ${count(basis?.denominator)}`,
  ];

  if (basis?.model?.kind === 'declared') {
    lines.push(`trained on: ${basis.model.trained_on.join(', ')}`);
  }

  return lines.join('\n');
}

/** Verdict's own words when nothing declares what the model was trained on. */
export const UNDECLARED = 'model fit: undeclared (WARNING: nothing shows the model was not trained on the scored subjects)';
