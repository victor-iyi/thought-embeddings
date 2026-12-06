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

/** A length band's bins in Verdict's words: fixed bins of `2 tol + 1` words, or the exact length at `tol` 0. */
function binWords(tol) {
  if (!Number.isInteger(tol) || tol < 0) {
    return 'length bins unknown';
  }

  return tol === 0 ? 'exact length' : `length bins of ${2 * tol + 1} words`;
}

/** The gallery in Verdict's words: `GallerySpec`'s `Display`. */
function galleryWords(gallery) {
  switch (gallery?.kind) {
    case 'cross_reader':
      return 'cross-reader';
    case 'cross_reader_length_band':
      return `cross-reader, ${binWords(gallery.tol)}`;
    case 'text':
      return 'text';
    case 'text_length_band':
      return `text, ${binWords(gallery.tol)}`;
    case 'vocab':
      return `the ${count(gallery.top)} most frequent training words`;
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

/** A word floor in Verdict's words: `WordFloor`'s `Display` (`"frequency"` or `{ characters: { tol } }`). */
function wordFloorWords(word) {
  if (word === 'frequency') {
    return 'training word frequency';
  }

  if (word?.characters !== undefined) {
    return `characters ${PLUS_MINUS}${word.characters.tol}`;
  }

  return 'word floor';
}

/** A floor's name in Verdict's words: `FloorSpec`'s `Display`. */
export function floorWords(floor) {
  switch (floor?.floor) {
    case 'length':
      return `length ${PLUS_MINUS}${floor.tol}`;
    case 'position':
      return 'presentation position';
    case 'signature':
      return `piece signature (${signatureWords(floor.kind)})`;
    case 'features':
      return `features \`${floor.name}\``;
    case 'features_to_text':
      return `features \`${floor.name}\` mapped to text (ridge ${ridgeWords(floor.ridge)})`;
    case 'word':
      return wordFloorWords(floor.word);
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

  const presentation = presentationWords(basis?.presentation);

  if (presentation !== null) {
    lines.push(presentation);
  }

  return lines.join('\n');
}

/** The badge words for a stimulus-and-position-locked basis, and their one-line tooltip. */
export const LOCKED = {
  words: 'stimulus-and-position-locked',
  title: 'every subject met each stimulus at the same place in the session, so presentation position alone could rank this score',
};

/**
 * What the presentation order allows, in Verdict's words: `Presentation`'s `Display`, shortened; `null` when the basis
 * records none (a text gallery, or a card written before Verdict recorded it).
 */
export function presentationWords(presentation) {
  switch (presentation?.order) {
    case 'unrecorded':
      return 'presentation order: not recorded';
    case 'stimulus_and_position_locked':
      return `presentation order: ${LOCKED.words} (all ${count(presentation.queries)} queries)`;
    case 'partial':
      return `presentation order: ${count(presentation.locked)} of ${count(presentation.queries)} queries position-locked`;
    default:
      return null;
  }
}

/** Verdict's own words when nothing declares what the model was trained on. */
export const UNDECLARED = 'model fit: undeclared (WARNING: nothing shows the model was not trained on the scored subjects)';
