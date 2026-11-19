# The score bar

The score bar is the component the dashboard is built around. Its input is one Verdict
[metric](../glossary.md#metric-with-basis) exactly as the API sent it: value, interval, chance, `p`, basis, floors,
and the source that says where it was read. **There is no way to give it a bare number.**

![The anatomy of a score bar. A track with a chance tick, a hatched band to the strongest floor with a tick per floor,
and a score dot with its interval. To the right: value, interval, margin over the floor in words, count, and a
provenance chip. Below: the basis line. Underneath: the badges and refusals. The numbers in the figure are made up to
show the parts.](../img/dashboard-score-bar.svg)

The code is `crates/the-dash/assets/parts/scorebar.js`. The figure's numbers are made up.

On this page:

- [What it draws](#what-it-draws)
- [What it refuses](#what-it-refuses)
- [Badges](#badges)
- [The compact form](#the-compact-form)

## What it draws

| Part            | Means                                                                                             |
| --------------- | ------------------------------------------------------------------------------------------------- |
| track           | the metric's range                                                                                |
| chance tick     | the chance level, labelled "chance"                                                               |
| floor band      | hatched, from chance to the strongest floor, with one tick for each floor; hover or focus names a floor and gives its value, its paired difference interval and whether it is cleared |
| score           | a dot with its interval as a whisker, in the model's colour, or red with a lock for a held-out score |
| read-out        | the value at fixed digits, the interval, and the margin over the strongest floor in words: "cleared" or "not cleared". A top-k metric also gives the count: "34 of 771" |
| provenance chip | the first 8 hex digits of the scorecard's key; a click opens the Store page on it                |
| basis line      | built from the metric's `basis`, field by field, in Verdict's words: the gallery and its tolerance; queries scored of total; candidates; the dataset; what the model was trained on; the fit |

A held-out bar is stamped "held out, scored once".

## What it refuses

It refuses to draw without `basis`, `chance` or `floors`, or without a source, and shows "basis missing" in its
place. In development (`?mode=development` on the address) a refusal throws in the console. It shows Verdict's own
warning when the model fit is undeclared.

`null`, which is how Verdict writes NaN, reads as "unknown" and is drawn as a gap, never as zero.

## Badges

| Badge            | When                                                                                |
| ---------------- | ----------------------------------------------------------------------------------- |
| undeclared       | the metric's model fit is not declared: Verdict's warning, in its words            |
| unverified       | the text encoder is pinned, not verified                                            |
| scratch          | the number comes from a [scratch recipe](../glossary.md#scratch-recipe)             |
| floors missing   | no brain-free floor was computed for the score                                      |
| non-finite rows  | queries or candidates were dropped for NaN or infinite embeddings                   |
| stale            | measured under the mis-fitted length projection: any number imported from the Python system |

## The compact form

A sparkline-sized track with the dot, the chance tick, the floor band and the value is what tables and cards use. It
takes the same input and has the same refusals.

The tests that hold this: `crates/the-dash/tests/assets.rs` checks that the bar has words for every tag Verdict
writes, and the manual checklist ([Testing the dashboard](testing.md)) looks at a bar that refuses.
