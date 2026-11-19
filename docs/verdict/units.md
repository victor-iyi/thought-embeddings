# Units in the verdict

A scorecard counts readings. For a model that reads a whole sentence, one reading is one **unit**
([Units](../views/units.md)): one subject's reading of one sentence, or one trial. This page is about the readings a
unit gives, the text a scorecard is scored against, and how both are laid out in the store.

## Unit readings

`Readings::from_units(view, frame, cancel)` (`crates/the-verdict/src/frames/units.rs`) makes one reading per unit (the [unit readings](../glossary.md#unit-readings)) of a
folded frame that holds at least one epoch, in unit order. It gives a `UnitReadings`:

| Field | Holds |
| --- | --- |
| `readings` | the readings: subject, task, stimulus and word count of each unit |
| `units` | the unit row of each reading, rising |
| `roles` | each reading's role in the frame's fold: train, validation, test or none |

- The **stimulus** of a reading is `Frame::unit_text`: the unit event's own text, so every member of a sentence unit
  gives the sentence's id. A trial's stimulus is its class label's id. A unit with no text has stimulus 0.
- The **word count** is the unit's words as written; 0 for a trial.
- Units of an aggregate recording, one with no subject, are left out, as `Readings::from_frame` leaves out their epochs.

An embedding matrix scored against these readings has one row per unit, in this order. The order is checked.
`UnitReadings::check_order(units)` takes the unit row of each row of the matrix, as its writer recorded them, and
refuses a matrix whose rows are other units or in another order, naming the first row that differs. A matrix in
another order would score as plausible, wrong numbers. This is the check that stops it.

`UnitReadings::with_role(role)` returns the reading rows of a role, in row order.

### As an artifact

`unit_readings(store, view, frame, cancel)` (`crates/the-verdict/src/artifacts/readings.rs`) stores the readings as a
`verdict.readings` artifact. Its key is made of:

- the frame's base id, which is the frame without its fold;
- the epochs' key;
- the masks' key, which names the units;
- the form `"unit"`.

So every fold of one frame and one split shares one artifact. Each reading's role is read from the frame in memory, not
from the artifact. The form `"unit"` keeps it apart from `frame_readings`, the readings of a frame's epochs: two unit
kinds over one frame are two sets of readings, because the units are rows of the masks' units table.

A frame outside a fold has no units, and `unit_readings` says `NotApplicable`.

## Gaze: what the words alone say

`gaze_features` (`crates/the-verdict/src/frames/gaze.rs`) makes the [gaze features](../glossary.md#gaze-features), a brain-free vector for each unit reading: which words
have an epoch, how many epochs, and how long each lasted. It reads the frame's tables and no EEG sample.

One row holds `GAZE_WIDTH` values (`8 + 2 * GAZE_SLOTS`, with `GAZE_SLOTS` = 64 word slots):

| Values | Count |
| --- | --- |
| members, the unit's word count, members over words | 3 |
| sum, mean, population deviation, minimum and maximum of the members' durations in seconds | 5 |
| a presence flag for each word slot | 64 |
| the summed duration of each word slot | 64 |

A word at or past slot 64 folds into the last slot, and `folded` counts how many. The result is `None` when the epochs
are not anchored on fixations: a trial, a sentence or a word epoch has no gaze route, and a report says so
(`GazeNote`).

Gaze feeds two floors ([Floors](floors.md)). The features floor is a cosine on the standardised vector. The
features-to-text floor fits a ridge map from the vector to the text vectors on the train readings and ranks its output
against the text gallery exactly as the model is ranked (`FloorSpec::FeaturesToText`, ridge `DEFAULT_RIDGE`, 1000
thousandths, so a ridge of 1). A fold with too few training readings that have a text cannot fit the map: the floor is
not listed, and the report names the cell among `floors_missing`.

## The length probe

The [length probe](../glossary.md#length-probe), `length_probe` in `crates/the-verdict/src/probe.rs`, says how much of the word count an embedding carries: a ridge
regression of the word count on the standardised embeddings, fitted on the train readings, scored on the queries, beside
the same regression on permuted train targets. It reports R squared for both. A probe is not a retrieval metric, so it
travels in a report, never in a scorecard. Trials have no word count, so a probe over them is `NotApplicable`. The
ridge is `PROBE_RIDGE` (1.0) and the permutation seed `PROBE_SEED` (0).

## The text layout

A text encoder makes two artifacts for a view: the **text vectors** and the **sub-word piece counts**. Their files are
written and read in one module, `crates/the-verdict/src/artifacts/text.rs`, so the producer and every reader (training,
a text gallery, the signature floors) read one layout.

| File | Name in code | Holds |
| --- | --- | --- |
| `ids.npy` | `TEXT_IDS` | the content ids of the texts, `u64`, strictly rising |
| `vectors/vectors.npy` | `TEXT_VECTORS` | the text vectors, `f32` `[n, dim]`, one unit-length row per id |
| `pieces/pieces.npy` | `PIECES` | the piece counts, `u16` `[n, width]`, each word's count in order, zero padded |

The writers check what they write: a zero `dim`, vectors that are not one row per id, or ids that are zero or not
strictly rising are `Shape` errors, before any file is made. A reader refuses the same.

A `TextLevel` says which text of a unit is embedded: `Sentence` (what a reader read) or `Label` (a trial's class label).

### What a consumer gets

`TextProvider` is the trait a host implements (`the-text`'s `Provider` does,
[Text targets](../models/text.md)). A scorecard and a run depend on it and on no encoder:

| Method | Gives |
| --- | --- |
| `spec(model)` | the keyed spec of a model, with no work and no file: enough to compute a run key |
| `resolve(store, view, model, level, cancel)` | a `TextHandle`, building or finding the artifacts |

A `TextHandle` holds:

| Field | Holds |
| --- | --- |
| `targets` | the text vectors artifact's key: what a run keys on |
| `vectors` | the group hash of its `vectors/` files: recorded in a run's bill, checked by a worker |
| `dim` | the vectors' width |
| `pieces` | the piece counts' key, when the encoder's tokeniser is at hand |
| `card` | the encoder's card: name, revision, licence, parity |
| `spec` | the encoder's keyed spec: family, pooling, prefix, maximum length |
