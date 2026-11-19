# Pages

![The pages of the dashboard. Eight pages in the side rail: Now, Runs, Matrix, Compare, Devices, Models, Library and
Store. A run is a ninth route with seven tabs. A run opens from Now and Runs; Compare from a selection of runs or a
Matrix cell; Store from any provenance chip.](../img/dashboard-pages.svg)

Every page reads the JSON API ([The API](api.md)) and one event stream. None polls on a timer. Every number that is
a score is a [score bar](score-bar.md): there is no way to draw one without its basis.

On this page:

- [Now](#now)
- [Runs](#runs)
- [Run](#run)
- [Matrix](#matrix)
- [Compare](#compare)
- [Devices, Models, Library, Store](#devices-models-library-store)
- [Keys, links and phones](#keys-links-and-phones)

## Now

What is live, and what needs you. Panels are titled as questions on the Overview of a run and as plain nouns here.

| Panel               | Shows                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------ |
| Live strip          | one card for each open run: state, name, progress, updates a second, time left, the selection metric as a compact score bar, buttons |
| Matrices in motion  | plans that are not finished: arms as blocks, folds as rows, seeds as columns, one state glyph each     |
| Needs attention     | a failed, stale, foreign or scratch run, with the command that continues it and a Copy button          |
| Just finished       | the last five finished runs, each with its held-out compact bar                                        |

With control off the card shows `the runs pause ID` and the other commands to copy, instead of buttons.

Needs attention also warns when the store's disk is nearly full. The dashboard reads the free space of the file system
that holds the store every 30 seconds (`Limits::disk_every`; `None` turns it off), with `statvfs`, on a thread of its
own (`crates/the-dash/src/api/now/disk.rs`). On APFS this is the space a write can use now: purgeable space is not
counted, so the warning comes earlier than Finder suggests.

## Runs

Every run, newest first, filtered and grouped. A filter is text: `exp:berger arm:base`, `held:S02`, or a free word that
matches names and ids. The address keeps it (`#/runs?q=...`). Group by arm gives a row of counts and the mean and
range of the scores, or "different galleries: no mean" when the rows were scored on several. Scratch runs are left
out until you ask. Tick two to eight runs to compare them.

## Run

A run opens on seven tabs. The header holds the state, the name, the coordinates of the fold (the training
subjects, the validation subjects, and the held-out subject outlined with a lock), the full key with Copy, and the
device, precision, replay class (or "not recorded"), start time and elapsed time.

| Tab         | Shows                                                                                                           |
| ----------- | --------------------------------------------------------------------------------------------------------------- |
| Overview    | six panels: Is it learning? Is the score honest? Will it finish? What is it? Was the held-out subject kept out? Where is it? |
| Curves      | every logged series, grouped; shared cursor; the x axis switches between units, epochs and time               |
| Scores      | each gallery's evaluations as compact bars; the newest card as a table; the held-out report apart              |
| System      | device samples over time, or "No system samples for this run"                                                  |
| Checkpoints | states, the lineage, whether it verifies, the export commands                                                  |
| Recipe      | the keyed recipe, one `path = value` a line, lines that differ from the base arm marked, then `[exec]` apart   |
| Log         | the journal's open, state, sealed, control, resume, warn, note and end lines                                   |

Buttons follow the state: a running run has Pause, Stop and Seal now; a paused one Resume, Stop and Seal now; a
stopped, stale or failed one "Resume (starts `the train resume`)"; a finished or pending one none.

Banners say what a reader must know: "Floors missing", "Scratch", "Foreign", "Parity unverified" (the text encoder is
pinned, not verified) and "Resumed with a different tuning digest".

**Redone work is drawn, not hidden.** A line the reader marked `lost` is a faint dashed ghost with hollow points, in the
series' colour, behind the curve that replaced it ([Pause and resume](../runs/pause-resume.md#work-that-is-done-again-is-kept-and-marked)).
Each attempt whose work was done again is its own stretch, so two crashes are two ghosts and no line joins them. The
legend has one switch, "done again later", shown only when a panel has a ghost: off, the ghost is not drawn and does not
count for the plot's range. Hovering a ghost point says which attempt wrote it and where it was read. The same holds on
the Overview's loss curve and on Compare. While a run is live and a later attempt resumes it, the page reads the run
again and the old stretch becomes a ghost without a reload.

**Held-out numbers never appear on a curve.** On a finished run they appear once, as bars stamped "held out, scored
once", in "Is the score honest?" and apart on Scores. On a live run the page says the held-out bars come after the
report.

Curves: raw values are drawn faint with a smoothed line on top (a time-weighted moving average). Scores are never
smoothed: each is drawn with its interval. A panel of a retrieval metric always carries the chance line and the floor
lines, dashed and labelled at the right edge, so a curve that never clears its floor is obvious.

## Matrix

A plan as a table: folds are rows, arms are blocks of columns, and each cell shows its seeds as dots with the strongest
floor as a tick, the value range and "2 seeds, 0 clear the floor". The right-hand column gives each fold's chance and
floors. The bottom row is Verdict's own: per arm and seed, the mean, spread and range over folds. **The page computes
none of it.**

"Clears the floor" is a fill pattern on one teal ramp. There is no red-to-blue scale of margin, because red is already
the held-out colour. A table button lists every run, and a run with no number says why. Clicking a cell opens Compare.

## Compare

Two to eight runs side by side. It lists what differs between them (the recipe paths), then scores them under one
gallery key, pairing each later run against the first with Verdict's paired interval, "2 minus 1, per query, paired".
It shows each arm's seeds as a strip and says whether two arms are "inside seed spread" in words; it draws no bar of a
difference. Runs scored on different gallery keys are drawn apart, as "not comparable". Each run keeps its colour,
dash and marker everywhere.

## Devices, Models, Library, Store

| Page    | Shows                                                                                                                  |
| ------- | ---------------------------------------------------------------------------------------------------------------------- |
| Devices | one card for each device: its reading now, the runs that hold it, its tuning state, why it is idle, workers and claims |
| Models  | the model registry: role, commit, licence with its class and flags, fetched or not, size, parity                      |
| Library | one panel for each slot of parts with fields and defaults; datasets; experiments with their run counts; plans          |
| Store   | a finder for any artifact by key prefix; sizes and what a collection would free; a recipe, files and pins of an artifact |

A click on a provenance chip, anywhere, opens Store on that key.

## Keys, links and phones

`j` and `k` move a row, space selects, Enter opens, `c` compares the selection. Keys do nothing while a filter box has
focus. Every chart has a name and a "show as table" switch; legends and bars take focus; charts step with the arrow
keys. The layout works at desktop and phone width: wide tables scroll inside their own box, and nothing pushes the
page sideways. The address (`#/runs?q=...`, `#/run/ID/curves`, `#/store/9b232ebd`) holds the page, so a link shares
exactly what you see.
