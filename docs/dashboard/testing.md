# Testing the dashboard

Two kinds of check hold the dashboard. **Tests** run in CI and cover everything a program can see. A **checklist** covers
what only a person looking at a browser can: whether a page reads well, in both themes, at both widths. This page has
both. The pages that read the store's reference data (Devices, Models, Library, Store) and the snapshot are in
[Testing the dashboard, reference pages](testing-reference.md).

On this page:

- [What CI checks](#what-ci-checks)
- [Set up for the checklist](#set-up-for-the-checklist)
- [Now](#now)
- [Runs](#runs)
- [Run](#run)
- [Matrix](#matrix)
- [Compare](#compare)

## What CI checks

`cargo test -p the-dash` runs seven test binaries in `crates/the-dash/tests`:

| Binary     | Proves                                                                                                         |
| ---------- | -------------------------------------------------------------------------------------------------------------- |
| `api`      | cards come back byte for byte; every score, metric, card and interval carries a source; a pair sends each side whole; a series has at most two points per pixel and keeps minima and maxima; the column store holds its bound; claims are listed at most once in 30 s; no `GET` endpoint moves the quarantine folder |
| `assets`   | every embedded asset is listed and served with its `ETag`; the page and the kit link the same stylesheets; the page names no external URL; the score bar has words for every tag Verdict writes |
| `control`  | a `POST` needs control, a matching `Origin` and the start-up token; a run paused through the API writes a state |
| `http`     | the parser never panics; the limits hold; an unknown path is 404; off loopback a token is required; no response carries an `Access-Control-Allow-*` header |
| `palette`  | every colour is legible in both themes and under three colour-vision simulations                               |
| `snapshot` | a snapshot holds the same JSON as the API, names no external URL, carries no control token, holds only the runs asked for, and is a `runs.export` artifact keyed by its answers |
| `stream`   | a subscriber gets every line once across a seal and a reconnect; a new run and a heartbeat arrive with no second request |

```sh
cargo test -p the-dash
cargo test -p the-dash --test palette -- --nocapture   # prints the closest colour pair per theme
```

The tests read the same files the browser does. They cannot see a layout.

## Set up for the checklist

Serve the synthetic store and open the address it prints. Add `?mode=development` to the address so that a refusal
throws in the console:

```sh
cargo run -p the-dash --example serve_synthetic -- --serve        # --port N when 7878 is taken
```

A page's JavaScript is embedded in the binary. After you change a file, stop the example, run it again and reload
(a change of the fragment alone does not reload the page).

Check every page in **four views**: light and dark (the theme switch in the top bar, or the system's setting), at
desktop width (1280 px) and at phone width (375 px). At phone width nothing may push the page sideways: wide
tables and the lineage drawing scroll inside their own box.

The synthetic store holds one run of each state, so each can be seen:

| State                         | Where                                                                    |
| ----------------------------- | ------------------------------------------------------------------------ |
| running, paused, stopped, stale, failed, pending | plan `demo`, arm `deep`, seeds `s10` to `s15`          |
| a finished plan of two arms   | plan `berger`: arms `base`, `fixed`; folds S01 to S03; seeds 1 and 2     |
| a scratch run, no report      | `scratch/base/demo/loso/S01/s1`                                          |
| another numerics epoch        | `older/base/demo/loso/S01/s1` (shows `foreign`)                          |
| an unverified text encoder    | `unverified/base/demo/loso/S01/s1`                                       |
| a resume with a new tuning digest | `retuned/base/demo/loso/S01/s1`                                      |
| redone work                   | `ghosts/base/demo/loso/S01/s1` (finished after two crashes), `.../s2` (live after one) |

## Now

- [ ] **Live strip**: one card for each open run, with its state glyph and word, name, held-out chip with a lock,
      progress bar, "N of M updates, R a second, about T left", the selection metric as a compact score bar with its
      provenance chip, a sparkline with chance dotted and a Table button, the strongest floor in words, "state kept N
      ago", and its buttons (Pause and Stop on a running run; Resume and Stop on a paused one).
- [ ] With control off (`the dash --no-control`), the card shows `the runs pause ID` and the others with a Copy button.
- [ ] **Matrices in motion**: plan `demo` only. Arms as blocks, folds as rows, seeds as columns, one glyph for each run;
      "4 of 10 finished" and the estimate in words; the Table button lists every run.
- [ ] **Needs attention**: the foreign, scratch, failed and stale runs, each with a code and words; failed and stale show
      "0 units since its last state", `the train resume ID` with Copy, and a Resume button. With nothing: "Nothing needs you".
- [ ] **Just finished**: the last five, each with its held-out compact bar (red, with a lock); "no held-out report" for the
      scratch run.

## Runs

- [ ] Every run but the scratch one is listed ("N of M runs shown; 1 scratch run left out"); ticking "show scratch runs"
      adds it with its "scratch recipe" badge.
- [ ] `exp:berger arm:base` keeps the base runs of berger; `held:S02` keeps fold S02; a free word matches names and ids.
      The address keeps the filter, so a reload keeps it.
- [ ] Group by arm: each group row gives runs, finished, and the mean and range of the scores, or "different galleries:
      no mean".
- [ ] Unticking a column hides it, and the choice survives a reload. Selection and held-out columns are compact score
      bars, never bare numbers.
- [ ] Ticking two to eight runs enables "Compare N selected". Keys: `j`, `k`, space, Enter, `c`; none work while the
      filter has focus.

## Run

- [ ] **Header**: state chip, name, coordinates with the held-out subject outlined in red with a lock, the full key with
      Copy and its provenance chip, device, precision, replay class (or "not recorded"), started, elapsed.
- [ ] **Buttons by state**: running: Pause, Stop, Seal now; paused: Resume, Stop, Seal now; stopped, stale, failed:
      "Resume (starts `the train resume`)"; finished, pending: none. A synthetic running run never answers; after 30 s
      the button says "no acknowledgement in time".
- [ ] **Banners**: "Floors missing" on a finished run, "Scratch", "Foreign", "Parity unverified" (and the bars marked
      unverified), "Resumed with a different tuning digest".
- [ ] **Overview** has six panels titled as questions: "Is it learning?", "Is the score honest?", "Will it finish?", "What
      is it?", "Was the held-out subject kept out?", "Where is it?". Learning shows the loss and the selection metric
      with its interval, chance and floor lines labelled at the right edge. Honest shows the validation bar, and on a
      finished run one held-out bar for each gallery stamped "held out, scored once".
- [ ] **Curves**: panels grouped; x axis switches units, epochs, time; one cursor across panels. On the `ghosts` runs the
      lost work is a faint dashed ghost behind the curve that replaced it.
- [ ] **Scores**: a metric switch; for each gallery the evaluations as compact bars; the newest card as a table (value,
      interval, chance, each floor with its difference interval, queries scored of total, hits "4 of 12"); the held-out
      report apart, "evaluated once, on the selected state", with the length probe, the gaze line and each missing floor.
- [ ] **System**: "No system samples for this run" on synthetic runs. **Checkpoints**: the states table, the lineage
      with "The lineage verifies", three export commands and four `the weights export` commands, each with Copy.
- [ ] **Recipe**: one `path = value` a line, lines that differ from the base arm marked `±`, `[exec]` apart.
      **Log**: the journal's lines with time, unit and words.
- [ ] **Live**: while a run is live a line redraws only what reads it. The browser's network panel shows no request for a
      `counter` or `episode` line.
- [ ] With a run's page open as it finishes, "Is the score honest?" says no report is read yet, then shows the held-out
      bars without a reload.

## Matrix

- [ ] The plan switch lists `berger` and `demo`. On berger: rows S01 to S03, columns `base` and `fixed`, each cell showing
      both seeds as dots, the strongest floor as a tick, the value range, and "2 seeds, 0 clear the floor".
- [ ] The right-hand column gives each fold's chance and floors. The bottom row is Verdict's: per arm and seed, mean,
      spread, range, chance, "top-1 significant in 0 of 3 folds; above chance in 3". The page computes none of it.
- [ ] On plan `demo`, the `deep` cell shows state glyphs and no number; Verdict's row lists each seed's missing fold.
- [ ] The Table button lists every run: state, value, interval, strongest floor, margin with "cleared" or "not cleared",
      gallery key, source. A run with no number says why. Clicking a cell opens Compare.

## Compare

- [ ] With fewer than two runs it shows a picker of every run (scratch left out unless asked).
- [ ] With berger `base` and `fixed`, seeds 1 and 2 of S01: a legend with swatches; "What differs" lists `/arm`, `/name`,
      `/seed`; Scores shows four full bars under one gallery key and Verdict's paired interval under runs 2 to 4.
- [ ] Held out switches every bar to the reports' cards (red, "held out, scored once").
- [ ] Against seed spread: one strip for each arm, a Table button, and "inside seed spread" in words; no bar of a difference.
- [ ] Curves: each run's `loss/total` with its own colour, dash and marker.
