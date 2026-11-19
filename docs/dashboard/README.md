# The dashboard

The dashboard is a web page that ships inside the `the` binary (`crates/the-dash`). It shows what a training store
holds: live runs, finished ones, how arms compare, and which numbers clear their floors. It reads the store, and
it can steer a live run. It needs no build step and no download: the pages are plain JavaScript modules embedded in
the binary, and the one library, uPlot, is vendored.

| Page                           | Answers                                                       |
| ------------------------------ | ------------------------------------------------------------- |
| [Pages](pages.md)              | each page of the dashboard, and what it shows                 |
| [The score bar](score-bar.md)  | how a score is drawn with its basis and its chance level      |
| [The API](api.md)              | the endpoints behind the dashboard                            |
| [Testing the dashboard](testing.md) | the checks that run in CI, and the manual checklist for the browser |
| [Reference pages and the snapshot](testing-reference.md) | the rest of the manual checklist |

On this page:

- [Open it](#open-it)
- [Two themes, one meaning](#two-themes-one-meaning)
- [Control, and who may use it](#control-and-who-may-use-it)
- [A snapshot is one file](#a-snapshot-is-one-file)

## Open it

```sh
the dash                    # http://127.0.0.1:7878/, on the workspace's store
the dash --port 0           # a free port
the dash --no-control       # read only: the page shows the command to copy instead of a button
```

| Flag           | Meaning                                                                                  |
| -------------- | ---------------------------------------------------------------------------------------- |
| `--bind ADDR`  | the address to bind: `THE_DASH_BIND`, else `127.0.0.1`. Off loopback a token is required |
| `--port P`     | the port; 0 for a free one. The default is 7878                                           |
| `--control`    | serve run control even off loopback                                                      |
| `--no-control` | serve no run control: every `POST` is refused                                            |
| `--store`, `--remote` | the store, and a remote tier whose claims are listed                              |

To look without a store of your own, serve the synthetic one the tests use:

```sh
cargo run -p the-dash --example serve_synthetic -- --serve
```

With no argument the example serves one request to itself, prints the first line of the answer and leaves.
From Python: `the.dash.serve(store)`.

## Two themes, one meaning

Both themes are first-class. The system's setting picks, and the switch in the top bar overrides. **Colour is
meaning, and is never the only carrier of it**: each role also has a glyph, a word or a shape.

| Role       | Means                                         | Light     | Dark      | Also carried by                              |
| ---------- | --------------------------------------------- | --------- | --------- | -------------------------------------------- |
| model      | the model's number, training curves           | `#0E9488` | `#2DD4A7` | a solid dot with a whisker                   |
| held out   | the never-seen subject, and what it scored    | `#D9455F` | `#FB7185` | a lock, an outlined chip, the words "held out" |
| chance     | the chance level                              | `#5D6871` | `#667183` | a thin tick labelled "chance"                |
| floor      | brain-free floors                             | `#49505D` | `#BAC4D6` | a hatched band, one labelled tick per floor  |
| caution    | warnings, unverified, scratch, stale          | `#BB8005` | `#D99A2B` | a badge with a word                          |
| content    | text and content                              | `#5F51C7` | `#A69AF5` | text                                         |
| evaluation | Verdict's own marks: intervals, basis         | `#3B7DD8` | `#4486CE` | text                                         |

The values are in `crates/the-dash/assets/tokens.css`. A test computes the contrast of every role and series
colour against both surfaces (at least 3 to 1) and the distance between every pair that can share a chart under
three colour-vision simulations. A colour that fails is changed per theme, never the test
(`crates/the-dash/tests/palette.rs`, `every_colour_is_legible_in_both_themes`). `cargo test -p the-dash --test
palette -- --nocapture` prints the closest pair per theme.

States are a glyph and a word, coloured third: running (a play mark), paused (two bars), stopped (a square),
finishing (an hourglass), finished (a check), failed (a cross), stale (a question mark), pending (a dot), claimed
elsewhere (two arrows), foreign (a slashed circle). The whole page works in greyscale.

The font is `Poppins, system-ui, sans-serif`: Poppins when it is installed, the system font otherwise. No font file
is shipped. Numbers use tabular figures and are right-aligned. Nothing animates except data arriving, and
`prefers-reduced-motion` is respected by doing nothing.

## Control, and who may use it

Pause, resume, stop and seal are `POST` requests. Four checks keep another site from driving the server
(`crates/the-dash/src/http/checks.rs`): the `Host` must be the bound address; a `POST` must carry the server's own
`Origin` and its start-up control token in the `X-The-Control` header; and off loopback every request carries the URL
token. No response carries an `Access-Control-Allow-*` header. [The API](api.md#control) lists them.

## A snapshot is one file

```sh
the dash snapshot --plan plan.berger.zuco1.loso --out berger.html
the dash snapshot --run RUN_A RUN_B --out two-runs.html
```

A snapshot is the same page, its styles, scripts and modules inlined, and the answers of the API for the chosen runs
or plan in one JSON block. It needs no server, opens offline, names no address and holds no control token. Control is
off, and a page that asks for something the file does not hold says "not in this snapshot". The file is also
published as a `runs.export` artifact keyed by its answers, so a second snapshot of the same answers is a store hit.
In Python: `the.dash.snapshot(...)`, and `dashboard_snapshot.py` in the [examples](../guide/examples.md#python).
