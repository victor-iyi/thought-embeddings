# The API

The server (`crates/the-dash/src/http/mod.rs`) is hand-written HTTP/1.1: one acceptor, a bounded pool of workers, and
event streams on threads of their own. Its API is `GET` endpoints over `the-runs` and the store, one event stream,
and one `POST`. **The server only reads the store.** It never makes an artifact, never sets one aside and never takes a
run's lock.

On this page:

- [The endpoints](#the-endpoints)
- [Where a value came from](#where-a-value-came-from)
- [Series](#series)
- [The event stream](#the-event-stream)
- [Control](#control)
- [Limits](#limits)

## The endpoints

The list is in `crates/the-dash/src/api/mod.rs`. Try them on the synthetic store with
`cargo run -p the-dash --example serve_synthetic -- --serve`.

| Endpoint                                              | Answers                                                              |
| ----------------------------------------------------- | -------------------------------------------------------------------- |
| `GET /api/meta`                                       | store root, host, version, built backends, control on or off         |
| `GET /api/now`                                        | the live strip, matrices in motion, needs attention, just finished   |
| `GET /api/runs?state=&q=&plan=`                       | run summaries                                                        |
| `GET /api/runs/{id}`                                  | the card or `open.json`, status, states, segments, pins              |
| `GET /api/runs/{id}/series?names=&x=&px=`             | named series, reduced to the width asked                             |
| `GET /api/runs/{id}/cards?purpose=&label=`            | validation scorecards                                                |
| `GET /api/runs/{id}/report`                           | the held-out report                                                  |
| `GET /api/runs/{id}/system?px=`                       | device samples                                                       |
| `GET /api/runs/{id}/events?after=&kinds=`             | events from a sequence number                                        |
| `GET /api/runs/{id}/lineage`, `.../verify`            | the chain as a graph, and whether it verifies                        |
| `GET /api/runs/{id}/export?format=csv\|tfevents\|json`  | the [exports](../runs/exports.md)                                    |
| `GET /api/diff?runs=a,b,c`                            | the recipe paths at which runs differ                                |
| `GET /api/pair?a=&b=&label=&metric=&role=`            | two runs' metrics, each whole, for a paired comparison               |
| `GET /api/matrix?plan=&label=&metric=&role=`          | a plan's matrix, from Verdict's summary                              |
| `GET /api/devices`, `/api/models`, `/api/library`, `/api/store`, `/api/artifacts/{key}` | the reference pages |
| `GET /api/stream?runs=a,b`                            | the [event stream](#the-event-stream)                                |
| `POST /api/runs/{id}/control`                         | [control](#control)                                                  |

Anything else is 404, and a method other than `GET`, `HEAD` and `POST` is 405.

## Where a value came from

Every value of every reply comes with its **source**: where it was read (`crates/the-dash/src/api/sourced.rs`,
`Source`).

| Source                                            | Means                                                            |
| ------------------------------------------------- | ---------------------------------------------------------------- |
| `{"artifact": KEY, "seq": N}`                     | a line of a segment or a record                                  |
| `{"journal": RUN, "seq": N}`                      | a line of the live stretch                                       |
| `{"scorecards": [A, B]}`                          | a value computed from two scorecards (a paired difference)       |
| `{"live": WHAT, "read_unix_ms": T}`               | a reading taken when the reply was made (a device, the disk)     |

Scorecards are sent **byte for byte as Verdict wrote them**, and a pair sends each side's metric whole. The provenance
chip of a [score bar](score-bar.md) is made from the source. A score without a source is refused by the bar.

## Series

A series reply is reduced to the width of the chart: for each pixel it keeps the minimum and the maximum, plus the
last point. At or below two points per pixel it is raw. So a chart of a million updates costs the same to send as one
of a thousand, and no spike is lost. The widest reply is 4096 px.

Series come from a **column store**: typed-array columns for each run and name, built once from the reader and
extended by the tailer. It holds at most 64 runs and 256 MiB of columns; the least recently read run goes first. A later
attempt's `resume` line drops a run's columns, so the next request reads which points that attempt does again.

## The event stream

`GET /api/stream?runs=a,b` is one stream for each browser tab, carrying every run the tab shows (at most 32). The
tailer reads each open journal four times a second and fans whole new lines out to the streams that carry their run.
Once a second it scans the live area and the run pins and sends what changed as `runs` and `now` messages.

| Event  | Carries                                                       |
| ------ | ------------------------------------------------------------- |
| `line` | `{"run", "seq", "source", "line"}`: one journal line          |
| `runs` | run summaries that changed                                    |
| `now`  | the home page's data, with the newest heartbeat               |

Each message id names the newest line sent of every run, `run:seq`, so a reconnect resumes exactly from
`Last-Event-ID`. A slow stream is dropped from a bounded queue and reconnects. The live pill turns amber, then red, as
the last heartbeat ages.

## Control

`POST /api/runs/{id}/control` with the body `{"request": "pause" | "resume" | "stop" | "seal"}`. It writes the request
for the trainer and waits for its answer in `status.json` (30 s by default). A resume of a stopped run starts
`the train resume` as a child process, at most 4 at once. A request for a run another machine holds is left on the tier,
and its holder reads it at its next claim renewal.

A `POST` is served only when all of these hold (`crates/the-dash/src/http/checks.rs`):

- control is on (`--no-control` turns it off);
- the `Host` header is the bound address, so a page on another site cannot reach it by a rebound name;
- the `Origin` is the server's own;
- the `X-The-Control` header holds the start-up control token, 128 bits from the system's random source, which the
  page the server gave you carries.

Off loopback every request must also carry the URL token (`?token=`, then a cookie), and the server makes one if you
gave none. No response carries an `Access-Control-Allow-*` header.

## Limits

`Limits` has these defaults (`crates/the-dash/src/http/mod.rs`, `Limits`):

| Limit                 | Default   | Limit                | Default   |
| --------------------- | --------- | -------------------- | --------- |
| request head          | 8 KiB     | runs in the column store | 64    |
| open connections      | 64        | bytes of columns     | 256 MiB   |
| worker threads        | 16        | runs on one stream   | 32        |
| read timeout          | 10 s      | resume children      | 4         |
| widest series reply   | 4096 px   | tier claims listed   | every 30 s |

The tests that hold them are in `crates/the-dash/tests/http.rs` and `crates/the-dash/tests/api.rs`
([Testing the dashboard](testing.md)).
