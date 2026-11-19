# Fetching a dataset

`fetch` downloads the files a dataset publishes into its [source folder](../glossary.md#source-folder). It is the
optional first step of the [ingest engine](README.md). The command is `the ingest fetch --dataset <id>`
([Data and the store](../guide/data-and-store.md)).

A fetch that is stopped loses almost nothing: the next fetch carries on from the partial files.

On this page:

- [What is downloaded](#what-is-downloaded)
- [One file, step by step](#one-file-step-by-step)
- [Resuming](#resuming)
- [Failures and retries](#failures-and-retries)
- [What a fetch reports](#what-a-fetch-reports)
- [Constants](#constants)

## What is downloaded

The [adapter](../glossary.md#adapter) says where the files are (`Adapter::remote` in
`crates/the-adapter/src/adapter/mod.rs`):

| `Remote`                  | Meaning                                                         |
| ------------------------- | --------------------------------------------------------------- |
| `Remote::Files(list)`     | files at fixed URLs, each with an optional size and SHA-256     |
| `Remote::Osf { project }` | an OSF project; its storage is listed, with sizes and checksums |

For a listing, the adapter also filters. `Adapter::descend` says which folders to list. `Adapter::place` says where a
file goes in the source folder, or returns `None` for a file the adapter does not read. Such a file is not
downloaded. An adapter with no remote gives `IngestError::NoRemote`.

Two published files placed at the same local path stop the fetch before any download.

## One file, step by step

```mermaid
flowchart TD
  there{"file already in the folder?"} -- "yes, at the published size" --> present["keep it unread: present"]
  there -- "yes, at another size" --> refuse["error: the file is left alone"]
  there -- no --> part{"a .part file from an earlier run?"}
  part -- yes --> hash["restore its hashes, read only what they do not cover"]
  part -- no --> start["start at byte 0"]
  hash --> ask["ask the host for the rest (HTTP range)"]
  start --> ask
  ask --> stream["write, hash and count each piece as it arrives"]
  stream --> check{"size and SHA-256 match?"}
  check -- yes --> place["rename into place, record the BLAKE3 in the store"]
  check -- no --> bad["remove the .part file: checksum error"]
```

The code is `Fetcher::fetch_file` in `crates/the-ingest/src/fetch/download.rs`.

- Bytes go to `<file>.part` until the file is complete and checked. Then the file is renamed into place.
- Two hashes are computed from the same bytes as they arrive. SHA-256 is checked against what the host publishes.
  BLAKE3 is the file's [fingerprint](../glossary.md#fingerprint); it is recorded in the store. So a later build does not
  read the file just to hash it.
- The file is asked for as it is stored (`Accept-Encoding: identity`). The resume offset, the size and the checksum
  then all count the same bytes.
- A file already in place is trusted by its size alone. It is not read.

Several files download at once, the largest first: `Options::downloads` of them (`--downloads`, or `downloads=` in
Python), and never more than `MAX_DOWNLOADS`, which is also the default. They run on threads of the fetch's own,
because a download waits on the network, not on a core. `Options::jobs` plays no part in a fetch.

## Resuming

A fetch keeps these files beside each unfinished download (an interrupted one leaves the first two):

| File                | Holds                                                                   |
| ------------------- | ----------------------------------------------------------------------- |
| `<file>.part`       | the bytes received so far                                               |
| `<file>.part.state` | the hashes of those bytes, and the `.part` file's size, times and inode |
| `<file>.part.lock`  | an advisory lock, held while a fetch runs; removed when it ends         |

A second fetch of the same file, while the first holds `<file>.part.lock`, fails with `Unrecognised` ("another fetch
is downloading it") and leaves the partial file alone. A file system without locks logs a warning once and goes on.

The state is small JSON: `{"hashes": {...}, "file": {...}}` (`State` in `crates/the-ingest/src/fetch/state.rs`). It
is saved when an attempt stops: the body ends, the connection breaks, or the fetch is cancelled. The `.part` file is
flushed to disk first. A state is saved only for a file larger than a mebibyte.

The next fetch then does this:

1. It restores the hashes from the state.
2. It reads only the end of the `.part` file that the state does not cover.
3. It asks the host for the rest with an HTTP range request.

What can go differently:

| Case                                                       | What happens                                               |
| ---------------------------------------------------------- | ---------------------------------------------------------- |
| the state is missing, torn, or older than the `.part` file | the `.part` file is read once in full; never a wrong hash  |
| the process was killed outright                            | no new state was saved, so the same full read              |
| the host ignores the range, or answers from another offset | the `.part` file is dropped; the file comes from its start |
| the `.part` file is longer than the published size         | it is dropped; the download starts over                    |
| a resumed file fails its checksum                          | one more download from the first byte, then an error       |

The last row covers a `.part` file left from an older version of the published file.

Both files are removed once the download is complete, checked and renamed.

## Failures and retries

A failure is one of two kinds (`Failure` in `crates/the-ingest/src/fetch/retry.rs`).

| Kind          | Examples                                                                                        | What the fetch does                |
| ------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------- |
| may pass      | a dropped connection, a silent host, a timeout, a `5xx`, `408` or `429` reply, a body cut short | retries, resuming where it stopped |
| will not pass | a `404`, a local disk error, more bytes than published                                          | fails that file at once            |

Retry rules (`Retry::run`):

- The pause doubles with each failure in a row: 2 s, 4 s, 8 s. A host may ask for a longer pause with `Retry-After`;
  it gets at most `PATIENCE`.
- A failure is final after `ATTEMPTS` attempts in a row that made no progress. "Progress" means the attempt added at
  least `PROGRESS` bytes past the most the file ever held.
- An attempt that made progress starts the count over. So a long download on a bad link goes on for as long as each
  attempt gets further.
- A host that goes silent in the middle of a reply is given up on after `STALL_TIMEOUT`. The attempt is then retried
  from where it stopped.

**Cancelling.** The cancel flag is checked before every read of a reply and during every pause. So Ctrl-C takes
effect at once while bytes arrive, and within `STALL_TIMEOUT` at the latest when a host is silent. Finished files
stay. Partial files resume next time.

One failed file does not hide the others. The fetch ends with `IngestError::Files`, which names every failed file
with its error. The files that arrived are kept.

One case cannot be detected. A file published with no size and no SHA-256, and served with no `content-length` and no
chunked encoding, ends only when the host closes the connection. A connection dropped early then looks like the end
of the file. OSF publishes both, so only a `Remote::Files` entry that gives neither runs this risk.

## What a fetch reports

`fetch` returns a `FetchSummary` (`crates/the-ingest/src/fetch/mod.rs`):

| Field         | Meaning                                                                                |
| ------------- | -------------------------------------------------------------------------------------- |
| `root`        | the source folder                                                                      |
| `files`       | every published file the adapter reads, sorted by path, each with its size and outcome |
| `downloaded`  | bytes of the files this run completed, a resumed file's earlier part included          |
| `transferred` | bytes this run received from the hosts                                                 |
| `leftovers`   | partial downloads that no file of this fetch will ever complete                        |
| `elapsed`     | wall time, listing included                                                            |

A file's outcome is one of three (`Fetched`):

| Outcome      | Meaning                                                          |
| ------------ | ---------------------------------------------------------------- |
| `present`    | it was already in the folder                                     |
| `downloaded` | it was downloaded now, from its first byte                       |
| `resumed`    | a `.part` file from an earlier run was completed, its bytes kept |

**`downloaded` and `transferred` differ on purpose.** `downloaded` counts the whole of each downloaded or resumed
file, the part that was already on disk included. `transferred` counts what came over the network in this run.

| Situation                                     | `transferred` compared with `downloaded` |
| --------------------------------------------- | ---------------------------------------- |
| every file downloaded in one go               | equal                                    |
| a file was resumed                            | less                                     |
| a host would not resume and sent a file again | more                                     |
| every file was already present                | both 0                                   |

**`leftovers`** are files named `*.part`, `*.part.state` or `*.part.state.tmp` that are still in the folders of the
fetched files when every file is in place. They belong to a file that is no longer published, or to one that was put
in place by hand. They are reported and logged as a warning. They are never removed: delete them yourself.

The command line prints one line of counts ("X added, Y received") and a line for the leftovers. Its JSON has
`transferred` and `leftovers`. The Python `FetchSummary` has both fields too ([Python](../guide/python.md)).

## Constants

| Constant           | Value   | Meaning                                                           |
| ------------------ | ------- | ----------------------------------------------------------------- |
| `MAX_DOWNLOADS`    | 6       | most downloads at once                                            |
| `ATTEMPTS`         | 4       | attempts in a row with no progress before a failure is final      |
| `PARTIAL`          | `.part` | suffix of a file being downloaded                                 |
| `CONNECT_TIMEOUT`  | 30 s    | longest wait to connect                                           |
| `RESPONSE_TIMEOUT` | 60 s    | longest wait for a reply's headers                                |
| `STALL_TIMEOUT`    | 60 s    | longest silence inside a reply                                    |
| `RETRY_BASE`       | 1 s     | half the first pause; pauses are 2 s, 4 s, 8 s                    |
| `PROGRESS`         | 1 MiB   | bytes an attempt must add to count as progress                    |
| `PATIENCE`         | 120 s   | longest pause a host may ask for                                  |
| `CHUNK`            | 1 MiB   | bytes gathered before one write and hash                          |
| `BLOCK`            | 1 MiB   | stretch hashed as one BLAKE3 subtree; a state covers whole blocks |
| `JOIN_HASHES`      | 256 KiB | smallest piece whose two hashes run side by side                  |
| `WRITE_EVERY`      | 250 ms  | longest a download gathers bytes before it writes them            |
| `MAX_PAGES`        | 10,000  | listing pages read at most; a bound, not a measurement            |

Where they are defined:

- `crates/the-ingest/src/fetch/mod.rs`: `MAX_DOWNLOADS`, `ATTEMPTS`, `PARTIAL`, `CONNECT_TIMEOUT`, `RESPONSE_TIMEOUT`
- `crates/the-ingest/src/fetch/retry.rs`: `STALL_TIMEOUT`, `RETRY_BASE`, `PROGRESS`, `PATIENCE`
- `crates/the-ingest/src/fetch/hashes.rs`: `CHUNK`, `BLOCK`, `JOIN_HASHES`
- `crates/the-ingest/src/fetch/download.rs`: `WRITE_EVERY`
- `crates/the-ingest/src/fetch/listing.rs`: `MAX_PAGES`

The doc example at the top of `crates/the-ingest/src/fetch/mod.rs` downloads a file from a local test host, then
fetches again and finds it in place.
