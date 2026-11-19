# Data and the store

Getting a dataset in, and looking after the store. The rest of the commands are in [Usage](usage.md).

- [Data: fetch, build, verify](#data-fetch-build-verify)
- [The store](#the-store)

## Data: fetch, build, verify

Each [dataset](../glossary.md#dataset) has one id. `the datasets` lists them. Two are implemented today: `zuco1`
(ZuCo 1.0) and `zuco2` (ZuCo 2.0). Each is tens of gigabytes; ZuCo 2.0's 36 files are 67.3 GB
(`datasets/registry.toml`, the `size` field of `zuco2`).

```mermaid
flowchart LR
  fetch["the ingest fetch"] --> data["res/data/&lt;id&gt;"]
  data --> build["the ingest build"] --> store[("res/store<br/>native parse + THE-IR, pinned")]
  parity["tools/parity"] --> digests["res/parity/&lt;id&gt;"]
  store --> verify["the ingest verify"]
  digests --> verify
```

```sh
the ingest fetch  --dataset zuco2          # download into res/data/zuco2
the ingest build  --dataset zuco2          # parse, lower to THE-IR, index, pin
the ingest build  --dataset zuco2 --fetch  # both in one step
the ingest status --dataset zuco2          # what is built: sources, native artifact, parity
```

What to know:

- `--dataset` defaults to `zuco1`. `status` without it shows every implemented dataset.
- **Fetch** downloads several files at once (`--downloads N`, at most 6, which is also the default; `build --fetch`
  takes it too). It resumes a partial file and checks each file's checksum. It prints two byte counts. "Added" is
  the size of the files it completed, a resumed file's earlier part included. "Received" is what came from the hosts.
  It also lists leftover partial files that no download will complete; it never removes them.
- **Build** reads each source file once. It [parses](../glossary.md#native-parse) it, [lowers](../glossary.md#lowering)
  it to THE-IR, then writes the indexes and [pins](../glossary.md#pin) them. `the ingest parse` is another name for it.
- A second build on unchanged files does no work: every step is found in the store.
- `--jobs N` sets how many files a build or a verify works on at once. The default is the number of cores, or fewer
  on a machine with little memory. A fetch takes `--downloads` (`--jobs` is still accepted there as its old name).
- If the files are already on disk, point `--source DIR` at them.

**Verify** compares our parse with an [independent reader](../glossary.md#independent-reader): scipy for ZuCo 1.0,
h5py for ZuCo 2.0. First write the reference digests, once. Then check:

```sh
uv run --project tools/parity python -m parity res/data/zuco2/'Matlab files'/*.mat --dataset zuco2
the ingest verify --dataset zuco2
```

- The Python tool writes into `res/parity/<id>` unless `--out` says otherwise. It skips files it already digested;
  `--force` does them again. `--jobs N` digests N files at once.
- `the ingest verify` fails if any file has no reference digest. `--allow-missing` lets it pass; the dataset then
  stays unverified. It also fails if any file's parity failed, in this run or an earlier one.
- A second verify digests nothing: each digest is in the store.

**Inspect** one file without building it:

```sh
the ingest probe <file.mat>   # every field path with its classes, storage types, dims and counts
```

`probe` reads MAT v5 files. It refuses a v7.3 file and says so.

The engine behind these commands is described in [The ingest engine](../ingest/README.md).

## The store

```sh
the store status                   # artifacts, bytes, pins, stale staging, quarantine, remote tier
the store ls                       # every artifact: key, size, kind
the store verify [KEY] [--force]   # check artifacts against their manifests; all of them without a KEY
the store pins                     # list the pins
the store pin NAME KEY             # keep an artifact, and its inputs, through gc
the store unpin NAME
the store gc [--apply]             # report what no pin reaches; --apply removes it
the store push --remote DIR        # copy local artifacts the remote tier lacks
```

- `KEY` is a whole key (64 hexadecimal characters) or its first 4 or more, as long as they name one artifact
  (`crates/the-cli/src/store/key.rs`, `KeyArg`).
- `verify` trusts a file whose [stamp](../glossary.md#stamp) still matches. `--force` hashes every file. It checks every
  artifact on every core, then exits with status 1 if any failed.
- `gc` only reports unless you pass `--apply`. `--staging-hours N` sets how old a leftover staging folder or a
  quarantined artifact must be before it counts as stale (default 24; 0 means all of them).
- `push` needs a remote tier: `--remote DIR` or `THE_STORE_REMOTE`.

How the store works is in [The store](../store/README.md).
