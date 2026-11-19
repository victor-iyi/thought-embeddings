# Configuration: folders, variables and `.env`

Where thought-embeddings reads and writes, and how to move each folder. The commands themselves are in
[Usage](usage.md).

- [The folders](#the-folders)
- [Which setting wins](#which-setting-wins)
- [The `.env` file](#the-env-file)
- [Other variables](#other-variables)

## The folders

Everything lives under `res/` in the [workspace](../glossary.md#workspace). Git ignores `res/`.

```text
res/
├── data/<id>/     source files of one dataset, read only
├── parity/<id>/   reference digests from the independent reader
├── store/         every artifact
└── tmp/           scratch folders of examples and tests, removed when they end
```

Each folder can be moved with a variable or a flag:

| Folder            | Holds                                                    | Variable           | Flag       |
| ----------------- | -------------------------------------------------------- | ------------------ | ---------- |
| `res/data/<id>`   | a dataset's [source files](../glossary.md#source-file)   | `THE_DATA`         | `--source` |
| `res/parity/<id>` | its [reference digests](../glossary.md#reference-digest) | `THE_PARITY`       | `--parity` |
| `res/store`       | the local [store](../glossary.md#store)                  | `THE_STORE`        | `--store`  |
| none by default   | the [remote tier](../glossary.md#tier-remote)            | `THE_STORE_REMOTE` | `--remote` |

Four rules:

- `THE_DATA` and `THE_PARITY` name the **parent** folder. The dataset id is added: `$THE_DATA/zuco1`.
- `--source` and `--parity` name the dataset's own folder, with no id added.
- A variable must hold an absolute path. A relative one is refused.
- Outside a workspace there is no default store. Pass `--store` or set `THE_STORE`.

The code: `crates/the-ingest/src/location/mod.rs` (`default_source`, `default_parity`) and
`crates/the-store/src/location.rs` (`default_root`).

## Which setting wins

```mermaid
flowchart LR
  flag["command-line flag"] --> shell["shell variable"] --> env[".env file"] --> default["res/ in the workspace"]
```

Read it left to right: the first one that is set is used.

## The `.env` file

A file named `.env` at the workspace root gives defaults for the `THE_*` variables. Git ignores it.

```sh
# .env
THE_DATA="/Volumes/External/thought-embeddings/data"   # holds zuco1/, zuco2/, ...
```

| Rule                     | Detail                                                             |
| ------------------------ | ------------------------------------------------------------------ |
| The shell wins           | A variable the shell set, and that is not empty, is never replaced |
| Only `THE_*` names count | Any other line is ignored, except to fill a later `${NAME}`        |
| A bad file stops the run | A line that is not `NAME=value` is an error, even for `the --help` |
| It can be turned off     | Set `THE_NO_DOTENV` to anything but the empty string               |

A variable of another program, such as `NO_COLOR` or `RAYON_NUM_THREADS`, belongs in the shell, not in this file.

Who reads the file:

| Program                                     | Reads `.env`? | How                                               |
| ------------------------------------------- | ------------- | ------------------------------------------------- |
| the `the` binary                            | yes           | in place; it never changes its own environment    |
| Python, `import the`                        | yes           | copies the values into `os.environ`               |
| Rust examples of the `the` crate            | yes           | through `the::open_store` and `the::dotenv::load` |
| a Rust program that calls `the::open_store` | yes           | the same call the examples make                   |
| other Rust examples and library calls       | no            | export the variable in the shell first            |

The rules are in `crates/the/src/dotenv.rs`. Tests that run the binary or import the package set `THE_NO_DOTENV=1`,
so a developer's file never reaches them.

## Other variables

| Variable           | Read by                            | Effect                                                          |
| ------------------ | ---------------------------------- | --------------------------------------------------------------- |
| `THE_LOG`          | the binary, the Python package     | log filter, such as `the_ingest=trace`; wins over `-v` and `-q` |
| `THE_NO_DOTENV`    | the binary, the Python package     | turns the `.env` file off                                       |
| `THE_DEVICE`       | the binary, the Python package     | the device a run uses when no `--device` or `exec.device` names one (`auto`, `flex`, `metal`, `cuda:1`) |
| `THE_HF_TOKEN`     | `the models fetch`, `the.models`   | the access token for a gated model on the model hub                 |
| `THE_HF_ENDPOINT`  | `the models fetch`, `the.models`   | another hub address, such as a mirror or a local test server    |
| `THE_DASH_BIND`    | `the dash`, `the.dash.serve`       | the address the dashboard binds, when `--bind` is not given     |
| `THE_ZTE_ROOT`     | `tools/baseline/profile_python.py` | where the Python `zte` repository is                            |
| `THE_NUMPY_PYTHON` | one ignored test of `the-store`    | a Python with NumPy, to check the NPY files                     |
