# THE-IR: rules and versions

This page lists the rules every THE-IR [artifact](../glossary.md#artifact) keeps, what happens when the layout
changes, and the errors a caller can get. Read [THE-IR](README.md) first for the ideas.

- [Who checks the rules](#who-checks-the-rules)
- [The rules of a recording](#the-rules-of-a-recording)
- [The rules of a text table](#the-rules-of-a-text-table)
- [The rules of a dataset](#the-rules-of-a-dataset)
- [The same on one thread as on many](#the-same-on-one-thread-as-on-many)
- [Versions](#versions)
- [Errors](#errors)

## Who checks the rules

Every rule is checked twice.

1. **The writer** refuses anything that would break a rule, at the call that adds it.
2. **The reader** checks every rule again, once, when a recording or a dataset is opened.

So a file that was changed by hand, or written by another tool, cannot reach an accessor. After a successful open,
code can index a row without checking it.

```mermaid
flowchart LR
  adapter["adapter"] -->|"add_stream, add_event, ..."| writer["RecordingWriter<br/>refuses a broken rule"]
  writer -->|"finish"| files["files in the store"]
  files -->|"Recording::open"| reader["Recording<br/>checks every rule once"]
  reader --> use["accessors return slices"]
```

The rules both sides share are in one file, `crates/the-ir/src/recording/rules.rs`. The reader's checks are in
`crates/the-ir/src/recording/reader/check.rs`.

## The rules of a recording

`Recording::open` returns `IrError::Invalid` for the first rule below that fails
(`crates/the-ir/src/recording/reader/mod.rs`, `Recording::open`).

**Streams and features**

| Rule                                                      | Why                            |
| --------------------------------------------------------- | ------------------------------ |
| a stream name is unique and made of `a`-`z`, `0`-`9`, `_` | the name becomes a folder name |
| a stream's rate is finite and above 0                     | time is computed from it       |
| a stream has at least one channel                         | a row must hold something      |
| a feature name is not empty and is unique                 | a feature is found by its name |

**Parts and spans**

| Rule                                                               | Why                                        |
| ------------------------------------------------------------------ | ------------------------------------------ |
| each part is f32 with the shape `recording.json` declares          | samples are read as f32 rows               |
| a span has at least one row and lies inside its part               | a span is a slice of a part                |
| spans come in (part, row) order and never overlap                  | one row belongs to at most one span        |
| a span's start time is -1 (unknown) or not negative                | time counts from the recording's start     |
| the number of spans and their total rows equal the stream's counts | the description must agree with the tables |

**Events**

| Rule                                                             | Why                                          |
| ---------------------------------------------------------------- | -------------------------------------------- |
| the kind, timing and role codes are known                        | a code is turned back into an enum           |
| a parent is an earlier row                                       | the tree can be walked without loops         |
| a parent is of a kind that may enclose the event                 | a fixation sits on a word, not on a sentence |
| every text an event names is in the recording's text table       | an id must lead to a text                    |
| an event's `word` is a word-level text                           | a word is a word                             |
| the word index is -1 or fits in `u32`; the ordinal fits in `u32` | the writer takes both as `u32`               |
| `event_texts.npy` has one row per event                          | the two tables are read row for row          |

**Extents, features and counts**

| Rule                                                                    | Why                                        |
| ----------------------------------------------------------------------- | ------------------------------------------ |
| an extent names an event, a stream and a span that exist                | each is used as an index                   |
| an extent has at least one row and ends inside its span                 | it must not read the next span's samples   |
| `features.npy` is f32 with one row per event and one column per feature | values are read by event row               |
| the counts in `recording.json` equal what the tables hold               | a summary read from the JSON alone is true |

The writer adds two rules of its own (`crates/the-ir/src/recording/writer/mod.rs`, `RecordingWriter::finish`):

- every stream has at least one span;
- no span is left begun and unfinished.

## The rules of a text table

A text table is the pair `text/units.npy` and `text/bytes.npy`. `TextTable::read` checks every unit
(`crates/the-ir/src/text/table/mapped.rs`, `check_unit`):

| Rule                                             | Why                                             |
| ------------------------------------------------ | ----------------------------------------------- |
| ids are in strictly rising order                 | no row is repeated; a lookup is a binary search |
| a unit's byte range lies inside `text/bytes.npy` | the text is a slice of the bytes                |
| the bytes are valid UTF-8                        | a text is a string                              |
| the level code is known                          | a code is turned back into a level              |
| the text is not empty                            | no stimulus is nothing                          |
| the text is stored normalised                    | one text has one stored form                    |
| the id is the hash of the level and the text     | an id cannot name the wrong text                |

Two tables with the same units write the same bytes, because units are stored in id order.

A table that was read keeps its two files mapped. Those files must not be rewritten while the table, a clone of it,
or the `Recording` or `Dataset` that holds it is alive. Files in a store never are. `TextTable::write` refuses to
write over files that a table from the same read still maps (`crates/the-ir/src/text/table/mod.rs`, `TextTable`,
method `write`).

Adding a text can fail in two ways (method `insert` of the same type):

- the text is empty once normalised: `IrError::Invalid`;
- another text, or the same text at another level, already has the id: `IrError::Collision`.

## The rules of a dataset

`Dataset::open` checks (`crates/the-ir/src/dataset/reader.rs`, `Dataset::open`):

- `dataset.json` was written by this IR version;
- the merged text table passes the text rules above;
- the texts per level equal the counts in the index.

`Dataset::recording` then checks each recording in full when it opens it. That is true even though the index was
built from a recording that passed.

The builder refuses (`crates/the-ir/src/dataset/builder.rs`, `DatasetBuilder::add_scan` and
`DatasetBuilder::finish`):

| Refused                                        | Error                |
| ---------------------------------------------- | -------------------- |
| a recording of another dataset than the card's | `IrError::Invalid`   |
| two recordings with the same identity          | `IrError::Invalid`   |
| more than 65,536 distinct subjects             | `IrError::Invalid`   |
| texts that collide with texts already merged   | `IrError::Collision` |
| a dataset with no recording                    | `IrError::Invalid`   |

In the index, recordings are sorted by subject, session, task and run. Subjects, tasks and capabilities are sorted
too.

## The same on one thread as on many

Large tables are checked and counted on every core ([THE-IR: writing and reading](reader.md#what-an-open-costs)). The
answer does not depend on the number of threads:

- A check reports the lowest failing row, whichever core found it first
  (`crates/the-ir/src/tables.rs`, `first_failure`).
- Counts are whole numbers, so their sum is the same in any order
  (`crates/the-ir/src/recording/meta.rs`, `RecordingCounts`).
- The index is the same whatever order recordings were scanned in. It depends only on the order they are added in.

## Versions

The layout has one version number: `IR_VERSION`, now 3 (`crates/the-ir/src/layout/mod.rs`, `IR_VERSION`).

| Where the version is                               | What it does there                                                        |
| -------------------------------------------------- | ------------------------------------------------------------------------- |
| `recording.json` and `dataset.json` (`ir_version`) | says which layout the files have                                          |
| the recipe of every recording and dataset index    | changes the [key](../glossary.md#key), so a new version is a new artifact |

The recipes are built in `crates/the-ingest/src/engine/recipes.rs` (`lowering_recipe`) and
`crates/the-ingest/src/engine/publish.rs`.

What this means in practice:

- **A reader refuses any other version.** `Recording::open`, `RecordingMeta::read`, `Dataset::open` and
  `DatasetIndex::read` return `IrError::Version`. An old artifact is never reinterpreted.
- **A new version lowers again.** The key of every recording changes with the version. The next
  `the ingest build` finds no artifact under the new keys, so it lowers each recording again from its source. The
  old artifacts stay in the store until they are collected.

Three other numbers change artifacts in the same way:

| Number                 | Where                                                        | A change means                |
| ---------------------- | ------------------------------------------------------------ | ----------------------------- |
| the adapter's version  | `Provenance::adapter_version` and the card                   | that dataset is lowered again |
| the content id context | `CONTENT_CONTEXT` in `crates/the-ir/src/text/content/mod.rs` | every content id changes      |
| a view's version       | such as `EPOCHS_VERSION` ([Views](../views/README.md))       | that view is built again      |

## Errors

Every failure of this crate is an `IrError` (`crates/the-ir/src/error.rs`). Each variant says where it happened.

| Variant     | Means                                                                          |
| ----------- | ------------------------------------------------------------------------------ |
| `Store`     | the store failed: an NPY file could not be written, mapped or read as its type |
| `Io`        | a file or folder operation failed; the path is named                           |
| `Json`      | `recording.json` or `dataset.json` could not be parsed or written              |
| `Invalid`   | a writer was asked for something THE-IR cannot hold, or a file breaks a rule   |
| `Version`   | the artifact was written by another IR version                                 |
| `Collision` | two different texts, or one text at two levels, have the same content id       |
| `Lost`      | a pin names an artifact the store no longer holds                              |

`Lost` is different from "never built". `Dataset::pinned` returns `Ok(None)` when there is no pin at all, and
`IrError::Lost` when the pin exists but its artifact is gone.

The tests that change stored files by hand and expect each refusal are in `crates/the-ir/tests/tamper.rs`.
