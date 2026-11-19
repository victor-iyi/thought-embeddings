# ZuCo: one file, end to end

This page follows one ZuCo results file through a build: read, parsed into L2, verified, lowered into a recording
and checked. Then it lists what the store keys of those artifacts are made of. The corpora themselves are on
[ZuCo](README.md).

- [One file, end to end](#one-file-end-to-end)
- [What keys the artifacts](#what-keys-the-artifacts)

## One file, end to end

```mermaid
flowchart LR
  file["results&lt;S&gt;_&lt;T&gt;.mat"] --> read{"Corpus.read"}
  read -->|"zuco1"| v5["MAT v5 reader"]
  read -->|"zuco2"| v73["MAT v7.3 reader"]
  v5 --> ws["write_sentences"]
  v73 --> ws
  ws --> l2[("L2 artifact")]
  l2 --> dg["digest"] --> cmp["compare"]
  ref["tools/parity: scipy or h5py"] --> cmp
  l2 --> low["lower_file"] --> rec[("recording")]
  rec --> chk["check_recording"]
  l2 --> chk
```

**1. Read.** Both readers hand over the root struct array one sentence at a time. One loop,
`write_sentences` in `crates/the-data/src/zuco/writer/mod.rs`, writes every sentence into L2.

- The loop runs on `the_adapter::ahead`. On a pool of two or more threads the next sentence is decoded while the
  current one is written. One more sentence is in memory then. The bytes written are the same either way.
- A file must hold `sentenceData` and nothing else. A file with another variable, with `sentenceData` twice, or
  without it is refused: L2 would not keep the rest.
- A file whose `sentenceData` has no sentences is fine. It parses to an L2 of no rows and lowers to an empty
  recording.

**2. Order.** A MAT v5 file is always read once, front to back. A MAT v7.3 file is HDF5, which is read by address,
so its reader can choose. `Corpus` chooses in its `Native::parse` (`crates/the-data/src/zuco/adapter/mod.rs`,
`ReadOrder`):

| The source is                           | Order                  | Why                                        |
| --------------------------------------- | ---------------------- | ------------------------------------------ |
| being [fingerprinted] in this same pass | `ReadOrder::FileOrder` | the fingerprint needs every byte, in order |
| already fingerprinted                   | `ReadOrder::ByAddress` | fewer bytes are read                       |

[fingerprinted]: ../glossary.md#fingerprint

The L2 written is the same in either order. More in
[the v7.3 reader page](../../formats/mat-v73-hdf5/reader.md).

**3. L2.** [L2](../../glossary.md#l2) keeps everything: every value of every field, with its class, storage type,
dims and presence. See [ZuCo L2](l2.md).

**4. Verify.** `digest` hashes L2 one [path pattern](../../glossary.md#path-pattern) at a time. The result is compared
with the digest `tools/parity` made from the same `.mat` file with another reader. See
[ZuCo parity](parity.md).

**5. Lower.** `lower_file` in `crates/the-data/src/zuco/lower/mod.rs` writes one THE-IR recording:

| In the file                      | In the recording                                                          |
| -------------------------------- | ------------------------------------------------------------------------- |
| a sentence's EEG                 | kept whole, as a span of the `eeg` stream                                 |
| a fixation's EEG, a slice        | a view into its sentence's span: no samples are stored again              |
| a fixation's EEG, a prefix slice | two extents: its head in its buffer's span, its tail in a span of its own |
| a fixation's EEG, own            | a span of its own                                                         |
| eye tracking                     | the `gaze` stream, when the tracker's rate could be measured              |
| sentences, words, fixations      | events                                                                    |
| word measures                    | features of word events                                                   |

- `single` sample columns (ZuCo 1.0) are adopted as stream parts. Their bytes and hashes are reused.
- `double` ones (ZuCo 2.0) are rounded to `f32` in batches of at most 2,097,152 values, on the pool. The rounding is
  counted among the recording's omissions ([ZuCo parity](parity.md#double-to-single-the-rounding-bound)).
- Texts and word measures come from the small frame of value blocks alone. The bulk frame is never decompressed.
- Everything left out of the recording is counted, with a reason, in its provenance. A word struct without fields
  gives no word events and is counted as "word structs without fields: no word events".

**6. Check.** `check_recording` in `crates/the-data/src/zuco/check.rs` compares every sample of a recording with the
value L2 holds for it. It shares no code with the lowering. A single must match bit for bit; a double must match
after rounding to the nearest single. `checked` in the same file keeps the result in the store, so a second run reads
no sample.

## What keys the artifacts

Each row below is part of a store [key](../../glossary.md#key). Change a name, a version or a parameter, and the
artifacts are made again under new keys.

| Stage        | Producer name            | Version               | Parameters                         | Kind            |
| ------------ | ------------------------ | --------------------- | ---------------------------------- | --------------- |
| native parse | `the-data/{id}-l2`       | 2 (`LAYOUT_VERSION`)  | see below                          | `{id}.l2`       |
| digest       | `the-data/{id}-digest`   | 2 (`DIGEST_SPEC`)     | none                               | `ingest.digest` |
| lowering     | `the-data/{id}-lower`    | 5 (`ADAPTER_VERSION`) | `{"montage": <hash of the table>}` | `ir.recording`  |
| check        | `the-data/zuco-ir-check` | 1 (`CHECK_VERSION`)   | none; its inputs are the two keys  | `zuco.ir-check` |

- **Native parameters.** ZuCo 1.0: `{"layout":2}`. ZuCo 2.0: `{"layout":2,"precision":"double"}`. ZuCo 1.0 leaves
  `precision` out on purpose. Its recipe is older than the field, and naming `single` would re-key and re-parse
  all of its L2.
- **The montage hash** is the BLAKE3 of the channel table, `crates/the-data/src/zuco/chanlocs.csv`
  (`crates/the-data/src/zuco/montage.rs`, `table_hash`). Today
  it is `997096790fb67bae1a37f8f65e6d8100513b45cb072e007d83e2da787c740850`. A corrected table re-lowers every
  recording, whatever the version says.
- **The check** is keyed by the recording's key and the L2's key, in that order.
- **A test pins the first three rows**:
  `the_producer_names_versions_and_params_of_both_corpora_are_the_ones_their_artifacts_are_keyed_by` in
  `crates/the-data/src/zuco/adapter/tests.rs`. A change must be a deliberate edit of that test.

Each key also carries the dependency closure of `the-data`. What else re-keys is in
[Re-keying](../../design/rekeying.md).
