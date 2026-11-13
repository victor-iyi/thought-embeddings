# ZuCo: the digest and the rounding bound

Two questions about a ZuCo build, and how the code answers them:

1. **Did we read the file right?** A [digest](../../glossary.md#digest) of our parse is compared with a digest made by
   another reader of the same file.
2. **What did rounding lose?** ZuCo 2.0 stores doubles. THE-IR streams hold singles. The loss is bounded, counted
   and written down.

- [The parity check](#the-parity-check)
- [What the digest hashes](#what-the-digest-hashes)
- [Double to single: the rounding bound](#double-to-single-the-rounding-bound)
- [See it for a build](#see-it-for-a-build)

The corpora are on [ZuCo](README.md). The steps of a build are on [ZuCo pipeline](pipeline.md).

## The parity check

```mermaid
flowchart LR
  mat["results file (.mat)"] --> ours["our reader"] --> l2[("L2")] --> d1["digest()"]
  mat --> theirs["tools/parity: scipy or h5py"] --> d2["reference digest"]
  d1 --> cmp{"same hash and count, pattern by pattern?"}
  d2 --> cmp
```

The digest is defined on MATLAB values, not on bytes of a file. So any two readers that agree on every value agree
on every digest. The [independent reader](../../glossary.md#independent-reader) is scipy for ZuCo 1.0 and h5py for
ZuCo 2.0.

The rules of the comparison (`crates/the-adapter/src/parity/mod.rs`, `compare`):

- A pattern matches when both sides have it, with the same hash and the same count.
- The check passes only if every pattern matches **and** there is at least one. Comparing nothing proves nothing.
- Both digests are JSON with sorted keys, two-space indentation and a final newline (`to_json` in the same file).
  That is byte for byte what `tools/parity` writes.

## What the digest hashes

The code is `crates/the-data/src/zuco/digest/mod.rs`, `digest`.

Values are visited depth-first, in file order: struct elements column by column, fields in the struct's own order,
cell items column by column. Each value has a [path pattern](../../glossary.md#path-pattern), such as
`sentenceData.word.rawEEG{}`. Each pattern owns one BLAKE3 hasher and one count.

Two small encodings are used. $\mathrm{le}_{64}$ is a number as 8 little-endian bytes, and $\Vert$ joins bytes:

$$
\mathrm{dims}(d_1..d_k) = \mathrm{le}_{64}(k) \Vert \mathrm{le}_{64}(d_1) \Vert \cdots \Vert \mathrm{le}_{64}(d_k)
\qquad
\mathrm{tag}(c, d) = \mathrm{le}_{64}(|c|) \Vert c \Vert \mathrm{dims}(d)
$$

Here $c$ is a class name in ASCII and $d$ the value's dims. What each value feeds:

| Value                          | Feeds the hasher of | With these bytes                                                             |
| ------------------------------ | ------------------- | ---------------------------------------------------------------------------- |
| a struct or cell with elements | `<pattern>#dims`    | `dims(d)`. Its children then feed their own patterns.                        |
| any value with zero elements   | `<pattern>`         | `tag("empty", d)`                                                            |
| a zero-byte `[]`               | `<pattern>`         | `tag("empty", (1, 0))`                                                       |
| char                           | `<pattern>`         | `tag("char", d)`, the byte length of its UTF-8 text as `le64`, then the text |
| logical                        | `<pattern>`         | `tag("logical", d)`, then one byte per element, 0 or 1                       |
| numeric                        | `<pattern>`         | `tag(class, d)`, the real part, then the imaginary part if complex           |

Details:

- A zero-byte `[]` has no dims in the file. scipy loads it as `1 x 0`, so it is digested with those dims
  (`EMPTY_DIMS` in the same file).
- Char text is taken in column-major order. A lone surrogate becomes U+FFFD.
- Numbers are fed in the class's own type, little-endian, column-major.

The result, for each pattern $p$:

```math
\mathrm{digest}[p] = \big\{\
  \texttt{blake3}: \mathrm{hex}\,\mathrm{BLAKE3}(\text{bytes fed to } p),\ \
  \texttt{count}: \text{values fed to } p\
\big\}
```

How it runs:

- Each pattern has its own hasher, so the patterns are hashed side by side on the pool. The digest is the same for
  any number of threads.
- A value of 128 KiB or more is hashed on several threads (`PARALLEL_MIN`).
- A long value is fed in pieces of 4 MiB, with a cancel check between pieces (`PIECE`).

The spec has a version, `DIGEST_SPEC`, now 2. It is part of the digest's store key.

## Double to single: the rounding bound

THE-IR streams are `f32`. ZuCo 2.0's samples are `double`. So the lowering rounds each sample to the nearest
single (`crates/the-adapter/src/samples/mod.rs`, `to_f32_le`). The doubles stay in L2; nothing is lost from the
store.

How big can the error be? A single has a 24-bit significand. For a value $x$ in the normal range of `f32`, rounding
to nearest errs by at most half a step:

$$
\lvert x - \mathrm{fl}_{32}(x) \rvert \le 2^{\lfloor \log_2 \lvert x \rvert \rfloor - 24}
$$

EEG values are small, so their error is tiny. Gaze **timestamps** are not small: they are milliseconds on the
tracker's clock, in the millions. For a timestamp of $t$ ms:

| Timestamp $t$                       | Largest error | For scale                        |
| ----------------------------------- | ------------- | -------------------------------- |
| from $2^{22}$ ms (about 70 minutes) | 0.25 ms       |                                  |
| from $2^{23}$ ms                    | 0.5 ms        |                                  |
| from $2^{24}$ ms                    | 1 ms          |                                  |
| from $2^{25}$ ms                    | 2 ms          | one eye-tracker sample at 500 Hz |

The lowering does not hide this. It writes [omissions](../../glossary.md#omission) into each recording's provenance
(`crates/the-data/src/zuco/lower/omissions.rs`, `rounding_omissions`):

| Omission                               | Count                                                    | Present when                            |
| -------------------------------------- | -------------------------------------------------------- | --------------------------------------- |
| stream values rounded to single        | every EEG value written, and every gaze value            | the file is double precision            |
| gaze times whose rounding changes them | the times that changed; the text names the largest error | there is a gaze stream and an error > 0 |

- The first is **counted, not measured**. It says how many values were rounded, not how large the error was.
- The second is **measured**, by `rounding_loss_column` in the same `samples` file. Its error is named by the next
  power of two at or above the largest change. So recordings at the same magnitude share one omission text, and a
  summary over recordings has one line per magnitude.
- A ZuCo 1.0 recording has neither. Its samples are already single.

The gaze **rate** is not affected. It is measured from the time column at full precision, before any rounding
(`crates/the-data/src/zuco/lower/streams/mod.rs`, `scan_gaze`).

## See it for a build

The numbers above are bounds. To see what a real build recorded, build the dataset, then read it back:

```sh
cargo run -p the-cli -- ingest build --dataset zuco2    # parse, lower and pin
cargo run -p the-cli -- ingest verify --dataset zuco2   # the parity check, for every file
```

Each recording's `recording.json` lists its omissions under `provenance.omissions`, each with a `count` and a
`what`.

To check every sample of every recording against L2 (a double must equal L2's value rounded to single, bit for
bit):

```sh
cargo run --release -p the-data --example ir_matches_l2 -- zuco2
```

To watch one file's parity check pattern by pattern, with no data needed:

```sh
cargo run -p the-data --example zuco_parity
```
