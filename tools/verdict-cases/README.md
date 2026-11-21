# tools/verdict-cases

Writes the `.npz` fixtures that `the-verdict`'s tests read. It needs numpy and the standard library only, and it
downloads nothing.

| File              | What it does                                                                         |
| ----------------- | ------------------------------------------------------------------------------------ |
| `generate.py`     | The command line: writes the two cases and the two reader archives                   |
| `cases.py`        | The synthetic cases: the recipe (`Spec`), the seed, the construction and the layout  |
| `npz_fixtures.py` | The two archives the `.npz` reader is tested on, as literal values                   |

## Run

```sh
uv run --no-sync --project bindings/python python tools/verdict-cases/generate.py
```

It writes into `crates/the-verdict/tests/fixtures` (`--out DIR` writes elsewhere) and prints each file:

| File                    | Written with             |
| ----------------------- | ------------------------ |
| `cases/case-main.npz`   | `np.savez_compressed`    |
| `cases/case-ties.npz`   | `np.savez_compressed`    |
| `npz/readings.npz`      | `np.savez_compressed`    |
| `npz/stored.npz`        | `np.savez`               |

A zip records the time it was written, so two runs give different bytes. Tests compare arrays (names, dtypes,
shapes and values), never bytes.

## The two cases

Each case is the readings archive `the embed` writes (`embeddings`, `subject`, `task`, `sentence_idx`, `n_words`,
`content_id`), plus `word_pieces` and a text table (`text_content_id`, `text_vectors`, `text_word_pieces`,
`text_n_words_median`). A reading's embedding is its text's vector plus a subject offset plus noise.

| Case   | Subjects | Texts | Width | Seed       | Made to                               |
| ------ | -------- | ----- | ----- | ---------- | ------------------------------------- |
| `main` | 6        | 40    | 16    | 20261114   | look like a real sweep                |
| `ties` | 3        | 14    | 3     | 20261115   | tie a lot: embeddings are rounded to integers |

Both cases also hold, on purpose:

- **Twin texts.** Texts 3 and 11, and texts 5 and 8, share a vector, a length and their piece counts. So the text
  gallery, the length floor and the signature floors see exact ties.
- **Planted duplicates.** Seven readings are exact copies of others: three across subjects and texts, two across
  subjects on one text, two within a subject across texts.
- **Missing readings.** A subject skips a text with probability 0.1 (`main`) or 0.15 (`ties`). The last text is
  read by the first subject only, so that query has no positive and must be excluded and counted. The text before
  it is read by two subjects only.
- **Word counts that drift.** A reading's word count is its text's count, now and then one more or one less (3 to 20
  words), so a text's median length can fall between two counts.
- **Length collisions.** At least two texts share a length, or the generator stops.

`content_id` is never 0: 0 means "no stimulus" to Verdict's readings.

## The two reader archives

Both hold six readings by three subjects (`ZAB`, `ZDM`, `ZGW`) of two texts, plus one array for each remaining dtype
the reader decodes (`flags` bool, `weights` float64, `small` uint16, a 0-d `scalar` int32).

- `readings.npz` (deflated members) has `content_id`: it reads as readings with piece counts.
- `stored.npz` (stored members) has no `content_id`: it proves stored members read, and that an archive which
  cannot say which readings share a text is refused.
