# Datasets in THE-IR from Python

A built dataset reads back as an `ir.Dataset`, and each recording of it as an `ir.Recording`. This page shows how to
read them. The Rust side is in [THE-IR: writing and reading](api.md).

```python
import the
from the import ir

store = the.Store()
zuco = the.ingest.build(store, 'zuco1')  # parse, lower, index, pin; fetch=True downloads first
print(sorted(zuco.capabilities))
print(zuco.missing(['neural.word_onset | neural.fixation']))  # what an experiment needs and this lacks

recording = zuco.recording(0)

for event, samples in recording.epochs('fixation', 'eeg'):
    ...  # (rows, channels) float32 views into the store

texts = zuco.texts()  # content id -> (level, text)
assert ir.dataset(store, 'zuco1') == zuco  # read back without building
```

Every table is an NPY file (`events()`, `extents()`, `spans(stream)`, `part(stream, k)`, `features()`, ...). It is
mapped read-only and checked by Rust when the recording opens. Codes index `EVENT_KINDS`, `LEVELS`, `TIMINGS` and
`ROLES`. A stream's `kind` is one of `STREAM_KINDS`. The dtype and shape of each reader are in
[Python](../guide/python.md#what-comes-back-as-an-array).

## One event at a time

To read one event instead of every event of a kind:

| Call                             | Gives                                                                  |
| -------------------------------- | ---------------------------------------------------------------------- |
| `recording.epoch(event, stream)` | the event's samples in that stream, or `None`                          |
| `recording.children(event)`      | the events it is the parent of: a sentence's words, a word's fixations |
| `recording.text(event)`          | the content id of what it presents; look it up in `texts`              |

`zuco.recording(i)` returns the same object while you still hold it. So a recording is checked and mapped once.

## Mistakes

| Mistake                     | Raises       |
| --------------------------- | ------------ |
| unknown stream              | `KeyError`   |
| unknown event kind          | `ValueError` |
| event row outside the table | `IndexError` |
| artifact fails its checks   | `IrError`    |
