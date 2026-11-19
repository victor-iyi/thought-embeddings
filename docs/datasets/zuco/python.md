# The ZuCo corpora's native parse from Python

`the.data` gives Python the native artifacts of the two ZuCo corpora, the [L2 layout](l2.md) each file parses into.

```python
import the
from the.data import zuco1

corpus = zuco1.parse(the.Store())  # built once, ever
file = corpus.file('ZAB', 'NR')
eeg = file.eeg()  # (rows, 105) float32 numpy.memmap
sentence = file.sentence_eeg(0)  # a plain array that views eeg: no copy
segment = file.segment_eeg(12)  # one fixation's (T, 105) EEG, or None
```

`zuco1.corpus(store)` reads without building. `zuco2` is the same for ZuCo 2.0, with `float64` arrays. Every `L2File`
method and constant is in [Python](../../guide/python.md#the-zuco-readers-datazuco-zuco1-zuco2).
