# Cost

How big a model is, and how much work one batch is, from closed forms alone. Nothing is built and no device is
opened. The forms are in `crates/the-nn/src/cost.rs`.

## The unit

A **multiply-add** (MAC) is one multiply and one add of a matrix product, a convolution or an attention product. It
is two FLOPs. A norm, an activation, a softmax and the weighting of a pool are counted apart as **element
operations**, one per value written. Left out of both: bias additions, the attention scale, the rotary turn, the fit
and the projection's gains.

A training step costs three times the forward pass, by convention (`Cost::train`).

## The forms

Write `d` for a stack's width, `f = 4d` for its feed-forward width, `n` for tokens in a window and `L` for words in a
reading.

| Quantity | Closed form |
| --- | --- |
| parameters of one block | `4 d^2 + 2 d f + f + 9 d` (`q, k, v, o` with biases; two feed-forward maps; two norms) |
| linear MACs of one block over `n` tokens | `n (4 d^2 + 2 d f)` |
| attention MACs of one block over `n` tokens | `2 n^2 d` (the scores and their use) |
| element operations of one block | `2 n d + heads n^2 + n f` (two norms, the softmax, the activation) |

The attention term is the only one quadratic in length. Every other term is linear.

### Parameters by module

| Module | Parameters |
| --- | --- |
| projection | `(l + 1) + H K` for degree `l`, `H = (l + 1)^2` functions, `K` filters |
| stem | `K k d_t + 3 d_t` for kernel `k` |
| temporal stack | `N_t * block(d_t, f_t) + 2 d_t` |
| word pool | `(d_t + 1) + (d_t d_w + d_w)` |
| word stack | `N_w * block(d_w, f_w) + 2 d_w` |
| sentence pool | `d_w + 1` |
| head | `d_w p + p + p d_e + d_e` for hidden width `p` and text width `d_e` |

### MACs

| Stage | Per | Closed form |
| --- | --- | --- |
| the step's filters `A` | step | `C H K` |
| projection | window of `T` samples | `C K T` |
| stem | window | `K k d_t n`, with `n = ceil(T / s)` |
| temporal blocks | window | `N_t` blocks of the two block forms above |
| word pool | window | `n d_t + d_t d_w` |
| word blocks | reading | `N_w` blocks over `L` words |
| sentence pool and head | reading | `L d_w + d_w p + p d_e` |

## The default encoder

`cargo run -p the-nn --example cost` prints every number below from the closed forms (`crates/the-nn/examples/cost.rs`).
The text width is E5's, `d_e = 768`; channels are 105.

```text
module             parameters
projection               1575
stem                    51392
temporal               100096
word_pool               16705
words                 3159552
sentence_pool             257
head                   525568
total                 3855145
```

Per window, at three synthetic lengths (the default policy's median, 99th percentile and longest):

```text
 samples  tokens   projection         stem  blocks linear    blocks quad      pool    total MACs  quadratic
     121      31       406560      1587200        3047424         246016     18368       5305568       4.6%
     318      80      1068480      4096000        7864320        1638400     21504      14688704      11.2%
     770     193      2587200      9881600       18972672        9535744     28736      41005952      23.3%
```

Per reading, at three word counts:

```text
   words      blocks linear    blocks quad  pool and head    total MACs  quadratic
      11       34603008         247808         527104      35377920       0.7%
      28       88080384        1605632         531456      90217472       1.8%
      37      116391936        2803712         533760     119729408       2.3%
```

And one whole step of 128 readings of 11 words, every word 121 samples:

```text
11998778144 forward MACs (164640 of them the step's filters), 35996334432 training MACs, 76322816 element operations
```

What the numbers say:

- Most of the parameters are in the word stack (3,159,552 of 3,855,145). Most of the work is in the per-window stages
  (projection, stem, temporal blocks, word pool), because they run once per window and a reading has many windows.
- The quadratic share grows with length: 4.6% of a median window and 23.3% of the longest. For a reading it stays
  small, because a reading has few words.
- This is why windows are padded to a few rungs and not to the longest ([Shapes](../compute/shapes.md)). Padded tokens
  cost the same MACs as real ones, since the work is dense and a masked key is computed and then discarded.

## Held to the modules

A closed form that drifts is worse than none. Two tests hold these:

- The parameter counts are held to the built Burn modules (`crates/the-nn/tests/counts.rs`).
- The multiply-adds are held to the plain-Rust oracle's counters
  ([Kernels](../compute/kernels.md)). The oracle counts dense work, so a count depends on shapes alone, never on a
  mask.

The element operations follow the same conventions, but no independent count checks the legacy arm's, so quote those as
estimates ([The legacy arm](legacy.md)).

## Ask for yours

Python prints the same from a recipe: `encoder_cost.py` (`bindings/python/examples/encoder_cost.py`), listed in
[Examples](../guide/examples.md).
