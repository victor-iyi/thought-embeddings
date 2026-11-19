# The loss

The loss is a symmetric multi-positive InfoNCE against the unique texts of a step, with each anchor's negatives taken
from its own length band and task, plus a variance term and a covariance term
(`crates/the-train/src/objective/mod.rs`, `Objective`). Its part is `loss.info_nce`.

On this page:

- [The shape of it](#the-shape-of-it)
- [Positives and negatives](#positives-and-negatives)
- [Bands](#bands)
- [The learned scale](#the-learned-scale)
- [What a step logs](#what-a-step-logs)

## The shape of it

```text
L_e2t = - 1/|V| sum over anchors i of  log [ sum over positives j of i  exp(s z_i . t_j)
                                              / sum over candidates k of i  exp(s z_i . t_k) ]
L_t2e = the same with the roles of z and t exchanged
L     = (L_e2t + L_t2e) / 2  +  lambda_v L_var  +  lambda_c L_cov
```

- `z_i` is the encoder's vector for reading `i`. `t_j` is the frozen text encoder's vector for text `j`. Both are
  unit length.
- `s` is a learned scale, the inverse of a temperature.
- The logits are `[B, U]`: each reading against the `U` unique texts of the step, not `[B, B]`. Two readings of one
  sentence would give two equal columns in the `[B, B]` form, so the `[B, U]` form gives the same value at about
  `1 / P` of the logits. The log of the number of readings of each text is added to its column to keep it exact.
- The variance and covariance terms are the VICReg terms. Their weights are `loss.vicreg.variance` and
  `loss.vicreg.covariance`, 1.0 each by default.

## Positives and negatives

| Role      | Who                                                                                           |
| --------- | --------------------------------------------------------------------------------------------- |
| positives | the readings of the same text in this batch (other subjects, or other repeats of the sentence) |
| negatives | the other texts of the batch that are inside the anchor's length band and, by default, task    |

The anchors are the real readings of the batch. Padding rows are exactly zero and take no part.

## Bands

`loss.band` is how far, in words, a negative's length may be from its anchor's. The default is 1. `loss.same_task` (true
by default) keeps negatives to the anchor's own task. `loss.min_candidates` is the fewest candidates an anchor needs
to count; the default is 8.

An anchor with fewer candidates than that **stays in the loss** and is counted. Its band is never widened, because a
wider band would hide the length shortcut the band exists to remove. The count is the scalar `batch/short_band`.

The same idea is used to score: `select.gallery` defaults to a text gallery with a length band of 1, so the selection
number is measured on the same footing as the loss ([Model selection](selection.md)).

## The learned scale

The scale is `min(exp(theta), loss.max_scale)`. `theta` is a learned parameter, started from `loss.temperature`
(0.07 by default). `max_scale` is 100 by default. The variance term uses a floor of
`1e-4` inside its square root (`VARIANCE_EPSILON` in `crates/the-train/src/objective/loss.rs`).

Two details keep every gradient finite:

- a masked logit is the most negative finite 32-bit float, never an infinity;
- the norm of a row is floored on its square before the root, so a zero padding row does not carry `0 * inf`.

## What a step logs

A step writes these scalars to the run's journal. Their names are a closed set, so a retrieval number can never be
logged as a scalar ([Events](../runs/events.md#scalars)):

| Scalar                     | Meaning                                              |
| -------------------------- | ---------------------------------------------------- |
| `loss/total`               | the whole loss                                       |
| `loss/e2t`, `loss/t2e`     | the two directions                                   |
| `loss/var`, `loss/cov`     | the variance and covariance terms                    |
| `grad/norm`                | the global gradient norm before clipping             |
| `batch/anchors`            | real readings in the step                            |
| `batch/short_band`         | anchors with too few candidates                      |
| `lr`, `scale`              | the learning rate and the logit scale                |
| `time/evaluate_ms`         | the time of one evaluation                           |
