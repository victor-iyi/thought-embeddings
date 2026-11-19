r"""Calls the Python `zte` instruments on synthetic cases and records each answer beside the call that made it.

Nothing here re-implements a metric: a value in the result blocks is a value `zte` returned. A JSON `null` stands for
NaN, which JSON has no literal for.
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# and resolves, which it does not here.
# pyright: reportMissingImports=false

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from cases import Case, Readings, TextTable

type Json = None | bool | int | float | str | Sequence[Json] | Mapping[str, Json]
"""A JSON value; `NaN` and infinities are written as `null`, which is how the Rust reader sees them."""

# The `zte` package is untyped and imported by name at run time (one script also patches a function in it), so
# its modules are typed here once.
type ZteModule = Any
"""An imported `zte` module, whose functions are looked up by name."""

KS: Final[tuple[int, ...]] = (1, 5, 10)
"""The top-K cut-offs every retrieval call is scored at."""

LENGTH_TOLS: Final[tuple[int, ...]] = (0, 1, 2)
"""The word-count tolerances of the stratified galleries and the length oracle."""

SIGNATURE_KINDS: Final[tuple[str, ...]] = ('total', 'multiset', 'profile')
"""The piece-signature kinds the signature oracle is run for."""

BINARY_RATE: Final[float] = 0.2
"""The share of ones in the binary bootstrap vector."""


def jsonable(value: object) -> Json:
    """Converts a `zte` result to JSON, with NaN and infinities as `null`.

    Args:
        value (object): A scalar, array, tuple, list or dict of those.

    Returns:
        Json: The same content in plain JSON types.

    Raises:
        TypeError: If a value has no JSON form.
    """
    match value:
        case None | bool() | str():
            return value
        case np.ndarray():
            return jsonable(value.tolist())
        case dict():
            return {str(key): jsonable(item) for key, item in value.items()}
        case list() | tuple():
            return [jsonable(item) for item in value]
        case np.integer() | int():
            return int(value)
        case np.floating() | float():
            number = float(value)
            return number if math.isfinite(number) else None
        case _:
            raise TypeError(f'No JSON form for {type(value).__name__}.')


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalises rows in float64 with the audit path's `+ 1e-12` in the norm.

    Args:
        matrix (np.ndarray): `(n, d)` rows.

    Returns:
        np.ndarray: The float64 unit rows.
    """
    wide = np.asarray(matrix, dtype=np.float64)

    return wide / (np.linalg.norm(wide, axis=1, keepdims=True) + 1e-12)


def call(function: str, arguments: str, **fields: object) -> dict[str, Json]:
    """Starts a result block recording the exact `zte` function and arguments.

    Args:
        function (str): The dotted path of the function.
        arguments (str): The argument list as it was called, in words.
        **fields (object): The recorded inputs and outputs, converted with `jsonable`.

    Returns:
        dict[str, Json]: The block.
    """
    return {'function': function, 'arguments': arguments, **{name: jsonable(value) for name, value in fields.items()}}


def retrieval_blocks(readings: Readings, sb: ZteModule, rb: ZteModule) -> dict[str, Json]:
    """Runs the readings-gallery functions for every held-out subject.

    Args:
        readings (Readings): The readings scored.
        sb (ZteModule): The imported `zte.evaluation.audit.scoreboard` module.
        rb (ZteModule): The imported `zte.evaluation.audit.rebaseline` module.

    Returns:
        dict[str, Json]: `cross_subject_holdout_retrieval` and `stratified_retrieval` per subject and tolerance.
    """
    embeddings, content_id = readings.embeddings, readings.content_id
    subject_codes, n_words = readings.subjects, readings.n_words
    subjects = sorted({str(s) for s in subject_codes})
    cross: dict[str, Json] = {}
    stratified: dict[str, Json] = {}

    for holdout in subjects:
        cross[holdout] = jsonable(
            sb.cross_subject_holdout_retrieval(embeddings, content_id, subject_codes, holdout, KS)
        )

        cells: dict[str, Json] = {
            'none': jsonable(rb.stratified_retrieval(embeddings, content_id, subject_codes, holdout, None, ks=KS))
        }
        for tol in LENGTH_TOLS:
            cells[f'tol{tol}'] = jsonable(
                rb.stratified_retrieval(embeddings, content_id, subject_codes, holdout, n_words, length_tol=tol, ks=KS)
            )
        stratified[holdout] = cells

    return {
        'cross_subject_holdout_retrieval': call(
            'zte.evaluation.audit.scoreboard.cross_subject_holdout_retrieval',
            'sent_emb=embeddings, content_ids=content_id, subjects=subject, holdout=<subject>, ks=(1, 5, 10)',
            by_holdout=cross,
        ),
        'stratified_retrieval': call(
            'zte.evaluation.audit.rebaseline.stratified_retrieval',
            'sent_emb=embeddings, content_ids=content_id, subjects=subject, holdout=<subject>, '
            'n_words=None | n_words, length_tol=0|1|2, ks=(1, 5, 10), n_boot=2000, seed=0',
            by_holdout=stratified,
        ),
    }


def rescore_blocks(readings: Readings, texts: TextTable, sb: ZteModule) -> dict[str, Json]:
    """Runs `_rescore_cell` for the Text and TextLengthBand galleries, with and without a text left out.

    Args:
        readings (Readings): The readings scored.
        texts (TextTable): The text-level table, with its `vectors`.
        sb (ZteModule): The imported `zte.evaluation.audit.scoreboard` module.

    Returns:
        dict[str, Json]: The score matrices' inputs and every cell's output, per held-out subject.
    """
    if texts.vectors is None:
        raise ValueError('rescoring needs the text vectors')

    subjects = sorted({str(s) for s in readings.subjects})
    unit_text = unit_rows(texts.vectors)
    unit_read = unit_rows(readings.embeddings)

    # A text no reader saw has no length; it stays out of the gallery as it does in `zte`, where galleries are
    # built from the texts that were read. Two read texts are also left out of the `subset` gallery on purpose, so
    # their queries fall back to the reading's own word count and have no positive (excluded).
    present = np.isin(texts.content_id, readings.content_id)
    left_out = np.flatnonzero(present)[[1, 7]]
    variants = {
        'full': np.flatnonzero(present),
        'subset': np.array([t for t in np.flatnonzero(present) if t not in left_out]),
    }

    out: dict[str, Json] = {}
    for variant, gallery in variants.items():
        g_ids = texts.content_id[gallery]
        g_words = texts.n_words_median[gallery]
        by_holdout: dict[str, Json] = {}

        for holdout in subjects:
            q = np.flatnonzero(readings.subjects == holdout)
            scores = unit_read[q] @ unit_text[gallery].T
            q_ids = readings.content_id[q]
            q_words = sb._lengths_in_gallery_units(q_ids, g_ids, g_words, readings.n_words[q])

            cells: dict[str, Json] = {'text': jsonable(sb._rescore_cell(scores, q_ids, g_ids, None, None, 0, KS, 0))}
            for tol in LENGTH_TOLS:
                cells[f'band_tol{tol}'] = jsonable(sb._rescore_cell(scores, q_ids, g_ids, q_words, g_words, tol, KS, 0))
            by_holdout[holdout] = {
                'query_rows': jsonable(q),
                'query_gallery_lengths': jsonable(q_words),
                'cells': cells,
            }
        out[variant] = jsonable(
            {
                'gallery_text_rows': gallery,
                'gallery_content_id': g_ids,
                'gallery_lengths': g_words,
                'by_holdout': by_holdout,
            }
        )

    return {
        'rescore_cell': call(
            'zte.evaluation.audit.scoreboard._rescore_cell',
            'scores=cos(embeddings[query rows], text_vectors[gallery rows]) in float64 (unit rows, +1e-12 in the '
            'norm; not stored), q_ids, g_ids, '
            'q_words=None | _lengths_in_gallery_units(...), g_words=None | gallery_lengths, length_tol=0|1|2, '
            'ks=(1, 5, 10), seed=0',
            variants=out,
        )
    }


def oracle_blocks(
    content_id: np.ndarray,
    n_words: np.ndarray,
    texts: TextTable,
    rb: ZteModule,
) -> dict[str, Json]:
    """Runs the brain-free floors on the distinct texts.

    Args:
        content_id (np.ndarray): `(n,)` id of each reading's text.
        n_words (np.ndarray): `(n,)` word count of each reading.
        texts (TextTable): The text-level ids, median lengths and piece counts.
        rb (ZteModule): The imported `zte.evaluation.audit.rebaseline` module.

    Returns:
        dict[str, Json]: `length_oracle` over first-reading and median lengths, and `signature_oracle` per kind.
    """
    # The report takes one length per distinct stimulus, from the first reading in sorted-id order.
    order = np.argsort(content_id, kind='stable')
    _, first = np.unique(content_id[order], return_index=True)
    first_reading = n_words[order][first].astype(np.float64)

    present = np.isin(texts.content_id, content_id)
    median = texts.n_words_median[present]

    first_block = {f'tol{t}': jsonable(rb.length_oracle(first_reading, tol=t, ks=KS)) for t in LENGTH_TOLS}
    median_block = {f'tol{t}': jsonable(rb.length_oracle(median, tol=t, ks=KS)) for t in LENGTH_TOLS}

    pieces = texts.word_pieces[present]
    signatures: dict[str, Json] = {}
    for kind in (*SIGNATURE_KINDS, 'words'):
        signatures[kind] = jsonable(rb.signature_oracle(rb.piece_signatures(pieces, kind), name=kind, ks=KS))

    return {
        'length_oracle_first_reading': call(
            'zte.evaluation.audit.rebaseline.length_oracle',
            'lengths=n_words of the first reading (stable sort by content_id) of each distinct stimulus, '
            'tol=0|1|2, ks=(1, 5, 10)',
            lengths=first_reading,
            by_tol=first_block,
        ),
        'length_oracle_median': call(
            'zte.evaluation.audit.rebaseline.length_oracle',
            'lengths=median word count over the readings of each read text (text_n_words_median), tol=0|1|2, '
            'ks=(1, 5, 10)',
            lengths=median,
            by_tol=median_block,
        ),
        'signature_oracle': call(
            'zte.evaluation.audit.rebaseline.signature_oracle',
            'signatures=piece_signatures(text_word_pieces[read texts], kind), name=kind, ks=(1, 5, 10)',
            text_content_id=texts.content_id[present],
            by_kind=signatures,
        ),
    }


def case_block(case: Case, file: str, sb: ZteModule, rb: ZteModule) -> dict[str, Json]:
    """Collects everything `zte` returns for one case.

    Args:
        case (Case): The case.
        file (str): The `.npz` file name.
        sb (ZteModule): The imported scoreboard module.
        rb (ZteModule): The imported rebaseline module.

    Returns:
        dict[str, Json]: The case's description and results.
    """
    readings = Readings(case.embeddings, case.content_id, case.subjects, case.n_words)
    texts = TextTable(case.text_content_id, case.text_n_words_median, case.text_word_pieces, case.text_vectors)

    return {
        'file': file,
        'seed': case.spec.seed,
        'n_readings': len(case.embeddings),
        'n_texts': len(case.text_content_id),
        'dim': case.embeddings.shape[1],
        'subjects': sorted({str(s) for s in case.subjects}),
        'planted_duplicates': case.planted,
        **retrieval_blocks(readings, sb, rb),
        **rescore_blocks(readings, texts, sb),
        **oracle_blocks(case.content_id, case.n_words, texts, rb),
    }


def kernel_cases(sb: ZteModule) -> dict[str, Json]:
    """Scores hand-made tie cases with `first_hit_under_ties`.

    Args:
        sb (ZteModule): The imported scoreboard module.

    Returns:
        dict[str, Json]: The inputs and the `zte` outputs of every case.
    """
    nan = float('nan')
    wide = [0.5] * 200
    cases: list[tuple[str, list[float], list[bool], tuple[int, ...]]] = [
        ('no_ties_first', [0.9, 0.5, 0.1, -0.2], [True, False, False, False], (1, 2, 3, 5)),
        ('no_ties_third', [0.9, 0.8, 0.5, 0.1], [False, False, True, False], (1, 2, 3, 5)),
        ('two_positives_apart', [0.2, 0.9, 0.5, 0.7], [True, False, True, False], (1, 2, 3, 5)),
        ('all_tied_one_positive', [0.3] * 6, [False, True, False, False, False, False], (1, 2, 3, 6, 10)),
        ('all_tied_two_positives', [0.3] * 6, [False, True, False, True, False, False], (1, 2, 3, 6, 10)),
        ('all_tied_all_positive', [0.3] * 4, [True] * 4, (1, 2, 4)),
        (
            'ahead_then_tied_block',
            [0.9, 0.8, 0.5, 0.5, 0.5, 0.1],
            [False, False, True, False, True, False],
            (1, 3, 4, 5),
        ),
        ('tie_inside_tolerance', [0.5, 0.5 + 5e-7, 0.5 - 5e-7, 0.1], [True, False, False, False], (1, 2, 3)),
        ('tie_just_outside_tolerance', [0.5, 0.5 + 2e-6, 0.1], [True, False, False], (1, 2, 3)),
        ('tolerance_edge_exact', [0.5, 0.5 + 1e-6, 0.1], [True, False, False], (1, 2, 3)),
        ('nan_scores_rank_last', [nan, 0.4, nan, 0.9], [True, False, False, False], (1, 2, 3, 4)),
        ('positive_is_nan', [nan, 0.4, nan, 0.9], [True, False, True, False], (1, 2, 3, 4)),
        ('all_nan', [nan] * 5, [False, True, False, False, False], (1, 3, 5)),
        ('negative_scores', [-0.9, -0.1, -0.5], [False, False, True], (1, 2, 3)),
        ('single_candidate', [0.2], [True], (1, 5)),
        ('large_tie_three_positives', wide, [i in (4, 90, 177) for i in range(200)], (1, 10, 50, 100, 200)),
        ('large_tie_after_leaders', [0.9] * 5 + wide, [False] * 5 + [i % 50 == 0 for i in range(200)], (1, 5, 10, 60)),
    ]

    out: list[Json] = []
    for name, scores, positives, ks in cases:
        result = sb.first_hit_under_ties(np.array(scores), np.array(positives), ks)
        out.append(
            {
                'name': name,
                'scores': jsonable(scores),
                'positives': positives,
                'ks': list(ks),
                'rank': jsonable(result.rank),
                'reciprocal': jsonable(result.reciprocal),
                'hit_at': {str(k): jsonable(v) for k, v in result.hit_at.items()},
            }
        )

    return call(
        'zte.evaluation.audit.scoreboard.first_hit_under_ties',
        'scores, positives, ks, tol=TIE_TOLERANCE (1e-6); a null score is NaN',
        cases=out,
    )


def binomial_cases(sb: ZteModule) -> dict[str, Json]:
    """Scores a grid of `_binom_tail_p` arguments, edge cases included.

    Args:
        sb (ZteModule): The imported scoreboard module.

    Returns:
        dict[str, Json]: The grid with `zte`'s output at each point.
    """
    hits = (-1, 0, 1, 2, 5, 10, 50, 100, 240, 700)
    sizes = (-1, 0, 1, 10, 100, 240, 700, 8400)
    rates = (-0.1, 0.0, 1e-6, 1.0 / 700, 0.01, 0.1, 0.5, 0.99, 1.0, 1.5, float('nan'))

    out: list[Json] = []
    for n in sizes:
        for h in hits:
            for p in rates:
                out.append({'hits': h, 'n': n, 'p': jsonable(p), 'expected': jsonable(sb._binom_tail_p(h, n, p))})

    return call(
        'zte.evaluation.audit.scoreboard._binom_tail_p',
        'hits, n, p_chance; a null p is NaN; hits is already rounded half to even by the caller',
        cases=out,
    )


def chance_cases(sb: ZteModule) -> dict[str, Json]:
    """Scores a grid of `chance_rank_percentile` arguments.

    Args:
        sb (ZteModule): The imported scoreboard module.

    Returns:
        dict[str, Json]: The grid with `zte`'s output at each point.
    """
    out: list[Json] = []
    for n in (0, 1, 2, 3, 10, 100, 700, 8400):
        for k in sorted({0, 1, 2, 5, 11, n // 2, n} & set(range(n + 1))):
            out.append({'n': n, 'k': k, 'expected': jsonable(sb.chance_rank_percentile(n, k))})

    return call('zte.evaluation.audit.scoreboard.chance_rank_percentile', 'n, k', cases=out)


def bootstrap_cases(sb: ZteModule, seed: int) -> dict[str, Json]:
    """Runs `_bootstrap_ci` on fixed vectors; the Rust RNG differs, so these are compared within a tolerance.

    Args:
        sb (ZteModule): The imported scoreboard module.
        seed (int): The base seed of the vectors.

    Returns:
        dict[str, Json]: Each vector with the `(mean, lo, hi)` `zte` returned for several seeds.
    """
    rng = np.random.default_rng(seed + 1)
    vectors = {
        'uniform_100': rng.random(100),
        'percentile_like_240': np.clip(rng.normal(0.8, 0.15, size=240), 0.0, 1.0),
        'binary_60': (rng.random(60) < BINARY_RATE).astype(np.float64),
        'single': np.array([0.7]),
        'constant_10': np.full(10, 0.25),
        'empty': np.zeros(0),
    }

    out: list[Json] = []
    for name, values in vectors.items():
        runs = {f'seed{s}': jsonable(sb._bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=s)) for s in (0, 7)}
        out.append({'name': name, 'values': jsonable(values), 'n_boot': 2000, 'alpha': 0.05, 'by_seed': runs})

    return call(
        'zte.evaluation.audit.scoreboard._bootstrap_ci',
        'values, n_boot=2000, alpha=0.05, seed=0|7; returns (mean, lo, hi); the mean is exact, lo and hi are '
        'numpy PCG64 resamples',
        cases=out,
    )
