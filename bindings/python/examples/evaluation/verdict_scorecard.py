"""Score embeddings the honest way: every number beside its interval, chance level, basis and brain-free floors.

A made-up archive (six subjects reading forty sentences, written with `numpy.savez` in the readings archive layout
`the embed` writes) is read back with `Embeddings.load`, ranked on a cross-reader gallery inside a length band, and
swept leave-one-subject-out. Nothing here needs data: the vectors are each sentence's own direction plus noise, so the
model has something to find, and the floors (word count, sub-word signature) show what is found without any brain.

Run it from `bindings/python`:

    uv run python examples/evaluation/verdict_scorecard.py [--noise 0.8] [--resamples 500]
"""

import argparse
import tempfile
from pathlib import Path

import numpy

import the


def main() -> None:
    """Writes a synthetic archive, scores one held-out subject, then all of them, printing what each claim rests on."""
    arguments = parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        path = write_archive(Path(root) / 'readers.npz', arguments.noise)

        # 1. The archive: readings (who read which sentence, how long it is) and one vector per reading.
        embeddings = the.verdict.Embeddings.load(path)
        print(f'1. {embeddings!r}')
        print(f'   readings: {embeddings.readings!r}')

        # 2. One held-out subject on a cross-reader gallery inside a +-1 word band. A metric prints with everything it
        #    rests on: interval, chance level, binomial tail, the basis, and every floor, cleared or not.
        card = the.verdict.score(
            embeddings,
            trained_on='undeclared',
            gallery='cross-reader-band',
            tol=1,
            holdout='S0',
            resamples=arguments.resamples,
        )
        print(f'2. held-out S0, top-1 on the length-banded gallery:\n{card.top1}')

        # 3. The basis is data too: how many queries were scored, how many left out for lack of a positive.
        basis = card.top1.basis
        queries = basis.queries
        print(f'3. {queries.scored} of {queries.total} queries scored, {queries.excluded_no_positive} excluded;')
        print(f'   gallery {basis.gallery} (tol {basis.tol}), key {basis.gallery_key[:12]}, fit: {basis.fit}')
        print(f'   model fit: {basis.model_fit} (the archive cannot say which subjects its encoder saw)')

        # 4. A floor is cleared only when the paired interval of (score - floor) lies above 0.
        for outcome in card.top1.floors:
            print(f'4. {outcome.floor:<16} {outcome.value:.4f}  cleared: {outcome.cleared}')

        # 5. Every subject held out in turn, summarised: the mean, spread and how many folds beat chance.
        sweep = the.verdict.loso(
            embeddings,
            trained_on='undeclared',
            gallery='cross-reader-band',
            tol=1,
            resamples=arguments.resamples,
        )
        print(f'5. {sweep.summary}')

        # 6. A scorecard is data: a dict, JSON, and read-only per-query arrays for your own paired comparisons.
        print(f'6. JSON keys {sorted(card.to_dict())}; {len(card.query_hits(1))} per-query top-1 values')
        print(f'   top-1 read-only: {not card.query_hits(1).flags.writeable}')


def write_archive(path: Path, noise: float) -> Path:
    """Writes six subjects' readings of forty sentences in the readings archive layout `the embed` writes.

    Each sentence has its own direction; a reading is that direction plus noise, so cosine retrieval can find it.

    Args:
        path (Path): Where to write the archive.
        noise (float): The standard deviation of the noise added to each reading.

    Returns:
        Path: The archive's path.
    """
    rng = numpy.random.default_rng(0)
    subjects, texts, dim = 6, 40, 16
    directions = rng.normal(size=(texts, dim))
    words = rng.integers(3, 12, size=texts)
    pieces = numpy.zeros((texts, 12), dtype=numpy.int16)

    for text, count in enumerate(words):
        pieces[text, :count] = rng.integers(1, 4, size=count)

    sentence = numpy.tile(numpy.arange(texts), subjects)
    vectors = directions[sentence] + noise * rng.normal(size=(subjects * texts, dim))

    numpy.savez(
        path,
        embeddings=vectors.astype(numpy.float32),
        subject=numpy.repeat([f'S{subject}' for subject in range(subjects)], texts),
        task=numpy.full(subjects * texts, 'NR'),
        n_words=words[sentence],
        content_id=sentence.astype(numpy.int64) + 1,
        word_pieces=pieces[sentence],
    )

    return path


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `noise` and `resamples`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--noise', type=float, default=0.8, help='noise added to each reading (default 0.8)')
    parser.add_argument('--resamples', type=int, default=500, help='bootstrap resamples (default 500)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
