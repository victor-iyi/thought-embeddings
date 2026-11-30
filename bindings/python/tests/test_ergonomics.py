"""Tests for the ergonomics of the view module: reprs, sizes, iteration, accepted inputs and closed-set aliases."""

import re
import typing
from collections.abc import Callable

import numpy
import pytest
from conftest import literal

import thought_embeddings
from thought_embeddings import view


@pytest.fixture(scope='module')
def cohort(tmp_path_factory: pytest.TempPathFactory) -> view.View:
    """The synthetic trial cohort's view, built once for this module."""
    store = thought_embeddings.Store(tmp_path_factory.mktemp('ergonomics') / 'store')
    view.synthetic(store, 'trial_cohort', 'trials')

    return view.View(store, 'trials')


@pytest.fixture(scope='module')
def parts(cohort: view.View) -> dict[str, typing.Any]:
    """Every view object of one fold, by name, so each is built once."""
    epochs = cohort.epochs('trial', cohort.stream('neural'))
    masks = cohort.masks(epochs, 'trial')
    splits = cohort.splits('loso', 'trial')
    frame = cohort.frame(epochs, reference='average', rate=250).fold(masks, splits, 0)

    return {
        'epochs': epochs,
        'nan': cohort.nan('eeg'),
        'masks': masks,
        'splits': splits,
        'frame': frame,
        'fit': frame.fit('zscore'),
        'power': frame.band_power(),
    }


def test_every_view_class_has_a_repr_naming_what_it_is(parts: dict[str, typing.Any]) -> None:
    """A REPL shows what each object is and which artifact, never a bare `<... object at 0x...>`."""
    patterns = {
        'epochs': r"Epochs\(dataset='[0-9a-f]{8}', epochs=\d+, key='[0-9a-f]{8}', outcome='(created|hit)'\)",
        'nan': r"Nan\(stream='eeg', key='[0-9a-f]{8}', outcome='(created|hit)'\)",
        'masks': r"Masks\(unit='trial', key='[0-9a-f]{8}', outcome='(created|hit)'\)",
        'splits': r"Splits\(folds=5, key='[0-9a-f]{8}', outcome='(created|hit)'\)",
        'fit': r"Fitted\(basis='train_split', frame='[0-9a-f]{8}', key='[0-9a-f]{8}', outcome='(created|hit)'\)",
        'power': r"BandPower\(bands=\['\w+'.*\], key='[0-9a-f]{8}', outcome='(created|hit)'\)",
    }

    for name, pattern in patterns.items():
        assert re.fullmatch(pattern, repr(parts[name])), (name, repr(parts[name]))

    assert 'epochs=' in repr(parts['frame'])


def test_a_frame_has_a_length_and_splits_iterate_their_folds(parts: dict[str, typing.Any]) -> None:
    """`len(frame)` counts its epochs, and `Splits` is a sized, indexable, iterable sequence of fold records."""
    frame, splits = parts['frame'], parts['splits']

    assert len(frame) == len(frame.all)
    assert len(splits) == len(splits.folds) == 5
    assert splits[0] == splits.folds[0]
    assert splits[-1] == splits.folds[-1]
    assert list(splits) == splits.folds
    assert [fold['held_out'] for fold in splits] == [fold['held_out'] for fold in splits.folds]

    with pytest.raises(IndexError, match=r'fold 5 is out of range: there are 5 folds \(0 to 4'):
        splits[5]

    with pytest.raises(IndexError, match=r'fold -6 is out of range: there are 5 folds \(0 to 4, or -5 to -1'):
        splits[-6]


def test_fit_roles_take_one_name_or_any_iterable_and_options_are_keyword_only(parts: dict[str, typing.Any]) -> None:
    """A single role, a tuple, a set and a list all fit the same; options after the transform need their names."""
    frame = parts['frame']
    keys = {
        frame.fit('euclidean', roles=roles).key
        for roles in ('train', ['train'], ('train',), {'train'}, frozenset({'train'}), iter(['train']))
    }

    assert len(keys) == 1
    assert frame.fit('euclidean', roles=['train', 'test']).key != next(iter(keys))

    with pytest.raises(TypeError):
        frame.fit('zscore', ['train'])  # type: ignore[misc]

    with pytest.raises(TypeError, match='role name or an iterable'):
        frame.fit('zscore', roles=3)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match='unknown role'):
        frame.fit('zscore', roles='nobody')  # type: ignore[arg-type]


def test_view_options_are_keyword_only(cohort: view.View) -> None:
    """Window, policy, seed, percent, reference, rate and tasks cannot be passed by position."""
    stream = cohort.stream('neural')
    epochs = cohort.epochs('trial', stream)

    with pytest.raises(TypeError):
        cohort.epochs('trial', stream, None, 'all')  # type: ignore[misc]

    with pytest.raises(TypeError):
        cohort.splits('loso', 'trial', 7, 20)  # type: ignore[misc]

    with pytest.raises(TypeError):
        cohort.frame(epochs, 'average')  # type: ignore[misc]

    with pytest.raises(TypeError):
        view.View(thought_embeddings.Store(), 'trials', ['NR'])  # type: ignore[misc]

    assert cohort.splits('loso', 'trial', seed=7, percent=20).key == cohort.splits('loso', 'trial', seed=7).key


@pytest.mark.parametrize('dtype', [numpy.uint32, numpy.int64, numpy.uint64, numpy.int32, numpy.uint16, numpy.int8])
def test_rows_take_any_integer_dtype_and_name_what_is_wrong_otherwise(
    parts: dict[str, typing.Any], dtype: type[numpy.integer]
) -> None:
    """Any integer array or list of ints selects epochs; floats, masks and tables are refused with the reason."""
    frame = parts['frame']
    train = frame.role('train')[:4]
    expected = frame.pack(train).epochs.tolist()

    assert frame.pack(train.astype(dtype)).epochs.tolist() == expected
    assert frame.pack(train.tolist()).epochs.tolist() == expected
    assert frame.pack(tuple(int(row) for row in train)).epochs.tolist() == expected

    with pytest.raises(TypeError, match='epoch rows must hold integers, not dtype float64'):
        frame.pack(train.astype(numpy.float64))

    with pytest.raises(TypeError, match='epoch rows must hold integers, not dtype bool'):
        frame.pack(numpy.ones(len(train), dtype=bool))

    with pytest.raises(ValueError, match='epoch rows must be one-dimensional'):
        frame.pack(train.reshape(2, 2))

    with pytest.raises(OverflowError, match='epoch row -1 is out of range: rows run from 0 to 4294967295'):
        frame.pack(numpy.array([-1], dtype=numpy.int64))


def parse_choices(call: Callable[[], object]) -> tuple[str, ...]:
    """The choices a refused call lists after `choose one of`, split into names."""
    with pytest.raises(ValueError, match='choose one of') as refused:
        call()

    return tuple(re.search(r'choose one of (.*)$', str(refused.value)).group(1).split(', '))  # type: ignore[union-attr]


def test_each_closed_set_alias_equals_the_choices_the_native_code_lists(
    cohort: view.View, parts: dict[str, typing.Any]
) -> None:
    """The `Literal` aliases users annotate with cannot drift from the names the library accepts."""
    stream, frame = cohort.stream('neural'), parts['frame']

    assert parse_choices(lambda: cohort.epochs('trial', stream, policy='x')) == literal(view.Policy)  # type: ignore[arg-type]
    assert parse_choices(lambda: cohort.epochs('trial', stream, containment='x')) == literal(view.Containment)  # type: ignore[arg-type]
    assert parse_choices(lambda: cohort.epochs('x', stream)) == literal(view.Anchor)  # type: ignore[arg-type]
    assert parse_choices(lambda: cohort.splits('x', 'trial')) == literal(view.Protocol)  # type: ignore[arg-type]
    assert parse_choices(lambda: frame.fit('zscore', per='x')) == literal(view.Per)  # type: ignore[arg-type]
    assert parse_choices(lambda: frame.fit('zscore', roles='x')) == literal(view.Role)  # type: ignore[arg-type]
    assert parse_choices(lambda: frame.band_power(measure='x')) == literal(view.Measure)  # type: ignore[arg-type]
    assert tuple(view.ROLES) == literal(view.Role)


def test_the_other_closed_sets_name_their_values_in_the_error(cohort: view.View) -> None:
    """Stream kinds and synthetic kinds list the same names their aliases hold."""
    names = tuple(typing.get_args(view.StreamKind.__value__))

    with pytest.raises(ValueError, match='unknown stream kind') as refused:
        cohort.stream('x')  # type: ignore[arg-type]

    assert names == ('neural', 'gaze', 'audio', 'auxiliary')
    assert 'x' in str(refused.value)

    kinds = parse_choices(
        lambda: view.synthetic(thought_embeddings.Store(), 'x', 'y')  # type: ignore[arg-type]
    )

    assert kinds == typing.get_args(view.SyntheticKind.__value__)


def test_transform_names_the_choices_in_its_error(parts: dict[str, typing.Any]) -> None:
    """An unknown transform lists the two the alias holds."""
    with pytest.raises(ValueError, match='choose one of zscore, euclidean'):
        parts['frame'].fit('x')  # type: ignore[arg-type]

    assert set(typing.get_args(view.Transform.__value__)) == {'zscore', 'euclidean'}


def test_batches_walk_every_row_once_per_pass_in_steps_of_a_size(parts: dict[str, typing.Any]) -> None:
    """Each pass yields every row exactly once, `len` counts the steps, and `drop_last` leaves the short one out."""
    frame = parts['frame']
    rows = frame.role('train')
    steps = view.Batches(frame, rows, size=5)

    assert len(steps) == -(-len(rows) // 5)
    assert numpy.concatenate([batch.epochs.copy() for batch in steps]).tolist() == rows.tolist()
    assert len(view.Batches(frame, rows, size=5, drop_last=True)) == len(rows) // 5
    assert all(len(batch) == 5 for batch in view.Batches(frame, rows, size=5, drop_last=True))
    assert 'size=5' in repr(steps)

    with pytest.raises(ValueError, match='size must be at least 1'):
        view.Batches(frame, rows, size=0)


def test_shuffled_batches_are_a_permutation_that_the_seed_decides_and_each_pass_changes(
    parts: dict[str, typing.Any],
) -> None:
    """The same seed gives the same passes; the second pass differs from the first; every pass keeps every row."""
    frame = parts['frame']
    rows = frame.role('train')

    def passes(seed: int) -> list[list[int]]:
        steps = view.Batches(frame, rows, size=4, shuffle=True, seed=seed)

        return [numpy.concatenate([batch.epochs.copy() for batch in steps]).tolist() for _ in range(2)]

    first, again, other = passes(1), passes(1), passes(2)

    assert first == again
    assert first != other
    assert first[0] != first[1]
    assert all(sorted(each) == sorted(rows.tolist()) for each in first)


def test_batches_apply_the_fit_and_refill_one_batch_when_nothing_holds_it(parts: dict[str, typing.Any]) -> None:
    """A fit is applied to every step; a loop that keeps no array sees one `Batch` object throughout."""
    frame, fit = parts['frame'], parts['fit']
    rows = frame.role('train')[:12]
    fitted = view.Batches(frame, rows, fit, size=4)
    plain = view.Batches(frame, rows, size=4)
    seen = {id(batch) for batch in fitted}
    fitted_first = next(iter(fitted)).samples.copy()
    plain_first = next(iter(plain)).samples.copy()

    assert len(seen) == 1
    assert not numpy.allclose(fitted_first, plain_first)
    assert numpy.allclose(fitted_first, frame.pack(rows[:4], fit).samples)
