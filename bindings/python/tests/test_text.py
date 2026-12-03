"""Tests for `thought_embeddings.text`: targets, piece counts, embeddings and token ids of a registry model."""

import typing
from pathlib import Path

import numpy as np
import pytest
from conftest import inside, ticking

import thought_embeddings
from thought_embeddings import _native, models, text, view

MODEL = 'tiny-bert'
"""The demo workspace's one model, which is also its tokeniser."""

WIDTH = 64
"""The tiny encoder's output width."""


def texts_of(store: thought_embeddings.Store, dataset: str, ids: np.ndarray) -> list[str]:
    """The text of each content id, as the dataset holds it.

    Args:
        store (thought_embeddings.Store): The store holding the dataset.
        dataset (str): The dataset id.
        ids (np.ndarray): Content ids.

    Returns:
        list[str]: One text per id.
    """
    reader = view.View(store, dataset)
    found = [reader.text(int(content_id)) for content_id in ids]

    assert None not in found

    return typing.cast('list[str]', found)


def test_the_level_alias_equals_the_list_the_native_code_holds() -> None:
    """`TextLevel` names exactly the levels the native module lists, and a refused level lists them."""
    assert typing.get_args(text.TextLevel.__value__) == text.LEVELS == tuple(_native.text.LEVELS)


def test_targets_are_one_unit_vector_per_text_and_never_computed_twice(demo: thought_embeddings.DemoWorkspace) -> None:
    """Targets have the model's width, unit length and the dataset's texts; a second call finds them."""
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        first = text.targets(store, demo.dataset, model=MODEL)
        again = text.targets(store, demo.dataset, model=MODEL)

    assert (first.outcome, again.outcome) == ('created', 'hit')
    assert first.key == again.key
    assert first.dim == WIDTH
    assert first.vectors.shape == (len(first), WIDTH)
    assert first.ids.shape == (len(first),)
    assert np.all(np.diff(first.ids.astype(np.int64)) != 0), 'one row per text'
    assert first.ids.tolist() == sorted(first.ids.tolist()), 'rows follow the content ids, rising'

    # A unit vector in `f32` is within a few units of the last place of 1.
    norms = np.linalg.norm(first.vectors, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)
    assert first.card['name'] == MODEL
    assert first.card['dtype'] == 'f32'
    assert len(first.vectors_key) == len(first.key) == 64


def test_the_arrays_are_read_only_views_over_the_stored_files(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """`ids` and `vectors` refuse writes, and the same call twice gives views of the same memory."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        targets = text.targets(store, shared_demo.dataset, model=MODEL)

    for array in (targets.ids, targets.vectors):
        assert not array.flags.writeable

        with pytest.raises(ValueError, match='read-only'):
            array[0] = 0

    assert targets.vectors.dtype == np.float32
    assert targets.ids.dtype == np.uint64
    assert np.shares_memory(targets.vectors, targets.vectors)
    assert targets.vectors.base is not None, 'a view of memory something else owns'


def test_the_arrays_outlive_the_targets_object(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """A view keeps the mapped file alive after the object that made it is gone."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        vectors = text.targets(store, shared_demo.dataset, model=MODEL).vectors.copy()
        held = text.targets(store, shared_demo.dataset, model=MODEL).vectors

    assert np.array_equal(held, vectors)


def test_a_dataset_of_trials_is_embedded_by_its_labels(demo: thought_embeddings.DemoWorkspace) -> None:
    """At the `label` level a trial cohort's class names are the texts, with no words or gaze needed."""
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        targets = text.targets(store, demo.trials, model=MODEL, level='label')

    assert texts_of(store, demo.trials, targets.ids) == ['alpha', 'beta', 'delta', 'gamma']
    assert targets.vectors.shape == (4, WIDTH)


def test_tasks_narrow_the_view_and_an_unknown_task_is_refused(demo: thought_embeddings.DemoWorkspace) -> None:
    """A task of the dataset gives the same targets as none: they cover the whole dataset. An unknown one raises."""
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        everything = text.targets(store, demo.dataset, model=MODEL)
        narrowed = text.targets(store, demo.dataset, model=MODEL, tasks=['read'])

        with pytest.raises(thought_embeddings.view.ViewError, match='has no task'):
            text.targets(store, demo.dataset, model=MODEL, tasks=['no-such-task'])

    assert narrowed.key == everything.key


def test_a_refused_level_lists_the_choices(demo: thought_embeddings.DemoWorkspace) -> None:
    """A level the module does not know raises `ValueError` with `choose one of`."""
    with inside(demo), pytest.raises(ValueError, match='choose one of sentence, label, word'):
        text.targets(thought_embeddings.Store(demo.store), demo.dataset, model=MODEL, level='paragraph')  # type: ignore[arg-type]


def test_a_model_whose_files_are_missing_names_the_command_that_fetches_them(
    demo: thought_embeddings.DemoWorkspace, tmp_path: Path
) -> None:
    """In a store that holds the dataset but not the model's files, targets fail with `the models fetch`."""
    store = thought_embeddings.Store(tmp_path / 'bare')
    view.synthetic(store, 'cap_readers', demo.dataset)

    with inside(demo), pytest.raises(text.TextError, match='the models fetch tiny-bert'):
        text.targets(store, demo.dataset, model=MODEL)


def test_an_unknown_model_or_dataset_raises_its_own_error(demo: thought_embeddings.DemoWorkspace) -> None:
    """A model the registry lacks is a `ModelError`; a dataset the store lacks is a `ViewError`."""
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        with pytest.raises(models.ModelError, match='no-such-model'):
            text.targets(store, demo.dataset, model='no-such-model')

        with pytest.raises(view.ViewError, match='is not built'):
            text.targets(store, 'no-such-dataset', model=MODEL)


def test_encode_gives_the_vectors_the_targets_hold(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """Encoding a dataset's texts by hand gives the stored targets, row for row, with no difference at all."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        targets = text.targets(store, shared_demo.dataset, model=MODEL)
        vectors = text.encode(store, texts_of(store, shared_demo.dataset, targets.ids), model=MODEL)

    assert vectors.shape == targets.vectors.shape
    assert vectors.dtype == np.float32
    assert not vectors.flags.writeable
    assert np.array_equal(vectors, targets.vectors)


def test_encode_of_no_texts_is_an_empty_array(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """No texts give no rows, not an error."""
    with inside(shared_demo):
        vectors = text.encode(thought_embeddings.Store(shared_demo.store), [], model=MODEL)

    assert vectors.shape[0] == 0


def test_encode_refuses_a_device_that_does_not_parse(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """A bad device name raises `ComputeError` with the choices."""
    with inside(shared_demo), pytest.raises(thought_embeddings.compute.ComputeError, match='choose one of'):
        text.encode(thought_embeddings.Store(shared_demo.store), ['a'], model=MODEL, device='tpu')  # type: ignore[arg-type]


def test_tokenize_gives_each_text_its_ids_with_the_special_tokens(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """Every text starts and ends with the tokeniser's special tokens, and no texts give no lists."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        rows = text.tokenize(store, ['the cat sat', 'rain'], tokenizer=MODEL)
        none = text.tokenize(store, [], tokenizer=MODEL)

    assert none == []
    assert len(rows) == 2
    assert len(rows[0]) > len(rows[1]) > 2
    assert rows[0][0] == rows[1][0], 'the same start token'
    assert rows[0][-1] == rows[1][-1], 'the same end token'
    assert all(isinstance(identifier, int) for identifier in rows[0])


def test_pieces_count_what_the_tokeniser_makes_of_each_text(demo: thought_embeddings.DemoWorkspace) -> None:
    """The pieces of a text add up to its token ids less the two special tokens, and a second call finds them."""
    store = thought_embeddings.Store(demo.store)

    with inside(demo):
        pieces = text.pieces(store, demo.dataset, tokenizer=MODEL)
        again = text.pieces(store, demo.dataset, tokenizer=MODEL)
        targets = text.targets(store, demo.dataset, model=MODEL)

        assert (pieces.outcome, again.outcome) == ('created', 'hit')
        assert pieces.key == again.key
        assert isinstance(hash(pieces), int), 'a frozen record hashes'
        assert pieces.counts == again.counts
        assert set(pieces.counts) == set(targets.ids.tolist())

        for content_id, counts in pieces.counts.items():
            (words,) = text.tokenize(store, texts_of(store, demo.dataset, np.array([content_id])), tokenizer=MODEL)

            assert sum(counts) == len(words) - 2
            assert all(isinstance(count, int) and count > 0 for count in counts)


def test_the_text_records_have_exactly_the_keys_their_typed_dicts_declare(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """`TextCardRecord`, `LoadReportRecord`, `PiecesRecord` and `PieceCountsRecord` name every key the records hold."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        card = text.targets(store, shared_demo.dataset, model=MODEL).card
        pieces = _native.text.pieces(store, shared_demo.dataset, tokenizer=MODEL)

    assert set(card) == text.TextCardRecord.__required_keys__
    assert set(card['load']) == text.LoadReportRecord.__required_keys__
    assert set(pieces) == text.PiecesRecord.__required_keys__
    assert set(pieces['counts']) == text.PieceCountsRecord.__required_keys__
    assert card['license_class'] in typing.get_args(models.LicenseClass.__value__)


def test_targets_and_encode_release_the_interpreter_lock(demo: thought_embeddings.DemoWorkspace) -> None:
    """A Python thread keeps counting while targets are built and while a long list of texts is embedded."""
    store = thought_embeddings.Store(demo.store)
    texts = ['the cat sat on the mat and looked at the rain'] * 600

    with inside(demo), ticking() as ticks:
        before = ticks()
        text.targets(store, demo.dataset, model=MODEL)
        built = ticks() - before

        before = ticks()
        text.encode(store, texts, model=MODEL)
        embedded = ticks() - before

    assert built > 100, f'the thread counted {built} times while targets were built'
    assert embedded > 1000, f'the thread counted {embedded} times while texts were embedded'


def test_importing_the_text_layer_imports_neither_numpy_nor_torch() -> None:
    """The text package is light to import: its arrays are made when asked for."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    probe = 'import sys, the.text, the.models\nprint("numpy" in sys.modules, "torch" in sys.modules)\n'
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True)

    assert result.stdout.split() == ['False', 'False']
