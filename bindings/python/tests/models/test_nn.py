"""Tests for `thought_embeddings.nn`: a recipe's model in closed form, and a finished run's embeddings."""

import contextlib
import tempfile
import tomllib
import typing

import numpy as np
import pytest
from conftest import Trained, inside, ticking

import thought_embeddings
from thought_embeddings import _native, models, nn, verdict

WIDTH = 64
"""The width of the demo's tiny text encoder."""


def demo_recipe(demo: thought_embeddings.DemoWorkspace) -> str:
    """The demo experiment's recipe, as TOML text.

    Args:
        demo (thought_embeddings.DemoWorkspace): The workspace.

    Returns:
        str: The recipe file's text.
    """
    return (demo.root / 'experiments' / 'recipes' / 'demo.toml').read_text()


class WritesToml:
    """An object that writes itself as TOML, as a recipe class does."""

    def __init__(self, text: str) -> None:
        """Holds the recipe's text.

        Args:
            text (str): The TOML.
        """
        self.text = text

    def to_toml(self) -> str:
        """The recipe as TOML text.

        Returns:
            str: The text.
        """
        return self.text


def test_each_closed_set_alias_equals_the_list_the_native_code_holds() -> None:
    """`ModelKind` and `EmbedRole` name exactly the kinds and roles the native module lists."""
    assert typing.get_args(nn.ModelKind.__value__) == nn.KINDS == tuple(_native.nn.KINDS) == ('encoder', 'windowed')
    assert typing.get_args(nn.EmbedRole.__value__) == nn.ROLES == tuple(_native.nn.ROLES)


def test_describe_counts_the_parameters_module_by_module(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """The modules' parameters add up to the model's, and a recipe given three ways gives one answer."""
    text = demo_recipe(shared_demo)

    described = nn.describe(text, channels=64, text_dim=WIDTH)

    assert described.kind == 'encoder'
    assert described.channels == 64
    assert described.text_dim == WIDTH
    assert described.params == sum(described.by_module.values())
    assert set(described.by_module) == {'projection', 'stem', 'temporal', 'word_pool', 'words', 'sentence_pool', 'head'}
    assert nn.describe(tomllib.loads(text), channels=64, text_dim=WIDTH) == described
    assert nn.describe(WritesToml(text), channels=64, text_dim=WIDTH) == described
    assert hash(described) == hash(nn.describe(text, channels=64, text_dim=WIDTH)), 'a frozen record hashes'

    with pytest.raises(TypeError):
        described.by_module['head'] = 0  # type: ignore[index]


def test_the_head_is_the_only_module_that_grows_with_the_text_width(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """Doubling the text width adds `(hidden + 1) * extra` parameters, all in the head, and the rest stay."""
    text = demo_recipe(shared_demo)
    hidden = tomllib.loads(text)['model']['head']['hidden']

    narrow = nn.describe(text, channels=64, text_dim=WIDTH)
    wide = nn.describe(text, channels=64, text_dim=2 * WIDTH)

    assert wide.params - narrow.params == (hidden + 1) * WIDTH
    assert {name: count for name, count in wide.by_module.items() if name != 'head'} == {
        name: count for name, count in narrow.by_module.items() if name != 'head'
    }


def test_the_encoder_does_not_depend_on_the_channel_count(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """The encoder's weights are shared across electrodes, so its parameters do not move with the channels."""
    text = demo_recipe(shared_demo)

    assert (
        nn.describe(text, channels=32, text_dim=WIDTH).params == nn.describe(text, channels=128, text_dim=WIDTH).params
    )


def test_the_windowed_model_is_built_for_one_channel_count(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """The windowed model describes itself at its own channel count and refuses another."""
    recipe = tomllib.loads(demo_recipe(shared_demo))
    recipe['model'] = {'kind': 'windowed', 'channels': 105}

    assert nn.describe(recipe, channels=105, text_dim=WIDTH).kind == 'windowed'

    with pytest.raises(nn.NnError, match='the windowed model is built for 105 channels, not 64'):
        nn.describe(recipe, channels=64, text_dim=WIDTH)


def test_a_recipe_that_does_not_read_is_an_nn_error() -> None:
    """Text that is not a recipe raises `NnError` with the parser's words; an object that is none raises `TypeError`."""
    with pytest.raises(nn.NnError):
        nn.describe('model = 3', channels=64, text_dim=WIDTH)

    with pytest.raises(
        nn.NnError, match='no part is called `no-such-model`; choose one of brainmodule, encoder, windowed'
    ):
        nn.describe({'model': {'kind': 'no-such-model'}}, channels=64, text_dim=WIDTH)

    with pytest.raises(TypeError, match='TOML text'):
        nn.describe(3, channels=64, text_dim=WIDTH)  # type: ignore[arg-type]


def test_the_cost_records_have_exactly_the_keys_their_typed_dicts_declare(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """`ModelCostRecord`, its encoder parts and `CostRecord` name exactly the keys the native calls return."""
    text = demo_recipe(shared_demo)

    described = _native.nn.describe(text, channels=64, text_dim=WIDTH)
    cost = _native.nn.cost(text, samples=[500], words=[7], channels=64, text_dim=WIDTH)

    assert set(described) == nn.ModelCostRecord.__required_keys__
    assert set(described['by_module']) == nn.EncoderParamsRecord.__required_keys__
    assert set(cost) == nn.CostRecord.__required_keys__


def test_cost_counts_what_a_batch_does(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """More windows cost more, a training step costs three forwards, and the parameters are the model's."""
    text = demo_recipe(shared_demo)

    one = nn.cost(text, samples=[500], words=[7], channels=64, text_dim=WIDTH)
    two = nn.cost(text, samples=[500, 500], words=[7, 7], channels=64, text_dim=WIDTH)

    assert one.macs > 0
    assert one.elementwise > 0
    assert one.train_macs == 3 * one.macs
    assert two.macs > one.macs
    assert two.params == one.params == nn.describe(text, channels=64, text_dim=WIDTH).params


def test_a_cost_may_take_the_text_width_from_the_registry(demo: thought_embeddings.DemoWorkspace) -> None:
    """Without `text_dim` the width is the registry model the recipe names, found from the working directory."""
    text = demo_recipe(demo)
    explicit = nn.cost(text, samples=[500], words=[7], channels=64, text_dim=WIDTH)

    with inside(demo):
        assert nn.cost(text, samples=[500], words=[7], channels=64) == explicit

    with contextlib.chdir(tempfile.gettempdir()), pytest.raises(models.ModelError, match='tiny-bert'):
        nn.cost(text, samples=[500], words=[7], channels=64)


def test_cost_takes_integers_only(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """Sample and word counts are integers, as every integer input of the package is."""
    with pytest.raises(TypeError, match='integers'):
        nn.cost(demo_recipe(shared_demo), samples=[500.5], words=[7], channels=64, text_dim=WIDTH)  # type: ignore[list-item]


def test_embed_of_a_run_that_does_not_exist_is_an_nn_error(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """A run the store lacks raises `NnError`; a role no fold has raises `ValueError`; a bad device raises."""
    store = thought_embeddings.Store(shared_demo.store)

    with pytest.raises(nn.NnError):
        nn.embed(store, 'no-such-run')

    with pytest.raises(ValueError, match='choose one of train, validation, test, all'):
        nn.embed(store, 'no-such-run', role='calibration')  # type: ignore[arg-type]

    with pytest.raises(thought_embeddings.compute.ComputeError, match='choose one of'):
        nn.embed(store, 'no-such-run', device='tpu')  # type: ignore[arg-type]


def test_embed_computes_once_then_finds_what_it_stored(trained: Trained) -> None:
    """A run's embeddings are stored by the first call; a second gives the same values and adds no artifact."""
    before = set(trained.store.keys())

    with ticking() as ticks:
        first = nn.embed(trained.store, trained.run, role='test', device='flex')
        counted = ticks()

    stored = set(trained.store.keys())
    second = nn.embed(trained.store, trained.run, role='test', device='flex')

    assert counted > 0, 'the interpreter was free while the run embedded'
    assert first.key in stored - before, 'the first call computed the embeddings and stored them'
    assert set(trained.store.keys()) == stored, 'found, not computed again'
    assert trained.store.artifact(first.key) is not None
    assert second.key == first.key
    assert second.run == first.run == trained.run
    assert np.array_equal(second.vectors, first.vectors)
    assert np.array_equal(second.units, first.units)


def test_embedded_rows_are_readings_that_verdict_scores(trained: Trained) -> None:
    """As many readings as vectors, in one order, read-only arrays, and Verdict takes them as they are."""
    embedded = nn.embed(trained.store, trained.run, role='test', device='flex')
    readings = embedded.readings

    assert len(embedded) > 0
    assert embedded.vectors.shape == (len(embedded), embedded.dim)
    assert len(readings) == len(embedded) == len(embedded.units) == len(embedded.roles)
    assert not embedded.vectors.flags.writeable
    assert not embedded.units.flags.writeable
    assert set(embedded.roles.tolist()) == {thought_embeddings.view.ROLES.index('test')}

    scored = verdict.Embeddings(embedded.vectors, readings)

    assert np.array_equal(scored.vectors, embedded.vectors)
    assert len(scored.readings) == len(embedded)


def test_the_readings_of_embeddings_are_built_once_and_shared_by_every_access(trained: Trained) -> None:
    """Each `readings` access shares the same columns: nothing is copied again per access."""
    embedded = nn.embed(trained.store, trained.run, role='test', device='flex')
    first, second = embedded.readings, embedded.readings

    assert first == second
    assert first.rows is not None and second.rows is not None
    assert np.shares_memory(first.rows, second.rows)
    assert np.shares_memory(first.subject, second.subject)


def test_all_roles_hold_every_role_of_the_fold(trained: Trained) -> None:
    """`all` holds the rows of each role, so its rows are the roles' rows together."""
    every = nn.embed(trained.store, trained.run, role='all', device='flex')
    parts = [nn.embed(trained.store, trained.run, role=role, device='flex') for role in ('train', 'validation', 'test')]
    joined = np.concatenate([part.units for part in parts])

    assert len(every) == sum(len(part) for part in parts)
    assert np.array_equal(np.sort(every.units), np.sort(joined))
    assert every.role == 'all'
    assert len(every.readings) == len(every)


def test_the_readings_of_all_roles_keep_their_rows_and_roles(trained: Trained) -> None:
    """`all`'s readings carry each row's unit and role, so `with_role` finds as many rows as embedding that role."""
    every = nn.embed(trained.store, trained.run, role='all', device='flex')
    readings = every.readings

    assert readings.rows is not None
    assert readings.roles is not None
    assert np.array_equal(readings.rows, every.units)
    assert np.array_equal(readings.roles, every.roles)

    for role in ('train', 'validation', 'test'):
        part = nn.embed(trained.store, trained.run, role=role, device='flex')

        assert len(readings.with_role(role)) == len(part) > 0, role


def test_embed_of_a_run_that_has_not_finished_names_its_key(trained: Trained) -> None:
    """A key the store holds no finished run for raises `NnError` naming that key, and stores nothing."""
    before = trained.store.keys()
    key = '0' * 64

    with pytest.raises(nn.NnError, match=f'{key} has not finished'):
        nn.embed(trained.store, key, device='flex')

    assert trained.store.keys() == before


def test_the_errors_and_classes_are_named_by_their_public_path() -> None:
    """`NnError` and `Embedded` report the module users import them from."""
    assert nn.NnError.__module__ == nn.Embedded.__module__ == 'thought_embeddings.nn'
    assert str(nn.NnError('no such run')) == 'no such run'
