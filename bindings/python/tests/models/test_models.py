"""Tests for `thought_embeddings.models`: the registry, a model's files as artifacts, and the call that downloads."""

import contextlib
import dataclasses
import shutil
import tempfile
import typing
from pathlib import Path

import pytest
from conftest import RefusingProxy, inside, ticking

import thought_embeddings
from thought_embeddings import _native, models

MODEL = 'tiny-bert'
"""The demo workspace's one model."""


def copy_files(store: thought_embeddings.Store, state: models.ModelState, to: Path) -> None:
    """Writes each file of a model that `store` holds into `to`, at the path the registry lists.

    Args:
        store (thought_embeddings.Store): The store holding the files.
        state (models.ModelState): The model's state in that store.
        to (Path): The folder to fill.
    """
    for file in state.files:
        assert file.key is not None

        artifact = store.artifact(file.key)

        assert artifact is not None

        shutil.copyfile(artifact.path(file.path), to / file.path)


def test_each_closed_set_alias_equals_the_list_the_native_code_holds() -> None:
    """`ModelStatus` and `ModelRole` name exactly the statuses and roles the native module lists."""
    assert typing.get_args(models.ModelStatus.__value__) == models.STATUSES == tuple(_native.models.STATUSES)
    assert typing.get_args(models.ModelRole.__value__) == models.ROLES == tuple(_native.models.ROLES)


def test_every_entry_of_the_real_registry_has_a_status_and_a_role_the_aliases_name() -> None:
    """The workspace's own registry reads, and none of its entries falls outside the closed sets."""
    entries = models.registry()

    assert entries, 'the workspace lists models'
    assert {entry.status for entry in entries} <= set(models.STATUSES)
    assert {entry.role for entry in entries} <= set(models.ROLES)


def test_the_registry_is_found_from_the_working_directory(demo: thought_embeddings.DemoWorkspace) -> None:
    """Inside a demo workspace its registry answers; outside, the enclosing workspace's does."""
    with inside(demo):
        assert [entry.name for entry in models.registry()] == [MODEL]

    with contextlib.chdir(tempfile.gettempdir()):
        assert MODEL not in {entry.name for entry in models.registry()}, 'the package falls back to its own workspace'


def test_an_entry_says_what_the_registry_records(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """The tiny encoder's entry carries its width, its files with sizes and checksums, and its licence."""
    with inside(shared_demo):
        entry = models.entry(MODEL)

    assert entry.name == MODEL
    assert entry.role == 'text-encoder'
    assert entry.dim == 64
    assert [file.path for file in entry.files] == ['model.safetensors', 'config.json', 'tokenizer.json']
    assert all(file.bytes > 0 and len(file.sha256) == 64 for file in entry.files)
    assert entry.license == 'MIT'
    assert entry.endpoint.startswith('https://'), 'the endpoint names no real host but is an address'

    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.name = 'other'  # type: ignore[misc]


def test_an_entry_hashes_and_its_spec_cannot_be_changed(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """A frozen entry is hashable and equal to itself read again; its spec is a read-only mapping."""
    with inside(shared_demo):
        entry, again = models.entry(MODEL), models.entry(MODEL)

    assert hash(entry) == hash(again) and {entry, again} == {entry}
    assert entry.spec['dim'] == 64

    with pytest.raises(TypeError):
        entry.spec['dim'] = 1  # type: ignore[index]


def test_an_unknown_model_lists_the_registry(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """Asking for a model the registry lacks raises `ModelError` naming what it holds."""
    with inside(shared_demo), pytest.raises(models.ModelError, match=MODEL):
        models.entry('no-such-model')


def keys(record: typing.Mapping[str, object]) -> set[str]:
    """The keys of a record, as a set.

    Args:
        record (typing.Mapping[str, object]): The record.

    Returns:
        set[str]: Its keys.
    """
    return set(record)


def declared(cls: type) -> set[str]:
    """Every key a `TypedDict` declares, required or not.

    Args:
        cls (type): The `TypedDict` class.

    Returns:
        set[str]: Its keys.
    """
    return set(cls.__required_keys__ | cls.__optional_keys__)  # type: ignore[attr-defined]


def test_an_entry_record_has_exactly_the_keys_its_typed_dicts_declare(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """`ModelEntryRecord` and every record it nests name exactly the keys the native entry holds."""
    with inside(shared_demo):
        record = _native.models.entry(MODEL)
        listed = _native.models.registry()

    assert keys(record) == declared(models.ModelEntryRecord)
    assert keys(record['source']) == declared(models.ModelSourceRecord)
    assert keys(record['card']) == declared(models.ModelCardRecord)
    assert all(keys(file) == declared(models.ModelFileRecord) for file in record['source']['files'])
    assert [keys(row) for row in listed] == [declared(models.ModelEntryRecord)] * len(listed)

    spec = record['spec']

    assert isinstance(spec, dict) and 'TextEncoder' in spec
    assert keys(spec) == declared(models.TextEncoderSpec)

    fields = spec['TextEncoder']

    assert keys(fields) == declared(models.TextEncoderSpecRecord)
    assert keys(fields['pooling']) == declared(models.PoolingRecord)
    assert keys(fields['prefixes']) == declared(models.PrefixesRecord)
    assert record['card']['license_class'] in typing.get_args(models.LicenseClass.__value__)


def test_a_state_record_has_exactly_the_keys_its_typed_dicts_declare(
    shared_demo: thought_embeddings.DemoWorkspace,
) -> None:
    """`ModelStateRecord` and `FileStateRecord` name exactly the keys `status` and `status_many` return."""
    store = thought_embeddings.Store(shared_demo.store)

    with inside(shared_demo):
        state = _native.models.status(store, MODEL)
        many = _native.models.status_many(store, [MODEL])

    assert keys(state) == declared(models.ModelStateRecord)
    assert all(keys(file) == declared(models.FileStateRecord) for file in state['files'])
    assert many == [state]


def test_status_reads_what_the_store_holds_with_no_network(
    shared_demo: thought_embeddings.DemoWorkspace, proxy: RefusingProxy, tmp_path: Path
) -> None:
    """The demo's store holds all three files; an empty store holds none, and says how many bytes it lacks."""
    with inside(shared_demo):
        held = models.status(thought_embeddings.Store(shared_demo.store), MODEL)
        empty = models.status(thought_embeddings.Store(tmp_path / 'empty'), MODEL)

    assert held.complete
    assert held.missing == 0
    assert held.missing_bytes == 0
    assert all(file.present and file.key is not None for file in held.files)

    assert not empty.complete
    assert empty.missing == 3
    assert empty.missing_bytes == sum(file.bytes for file in empty.files)
    assert [file.key for file in empty.files] == [file.key for file in held.files], 'a key comes from the registry'
    assert proxy.requests == []


def test_add_imports_the_files_under_the_keys_a_fetch_would_give_them(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path
) -> None:
    """Files copied from a folder get the keys the registry fixes, and a second add changes nothing."""
    source = thought_embeddings.Store(shared_demo.store)
    target = thought_embeddings.Store(tmp_path / 'target')
    folder = tmp_path / 'files'
    folder.mkdir()

    with inside(shared_demo):
        copy_files(source, models.status(source, MODEL), folder)

        added = models.add(target, MODEL, folder)
        again = models.add(target, MODEL, folder)

        assert added.complete
        assert again == added
        assert models.verify(target, MODEL).complete


def test_a_wrong_file_publishes_nothing(shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path) -> None:
    """A folder whose file differs from the registry's checksum is refused whole: the store gains no file."""
    source = thought_embeddings.Store(shared_demo.store)
    target = thought_embeddings.Store(tmp_path / 'target')
    folder = tmp_path / 'files'
    folder.mkdir()

    with inside(shared_demo):
        copy_files(source, models.status(source, MODEL), folder)
        (folder / 'config.json').write_bytes(b'{' + b' ' * (704 - 1) + b'}')

        with pytest.raises(models.ModelError):
            models.add(target, MODEL, folder)

        assert models.status(target, MODEL).missing == 3


def test_a_folder_without_the_files_is_refused(shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path) -> None:
    """An empty folder gives `ModelError`, not a partial import."""
    (tmp_path / 'empty').mkdir()

    with inside(shared_demo), pytest.raises(models.ModelError):
        models.add(thought_embeddings.Store(tmp_path / 'target'), MODEL, tmp_path / 'empty')


def test_verify_hashes_the_stored_files_again(shared_demo: thought_embeddings.DemoWorkspace) -> None:
    """The demo's stored files match the registry's checksums."""
    with inside(shared_demo):
        state = models.verify(thought_embeddings.Store(shared_demo.store), MODEL)

    assert state.complete


def test_fetch_stops_at_the_first_refused_request_and_names_each_file(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the network refusing every request, `fetch` raises `ModelError` naming the files, and stores nothing."""
    monkeypatch.setenv('THE_HF_ENDPOINT', 'http://hub.test')
    store = thought_embeddings.Store(tmp_path / 'target')

    with inside(shared_demo):
        with pytest.raises(models.ModelError, match='model.safetensors'):
            models.fetch(store, MODEL)

        assert models.status(store, MODEL).missing == 3


def test_fetch_of_models_already_in_the_store_downloads_nothing(
    shared_demo: thought_embeddings.DemoWorkspace, proxy: RefusingProxy
) -> None:
    """A fetch of a complete model returns its state and makes no request."""
    with inside(shared_demo):
        states = models.fetch(thought_embeddings.Store(shared_demo.store), MODEL)

    assert [state.name for state in states] == [MODEL]
    assert states[0].complete
    assert proxy.requests == []


def test_fetch_releases_the_interpreter_lock(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python thread keeps counting while `fetch` waits on a slow server."""
    slow = RefusingProxy(delay=0.4)

    for name in ('ALL_PROXY', 'HTTPS_PROXY', 'HTTP_PROXY'):
        monkeypatch.setenv(name, slow.url)

    monkeypatch.setenv('THE_HF_ENDPOINT', 'http://hub.test')

    try:
        with inside(shared_demo), ticking() as ticks:
            before = ticks()

            with pytest.raises(models.ModelError):
                models.fetch(thought_embeddings.Store(tmp_path / 'target'), MODEL)

            counted = ticks() - before
    finally:
        slow.close()

    assert slow.requests, 'the call reached the server'
    assert counted > 1000, f'the thread counted {counted} times while the call waited'


def test_pin_of_an_unknown_model_is_refused_before_any_request(
    shared_demo: thought_embeddings.DemoWorkspace, proxy: RefusingProxy
) -> None:
    """`pin` checks the registry first, so a mistyped name costs no request."""
    with inside(shared_demo), pytest.raises(models.ModelError, match='no-such-model'):
        models.pin('no-such-model')

    assert proxy.requests == []


def test_pin_reports_a_refused_hub_as_a_model_error(
    shared_demo: thought_embeddings.DemoWorkspace, proxy: RefusingProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the Hub refuses, `pin` raises `ModelError` and writes nothing into the registry."""
    monkeypatch.setenv('THE_HF_ENDPOINT', 'http://hub.test')
    registry = shared_demo.root / 'models' / 'registry.toml'
    before = registry.read_bytes()

    with inside(shared_demo), pytest.raises(models.ModelError):
        models.pin(MODEL, write=True)

    assert registry.read_bytes() == before
    assert proxy.requests


def test_parity_without_a_reference_raises_instead_of_recording(
    shared_demo: thought_embeddings.DemoWorkspace, tmp_path: Path
) -> None:
    """A reference file that is not there is an error of the store's, and no record is made."""
    with inside(shared_demo), pytest.raises(thought_embeddings.StoreError):
        models.parity(thought_embeddings.Store(shared_demo.store), MODEL, tmp_path / 'missing.npz')


def test_the_model_error_is_named_by_its_public_path() -> None:
    """`ModelError` reports the module users import it from."""
    assert models.ModelError.__module__ == 'thought_embeddings.models'
    assert str(models.ModelError('not fetched')) == 'not fetched'


def test_a_demo_workspace_is_a_workspace_in_which_the_model_is_fetched_and_targets_build_offline(
    tmp_path: Path, proxy: RefusingProxy
) -> None:
    """The folder has a catalogue, its model is complete, targets of width 64 build, and a rerun is a hit."""
    demo = thought_embeddings.demo_workspace(tmp_path / 'made')
    store = thought_embeddings.Store(demo.store)

    assert (demo.root / 'experiments' / 'catalog.toml').is_file()
    assert (demo.root / 'models' / 'registry.toml').is_file()
    assert (demo.model, demo.experiment, demo.dataset, demo.trials) == (MODEL, 'demo', 'demo', 'demo-trials')
    assert demo.store == demo.root / 'res' / 'store'

    with inside(demo):
        assert models.status(store, MODEL).complete

        first = thought_embeddings.text.targets(store, demo.dataset, model=MODEL)
        before = store.status().artifacts
        second = thought_embeddings.text.targets(store, demo.dataset, model=MODEL)

        assert first.dim == 64
        assert (first.outcome, second.outcome) == ('created', 'hit')
        assert second.key == first.key
        assert store.status().artifacts == before, 'a second call adds nothing'

    assert proxy.requests == []


def test_a_demo_workspace_can_be_written_twice_into_one_folder(tmp_path: Path) -> None:
    """Writing again into the same folder finds what is there and names the same things."""
    first = thought_embeddings.demo_workspace(tmp_path / 'again')
    second = thought_embeddings.demo_workspace(tmp_path / 'again')

    assert first == second
