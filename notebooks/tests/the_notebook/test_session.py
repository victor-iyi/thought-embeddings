"""The child session: read from the environment the setup cell sets, with the store opened as asked."""

import pathlib

import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import session


def set_session(monkeypatch: pytest.MonkeyPatch, root: pathlib.Path, **values: str) -> None:
    """Sets the session's variables the way `the_colab.setup` does, with the given overrides."""
    defaults = {
        'THE_NB_ROOT': str(root),
        'THE_NB_WORKSPACE': str(root),
        'THE_NB_SESSION': str(root / 'res' / 'notebooks' / 'sessions' / 's1'),
        'THE_NB_RESULTS': str(root / 'results'),
        'THE_NB_TIER': '',
        'THE_NB_DEVICE': 'flex',
        'THE_STORE': str(root / 'store'),
    }
    for name, value in (defaults | values).items():
        monkeypatch.setenv(name, value)


def test_current_reads_every_folder_and_mark_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    params = tmp_path / 'params.json'
    params.write_text('{"dataset": "demo", "seeds": [1]}', encoding='utf-8')
    set_session(monkeypatch, tmp_path, THE_NB_FIXTURE='1', THE_NB_PARAMS=str(params), THE_NB_TIER=str(tmp_path))

    current = session.current()

    assert current.id == 's1'
    assert current.root == tmp_path
    assert current.results == tmp_path / 'results'
    assert current.tier == tmp_path
    assert current.device == 'flex'
    assert current.fixture
    assert current.params == {'dataset': 'demo', 'seeds': [1]}


def test_an_empty_tier_variable_means_no_tier(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    set_session(monkeypatch, tmp_path)

    current = session.current()

    assert current.tier is None
    assert not current.fixture


def test_store_passes_the_tier_explicitly_and_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    tier = tmp_path / 'tier'
    tier.mkdir()
    set_session(monkeypatch, tmp_path, THE_NB_TIER=str(tier))

    with_tier = session.current().store()
    without = session.current().store(remote=False)

    remote = with_tier.status().remote
    assert remote is not None
    assert pathlib.Path(remote.removeprefix('dir:')).resolve() == tier.resolve()
    assert without.status().remote is None


def test_store_stops_with_one_line_when_no_store_was_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    set_session(monkeypatch, tmp_path)
    monkeypatch.delenv('THE_STORE')

    with pytest.raises(session.Stop) as stopped:
        session.current().store()

    assert stopped.value._render_traceback_() == [str(stopped.value)]
    assert 'setup cell' in str(stopped.value)


def test_the_root_is_found_from_a_nested_folder_without_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    (tmp_path / 'experiments').mkdir()
    (tmp_path / 'experiments' / 'catalog.toml').write_text('schema = 3\n', encoding='utf-8')
    (tmp_path / 'notebooks' / 'support').mkdir(parents=True)
    nested = tmp_path / 'notebooks' / 'python' / 'walkthroughs'
    nested.mkdir(parents=True)
    monkeypatch.delenv('THE_NB_ROOT', raising=False)

    found = session.find_root(nested)

    assert found == tmp_path


def test_sizes_print_in_binary_units() -> None:
    printed = [session.size(value) for value in (512, 421952, 3 * 1024**3)]

    assert printed == ['512 B', '412.1 KiB', '3.0 GiB']


def test_the_session_is_read_once_per_environment_and_its_parameters_on_every_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    params = tmp_path / 'params.json'
    params.write_text('{"seed": 1}', encoding='utf-8')
    set_session(monkeypatch, tmp_path, THE_NB_PARAMS=str(params))

    first = session.current()
    params.write_text('{"seed": 2}', encoding='utf-8')
    second = session.current()
    monkeypatch.setenv('THE_NB_DEVICE', 'cuda')
    third = session.current()

    assert (first.params, second.params) == ({'seed': 1}, {'seed': 2})
    assert first.device == second.device == 'flex'
    assert third.device == 'cuda'


@pytest.mark.parametrize(
    ('request_text', 'expected'),
    [('auto', 'auto'), ('flex', 'flex'), ('cuda:1', ('cuda', 1))],
)
def test_the_device_request_reads_as_the_typed_name_every_device_argument_takes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, request_text: str, expected: object
) -> None:
    set_session(monkeypatch, tmp_path, THE_NB_DEVICE=request_text)

    assert session.current().device_name() == expected


@pytest.mark.parametrize('request_text', ['tpu', 'cuda:first', 'auto:0'])
def test_a_device_request_naming_no_backend_stops_the_cell(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, request_text: str
) -> None:
    set_session(monkeypatch, tmp_path, THE_NB_DEVICE=request_text)

    with pytest.raises(session.Stop, match='THE_NB_DEVICE'):
        session.current().device_name()


def test_the_session_folder_is_there_inside_a_session_and_stops_the_cell_outside_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    set_session(monkeypatch, tmp_path)
    inside = session.current()
    outside = session.Session(
        id='',
        root=tmp_path,
        workspace=tmp_path,
        folder=None,
        results=tmp_path,
        tier=None,
        device='auto',
        fixture=False,
        store_root=None,
    )

    assert inside.session_folder() == tmp_path / 'res' / 'notebooks' / 'sessions' / 's1'
    with pytest.raises(session.Stop, match='setup cell'):
        outside.session_folder()


def test_the_host_record_is_read_typed_and_empty_where_setup_recorded_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    set_session(monkeypatch, tmp_path)
    current = session.current()
    assert current.folder is not None
    current.folder.mkdir(parents=True)
    host = {'products': {'wheel': 'built'}, 'gpus': [{'name': 'T4'}, {'index': 1}], 'card': {'rustc': '1.99'}}
    (current.folder / 'session.json').write_text(session.json.dumps({'host': host}), encoding='utf-8')

    found = current.host()

    assert found.products == {'wheel': 'built'}
    assert found.gpus == ('T4',)
    assert found.card == {'rustc': '1.99'}
    (current.folder / 'session.json').write_text('{}', encoding='utf-8')
    assert current.host() == session.Host(products={}, gpus=(), card={})
