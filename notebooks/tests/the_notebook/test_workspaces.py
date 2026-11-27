"""Working workspaces: the demo made once, overlays that never lose a pin, and the synthetic reading fixture."""

import contextlib
import json
import pathlib
import tomllib

import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import session, workspaces

import the

REPO = pathlib.Path(__file__).resolve().parents[3]

CANDIDATE = """# A second tiny encoder, for the overlay tests.
[[model]]
name = "tiny-bert-copy"
status = "candidate"
role = "text-encoder"
family = "bert"
endpoint = "https://example.invalid"
repo = "fixtures/tiny-bert"
revision = "0000000000000000000000000000000000000000"
license = "MIT"
license_class = "permissive"
gated = false
languages = ["en"]
dim = 64
max_length = 32
pooling = { kind = "masked_mean", normalize = true }

  [[model.file]]
  path = "model.safetensors"
  bytes = 0
  sha256 = ""
"""


@pytest.fixture(scope='module')
def root(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A repository-like workspace: the demo's catalogue, registry and store, plus a candidates file."""
    folder = tmp_path_factory.mktemp('repo')
    the.demo_workspace(folder)
    (folder / 'notebooks' / 'support').mkdir(parents=True)
    (folder / 'notebooks' / 'models').mkdir(parents=True)
    (folder / 'notebooks' / 'models' / 'candidates.toml').write_text(
        f'schema = 1\n\n{CANDIDATE}\n[[model]]\nname = "other"\nstatus = "candidate"\n', encoding='utf-8'
    )

    return folder


@pytest.fixture(autouse=True)
def environment(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The session variables of a clone workspace whose store is the demo's."""
    monkeypatch.setenv('THE_NB_ROOT', str(root))
    monkeypatch.setenv('THE_NB_WORKSPACE', str(root))
    monkeypatch.setenv('THE_STORE', str(root / 'res' / 'store'))
    monkeypatch.delenv('THE_NB_SESSION', raising=False)


def test_the_demo_is_made_once_and_found_after(root: pathlib.Path) -> None:
    first = workspaces.ensure('demo')
    stamp = (first / workspaces.MARK).stat().st_mtime_ns
    second = workspaces.ensure('demo')

    store = workspaces.store_of(second)
    assert first == second == root / 'res' / 'notebooks' / 'demo'
    assert (second / workspaces.MARK).stat().st_mtime_ns == stamp
    assert store is not None
    assert 'dataset.demo' in dict(the.Store(store).pins())
    assert workspaces.is_fixture(second)


def test_an_overlay_appends_a_candidate_once_and_keeps_later_edits(root: pathlib.Path) -> None:
    overlay = workspaces.overlay('one', candidates=['tiny-bert-copy'])
    registry = overlay / 'models' / 'registry.toml'
    with registry.open('a', encoding='utf-8') as file:
        file.write('# pinned here\n')

    again = workspaces.ensure('overlay:one')
    workspaces.overlay('one', candidates=['tiny-bert-copy'])

    text = registry.read_text(encoding='utf-8')
    names = [entry['name'] for entry in tomllib.loads(text)['model']]
    assert again == overlay
    assert names == ['tiny-bert', 'tiny-bert-copy']
    assert text.count('# pinned here') == 1
    assert (overlay / 'experiments' / 'catalog.toml').is_file()
    # A repository overlay records no store: it reads the session's, whichever that is.
    assert workspaces.store_of(overlay) is None
    assert not (root / 'models' / 'registry.toml').read_text(encoding='utf-8').count('tiny-bert-copy')


def test_an_overlay_of_the_demo_plans_with_the_demo_store() -> None:
    overlay = workspaces.overlay('demo-based', base='demo', candidates=['tiny-bert-copy'])
    store_root = workspaces.store_of(overlay)
    assert store_root is not None

    with contextlib.chdir(overlay):
        plan = the.train.plan(the.Store(store_root), 'demo', 'demo', arms=['base'], folds=['S1'], seeds=[1])

    assert len(plan) == 1
    assert workspaces.is_fixture(overlay)


def test_an_unknown_candidate_stops_naming_the_known_ones() -> None:
    with pytest.raises(session.Stop) as stopped:
        workspaces.overlay('two', candidates=['nothing-like-it'])

    assert 'nothing-like-it' in str(stopped.value)
    assert 'tiny-bert-copy' in str(stopped.value)


def test_every_entry_of_the_committed_candidates_file_reads_as_its_own_block() -> None:
    source = REPO / 'notebooks' / 'models' / 'candidates.toml'
    if not source.is_file():
        pytest.skip('the candidates file is not written yet')

    blocks = workspaces.candidates(source)

    names = [entry['name'] for entry in tomllib.loads(source.read_text(encoding='utf-8'))['model']]
    assert list(blocks) == names
    assert all(tomllib.loads(text)['model'][0]['name'] == name for name, text in blocks.items())


def test_the_readers_fixture_holds_fixations_gaze_and_a_fixed_window_recipe() -> None:
    fixture = workspaces.ensure('fixture:readers')
    store_root = workspaces.store_of(fixture)
    assert store_root is not None
    store = the.Store(store_root)

    dataset = the.ir.dataset(store, 'readers')
    path = fixture / 'experiments' / 'recipes' / 'readers.toml'
    the.train.Recipe.load(path)
    recipe = tomllib.loads(path.read_text(encoding='utf-8'))
    view = the.view.View(store, 'readers')
    epochs = view.epochs('fixation', view.stream('neural'), window=(0, 100_000_000), policy='largest')

    assert dataset is not None
    assert {'neural.fixation', 'gaze.stream'} <= dataset.capabilities
    assert recipe['view']['kind'] == 'fixation'
    assert recipe['view']['window'] == {'onset_ms': [0, 100]}
    assert len(epochs) > 0
    assert view.stream('gaze')
    assert workspaces.is_fixture(fixture)


def test_an_unknown_workspace_kind_stops() -> None:
    with pytest.raises(session.Stop):
        workspaces.ensure('nowhere')


def test_the_demo_is_made_again_when_the_session_tree_moves(
    root: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / 'session'
    folder.mkdir()
    monkeypatch.setenv('THE_NB_SESSION', str(folder))
    (folder / 'session.json').write_text(json.dumps({'tree': 'one'}), encoding='utf-8')
    first = workspaces.ensure('demo')
    marked = json.loads((first / workspaces.MARK).read_text(encoding='utf-8'))
    stamp = (first / workspaces.MARK).stat().st_mtime_ns

    same = workspaces.ensure('demo')
    unchanged = (same / workspaces.MARK).stat().st_mtime_ns
    (folder / 'session.json').write_text(json.dumps({'tree': 'two'}), encoding='utf-8')
    workspaces.ensure('demo')

    remade = json.loads((first / workspaces.MARK).read_text(encoding='utf-8'))
    assert (marked['tree'], marked['version']) == ('one', the.__version__)
    assert unchanged == stamp
    assert remade['tree'] == 'two'


def test_an_overlay_says_when_its_base_catalogue_has_moved(
    root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workspaces.overlay('moving')
    catalog = root / 'experiments' / 'catalog.toml'
    before = catalog.read_text(encoding='utf-8')
    try:
        catalog.write_text(before + '\n# moved\n', encoding='utf-8')
        capsys.readouterr()
        workspaces.overlay('moving')
    finally:
        catalog.write_text(before, encoding='utf-8')

    assert 'overlay moving: its base catalogue has moved since it was made' in capsys.readouterr().out
