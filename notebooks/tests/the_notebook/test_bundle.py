"""Results bundles: every file names its keys, nothing names the machine, and a bundle reads back with no store."""

import contextlib
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.needs_the

pytest.importorskip('the')

# After the skip: these import the package.
from the_notebook import _export, _scrub, _swap, bundle, plans, resources, session

import the

TEXT_SUFFIXES = {'.json', '.jsonl', '.csv', '.html', '.txt'}
"""The bundle files read as text when looking for machine names."""

SUPPORT = pathlib.Path(__file__).resolve().parents[2] / 'support'
"""The support packages' folder."""


def quiet(line: str) -> None:
    """Drops a progress line."""
    del line


@pytest.fixture(scope='module')
def demo(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """A demo workspace standing as the repository's workspace."""
    root = tmp_path_factory.mktemp('bundle').resolve() / 'demo'
    the.demo_workspace(root)
    (root / 'notebooks' / 'support').mkdir(parents=True)

    return root


@pytest.fixture(scope='module')
def exported(demo: pathlib.Path, tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Two plan runs of the demo and one scratch run, trained in a session with the fixture mark, exported once."""
    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path_factory.mktemp('session').resolve() / 's1')
        patch.setenv('THE_NB_FIXTURE', '1')
        store = the.Store(demo / 'res' / 'store')
        with contextlib.chdir(demo):
            plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1', 'S2'], seeds=[1])
            recipe = the.train.Recipe.load(demo / 'experiments' / 'recipes' / 'demo.toml')
            spec = the.train.scratch(recipe, dataset='demo', held_out='S3', seed=3)
            extra = the.train.run(store, spec, device='flex')

        runs = plans.run(store, plan, devices=('flex',), out=quiet)

        return bundle.export(store, plan, (*runs, extra), out=quiet)


def setup(patch: pytest.MonkeyPatch, demo: pathlib.Path, folder: pathlib.Path, **facts: str) -> None:
    """The session variables of a clone workspace on the demo's store, and a `session.json` as setup writes it."""
    patch.setenv('THE_NB_ROOT', str(demo))
    patch.setenv('THE_NB_WORKSPACE', str(demo))
    patch.setenv('THE_NB_SESSION', str(folder))
    patch.setenv('THE_NB_RESULTS', str(demo / 'res' / 'notebooks' / 'results'))
    patch.setenv('THE_NB_DEVICE', 'flex')
    patch.setenv('THE_STORE', str(demo / 'res' / 'store'))
    patch.setenv('THE_NO_DOTENV', '1')
    patch.delenv('THE_NB_FIXTURE', raising=False)
    patch.delenv('THE_NB_TIER', raising=False)
    folder.mkdir(parents=True, exist_ok=True)
    card = {'schema': 'the.notebooks.session/1', 'id': folder.name, 'root': '.', 'tree': 'abc'}
    card |= facts or {'commit': 'c0ffee', 'closure': 'c' * 64}
    (folder / 'session.json').write_text(json.dumps(card), encoding='utf-8')


# A manifest read back is indexed by the shape each test expects, which a type checker cannot follow from JSON.
type Manifest = Any
"""A bundle's `manifest.json`, as parsed."""


def manifest_of(folder: pathlib.Path) -> Manifest:
    """A bundle's manifest."""
    return json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))


def test_the_bundle_is_named_by_experiment_dataset_and_plan_key_and_names_its_build(exported: pathlib.Path) -> None:
    manifest = manifest_of(exported)

    assert exported.name == f'demo-demo-{manifest["plan"][:12]}'
    assert manifest['schema'] == bundle.SCHEMA
    assert manifest['format'] == bundle.FORMAT
    assert (manifest['tree'], manifest['commit'], manifest['closure']) == ('abc', 'c0ffee', 'c' * 64)
    assert manifest['device'] == 'flex:0'
    assert manifest['devices'] == ['flex:0']
    assert manifest['fixture'] is True
    assert len(manifest['runs']) == 3


def test_a_session_that_recorded_no_commit_or_closure_says_unknown(
    demo: pathlib.Path, exported: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 'bare', tree='abc')
        store, plan, runs = reopen(demo, exported)
        again = bundle.export(store, plan, runs, tmp_path / 'other' / exported.name, out=lines.append)

    manifest = manifest_of(again)
    assert (manifest['commit'], manifest['closure']) == ('unknown', 'unknown')
    assert any('recorded no commit, closure' in line for line in lines)


def test_a_source_bundle_without_a_commit_is_named_by_its_tree_and_not_told_to_rerun_setup(
    demo: pathlib.Path, exported: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 'unpacked', commit='', closure='c' * 64)
        store, plan, runs = reopen(demo, exported)
        again = bundle.export(store, plan, runs, tmp_path / 'other' / exported.name, out=lines.append)

    manifest = manifest_of(again)
    assert (manifest['tree'], manifest['commit'], manifest['closure']) == ('abc', 'unknown', 'c' * 64)
    assert any('no git commit (a source bundle)' in line for line in lines)
    assert not any('run the setup cell' in line for line in lines)


def test_a_loaded_bundle_lists_its_files_and_each_runs_labels_as_the_manifest_has_them(exported: pathlib.Path) -> None:
    manifest = manifest_of(exported)

    loaded = bundle.load(exported)

    assert loaded.files == tuple(manifest['contents'])
    assert 'summary.json' in loaded.files
    assert [run.labels for run in loaded.runs] == [tuple(entry['labels']) for entry in manifest['runs']]
    assert all(run.labels for run in loaded.runs)


def test_a_scratch_run_keeps_its_scratch_mark_arm_seed_and_fold(exported: pathlib.Path) -> None:
    manifest = manifest_of(exported)
    loaded = bundle.load(exported)

    scratch = [entry for entry in manifest['runs'] if entry['scratch']]
    planned = [entry for entry in manifest['runs'] if not entry['scratch']]

    assert len(scratch) == 1
    assert (scratch[0]['arm'], scratch[0]['seed'], scratch[0]['held_out']) == ('base', 3, 'S3')
    assert all(entry['scratch'] is False and entry['seed'] == 1 for entry in planned)
    assert loaded.run(scratch[0]['key']).scratch is True
    assert manifest['status']['scratch'] is True
    assert 'scratch: a recipe outside the catalogue' in manifest['status']['marks']


def test_every_run_file_exists_names_its_keys_and_the_cards_are_the_systems_rendering(exported: pathlib.Path) -> None:
    manifest = manifest_of(exported)

    for entry in manifest['runs']:
        names = {pathlib.PurePosixPath(path).name for path in entry['files']}
        labels = entry['labels']
        cards = {f'card.{label}.{suffix}' for label in labels for suffix in ('html', 'txt')}
        assert names == {'export.csv', 'card.json', 'report.json', 'embeddings.npz'} | cards
        assert {'text', 'cross_reader'} <= set(labels)
        assert all((exported / path).is_file() for path in entry['files'])
        assert all(source['run'] == entry['key'] for source in entry['sources'].values())
        assert any('embeddings' in source for source in entry['sources'].values())

    first = bundle.load(exported).card(manifest['runs'][0]['key'], 'text')
    assert first.html.lstrip().startswith('<')
    assert first.text.strip()
    assert manifest['sources']['summary.json'] == {'plan': manifest['plan']}


def test_no_file_names_the_host_the_home_or_an_absolute_path(exported: pathlib.Path, demo: pathlib.Path) -> None:
    forbidden = [str(pathlib.Path.home()), str(demo.resolve()), str(demo)]
    host = socket.gethostname()

    for path in exported.rglob('*'):
        if path.suffix not in TEXT_SUFFIXES:
            continue

        text = path.read_text(encoding='utf-8')
        assert not [item for item in forbidden if item in text], path.name
        assert host not in text, path.name


def test_the_bundle_reads_back_with_reports_embeddings_and_the_ledger(exported: pathlib.Path) -> None:
    loaded = bundle.load(exported)
    first = loaded.runs[0]

    report = loaded.report(first.id)
    embeddings = loaded.embeddings(first.key[:12])
    ledger = loaded.resources()

    written = json.loads((first.folder / 'report.json').read_text(encoding='utf-8'))
    assert {'text', 'cross_reader'} <= set(report)
    assert report == written
    assert written['text']['metrics'][0]['name'] == {'metric': 'top', 'k': 1}
    assert embeddings is not None
    assert len(embeddings.readings) == embeddings.vectors.shape[0]
    assert set(loaded.summary) == set(report)
    assert {run.key for run in loaded.runs if not run.scratch} <= set(ledger.filter(name='run')['run'].to_list())


def test_the_embeddings_archive_carries_every_role_with_its_labels(exported: pathlib.Path) -> None:
    loaded = bundle.load(exported)

    archive = np.load(loaded.runs[0].folder / 'embeddings.npz')

    assert set(archive.files) == {'embeddings', 'subject', 'task', 'content_id', 'n_words', 'unit', 'role'}
    assert set(archive['role'].tolist()) <= {'train', 'validation', 'test', 'calibration', ''}
    assert 'test' in set(archive['role'].tolist())
    assert archive['subject'].dtype.kind == 'U'


def test_the_recorded_strip_keeps_its_fixture_mark_in_a_session_without_one(
    exported: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('THE_NB_FIXTURE', raising=False)

    strip = bundle.load(exported).status()

    assert strip.fixture is True
    assert strip.encoders[0].name == 'tiny-bert'
    assert strip.encoders[0].parity in {'none', 'passed', 'failed'}
    assert 'fixture: synthetic data' in strip.marks()


def test_a_plan_on_synthetic_data_is_a_fixture_bundle_whatever_session_exports_it(
    demo: pathlib.Path, exported: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 'clone')
        assert session.current().fixture is False
        store, plan, runs = reopen(demo, exported)
        again = bundle.export(store, plan, runs, tmp_path / 'worker' / exported.name, embeddings=False, out=quiet)

    manifest = manifest_of(again)
    assert manifest['fixture'] is True
    assert manifest['status']['fixture'] is True
    assert _export.synthetic(store, 'demo') is True
    assert _export.synthetic(store, 'zuco1') is None


def test_a_bundle_reads_and_its_strip_rebuilds_without_the_package(exported: pathlib.Path) -> None:
    script = (
        'import sys\n'
        "sys.modules['the'] = None\n"
        "sys.modules['thought_embeddings'] = None\n"
        'from the_notebook import bundle\n'
        'loaded = bundle.load(sys.argv[1])\n'
        'print(str(loaded.status()))\n'
        'print(loaded.resources().height > 0, len(loaded.runs))\n'
    )
    variables = os.environ | {'PYTHONPATH': str(SUPPORT), 'THE_NO_DOTENV': '1'}

    done = subprocess.run(
        [sys.executable, '-c', script, str(exported)], env=variables, capture_output=True, text=True, check=False
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith('status | trainer:')
    assert 'fixture: synthetic data' in done.stdout
    assert done.stdout.splitlines()[-1] == 'True 3'


def reopen(demo: pathlib.Path, exported: pathlib.Path) -> tuple[the.Store, the.train.Plan, list[the.runs.Run]]:
    """The store, the plan and the runs of an exported bundle, opened again."""
    store = the.Store(demo / 'res' / 'store')
    loaded = bundle.load(exported)
    with contextlib.chdir(demo):
        plan = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S1', 'S2'], seeds=[1])

    return store, plan, [the.runs.open(store, run.key) for run in loaded.runs]


def test_exporting_again_keeps_other_ledgers_and_leaves_an_unchanged_bundle_alone(
    exported: pathlib.Path, demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    other = exported / 'resources' / 'earlier'
    other.mkdir(parents=True)
    (other / 'stages.jsonl').write_text('', encoding='utf-8')
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 's2')
        patch.setenv('THE_NB_FIXTURE', '1')
        store, plan, runs = reopen(demo, exported)
        again = bundle.export(store, plan, runs, exported, out=lines.append)
        stamp = (again / 'manifest.json').stat().st_mtime_ns
        third = bundle.export(store, plan, runs, exported, out=lines.append)

    assert again == third == exported
    assert (again / 'resources' / 'earlier' / 'stages.jsonl').is_file()
    assert (again / 'resources' / 's1' / 'stages.jsonl').is_file()
    assert lines[-1].startswith('bundle unchanged: ')
    assert (third / 'manifest.json').stat().st_mtime_ns == stamp
    assert not list(exported.parent.glob(f'{exported.name}.*'))


def test_a_plan_whose_pin_another_plan_moved_still_gets_its_snapshot_from_its_runs(
    exported: pathlib.Path, demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Another selection of the same experiment re-pins the plan name; the dashboard then knows it by its runs only."""
    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 's9')
        store, plan, runs = reopen(demo, exported)
        with contextlib.chdir(demo):
            other = the.train.plan(store, 'demo', 'demo', arms=['base'], folds=['S3'], seeds=[1])

        assert other.key != plan.key
        with pytest.raises(the.dash.DashError):
            the.dash.snapshot(store, tmp_path / 'direct.html', plan=plan.key)

        moved = bundle.export(store, plan, runs, tmp_path / 'moved', embeddings=False, out=quiet)

    assert (moved / 'snapshot.html').is_file()
    snapshot = bundle.load(moved).manifest['snapshot']
    assert isinstance(snapshot, dict)
    assert snapshot['written'] is True


def test_a_folder_that_is_not_this_plans_bundle_is_refused_and_kept(
    exported: pathlib.Path, demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    mine = tmp_path / 'my-results'
    mine.mkdir()
    (mine / 'thesis-figures.txt').write_text('keep me', encoding='utf-8')

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 's3')
        store, plan, runs = reopen(demo, exported)
        with pytest.raises(session.Stop) as stopped:
            bundle.export(store, plan, runs, mine, embeddings=False, snapshot=False, out=quiet)

        with pytest.raises(session.Stop):
            bundle.export(store, plan, runs, exported.parent, embeddings=False, snapshot=False, out=quiet)

    assert 'dest is the bundle folder, not its parent' in str(stopped.value)
    assert (mine / 'thesis-figures.txt').read_text(encoding='utf-8') == 'keep me'
    assert (exported / 'manifest.json').is_file()


def test_a_swap_cut_between_its_renames_is_restored_with_every_ledger(
    exported: pathlib.Path, demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    copy = tmp_path / 'results' / exported.name
    shutil.copytree(exported, copy)
    (copy / 'resources' / 'lost-vm').mkdir()
    (copy / 'resources' / 'lost-vm' / 'stages.jsonl').write_text('', encoding='utf-8')
    copy.rename(copy.with_name(f'{copy.name}.old-dead-1-0'))
    (copy.parent / f'{copy.name}.partial-dead-1').mkdir()
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 's4')
        store, plan, runs = reopen(demo, exported)
        bundle.export(store, plan, runs, copy, embeddings=False, snapshot=False, out=lines.append)

    assert lines[0] == f'restored {copy.name} from an export that stopped while replacing it'
    assert (copy / 'resources' / 'lost-vm' / 'stages.jsonl').is_file()
    assert not (copy.parent / f'{copy.name}.old-dead-1-0').exists()


def inodes(folder: pathlib.Path) -> dict[str, int]:
    """Every file of a folder by relative path, with its inode: a rewritten file gets a new one."""
    return {path.relative_to(folder).as_posix(): path.stat().st_ino for path in folder.rglob('*') if path.is_file()}


def test_a_new_sessions_ledger_adds_its_folder_and_the_manifest_and_rewrites_nothing_else(
    exported: pathlib.Path, demo: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    copy = tmp_path / 'results' / exported.name
    shutil.copytree(exported, copy)
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, demo, tmp_path / 'settle')
        patch.setenv('THE_NB_FIXTURE', '1')
        store, plan, runs = reopen(demo, exported)
        bundle.export(store, plan, runs, copy, out=quiet)
        before = inodes(copy)
        setup(patch, demo, tmp_path / 'later')
        patch.setenv('THE_NB_FIXTURE', '1')
        resources.record('run', 1.0, 2.0, 'hit', plan=plan.key, run=runs[0].key)
        # A file copy this session left when a sync of it was cut.
        (copy / 'summary.json.partial-later-1').write_text('{', encoding='utf-8')
        bundle.export(store, plan, runs, copy, out=lines.append)

    after = inodes(copy)
    rewritten = {path for path in before.keys() & after.keys() if before[path] != after[path]}
    assert sorted(after.keys() - before.keys()) == ['resources/later/session.json', 'resources/later/stages.jsonl']
    assert rewritten == {'manifest.json'}
    assert lines[-1].startswith('bundle updated: ') and '2 files' in lines[-1]
    assert sorted(manifest_of(copy)['contents']) == sorted(after.keys() - {'manifest.json'})
    assert not [path for path in copy.rglob('*') if '.partial-' in path.name]
    assert len(bundle.load(copy).runs) == 3


def test_a_bundle_whose_file_differs_from_its_manifest_is_refused(
    exported: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    copy = tmp_path / exported.name
    shutil.copytree(exported, copy)
    run = manifest_of(copy)['runs'][0]['id']
    with (copy / 'runs' / run / 'export.csv').open('a', encoding='utf-8') as file:
        file.write('torn\n')

    with pytest.raises(session.Stop) as stopped:
        bundle.load(copy)

    assert f'runs/{run}/export.csv' in str(stopped.value)
    assert 'differ from the manifest' in str(stopped.value)


def test_a_sync_writes_changed_files_by_rename_and_removes_unlisted_ones_after_the_manifest(
    tmp_path: pathlib.Path,
) -> None:
    dest, staging = tmp_path / 'dest', tmp_path / 'staging'
    for folder, files in ((dest, {'a.txt': 'same', 'b/c.txt': 'old', 'gone/d.txt': 'x'}), (staging, {})):
        folder.mkdir()
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding='utf-8')

    held = {'schema': 's', _swap.CONTENTS: _swap.contents(dest)}
    _swap.write_json(dest / _swap.MANIFEST, held)
    (staging / 'b').mkdir()
    (staging / 'a.txt').write_text('same', encoding='utf-8')
    (staging / 'b' / 'c.txt').write_text('newer', encoding='utf-8')
    _swap.write_json(staging / _swap.MANIFEST, {'schema': 's', _swap.CONTENTS: _swap.contents(staging)})
    kept = (dest / 'a.txt').stat().st_ino

    files, written = _swap.sync(staging, dest, 'me-1', held)

    assert (files, written) == (1, 5)
    assert (dest / 'a.txt').stat().st_ino == kept
    assert (dest / 'b' / 'c.txt').read_text(encoding='utf-8') == 'newer'
    assert not (dest / 'gone').exists()
    assert sorted(path.relative_to(dest).as_posix() for path in dest.rglob('*')) == [
        'a.txt',
        'b',
        'b/c.txt',
        'manifest.json',
    ]
    assert _swap.missing(dest, _swap.read_json(dest / _swap.MANIFEST)) == []  # type: ignore[arg-type]


def test_each_run_records_what_its_recipe_needs_and_whether_its_view_has_a_gaze_route(
    exported: pathlib.Path, demo: pathlib.Path
) -> None:
    recipe = the.train.Recipe.load(demo / 'experiments' / 'recipes' / 'demo.toml')
    fixation = recipe.replace({'view.kind': 'fixation'})

    entries = manifest_of(exported)['runs']

    assert all(entry['gaze_route'] is False for entry in entries)
    assert all('neural.sentence' in entry['requires'] for entry in entries)
    assert _export.route({'spec': {'recipe': fixation.to_dict()}}) == (fixation.requires, True)
    assert _export.route({'spec': {}}) == (None, None)


def test_publishing_over_another_exporters_bundle_replaces_it_and_leaves_no_copy(tmp_path: pathlib.Path) -> None:
    dest = tmp_path / 'b'
    for tag, text in (('one-1', 'first'), ('two-2', 'second')):
        staged = tmp_path / f'staged-{tag}'
        staged.mkdir()
        (staged / 'manifest.json').write_text(text, encoding='utf-8')
        _swap.publish(staged, dest, tag)

    assert (dest / 'manifest.json').read_text(encoding='utf-8') == 'second'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['b', 'staged-one-1', 'staged-two-2']


def test_the_scrubber_names_no_host_user_or_drive_folder_and_leaves_data_words_alone(tmp_path: pathlib.Path) -> None:
    drive = pathlib.Path('/gdrive/MyDrive/Jane Doe/the')
    home = pathlib.Path('/', 'home', 'jane')
    scrub = _scrub.Scrubber(
        {'results': drive / 'res' / 'notebooks' / 'results', 'drive': drive},
        host='Janes-MacBook-Pro.local',
        user='jane',
        home=home,
    )
    plain = _scrub.Scrubber({}, host='base', user='demo', home=pathlib.Path('/', 'home', 'someone'))
    table = tmp_path / 'export.csv'
    table.write_text('run,name,host\n00ab,demo/base/demo/loso/S1/2,base\n', encoding='utf-8')

    plain.csv(table)
    texts = [
        scrub.text(f'recorded on Janes-MacBook-Pro at 10:00 in {home}/x'),
        scrub.text(f'read from {drive}/res/data/zuco1'),
        str(scrub.json({'source': f'tier {drive}/res/store', 'host': 'x', 'path': '/srv/jane/y'})),
        plain.text('http://localhost:8787/dash, arm base, run demo/base/demo/loso/S1/2 in /srv/base/x'),
    ]

    assert texts[0] == 'recorded on <host> at 10:00 in <home>/x'
    assert texts[1] == 'read from <drive>/res/data/zuco1'
    assert texts[2] == "{'source': 'tier <drive>/res/store', 'path': 'y'}"
    assert texts[3] == 'http://localhost:8787/dash, arm base, run demo/base/demo/loso/S1/2 in /srv/<host>/x'
    assert table.read_text(encoding='utf-8') == 'run,name,host\n00ab,demo/base/demo/loso/S1/2,<host>\n'


def test_a_staged_file_naming_the_person_stops_the_export_and_names_the_file(tmp_path: pathlib.Path) -> None:
    scrub = _scrub.Scrubber({}, host='Janes-MacBook-Pro.local', user='jane', home=pathlib.Path('/', 'home', 'jane'))
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs' / 'card.json').write_text('{"note": "/opt/jane/x"}', encoding='utf-8')

    with pytest.raises(session.Stop) as stopped:
        scrub.verify(tmp_path)

    assert str(stopped.value) == 'runs/card.json would name the host or user name: nothing was published.'
    assert 'jane' not in str(stopped.value)


def test_a_folder_without_a_manifest_stops(tmp_path: pathlib.Path) -> None:
    with pytest.raises(session.Stop):
        bundle.load(tmp_path)


def test_the_demo_bundle_is_planned_run_and_exported_on_every_call(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / 'repo'
    (root / 'experiments').mkdir(parents=True)
    (root / 'experiments' / 'catalog.toml').write_text('schema = 3\n', encoding='utf-8')
    (root / 'notebooks' / 'support').mkdir(parents=True)
    lines: list[str] = []

    with pytest.MonkeyPatch.context() as patch:
        setup(patch, root, tmp_path / 'session')
        patch.setenv('THE_NB_RESULTS', str(tmp_path / 'results'))
        first = bundle.demo(out=quiet)
        stale = manifest_of(first) | {'format': 1}
        (first / 'manifest.json').write_text(json.dumps(stale), encoding='utf-8')
        second = bundle.demo(out=lines.append)

    manifest = manifest_of(second)
    assert first == second
    assert lines[-2] == '6 runs: 0 computed, 0 resumed, 6 hits'
    assert lines[-1].startswith('bundle written: ')
    assert manifest['format'] == bundle.FORMAT
    assert manifest['fixture'] is True
    assert len(manifest['runs']) == 6
