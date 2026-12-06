"""`nb.py bundle-source` and `nb.py lock`."""

import base64
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import types
from typing import Final

import nb
import pytest
from nbtools import locks
from nbtools.cells import BOOTSTRAP_SCRIPT

IGNORE: Final = 'res/\nignored.txt\n__pycache__/\n'
"""What the temporary repository ignores."""


def run(*arguments: str | pathlib.Path) -> int:
    return nb.main([str(argument) for argument in arguments])


HOST_WORKSPACE: Final = pathlib.Path(__file__).resolve().parents[1] / 'support' / 'the_colab' / 'workspace.py'
"""The host package's module that defines a bundle's manifest and tree id."""


def host_module(workspace: pathlib.Path) -> pathlib.Path:
    """Give the temporary workspace's stand-in host package the real `workspace` module (it imports only stdlib)."""
    (workspace / 'notebooks' / 'support' / 'the_colab' / 'workspace.py').write_bytes(HOST_WORKSPACE.read_bytes())

    return workspace


def git_workspace(workspace: pathlib.Path) -> pathlib.Path:
    """Make the temporary workspace a git working tree with tracked-style, untracked and ignored files (no commit)."""
    host_module(workspace)
    subprocess.run(['git', 'init', '-q'], cwd=workspace, check=True)
    (workspace / '.gitignore').write_text(IGNORE, encoding='utf-8')
    (workspace / 'README.md').write_text('# readme\n', encoding='utf-8')
    (workspace / 'crates').mkdir()
    (workspace / 'crates' / 'lib.rs').write_text('fn main() {}\n', encoding='utf-8')
    (workspace / 'script.sh').write_text('#!/bin/sh\n', encoding='utf-8')
    (workspace / 'script.sh').chmod(0o755)
    (workspace / 'ignored.txt').write_text('not shipped\n', encoding='utf-8')
    (workspace / 'res' / 'store').mkdir(parents=True)
    (workspace / 'res' / 'store' / 'artifact.bin').write_bytes(b'\0' * 1024)

    return workspace


def members(archive: pathlib.Path) -> dict[str, bytes]:
    """Name -> content of every regular file in a bundle."""
    with tarfile.open(archive) as tar:
        return {
            member.name: tar.extractfile(member).read()  # type: ignore[union-attr]
            for member in tar.getmembers()
            if member.isfile()
        }


def test_the_bundle_holds_every_unignored_file_and_nothing_from_res_or_git(workspace: pathlib.Path) -> None:
    git_workspace(workspace)
    output = workspace.parent / 'source.tar.gz'

    assert run('--root', workspace, 'bundle-source', '-o', output) == 0

    names = set(members(output))
    assert {
        'README.md',
        'crates/lib.rs',
        'script.sh',
        '.gitignore',
        'experiments/catalog.toml',
        'MANIFEST.json',
    } <= names
    assert 'ignored.txt' not in names
    assert not any(name.startswith(('res/', '.git/')) for name in names)


def test_the_manifest_maps_every_path_to_the_sha256_of_its_bytes(workspace: pathlib.Path) -> None:
    git_workspace(workspace)
    output = workspace.parent / 'source.tar.gz'
    run('--root', workspace, 'bundle-source', '-o', output)

    files = members(output)
    manifest = json.loads(files.pop('MANIFEST.json'))

    assert set(manifest) == set(files)
    assert manifest['README.md'] == hashlib.sha256(b'# readme\n').hexdigest()
    assert all(hashlib.sha256(content).hexdigest() == manifest[name] for name, content in files.items())


def test_the_bundle_does_not_contain_itself_when_written_inside_the_workspace(workspace: pathlib.Path) -> None:
    git_workspace(workspace)
    output = workspace / 'out' / 'source.tar.gz'
    run('--root', workspace, 'bundle-source', '-o', output)
    first = output.read_bytes()

    assert run('--root', workspace, 'bundle-source', '-o', output) == 0

    assert not any(name.startswith('out/') for name in members(output))
    assert output.read_bytes() == first


def test_the_same_tree_gives_the_same_bundle_bytes(workspace: pathlib.Path) -> None:
    git_workspace(workspace)
    first, second = workspace.parent / 'a.tar.gz', workspace.parent / 'b.tar.gz'

    run('--root', workspace, 'bundle-source', '-o', first)
    run('--root', workspace, 'bundle-source', '-o', second)

    assert first.read_bytes() == second.read_bytes()


def test_the_command_prints_the_file_count_the_bytes_and_the_tree_id(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git_workspace(workspace)
    output = workspace.parent / 'source.tar.gz'

    run('--root', workspace, 'bundle-source', '-o', output)

    text = capsys.readouterr().out
    count = len(members(output)) - 1
    assert f'files {count}, bytes ' in text
    assert 'tree id ' in text


def test_a_tracked_file_deleted_from_the_tree_is_left_out(workspace: pathlib.Path) -> None:
    git_workspace(workspace)
    subprocess.run(['git', 'add', 'README.md'], cwd=workspace, check=True)
    (workspace / 'README.md').unlink()
    output = workspace.parent / 'source.tar.gz'

    assert run('--root', workspace, 'bundle-source', '-o', output) == 0

    assert 'README.md' not in members(output)


def test_the_host_module_defines_the_manifest_and_the_tree_id_when_it_is_importable(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git_workspace(workspace)
    module = workspace / 'notebooks' / 'support' / 'the_colab' / 'workspace.py'
    module.write_text(
        "MANIFEST_NAME = 'MANIFEST.json'\n\n\n"
        'def manifest(root):\n'
        "    return {'README.md': 'host-hash', 'crates/lib.rs': 'other'}\n\n\n"
        "def tree_id(manifest):\n    return f'tree:{len(manifest)}'\n",
        encoding='utf-8',
    )
    output = workspace.parent / 'source.tar.gz'

    run('--root', workspace, 'bundle-source', '-o', output)

    files = members(output)
    assert json.loads(files['MANIFEST.json'])['README.md'] == 'host-hash'
    assert 'tree id tree:2' in capsys.readouterr().out


def test_without_the_host_module_the_command_fails_with_a_plain_line(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git_workspace(workspace)
    (workspace / 'notebooks' / 'support' / 'the_colab' / 'workspace.py').unlink()

    assert run('--root', workspace, 'bundle-source', '-o', workspace.parent / 'source.tar.gz') == 1

    assert 'the host package cannot list the workspace' in capsys.readouterr().err


def test_outside_a_git_working_tree_the_command_fails_with_a_plain_line(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    host_module(workspace)

    assert run('--root', workspace, 'bundle-source', '-o', workspace.parent / 'source.tar.gz') == 1

    assert 'its tree cannot be listed' in capsys.readouterr().err


def run_bootstrap(
    clone: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, str],
    *,
    loaded: types.ModuleType | None = None,
) -> tuple[pathlib.Path, dict[str, object]]:
    """Run the real bootstrap cell as Colab would, with a fake `google.colab`; return the root and its globals.

    Note:
        The kernel starts with no `the_colab` imported, or with `loaded` as the one an earlier run left behind.
    """
    source = BOOTSTRAP_SCRIPT.read_text(encoding='utf-8')
    fixed = "pathlib.Path('/content/thought-embeddings')"
    assert fixed in source
    source = source.replace(fixed, f'pathlib.Path({str(clone)!r})')

    colab = types.ModuleType('google.colab')
    colab.userdata = types.SimpleNamespace(get=lambda name: '')  # type: ignore[attr-defined]
    google = types.ModuleType('google')
    google.colab = colab  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'google', google)
    monkeypatch.setitem(sys.modules, 'google.colab', colab)
    for name in ('THE_SOURCE', 'THE_REPO', 'THE_REF', 'GITHUB_TOKEN', 'THE_NB_ROOT'):
        monkeypatch.delenv(name, raising=False)

    for name, value in settings.items():
        monkeypatch.setenv(name, value)

    monkeypatch.setattr(sys, 'path', list(sys.path))
    clone.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(clone.parent)
    previous = {name: module for name, module in sys.modules.items() if name.split('.')[0] == 'the_colab'}
    for name in previous:
        del sys.modules[name]

    if loaded is not None:
        sys.modules['the_colab'] = loaded

    cell: dict[str, object] = {'__name__': '__main__'}
    try:
        exec(compile(source, '<bootstrap>', 'exec'), cell)  # noqa: S102 - the cell under test
        root = pathlib.Path(os.environ['THE_NB_ROOT'])
    finally:
        for name in [name for name in sys.modules if name.split('.')[0] == 'the_colab']:
            del sys.modules[name]

        sys.modules.update(previous)
        os.environ.pop('THE_NB_ROOT', None)

    return root, cell


def bundled(workspace: pathlib.Path, name: str = 'source.tar.gz') -> pathlib.Path:
    """A source bundle of the temporary git workspace."""
    git_workspace(workspace)
    archive = workspace.parent / name
    assert run('--root', workspace, 'bundle-source', '-o', archive) == 0

    return archive


def test_a_bundle_extracts_through_the_bootstrap_cell_into_a_workspace(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = bundled(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'

    root, _ = run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})

    assert root.resolve() == clone.resolve()
    manifest = json.loads((clone / 'MANIFEST.json').read_text(encoding='utf-8'))
    assert (clone / 'experiments' / 'catalog.toml').is_file()
    assert (clone / 'notebooks' / 'support').is_dir()
    assert not (clone / 'res').exists()
    assert not (clone / 'ignored.txt').exists()
    assert all(hashlib.sha256((clone / name).read_bytes()).hexdigest() == digest for name, digest in manifest.items())
    assert f'workspace: {clone} (tree id ' in capsys.readouterr().out


def test_the_same_bundle_is_not_unpacked_again(workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = bundled(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'
    run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})
    (clone / 'kept.txt').write_text('still here\n', encoding='utf-8')

    run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})

    assert (clone / 'kept.txt').is_file()


def test_a_new_bundle_replaces_the_tree_and_keeps_res(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = bundled(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'
    run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})
    (clone / 'res' / 'store').mkdir(parents=True)
    (clone / 'res' / 'store' / 'kept.bin').write_bytes(b'kept')
    (workspace / 'README.md').write_text('# a newer readme\n', encoding='utf-8')
    assert run('--root', workspace, 'bundle-source', '-o', archive) == 0
    capsys.readouterr()

    run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})

    assert 'changed since' in capsys.readouterr().out
    assert (clone / 'README.md').read_text(encoding='utf-8') == '# a newer readme\n'
    assert (clone / 'res' / 'store' / 'kept.bin').read_bytes() == b'kept'


def test_a_new_bundle_in_a_kernel_that_loaded_the_old_package_stops_after_the_swap_and_asks_for_a_restart(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = bundled(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'
    run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})
    (workspace / 'README.md').write_text('# a newer readme\n', encoding='utf-8')
    assert run('--root', workspace, 'bundle-source', '-o', archive) == 0
    old = types.ModuleType('the_colab')

    with pytest.raises(Exception) as stopped:
        run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)}, loaded=old)

    rendered = stopped.value._render_traceback_()  # type: ignore[attr-defined]
    assert len(rendered) == 1
    assert 'restart the session' in rendered[0]
    assert (clone / 'README.md').read_text(encoding='utf-8') == '# a newer readme\n'

    root, _ = run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})

    assert root.resolve() == clone.resolve()


def test_a_bad_bundle_stops_with_one_line_and_a_later_good_one_still_unpacks(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = bundled(workspace)
    broken = workspace.parent / 'broken.tar.gz'
    broken.write_bytes(archive.read_bytes()[: archive.stat().st_size // 2])
    clone = workspace.parent / 'clone' / 'thought-embeddings'

    with pytest.raises(Exception) as stopped:
        run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(broken)})

    rendered = stopped.value._render_traceback_()  # type: ignore[attr-defined]
    assert len(rendered) == 1
    assert rendered[0].startswith(f'Could not unpack THE_SOURCE {broken}')
    assert not clone.exists()

    root, _ = run_bootstrap(clone, monkeypatch, {'THE_SOURCE': str(archive)})

    assert root.resolve() == clone.resolve()


def test_with_no_settings_it_clones_the_main_branch_of_the_projects_repository(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def refused(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(command))

        return subprocess.CompletedProcess(command, 1, b'', b'')

    monkeypatch.setattr(subprocess, 'run', refused)

    with pytest.raises(Exception) as stopped:
        run_bootstrap(tmp_path / 'clone' / 'thought-embeddings', monkeypatch, {})

    repository = 'https://github.com/victor-iyi/thought-embeddings.git'
    assert stopped.value._render_traceback_()[0].startswith(f'Could not get main of {repository}.')  # type: ignore[attr-defined]
    assert calls[0][:2] == ['git', 'clone']
    assert repository in calls[0]


def test_a_repository_url_holding_a_token_is_refused_without_printing_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {'THE_REPO': 'https://ghp_secret@github.com/owner/repo.git', 'THE_REF': 'main'}

    with pytest.raises(Exception) as stopped:
        run_bootstrap(tmp_path / 'clone' / 'thought-embeddings', monkeypatch, settings)

    line = stopped.value._render_traceback_()[0]  # type: ignore[attr-defined]
    assert 'GITHUB_TOKEN' in line
    assert 'ghp_secret' not in line


def git_repository(workspace: pathlib.Path) -> str:
    """Commit the temporary workspace in its own throwaway repository; return the commit."""
    git_workspace(workspace)
    identity = ['-c', 'user.name=test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false']
    subprocess.run(['git', 'add', '-A'], cwd=workspace, check=True)
    subprocess.run(['git', *identity, 'commit', '-q', '-m', 'tree'], cwd=workspace, check=True)

    return subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=workspace, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_a_clone_passes_the_token_through_the_environment_and_keeps_no_global_of_it(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = git_repository(workspace)
    calls: list[tuple[list[str], dict[str, str]]] = []
    real = subprocess.run

    def recording(command: list[str], **options: object) -> subprocess.CompletedProcess[bytes]:
        calls.append((list(command), dict(options.get('env') or {})))  # type: ignore[arg-type]

        return real(command, **options)  # type: ignore[call-overload]

    monkeypatch.setattr(subprocess, 'run', recording)
    clone = workspace.parent / 'clone' / 'thought-embeddings'
    settings = {'THE_REPO': str(workspace), 'THE_REF': commit, 'GITHUB_TOKEN': 'token-value'}

    root, cell = run_bootstrap(clone, monkeypatch, settings)

    basic = base64.b64encode(b'x-access-token:token-value').decode()
    git_calls = [(command, env) for command, env in calls if 'clone' in command or 'checkout' in command]
    assert root.resolve() == clone.resolve()
    assert len(git_calls) == 2
    assert all(basic not in ' '.join(command) for command, _ in calls)
    assert all(env['GIT_CONFIG_VALUE_0'] == f'Authorization: Basic {basic}' for _, env in git_calls)
    assert not any('token-value' in repr(value) or basic in repr(value) for value in cell.values())
    assert f'(commit {commit[:12]})' in capsys.readouterr().out


def test_a_ref_that_cannot_be_fetched_stops_with_one_line(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repository(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'

    with pytest.raises(Exception) as stopped:
        run_bootstrap(clone, monkeypatch, {'THE_REPO': str(workspace), 'THE_REF': 'no-such-ref'})

    assert stopped.value._render_traceback_()[0].startswith('Could not get no-such-ref of ')  # type: ignore[attr-defined]
    assert not clone.exists()


def trivial_crate(folder: pathlib.Path, name: str, *, workspace_table: bool) -> None:
    """A crate with no dependencies, so cargo needs no network to resolve it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'src').mkdir(exist_ok=True)
    (folder / 'src' / 'lib.rs').write_text('', encoding='utf-8')
    table = '\n[workspace]\n' if workspace_table else ''
    (folder / 'Cargo.toml').write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2024"\n{table}', encoding='utf-8'
    )


@pytest.mark.slow
def test_lock_copies_the_root_lock_and_lets_cargo_settle_the_helper(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('CARGO_NET_OFFLINE', 'true')
    trivial_crate(workspace, 'root-crate', workspace_table=True)
    subprocess.run(['cargo', 'generate-lockfile', '--offline'], cwd=workspace, check=True, capture_output=True)
    helper = workspace / 'notebooks' / 'rust' / 'the-notebook'
    trivial_crate(helper, 'the-notebook', workspace_table=True)
    fixed_locks([], monkeypatch)

    assert run('--root', workspace, 'lock') == 0

    lock = (helper / 'Cargo.lock').read_text(encoding='utf-8')
    assert 'name = "the-notebook"' in lock
    assert 'mismatch check: 0 found' in capsys.readouterr().out


def fixed_locks(mismatches: list[str], monkeypatch: pytest.MonkeyPatch, notes: list[str] | None = None) -> None:
    """A lock comparison that answers `mismatches` and `notes` for every lock."""
    fixed = locks.Comparison(tuple(mismatches), tuple(notes or ()))
    monkeypatch.setattr(locks, 'compare', lambda root_lock, other_lock: fixed)


def lock_workspace(
    workspace: pathlib.Path, answer: list[str], monkeypatch: pytest.MonkeyPatch, *, notes: list[str] | None = None
) -> pathlib.Path:
    """A root crate and a helper crate with no dependencies, both locks, and a lock check whose answer is fixed."""
    monkeypatch.setenv('CARGO_NET_OFFLINE', 'true')
    trivial_crate(workspace, 'root-crate', workspace_table=True)
    subprocess.run(['cargo', 'generate-lockfile', '--offline'], cwd=workspace, check=True, capture_output=True)
    helper = workspace / 'notebooks' / 'rust' / 'the-notebook'
    trivial_crate(helper, 'the-notebook', workspace_table=True)
    subprocess.run(['cargo', 'generate-lockfile', '--offline'], cwd=helper, check=True, capture_output=True)
    fixed_locks(answer, monkeypatch, notes)

    return helper


@pytest.mark.slow
def test_lock_prints_the_closure_notes_of_the_lock_it_wrote(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_workspace(workspace, [], monkeypatch, notes=['serde 1.0.2: gains serde_derive 1.0.2'])

    assert run('--root', workspace, 'lock') == 0

    assert capsys.readouterr().out.count('note: serde 1.0.2: gains serde_derive 1.0.2') == 1


@pytest.mark.slow
def test_lock_with_a_mismatch_exits_one_names_it_and_leaves_the_helper_lock_alone(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = lock_workspace(workspace, ['serde 1.0.1: the root lock has 1.0.2'], monkeypatch)
    before = (helper / 'Cargo.lock').read_bytes()

    assert run('--root', workspace, 'lock') == 1

    assert 'mismatch: serde 1.0.1: the root lock has 1.0.2' in capsys.readouterr().err
    assert (helper / 'Cargo.lock').read_bytes() == before


@pytest.mark.slow
def test_lock_that_cargo_cannot_resolve_leaves_the_helper_lock_alone(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = lock_workspace(workspace, [], monkeypatch)
    (helper / 'Cargo.lock').write_text('# the committed helper lock\n', encoding='utf-8')
    manifest = helper / 'Cargo.toml'
    manifest.write_text(manifest.read_text(encoding='utf-8') + '\n[dependencies]\nnot-a-crate = "9"\n')

    assert run('--root', workspace, 'lock') == 1

    assert 'cargo metadata failed' in capsys.readouterr().err
    assert (helper / 'Cargo.lock').read_text(encoding='utf-8') == '# the committed helper lock\n'
    assert not (helper.parent / '.the-notebook.lock').exists()


@pytest.mark.slow
def test_lock_starts_from_the_helper_lock_when_it_agrees_and_from_the_root_lock_when_fresh(
    workspace: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_workspace(workspace, [], monkeypatch)

    assert run('--root', workspace, 'lock') == 0
    assert 'resolved from its own lock' in capsys.readouterr().out

    assert run('--root', workspace, 'lock', '--fresh') == 0
    assert 'resolved from the root lock' in capsys.readouterr().out


def test_lock_without_a_helper_crate_says_so(workspace: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    (workspace / 'Cargo.lock').write_text('version = 4\n', encoding='utf-8')

    assert run('--root', workspace, 'lock') == 1

    assert 'no helper crate to lock' in capsys.readouterr().err


def test_a_clone_with_no_record_is_used_until_a_secret_names_another_tree(
    workspace: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = git_repository(workspace)
    clone = workspace.parent / 'clone' / 'thought-embeddings'
    clone.parent.mkdir(parents=True)
    subprocess.run(['git', 'clone', '-q', str(workspace), str(clone)], check=True)
    (clone / 'kept.txt').write_text("made by the cell's own clone\n", encoding='utf-8')

    root, _ = run_bootstrap(clone, monkeypatch, {})

    assert root.resolve() == clone.resolve()
    assert (clone / 'kept.txt').is_file()

    run_bootstrap(clone, monkeypatch, {'THE_REF': 'some-branch'})

    assert (clone / 'kept.txt').is_file()

    run_bootstrap(clone, monkeypatch, {'THE_REPO': str(workspace), 'THE_REF': commit})

    assert 'changed since' in capsys.readouterr().out
    assert not (clone / 'kept.txt').exists()
