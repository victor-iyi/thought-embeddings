"""The workspace: finding it, naming working workspaces, and the manifest and tree id a build key rests on."""

import json
import pathlib
import re
import shutil
import subprocess

import pytest
from the_colab import workspace

REPO = pathlib.Path(__file__).resolve().parents[3]

INCLUDE = re.compile(r'include_(?:str|bytes)!\s*\(\s*(concat!\s*\(\s*)?"([^"]+)"')
"""A literal `include_str!`/`include_bytes!` path, or the first literal of a `concat!` one."""


def _git(root: pathlib.Path, *argv: str) -> None:
    """Run git in a scratch repository."""
    subprocess.run(['git', *argv], cwd=root, check=True, capture_output=True)


@pytest.fixture
def tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A small git workspace: keyed files, a notebook, an ignored file and an untracked one."""
    root = tmp_path / 'tree'
    for name, text in {
        'experiments/catalog.toml': 'experiments = []\n',
        'crates/a/src/lib.rs': 'pub fn a() {}\n',
        'notebooks/support/the_colab/__init__.py': '"""Host."""\n',
        'notebooks/rust/the-notebook/src/lib.rs': '//! Helper.\n',
        'notebooks/python/one.ipynb': '{}\n',
        '.gitignore': 'res/\nignored.txt\n',
        'ignored.txt': 'not listed\n',
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding='utf-8')

    _git(root, 'init', '--quiet')
    _git(root, 'add', '.')
    (root / 'untracked.toml').write_text('new = true\n', encoding='utf-8')
    (root / 'res' / 'store').mkdir(parents=True)
    (root / 'res' / 'store' / 'artifact').write_text('scratch\n', encoding='utf-8')

    return root


def test_manifest_lists_tracked_and_untracked_files_but_not_ignored_ones(tree: pathlib.Path) -> None:
    """Untracked files are covered (a dirty tree keys differently); ignored files and `res/` are not."""
    listed = workspace.manifest(tree)

    assert 'untracked.toml' in listed
    assert 'crates/a/src/lib.rs' in listed
    assert 'ignored.txt' not in listed
    assert not any(name.startswith('res/') for name in listed)
    assert listed['crates/a/src/lib.rs'] == workspace.sha256(tree / 'crates/a/src/lib.rs')


def test_tree_id_changes_with_keyed_files_and_not_with_notebooks(tree: pathlib.Path) -> None:
    """A file outside `notebooks/` re-keys every product; a notebook, the host package and the helper crate do not."""

    def tree_id() -> str:
        return workspace.tree_id(workspace.manifest(tree))

    before = tree_id()
    (tree / 'notebooks/python/one.ipynb').write_text('{"cells": []}\n', encoding='utf-8')
    (tree / 'notebooks/support/the_colab/__init__.py').write_text('"""Changed."""\n', encoding='utf-8')
    (tree / 'notebooks/rust/the-notebook/src/lib.rs').write_text('//! Changed.\n', encoding='utf-8')
    after_notebooks = tree_id()
    (tree / 'untracked.toml').write_text('new = false\n', encoding='utf-8')
    after_untracked = tree_id()

    assert after_notebooks == before
    assert after_untracked != before


def test_reading_the_commit_never_writes_the_repositorys_index(tree: pathlib.Path) -> None:
    """Every setup asks git for the commit; the query must not refresh or lock `.git/index` under the owner."""
    _git(tree, '-c', 'user.name=test', '-c', 'user.email=test@example.invalid', 'commit', '--quiet', '-m', 'one')
    (tree / 'crates/a/src/lib.rs').touch()
    before = (tree / '.git' / 'index').read_bytes()

    found = workspace.commit(tree)
    workspace.manifest(tree)

    assert found is not None
    assert (tree / '.git' / 'index').read_bytes() == before


def test_a_source_bundle_manifest_gives_the_same_tree_id_as_git(tree: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """A bundle unpacked without `.git` (its `MANIFEST.json` lists the files) keys exactly like the git tree."""
    from_git = workspace.manifest(tree)
    bundle = tmp_path / 'bundle'
    for name in from_git:
        (bundle / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tree / name, bundle / name)

    (bundle / workspace.MANIFEST_NAME).write_text(json.dumps(from_git), encoding='utf-8')

    from_bundle = workspace.manifest(bundle)

    assert from_bundle == from_git
    assert workspace.tree_id(from_bundle) == workspace.tree_id(from_git)


def test_a_bundle_file_edited_after_unpacking_is_hashed_as_it_is_now(
    tree: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The bundle's manifest gives the file list only; content is hashed from disk, so an edit re-keys."""
    listed = workspace.manifest(tree)
    bundle = tmp_path / 'bundle'
    shutil.copytree(tree, bundle, ignore=shutil.ignore_patterns('.git'))
    (bundle / workspace.MANIFEST_NAME).write_text(json.dumps(listed), encoding='utf-8')
    (bundle / 'crates/a/src/lib.rs').write_text('pub fn a() -> u8 { 1 }\n', encoding='utf-8')

    edited = workspace.manifest(bundle)

    assert workspace.tree_id(edited) != workspace.tree_id(listed)


def test_a_folder_without_git_or_bundle_manifest_is_refused(tmp_path: pathlib.Path) -> None:
    """With nothing to list the tree from, the manifest refuses rather than guessing."""
    with pytest.raises(workspace.WorkspaceError, match='MANIFEST.json'):
        workspace.manifest(tmp_path)


def test_tree_id_of_this_repository_is_a_stable_sha256() -> None:
    """The repository's own tree hashes twice to the same 64-hex id."""
    first = workspace.tree_id(workspace.manifest(REPO))
    second = workspace.tree_id(workspace.manifest(REPO))

    assert first == second
    assert re.fullmatch(r'[0-9a-f]{64}', first)


def test_every_file_compiled_in_or_read_by_a_build_script_is_keyed() -> None:
    """No `include_str!`/`include_bytes!` input, lock or toolchain file leaves the keyed roots or the manifest."""
    listed = workspace.manifest(REPO)
    sources = [
        path for top in ('crates', 'bindings') for path in (REPO / top).rglob('*.rs') if 'target' not in path.parts
    ]
    inputs: list[pathlib.Path] = []
    for source in sources:
        text = source.read_text(encoding='utf-8', errors='replace')
        for match in INCLUDE.finditer(text):
            found = (source.parent / match.group(2)).resolve()
            # A `concat!` path names a folder prefix; everything under it must be keyed.
            inputs.extend(sorted(found.parent.rglob('*')) if match.group(1) else [found])

    inputs += [REPO / 'Cargo.lock', REPO / 'closures.lock', REPO / 'rust-toolchain.toml']

    outside = []
    for found in inputs:
        if not found.is_file():
            continue

        name = found.relative_to(REPO).as_posix()
        if not workspace.keyed(name) or name not in listed:
            outside.append(name)

    assert len(inputs) > 20
    assert outside == []


def test_working_names_the_clone_and_generated_workspaces(tmp_path: pathlib.Path) -> None:
    """'clone' is the root; 'demo', 'overlay:<name>' and 'fixture:<name>' live under the scratch folder."""
    clone = workspace.working(tmp_path, 'clone')
    demo = workspace.working(tmp_path, 'demo')
    overlay = workspace.working(tmp_path, 'overlay:spaces')
    fixture = workspace.working(tmp_path, 'fixture:readers')

    assert (clone.path, clone.generated, clone.fixture) == (tmp_path, False, False)
    assert (demo.path, demo.spec, demo.fixture) == (tmp_path / 'res/notebooks/demo', 'demo', True)
    assert (overlay.spec, overlay.fixture) == ('overlay:spaces', False)
    assert fixture.spec == 'fixture:readers'
    assert fixture.fixture


@pytest.mark.parametrize('spec', ['', 'overlay', 'overlay:', 'overlay:../x', 'store:x'])
def test_working_refuses_an_unknown_spec(tmp_path: pathlib.Path, spec: str) -> None:
    """A spec that names no workspace is refused with the accepted forms."""
    with pytest.raises(workspace.WorkspaceError, match='clone'):
        workspace.working(tmp_path, spec)


def test_find_root_walks_up_from_a_nested_folder(tree: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From any folder inside, the root is the nearest one holding the marker and the support folder."""
    monkeypatch.delenv('THE_NB_ROOT', raising=False)
    nested = tree / 'notebooks' / 'python'

    assert workspace.find_root(nested) == tree.resolve()
    assert workspace.find_root(tree.parent) is None


def test_find_root_prefers_the_recorded_root(tree: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded `THE_NB_ROOT` wins over the working directory (a child standing in a demo root)."""
    monkeypatch.setenv('THE_NB_ROOT', str(tree))

    assert workspace.find_root(pathlib.Path('/')) == tree.resolve()


def test_closure_and_toolchain_are_read_from_the_repository() -> None:
    """The card's closure hash and the key's rustc channel come from the committed files."""
    assert re.fullmatch(r'[0-9a-f]{64}', workspace.closure(REPO) or '')
    assert workspace.toolchain(REPO)
