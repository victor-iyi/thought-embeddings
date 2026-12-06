"""The notebooks' environment: synced exactly as locked and once; the package installed once per key, in its folder."""

import pathlib
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Sequence

import pytest
from the_colab import env, runtime

NOTEBOOKS = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A workspace with copies of the notebooks' manifest, lock and Python pin."""
    for name in ('pyproject.toml', 'uv.lock', '.python-version'):
        (tmp_path / 'notebooks').mkdir(exist_ok=True)
        shutil.copyfile(NOTEBOOKS / name, tmp_path / 'notebooks' / name)

    return tmp_path


class FakeUv:
    """Stands in for `subprocess.run` of uv: records each call and makes the environment's interpreter."""

    def __init__(self, root: pathlib.Path) -> None:
        """No calls yet."""
        self.root = root
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str], **options: object) -> subprocess.CompletedProcess[str]:
        """Record the call; a sync creates `bin/python`, an install fills its `--target` folder."""
        self.calls.append(list(argv))
        if 'install' in argv:
            package = pathlib.Path(argv[argv.index('--target') + 1]) / env.MODULE
            package.mkdir(parents=True)
            (package / '__init__.py').write_text('', encoding='utf-8')

        if 'sync' in argv:
            python = env.python_of(env.folder(self.root))
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text('', encoding='utf-8')
            assert options['env']['UV_PROJECT_ENVIRONMENT'] == str(env.folder(self.root))  # type: ignore[index]

        return subprocess.CompletedProcess(list(argv), 0, '', '')


def test_the_sync_is_locked_and_keeps_the_installed_wheel(root: pathlib.Path) -> None:
    """`--locked` refuses a stale lock; `--inexact` keeps the wheel a sync would otherwise remove; no dev tools."""
    argv = env.sync_command(['uv'], root, ['gpu'])

    assert argv[:5] == ['uv', 'sync', '--locked', '--inexact', '--no-dev']
    assert argv[argv.index('--project') + 1] == str(root / 'notebooks')
    assert argv[-2:] == ['--extra', 'gpu']


def test_ensure_syncs_once_per_lock_and_again_when_the_lock_changes(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rerun with the same lock and extras runs nothing; an edited lock or a new extra syncs again."""
    fake = FakeUv(root)
    monkeypatch.setattr(env.subprocess, 'run', fake)
    monkeypatch.setattr(env, 'uv', lambda: ['uv'])

    first = env.ensure(root)
    env.ensure(root)
    syncs_after_rerun = len(fake.calls)
    env.ensure(root, extras=['gpu'])
    (root / 'notebooks' / 'uv.lock').write_text('changed\n', encoding='utf-8')
    env.ensure(root, extras=['gpu'])

    assert first.python == root / 'res/notebooks/env/bin/python'
    assert syncs_after_rerun == 1
    assert len(fake.calls) == 3


def test_an_edit_to_the_manifest_alone_does_not_sync_again(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test or tool settings change nothing a child imports; with `--locked` uv itself refuses a stale lock."""
    fake = FakeUv(root)
    monkeypatch.setattr(env.subprocess, 'run', fake)
    monkeypatch.setattr(env, 'uv', lambda: ['uv'])

    env.ensure(root)
    with (root / 'notebooks' / 'pyproject.toml').open('a', encoding='utf-8') as manifest:
        manifest.write('\n[tool.pytest.ini_options]\nmarkers = ["new"]\n')
    env.ensure(root)

    assert len(fake.calls) == 1


def test_the_package_is_installed_once_per_wheel_into_its_keys_folder(
    root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The same wheel twice installs once; a new wheel replaces the folder whole, nothing is left beside it."""
    fake = FakeUv(root)
    monkeypatch.setattr(env.subprocess, 'run', fake)
    monkeypatch.setattr(env, 'uv', lambda: ['uv'])
    environment = env.ensure(root)
    wheel = tmp_path / 'thought_embeddings-0.1.0-cp314-cp314-linux_x86_64.whl'
    site = tmp_path / 'pkg' / 'key' / 'site'

    first = env.install_wheel(environment, wheel, 'a' * 64, site)
    second = env.install_wheel(environment, wheel, 'a' * 64, site)
    third = env.install_wheel(environment, wheel, 'b' * 64, site)

    install = next(call for call in fake.calls if 'install' in call)
    assert (first, second, third) == (True, False, True)
    assert '--no-deps' in install
    assert install[install.index('--python') + 1] == str(environment.python)
    assert env.installed(site) == 'b' * 64
    assert sorted(path.name for path in site.parent.iterdir()) == ['site']


def _wheel(folder: pathlib.Path) -> pathlib.Path:
    """A minimal pure wheel of the package's import name, enough for an installer."""
    wheel = folder / 'thought_embeddings-0.0.1-py3-none-any.whl'
    info = 'thought_embeddings-0.0.1.dist-info'
    files = {
        f'{env.MODULE}/__init__.py': 'VALUE = 1\n',
        f'{info}/METADATA': 'Metadata-Version: 2.1\nName: thought-embeddings\nVersion: 0.0.1\n',
        f'{info}/WHEEL': 'Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
    }
    with zipfile.ZipFile(wheel, 'w') as archive:
        for name, text in files.items():
            archive.writestr(name, text)

        archive.writestr(f'{info}/RECORD', ''.join(f'{name},,\n' for name in [*files, f'{info}/RECORD']))

    return wheel


def _off_colab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat this machine as off Colab, where `uv()` finds uv or says it is missing and never installs it."""
    monkeypatch.delenv('COLAB_RELEASE_TAG', raising=False)
    monkeypatch.setattr(runtime, 'on_colab', lambda: False)


def test_uv_installs_a_wheel_into_a_key_folder_and_the_start_check_accepts_only_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real uv fills the folder; a child with it on its path passes the check, a different wheel's digest fails."""
    _off_colab(monkeypatch)
    try:
        env.uv()
    except env.EnvError:
        pytest.skip('uv is not installed here')

    environment = env.Environment(tmp_path / 'env', pathlib.Path(sys.executable), ())
    site = tmp_path / 'pkg' / 'key' / 'site'

    env.install_wheel(environment, _wheel(tmp_path), 'c' * 64, site)
    good = subprocess.run(
        [sys.executable, '-c', env.check_code(site, 'c' * 64)],
        env={'PYTHONPATH': str(site)},
        capture_output=True,
        text=True,
        check=False,
    )
    bad = subprocess.run(
        [sys.executable, '-c', env.check_code(site, 'd' * 64)],
        env={'PYTHONPATH': str(site)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert (site / env.MODULE / '__init__.py').is_file()
    assert good.returncode == 0, good.stderr
    assert bad.returncode != 0
    assert 'run the setup cell again' in bad.stderr


def test_a_failed_sync_says_what_uv_said(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The error uv prints reaches the notebook; no stamp is written, so the next run tries again."""

    def failing(argv: Sequence[str], **options: object) -> subprocess.CompletedProcess[str]:
        del options
        return subprocess.CompletedProcess(list(argv), 2, '', 'error: the lockfile needs to be updated')

    monkeypatch.setattr(env.subprocess, 'run', failing)
    monkeypatch.setattr(env, 'uv', lambda: ['uv'])

    with pytest.raises(env.EnvError, match='lockfile needs to be updated'):
        env.ensure(root)

    assert not (env.folder(root) / env.STAMP).exists()


def test_uv_off_colab_comes_from_the_machine_or_is_named_missing_never_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off Colab uv comes from the machine; without it the one line says so, and pip is never run."""
    _off_colab(monkeypatch)
    real_run = env.subprocess.run

    def no_pip(argv: Sequence[str], **options: object) -> subprocess.CompletedProcess[str]:
        assert 'pip' not in argv, argv
        return real_run(argv, **options)  # type: ignore[call-overload]

    monkeypatch.setattr(env.subprocess, 'run', no_pip)

    try:
        command = env.uv()
    except env.EnvError as error:
        assert 'uv is not installed' in str(error)
    else:
        assert command
