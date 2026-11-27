"""The notebooks' Python 3.14 environment: uv, the locked environment under `res/notebooks/env`, the package per key.

Note:
    The locked environment is shared by every session of a workspace and never holds the package; each product key's
    wheel is installed into its own folder (`res/notebooks/pkg/<key>/site`) that only that session's child has on its
    path, so another notebook's setup can never swap the package under a running child.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from the_colab import runtime, workspace

log = logging.getLogger('the_colab')

MODULE: Final = 'thought_embeddings'
"""The import name the wheel installs (`the` is its alias)."""

STAMP: Final = '.the-colab.json'
"""The file in the environment recording what it was synced from, so a rerun does nothing."""

INSTALLED: Final = '.the-colab-wheel'
"""The file in a package folder holding the SHA-256 of the wheel installed there."""

UV_TIMEOUT_SECONDS: Final = 1800
"""Longest one uv command may take (it may download Python 3.14 and every locked package)."""

UV_INSTALL_TIMEOUT_SECONDS: Final = 300
"""Longest installing uv itself may take."""

ANALYSIS_EXTRA: Final = 'gpu'
"""The extra that adds CuPy to the child for GPU analysis (`setup(analysis_gpu=True)`)."""

# pip refuses anything but these files, so a changed upload under the same version is never installed. The digests are
# PyPI's for uv 0.13.9's x86_64 and aarch64 Linux wheels.
UV_REQUIREMENT: Final = (
    'uv==0.13.9'
    ' --hash=sha256:d7f459fe4fd247d830351c75686d3996ace3c6f3f728eb0e85a30b7ada0cef19'
    ' --hash=sha256:2c45530751517d6c3bbc69a19473f6effe47cce047bede01ffd8af7ea7b36b25'
    ' --hash=sha256:5435c5ce14a56431208ca0996416d310f1598e8c2c8ba707688985a16bb82dbe'
    ' --hash=sha256:ecb6028d79dc96fbeafffe5c8af62a7099487ebc05a701e76714eebcffd06375'
)
"""The uv installed with pip on a runtime without one, pinned by version and file digests."""


class EnvError(Exception):
    """The environment could not be made; the message says what to do."""


@dataclass(frozen=True, slots=True)
class Environment:
    """The notebooks' 3.14 environment."""

    folder: pathlib.Path
    python: pathlib.Path
    extras: tuple[str, ...]

    @property
    def bin(self) -> pathlib.Path:
        """The folder holding the environment's interpreter and scripts."""
        return self.python.parent


def uv() -> list[str]:
    """The command that runs uv: on the path, in its usual folder, or as a module of this interpreter.

    Raises:
        EnvError: When uv is missing off Colab (on Colab the pinned uv is installed with pip).
    """
    for candidate in (shutil.which('uv'), pathlib.Path.home() / '.local' / 'bin' / 'uv', runtime.cargo_bin() / 'uv'):
        if candidate and pathlib.Path(candidate).is_file():
            return [str(candidate)]

    if _uv_module():
        return [sys.executable, '-m', 'uv']

    if not runtime.on_colab():
        raise EnvError('uv is not installed: see https://docs.astral.sh/uv/ and run this cell again')

    print('installing uv with pip (once per runtime)', flush=True)
    with tempfile.TemporaryDirectory(prefix='the-uv-') as folder:
        requirements = pathlib.Path(folder) / 'requirements.txt'
        requirements.write_text(UV_REQUIREMENT + '\n', encoding='utf-8')
        argv = [sys.executable, '-m', 'pip', 'install', '--quiet', '--require-hashes', '--only-binary', ':all:']
        try:
            done = subprocess.run(
                [*argv, '-r', str(requirements)],
                capture_output=True,
                text=True,
                check=False,
                timeout=UV_INSTALL_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise EnvError(f'pip could not install uv: {error}') from error

    if done.returncode != 0 or not _uv_module():
        raise EnvError(f'pip could not install uv: {done.stderr.strip()[-400:]}')

    return [sys.executable, '-m', 'uv']


def _uv_module() -> bool:
    """Whether this interpreter has uv as a module."""
    try:
        done = subprocess.run([sys.executable, '-m', 'uv', '--version'], capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False

    return done.returncode == 0


def _run(
    argv: Sequence[str], what: str, *, cwd: pathlib.Path | None = None, variables: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a uv command; a failure to start or a time-out is an `EnvError` like a failed exit."""
    try:
        done = subprocess.run(
            list(argv), capture_output=True, text=True, check=False, timeout=UV_TIMEOUT_SECONDS, cwd=cwd, env=variables
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EnvError(f'{what} failed: {error}') from error

    if done.returncode != 0:
        log.error('%s failed: %s', what, done.stderr)
        raise EnvError(f'{what} failed:\n{done.stderr.strip()[-2000:]}')

    return done


def folder(root: pathlib.Path) -> pathlib.Path:
    """Where the environment lives: `res/notebooks/env` under the workspace."""
    return root / workspace.SCRATCH / 'env'


def python_of(env_folder: pathlib.Path) -> pathlib.Path:
    """The interpreter inside an environment folder."""
    if os.name == 'nt':
        return env_folder / 'Scripts' / 'python.exe'

    return env_folder / 'bin' / 'python'


def sync_command(command: Sequence[str], root: pathlib.Path, extras: Sequence[str]) -> list[str]:
    """The `uv sync` that makes the environment from the notebooks' manifest and lock, exactly as locked."""
    argv = [*command, 'sync', '--locked', '--inexact', '--no-dev', '--project', str(root / 'notebooks')]
    for extra in sorted(extras):
        argv += ['--extra', extra]

    return argv


def _stamp(env_folder: pathlib.Path) -> dict[str, object]:
    try:
        recorded = json.loads((env_folder / STAMP).read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}

    return recorded if isinstance(recorded, dict) else {}


# The manifest is not hashed: with `--locked` uv itself refuses a lock that no longer matches it, and an edit to its
# test or tool settings changes nothing a child imports.
def _lock_digest(root: pathlib.Path) -> str:
    """What the environment is made from: the notebooks' lock and Python pin."""
    digest = hashlib.sha256()
    for name in ('uv.lock', '.python-version'):
        path = root / 'notebooks' / name
        digest.update(name.encode() + b'\0' + (path.read_bytes() if path.is_file() else b''))

    return digest.hexdigest()


def ensure(root: pathlib.Path, *, extras: Sequence[str] = ()) -> Environment:
    """Make (or find) the notebooks' 3.14 environment; a rerun with the same lock and extras runs nothing.

    Raises:
        EnvError: When uv is missing off Colab, or `uv sync` fails.
    """
    env_folder = folder(root)
    python = python_of(env_folder)
    wanted = {'lock': _lock_digest(root), 'extras': sorted(extras)}
    if python.is_file() and all(_stamp(env_folder).get(name) == value for name, value in wanted.items()):
        return Environment(env_folder, python, tuple(sorted(extras)))

    print(f'making the Python 3.14 environment in {env_folder}', flush=True)
    variables = {**os.environ, 'UV_PROJECT_ENVIRONMENT': str(env_folder)}
    _run(sync_command(uv(), root, extras), 'uv sync', cwd=root, variables=variables)
    workspace.write_atomic(env_folder / STAMP, json.dumps(wanted, sort_keys=True))

    return Environment(env_folder, python, tuple(sorted(extras)))


def installed(site: pathlib.Path) -> str | None:
    """The SHA-256 of the wheel installed in a package folder, or `None` when there is none."""
    try:
        return (site / INSTALLED).read_text(encoding='utf-8').strip() or None
    except OSError:
        return None


def install_wheel(environment: Environment, wheel: pathlib.Path, digest: str, site: pathlib.Path) -> bool:
    """Install the wheel into its key's package folder `site` unless that exact wheel is there; `True` when installed.

    Note:
        The folder is filled under a temporary name and renamed into place, so a child never meets half a package.

    Raises:
        EnvError: When uv cannot install the wheel.
    """
    if installed(site) == digest:
        return False

    token = uuid.uuid4().hex[:12]
    partial = site.with_name(f'{site.name}.partial-{token}')
    retired = site.with_name(f'{site.name}.old-{token}')
    try:
        # The wheel's one dependency (numpy) is in the locked environment already; resolving it again could move a
        # locked package, so nothing but the wheel itself is installed.
        argv = [*uv(), 'pip', 'install', '--python', str(environment.python), '--no-deps', '--target', str(partial)]
        _run([*argv, str(wheel)], f'installing {wheel.name}')
        (partial / INSTALLED).write_text(digest + '\n', encoding='utf-8')
        if site.exists():
            site.rename(retired)

        partial.rename(site)
    except OSError as error:
        raise EnvError(f'installing {wheel.name} into {site} failed: {error}') from error
    finally:
        shutil.rmtree(partial, ignore_errors=True)
        shutil.rmtree(retired, ignore_errors=True)

    return True


def check_code(site: pathlib.Path, digest: str) -> str:
    """Code a child runs at every start: it stops unless `the` resolves to this session's package folder and wheel."""
    message = (
        f'this child does not see the package the session was set up with ({site}, wheel {digest[:12]}): '
        'run the setup cell again'
    )

    return (
        'def _the_colab_check():\n'
        '    import importlib.util, pathlib\n'
        f'    found = importlib.util.find_spec({MODULE!r})\n'
        f'    site = pathlib.Path({str(site)!r})\n'
        '    origin = pathlib.Path(found.origin).resolve() if found is not None and found.origin else None\n'
        f'    marker = site / {INSTALLED!r}\n'
        '    wheel = marker.read_text(encoding="utf-8").strip() if marker.is_file() else ""\n'
        f'    if origin is None or site.resolve() not in origin.parents or wheel != {digest!r}:\n'
        f'        raise RuntimeError({message!r})\n'
        '_the_colab_check()\n'
        'del _the_colab_check\n'
    )
