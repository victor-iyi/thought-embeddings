"""What a Python notebook's bootstrap cell runs, through `bootstrap.ipy`: find the workspace, load the host package.

Note:
    On Colab it uses the clone the cell fetched at THE_REF, unless an optional Colab secret names another tree:
    THE_SOURCE (a source bundle to unpack), or THE_REPO with GITHUB_TOKEN (another repository, cloned at THE_REF).
"""

import base64
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import urllib.parse
from typing import Final

_CLONE: Final[pathlib.Path] = pathlib.Path('/content/thought-embeddings')
_REPO: Final[str] = 'https://github.com/victor-iyi/thought-embeddings.git'
_REF: Final[str] = 'main'
_DRIVE: Final[str] = '/gdrive'
_NO_WORKSPACE: Final[str] = (
    'No workspace found. Open this notebook from inside the repository, or on Colab, where it clones the '
    'repository by itself.'
)


class _Stop(Exception):  # noqa: N818 - the name is what a reader sees if a front end shows the exception's type
    """Ends "Run all" with one plain line: IPython shows `_render_traceback_` instead of a traceback."""

    def _render_traceback_(self) -> list[str]:
        return [str(self)]


def _workspace(start: pathlib.Path) -> pathlib.Path | None:
    for folder in (start, *start.parents):
        if (folder / 'experiments' / 'catalog.toml').is_file() and (folder / 'notebooks' / 'support').is_dir():
            return folder

    return None


def _setting(name: str) -> str:
    value = os.environ.get(name, '')
    if not value and 'google.colab' in sys.modules:
        from google.colab import userdata  # noqa: PLC0415 - only present on Colab

        try:
            value = userdata.get(name) or ''
        except Exception:  # noqa: BLE001 - a missing secret or a refused access both mean "not set"
            value = ''

    return value


def _reason(error: Exception) -> str:
    return str(error).splitlines()[0] if str(error) else type(error).__name__


def _mount(source: str) -> None:
    if not (source == _DRIVE or source.startswith(_DRIVE + '/')) or os.path.ismount(_DRIVE):
        return

    try:
        from google.colab import drive  # noqa: PLC0415 - only present on Colab

        drive.mount(_DRIVE)
    except Exception as error:  # noqa: BLE001 - a refused or failed mount ends the same way, with its reason
        raise _Stop(f'Could not mount Drive for THE_SOURCE {source}: {_reason(error)}. Run this cell again.') from None


def _unpack(source: str, into: pathlib.Path) -> None:
    try:
        with tarfile.open(source) as bundle:
            bundle.extractall(into, filter='data')
    except Exception as error:  # noqa: BLE001 - a wrong path and a bad archive end the same way, with the reason
        raise _Stop(f'Could not unpack THE_SOURCE {source}: {_reason(error)}. Check the path and the file.') from None


# The token goes to git through the environment of its two calls only: never in an argument list (which every process
# on the machine can read), never in a global of this kernel.
def _git_environment() -> dict[str, str]:
    environment = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}
    token = _setting('GITHUB_TOKEN')
    if token:
        basic = base64.b64encode(f'x-access-token:{token}'.encode()).decode()
        environment |= {
            'GIT_CONFIG_COUNT': '1',
            'GIT_CONFIG_KEY_0': 'http.extraHeader',
            'GIT_CONFIG_VALUE_0': f'Authorization: Basic {basic}',
        }

    return environment


def _clone(ref: str, into: pathlib.Path) -> None:
    repo = _setting('THE_REPO') or _REPO
    parts = urllib.parse.urlsplit(repo)
    if parts.username or parts.password:
        raise _Stop(
            'THE_REPO holds a user name or token. Set it to the plain https URL and put the token in GITHUB_TOKEN.'
        )

    steps = (
        ['git', 'clone', '--quiet', '--filter=blob:none', '--no-checkout', repo, str(into)],
        ['git', '-C', str(into), 'checkout', '--quiet', ref],
    )
    environment = _git_environment()
    failed = any(subprocess.run(step, env=environment, capture_output=True, check=False).returncode for step in steps)
    del environment
    if failed:
        raise _Stop(
            f'Could not get {ref} of {repo}. For a private repository add a GITHUB_TOKEN secret with notebook '
            'access, or set THE_SOURCE to a source bundle.'
        )


def _identity(root: pathlib.Path) -> str:
    if (root / '.git').exists():
        done = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', '--short=12', 'HEAD'], capture_output=True, text=True, check=False
        )
        if done.returncode == 0:
            return f'commit {done.stdout.strip()}'

    if (root / 'MANIFEST.json').is_file():
        from the_colab import workspace  # noqa: PLC0415 - the support folder is on the path by now

        return f'tree id {workspace.tree_id(json.loads((root / "MANIFEST.json").read_text(encoding="utf-8")))}'

    return 'no commit and no source manifest'


# The clone keeps a record of what it was made from (the bundle's path, size and time, or the repository and ref), so a
# changed secret or a new bundle is fetched again instead of running the old tree; `res/` moves over to the new tree.
def _colab() -> pathlib.Path:
    record = _CLONE.with_name(f'.{_CLONE.name}.origin')
    recorded = record.read_text(encoding='utf-8').strip() if record.is_file() else ''
    present = _workspace(_CLONE)
    source = _setting('THE_SOURCE')
    ref = '' if source else _setting('THE_REF') or _REF
    if source:
        _mount(source)
        stat = pathlib.Path(source).stat() if os.path.isfile(source) else None
        origin = f'source {source} {stat.st_size} {stat.st_mtime_ns}' if stat else f'source {source}'
    else:
        origin = f'git {_setting("THE_REPO") or _REPO} {ref}'

    # A clone with no record is the cell's own, which it keeps at THE_REF, or one made by hand.
    if present is not None and (recorded or f'git {_REPO} {ref}') == origin:
        return present

    if present is not None:
        print(f'THE_SOURCE, THE_REPO or THE_REF changed since {_CLONE} was made; fetching it again')

    partial = _CLONE.with_name(f'.{_CLONE.name}.partial')
    shutil.rmtree(partial, ignore_errors=True)
    if source:
        _unpack(source, partial)
    else:
        _clone(ref, partial)

    if _workspace(partial) is None:
        raise _Stop(f'{source or ref} holds no workspace (no experiments/catalog.toml and notebooks/support).')

    if (_CLONE / 'res').is_dir():
        os.replace(_CLONE / 'res', partial / 'res')

    shutil.rmtree(_CLONE, ignore_errors=True)
    os.replace(partial, _CLONE)
    record.write_text(origin + '\n', encoding='utf-8')
    # A module this kernel imported from the old tree would keep running beside the new one.
    if 'the_colab' in sys.modules:
        raise _Stop('The new source is in place, but this kernel loaded the old one: restart the session, run again.')

    return _CLONE


# `bootstrap.ipy` runs this file by its path; run as text (a test), the working directory decides.
_start = os.environ.get('THE_NB_ROOT') or globals().get('__file__') or pathlib.Path.cwd()
_root = _workspace(pathlib.Path(_start).resolve())
if 'google.colab' in sys.modules and (_root is None or _root == _CLONE.resolve()):
    _root = _colab()

if _root is None:
    raise _Stop(_NO_WORKSPACE)

os.environ['THE_NB_ROOT'] = str(_root)
if str(_root / 'notebooks' / 'support') not in sys.path:
    sys.path.insert(0, str(_root / 'notebooks' / 'support'))

import the_colab  # noqa: E402, F401 - the support folder joins the path just above; the import is the check

print(f'workspace: {_root} ({_identity(_root)})')
