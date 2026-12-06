"""Scrubbing a results bundle: no host name, user name or absolute path leaves the machine, checked first."""

import csv
import getpass
import io
import os
import re
import socket
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from . import session

DROPPED: Final[frozenset[str]] = frozenset({'host', 'hostname', 'user', 'pid', 'cwd'})
"""Keys dropped from a bundle's JSON, and columns blanked in its CSVs: they name the machine or the person."""

TEXT_SUFFIXES: Final[frozenset[str]] = frozenset({'.json', '.jsonl', '.csv', '.html', '.txt'})
"""The bundle files read as text when checking for machine names."""

# The alternatives `nb.py check` refuses, but the tilde, which minified script in a snapshot holds as an operator. The
# pieces are joined so that this file does not itself match the pattern it describes.
HOME_PATHS: Final[re.Pattern[str]] = re.compile(
    '|'.join([r'/(?:Users|home)/[^/\s"\'<>]+/', '/' + 'root' + '/', r'[A-Za-z]:\\{1,2}Users\\'])
)
"""A path that names one user's home."""

EMBEDDED: Final[re.Pattern[str]] = re.compile(r'"(host|hostname|user)"\s*:\s*("[^"]*"|\{[^{}]*\})')
"""A machine key inside JSON embedded in a text file, such as a snapshot's data: a string, or an object of strings."""

NAMED: Final[re.Pattern[str]] = re.compile(r'"(name|hostname|user)"\s*:\s*"[^"]*"')
"""The fields of an embedded machine object that name it."""

# A name with a dot, a dash or a digit cannot be an ordinary word of the data (an arm, a subject, a URL host such as
# `localhost`), so it is replaced wherever it stands; a plain word only where it is a whole path segment.
DISTINCTIVE: Final[re.Pattern[str]] = re.compile(r'[.\-0-9]')
"""What makes a host or user name safe to replace anywhere."""

SHALLOWEST: Final[int] = 3
"""Path parts a shared ancestor of the results and the tier needs to stand as a root of its own (`/gdrive/MyDrive`)."""


def _anywhere(name: str) -> re.Pattern[str]:
    """`name` as a whole word."""
    return re.compile(rf'(?<![\w.-]){re.escape(name)}(?![\w-])')


ABSOLUTE: Final[re.Pattern[str]] = re.compile(r'(?:(?<=^)|(?<=[\s"\'=(,]))(?:/|[A-Za-z]:\\)[^\s"\'<>,]*')
"""An absolute path standing in text: a relative one, such as a run name `demo/base/...`, is data."""


class _Segment:
    """`name` as a whole segment of an absolute path, quacking like the pattern it stands beside."""

    def __init__(self, name: str) -> None:
        """Compiles the segment's pattern."""
        self._inner = re.compile(rf'(?<=[/\\]){re.escape(name)}(?=[/\\]|$)')

    def search(self, text: str) -> bool:
        """Whether any absolute path in `text` holds the segment."""
        return any(self._inner.search(match.group(0)) for match in ABSOLUTE.finditer(text))

    def sub(self, placeholder: str, text: str) -> str:
        """`text` with the segment replaced in every absolute path."""
        return ABSOLUTE.sub(lambda match: self._inner.sub(placeholder, match.group(0)), text)


def _machine(match: re.Match[str]) -> str:
    """An embedded machine key with its naming values replaced, keeping an object an object for the page's script."""
    key, value = match.group(1), match.group(2)
    if value.startswith('"'):
        return f'"{key}":"<{key}>"'

    return f'"{key}":' + NAMED.sub(lambda field: f'"{field.group(1)}":"<{key}>"', value)


class Scrubber:
    """Rewrites roots as `<name>`, the home as `<home>`, the host as `<host>` and the user as `<user>`."""

    def __init__(self, roots: Mapping[str, Path], *, host: str, user: str, home: Path) -> None:
        """Prepares every pattern once."""
        pairs = {str(form): f'<{name}>' for name, path in roots.items() for form in (path, path.resolve())}
        pairs |= {str(form): '<home>' for form in (home, home.resolve())}
        # The file system's root would match every path; a root that resolves there names nothing of the machine.
        kept = [(path, name) for path, name in pairs.items() if len(Path(path).parts) > 1]
        self._pairs = sorted(kept, key=lambda pair: len(pair[0]), reverse=True)
        names = [(form, '<host>') for form in dict.fromkeys((host, host.split('.', 1)[0])) if form]
        names += [(user, '<user>')] if user else []
        self._names = [
            (_anywhere(name) if DISTINCTIVE.search(name) else _Segment(name), placeholder)
            for name, placeholder in names
        ]

    @staticmethod
    def of(current: session.Session) -> Scrubber:
        """The scrubber of a session: its workspace, working workspace, results, store, tier, session and data roots."""
        roots: dict[str, Path] = {
            'workspace': current.root,
            'working': current.workspace,
            'results': current.results,
            'data': Path(os.environ.get('THE_DATA') or current.root / 'res' / 'data'),
        }
        optional = {'store': current.store_root, 'tier': current.tier, 'session': current.folder}
        roots |= {name: path for name, path in optional.items() if path is not None}
        if current.tier is not None:
            # The results and the tier both sit under the Drive root a person named, when Drive is attached.
            shared = Path(os.path.commonpath([current.results, current.tier]))
            if len(shared.parts) >= SHALLOWEST and shared not in (Path.home(), *Path.home().parents):
                roots['drive'] = shared

        return Scrubber(roots, host=socket.gethostname(), user=getpass.getuser(), home=Path.home())

    def text(self, value: str) -> str:
        """The text with every known root, the home, the host and the user replaced."""
        for path, name in self._pairs:
            value = value.replace(path, name)

        for pattern, placeholder in self._names:
            value = pattern.sub(placeholder, value)

        return EMBEDDED.sub(_machine, value)

    def json(self, value: object) -> object:
        """A JSON value: machine keys dropped, known roots rewritten, any other absolute path left as its name."""
        if isinstance(value, Mapping):
            return {str(key): self.json(item) for key, item in value.items() if str(key) not in DROPPED}

        if isinstance(value, list | tuple):
            return [self.json(item) for item in value]

        if isinstance(value, str):
            cleaned = self.text(value)

            return Path(cleaned).name if cleaned.startswith('/') and len(cleaned) > 1 else cleaned

        return value

    def file(self, path: Path) -> None:
        """Scrubs a text file in place."""
        path.write_text(self.text(path.read_text(encoding='utf-8')), encoding='utf-8')

    def csv(self, path: Path) -> None:
        """Scrubs a CSV in place, cell by cell: a machine column is blanked, every other cell scrubbed as text."""
        rows = list(csv.reader(io.StringIO(path.read_text(encoding='utf-8'), newline='')))
        if not rows:
            return

        machine = {index for index, name in enumerate(rows[0]) if name in DROPPED}
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator='\n')
        writer.writerow(rows[0])
        for row in rows[1:]:
            writer.writerow(
                f'<{rows[0][index]}>' if index in machine and cell else self.text(cell)
                for index, cell in enumerate(row)
            )

        path.write_text(buffer.getvalue(), encoding='utf-8')

    def verify(self, folder: Path) -> None:
        """Stops before publishing when any text file of the staged bundle still names the machine or the person.

        Raises:
            Stop: A file names a home path, a root, the host or the user; the line names the file, not the match.
        """
        roots = [path for path, _ in self._pairs]
        for path in sorted(folder.rglob('*')):
            if path.suffix not in TEXT_SUFFIXES or not path.is_file():
                continue

            text = path.read_text(encoding='utf-8')
            found = (
                'a home path'
                if HOME_PATHS.search(text)
                else 'an absolute path of this machine'
                if any(root in text for root in roots)
                else 'the host or user name'
                if any(pattern.search(text) for pattern, _ in self._names)
                else None
            )
            if found is not None:
                session.stop(f'{path.relative_to(folder)} would name {found}: nothing was published.')
