"""Building the products: rustup on demand, the wheel through maturin and the `the` binary through cargo, one target."""

from __future__ import annotations

import collections
import contextlib
import fcntl
import hashlib
import logging
import os
import pathlib
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from the_colab import env, procs, runtime, workspace
from the_colab.products import warm

log = logging.getLogger('the_colab')

# Within about 2% of the stock release profile on CPU training, with a third less build time and memory. Set through
# the environment, so no manifest says otherwise.
PROFILE_ENV: Final = {
    'CARGO_PROFILE_RELEASE_LTO': 'off',
    'CARGO_PROFILE_RELEASE_CODEGEN_UNITS': '1',
    'CARGO_PROFILE_RELEASE_DEBUG': '0',
}
"""The one release profile every product is built with."""

PROFILE_NAME: Final = 'release:' + ':'.join(
    f'{name.removeprefix("CARGO_PROFILE_RELEASE_").lower().replace("_", "-")}={value}'
    for name, value in sorted(PROFILE_ENV.items())
)
"""The profile as it enters the key, written from `PROFILE_ENV` so the two cannot differ."""

MATURIN_VERSION: Final = '1.16.0'
"""The maturin every wheel is built with (in the range the package's own build system asks for); part of the key."""

RUSTUP_VERSION: Final = '1.29.3'
"""The rustup installer fetched when a runtime has no cargo."""

RUSTUP_URL: Final = 'https://static.rust-lang.org/rustup/archive/{version}/{triple}/rustup-init'
"""Where rustup publishes each version's installer per target triple."""

# The digests static.rust-lang.org publishes beside each installer (`rustup-init.sha256`); the download is refused
# unless it matches.
RUSTUP_SHA256: Final = {
    'x86_64-unknown-linux-gnu': 'b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55',
    'aarch64-unknown-linux-gnu': '9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282',
}
"""The SHA-256 of `rustup-init` at `RUSTUP_VERSION`, per target triple."""

MAX_DOWNLOAD: Final = 64 << 20
"""Largest installer read from the network."""

BUILD_TIMEOUT_SECONDS: Final = 4 * 3600
"""Longest one build step may run before it is stopped."""

RUSTUP_TIMEOUT_SECONDS: Final = 900
"""Longest installing rustup and the pinned toolchain may take."""

STOP_WAIT_SECONDS: Final = 10.0
"""Seconds a stopped build gets after SIGINT before its whole process group is killed."""

TAIL_LINES: Final = 60
"""Lines of a failing build's output shown."""

PROGRESS_EVERY: Final = 50
"""A progress line is printed after this many crates compiled."""

COMPILING: Final = re.compile(r'^\s*Compiling\s+(\S+)\s+v')
"""A cargo progress line naming one crate it compiles."""

# A change to the workspace's own crates alone recompiles fewer crates than this (the workspace holds about 25),
# so only a build that also rebuilt dependencies pays for writing a new archive of hundreds of MB.
WARM_MIN_COMPILED: Final = 40
"""Crates a build must compile before its target is archived again, once its family has an archive."""


class BuildError(Exception):
    """A build step failed; the message holds the tail of its output."""


@dataclass(frozen=True, slots=True)
class Job:
    """What one build needs to know."""

    root: pathlib.Path
    features: tuple[str, ...]
    python: pathlib.Path
    target: pathlib.Path
    out: pathlib.Path
    cuda: runtime.Cuda | None
    install_rust: bool
    family: pathlib.Path | None
    manifest: Mapping[str, str]
    registry: pathlib.Path | None = None


@dataclass(frozen=True, slots=True)
class Step:
    """What one build command did."""

    argv: tuple[str, ...]
    compiled: tuple[str, ...]
    seconds: float


def _download(url: str) -> bytes:
    """The bytes at `url`, at most `MAX_DOWNLOAD`."""
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - a fixed https address
        data = response.read(MAX_DOWNLOAD + 1)

    if len(data) > MAX_DOWNLOAD:
        raise BuildError(f'{url} is larger than {MAX_DOWNLOAD} bytes')

    return data


def ensure_rust(root: pathlib.Path, *, install: bool) -> pathlib.Path:
    """The folder holding `cargo`, installing rustup and the toolchain `rust-toolchain.toml` pins when allowed.

    Raises:
        BuildError: When cargo is missing and installing is not allowed (off Colab), or the install fails.
    """
    cargo = runtime.tool('cargo')
    if cargo is not None:
        return pathlib.Path(cargo).parent

    if not install:
        raise BuildError('cargo is not installed: install rustup (https://rustup.rs) and run this cell again')

    host = runtime.triple()
    expected = RUSTUP_SHA256.get(host)
    if expected is None:
        raise BuildError(f'no pinned rustup installer for {host}: install rustup (https://rustup.rs) by hand')

    channel = workspace.toolchain(root) or 'stable'
    print(f'installing rustup {RUSTUP_VERSION} and Rust {channel} (minimal profile)', flush=True)
    try:
        data = _download(RUSTUP_URL.format(version=RUSTUP_VERSION, triple=host))
        if hashlib.sha256(data).hexdigest() != expected:
            raise BuildError(f'the rustup installer for {host} does not match its pinned SHA-256; nothing was run')

        with tempfile.TemporaryDirectory(prefix='the-rustup-') as folder:
            installer = pathlib.Path(folder) / 'rustup-init'
            installer.write_bytes(data)
            installer.chmod(0o700)
            argv = [str(installer), '-y', '--profile', 'minimal', '--default-toolchain', channel, '--no-modify-path']
            done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=RUSTUP_TIMEOUT_SECONDS)
    except (OSError, urllib.error.URLError, subprocess.TimeoutExpired) as error:
        raise BuildError(f'installing rustup failed: {error}') from error

    if done.returncode != 0:
        raise BuildError(f'rustup failed:\n{done.stderr.strip()[-2000:]}')

    return runtime.cargo_bin()


def environment(job: Job, cargo_bin: pathlib.Path) -> dict[str, str]:
    """The one environment both build steps share: target folder, profile, CUDA as the runtime reports it, Python."""
    variables = {**os.environ, **PROFILE_ENV}
    variables['CARGO_TARGET_DIR'] = str(job.target)
    # A Jupyter kernel asks every program for colour, even on a pipe, and a coloured line is not counted as a crate.
    variables['CARGO_TERM_COLOR'] = 'never'
    variables['PATH'] = os.pathsep.join([str(cargo_bin), variables.get('PATH', '')])
    # maturin points pyo3 at the interpreter it builds for; the cargo step is told the same, so both hash alike.
    variables['PYO3_PYTHON'] = str(job.python)
    if 'cuda' in job.features:
        if job.cuda is None:
            raise BuildError('a CUDA build needs a CUDA toolkit version: none was found (set THE_NB_CUDA_VERSION)')

        variables['CUDARC_CUDA_VERSION'] = job.cuda.code
        if job.cuda.root is not None:
            variables['CUDA_PATH'] = str(job.cuda.root)

    return variables


def _stop_group(process: subprocess.Popen[str]) -> None:
    """Stop a build step and everything it started: SIGINT to its group, then SIGKILL, then reap it."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGINT)

    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=STOP_WAIT_SECONDS)

    procs.kill(process.pid, group=True)
    process.wait()


def stream(
    argv: Sequence[str], variables: Mapping[str, str], cwd: pathlib.Path, label: str, registry: pathlib.Path | None
) -> Step:
    """Run a build command in its own process group, printing a line per `PROGRESS_EVERY` crates.

    Note:
        A time-out, an interrupt or any error stops the whole group (uv, maturin, cargo and every rustc), so no
        build outlives the cell that started it.

    Raises:
        BuildError: When the command cannot start, fails or runs past `BUILD_TIMEOUT_SECONDS`; with its output's tail.
    """
    print(f'{label}: {" ".join(argv[:4])} ...', flush=True)
    began = time.monotonic()
    try:
        process = subprocess.Popen(  # noqa: S603 - uv or cargo with arguments this module wrote
            list(argv),
            cwd=cwd,
            env=dict(variables),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            preexec_fn=procs.parent_death_hook(),  # noqa: PLW1509 - only the parent-death prctl, fork-safe
        )
    except OSError as error:
        raise BuildError(f'{label}: could not start {argv[0]}: {error}') from error

    if registry is not None:
        procs.register(registry, process.pid, 'build')

    expired = threading.Event()

    def expire() -> None:
        expired.set()
        _stop_group(process)

    timer = threading.Timer(BUILD_TIMEOUT_SECONDS, expire)
    timer.start()
    tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
    compiled: list[str] = []
    try:
        for line in process.stdout or ():
            tail.append(line.rstrip())
            match = COMPILING.match(line)
            if match:
                compiled.append(match.group(1))
                if len(compiled) % PROGRESS_EVERY == 0:
                    print(f'{label}: {len(compiled)} crates compiled', flush=True)

        code = process.wait()
    except BaseException:
        _stop_group(process)
        raise
    finally:
        timer.cancel()
        if registry is not None:
            with contextlib.suppress(OSError):
                procs.unregister(registry, process.pid)

    seconds = time.monotonic() - began
    if expired.is_set():
        raise BuildError(f'{label} ran past {BUILD_TIMEOUT_SECONDS} s and was stopped:\n' + '\n'.join(tail))

    if code != 0:
        log.error('%s failed with %s', label, code)
        raise BuildError(f'{label} failed (exit {code}) after {seconds:.0f} s:\n' + '\n'.join(tail))

    print(f'{label}: done, {len(compiled)} crates compiled in {seconds:.0f} s', flush=True)

    return Step(tuple(argv), tuple(compiled), seconds)


def _features(features: Sequence[str]) -> list[str]:
    return ['--features', ','.join(features)] if features else []


def wheel_command(job: Job, uv: Sequence[str]) -> list[str]:
    """The maturin command that builds the wheel into `job.out`."""
    manifest = job.root / 'bindings' / 'python' / 'Cargo.toml'

    return [
        *uv, 'tool', 'run', '--from', f'maturin=={MATURIN_VERSION}', 'maturin', 'build', '--release', '--locked',
        *_features(job.features), '-i', str(job.python), '-m', str(manifest), '-o', str(job.out),
    ]  # fmt: skip


def check_wheel(path: pathlib.Path) -> None:
    """Refuses a wheel whose archive does not read back whole, before it is published.

    Note:
        Builds of different keys share one target folder. Cargo's lock covers compiling, not maturin packing the
        library afterwards, so another build can rewrite that library while it is being zipped.

    Raises:
        BuildError: The archive does not open, or one of its members fails its size or CRC check.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
    except (OSError, zipfile.BadZipFile) as error:
        raise BuildError(f'maturin wrote an unreadable wheel {path.name}: {error}; run the setup cell again') from error

    if bad is not None:
        raise BuildError(
            f'maturin wrote a corrupt wheel ({bad} does not read back whole; another build most likely rewrote the '
            'shared target while it was packed): run the setup cell again'
        )


def binary_command(job: Job, *, with_wheel: bool) -> list[str]:
    """The cargo command that builds the `the` binary; with the wheel's package too when both share the target."""
    packages = ['-p', 'the-cli', *(['-p', 'the-py'] if with_wheel else [])]

    return ['cargo', 'build', '--release', '--locked', *packages, *_features(job.features)]


def restore_warm(family: pathlib.Path, target: pathlib.Path, root: pathlib.Path, manifest: Mapping[str, str]) -> None:
    """Restore the newest archive of `family` into an empty `target`; any failure means a cold build, said in a line."""
    if target.exists() and any(target.iterdir()):
        return

    try:
        newest = warm.newest(family)
        if newest is None:
            print(f'no warm archive for target/{target.name}: a cold build', flush=True)

            return

        done = warm.restore(newest, target, root, dict(manifest), scratch=target.parent / '.warm')
    except Exception as error:  # noqa: BLE001 - an archive is only a shortcut; whatever went wrong, cargo builds cold
        reason = str(error).splitlines()[0]
        print(f'warm archive not used for target/{target.name} ({reason}): a cold build', flush=True)

        return

    counts = f'{done.unchanged} files unchanged, {done.changed} changed or new'
    print(f'warm archive restored into target/{target.name}: {counts}', flush=True)


def save_warm(  # noqa: PLR0913 - the archive's inputs, then keyword-only settings
    family: pathlib.Path,
    target: pathlib.Path,
    manifest: Mapping[str, str],
    *,
    compiled: int,
    skip: warm.Skip | None = None,
) -> bool:
    """Archive `target` into `family` when the build was worth it; a failure is one line, never an error.

    Note:
        Nothing compiled: no archive. A family without one: any compile is enough. Otherwise at least
        `WARM_MIN_COMPILED` crates, since a small rebuild costs less than writing the whole target again.
    """
    if compiled == 0:
        return False

    try:
        if warm.newest(family) is not None and compiled < WARM_MIN_COMPILED:
            print(f'warm archive kept: {compiled} crates compiled, fewer than {WARM_MIN_COMPILED}', flush=True)

            return False

        warm.save(target, family, dict(manifest), scratch=target.parent / '.warm', skip=skip)
    except Exception as error:  # noqa: BLE001 - the build is done and published; the archive is optional
        print(f'warm archive not saved: {str(error).splitlines()[0]}', flush=True)

        return False

    return True


def skip_dep_info(member: tarfile.TarInfo) -> bool:
    """The dep-info files beside the final artifacts, which only external build systems read."""
    parent, _, _ = member.name.rpartition('/')

    return member.isfile() and parent == './release' and member.name.endswith('.d')


@contextlib.contextmanager
def target_lock(target: pathlib.Path) -> Iterator[None]:
    """Hold the one exclusive lock of a target folder; a build that has to wait for it says so in one line.

    Note:
        Cargo's own lock covers compiling only: maturin then packs the library, and the binary is copied out, while
        another build of a different key could already be rewriting both. The whole build step holds this lock.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f'.{target.name}.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for another build in target/{target.name} to finish', flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)

        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class CargoBuilder:
    """Builds the wheel and the binary in one target folder with one environment, warm archives around it."""

    def build(self, job: Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None]) -> None:
        """Build the products in `names` ('wheel', 'binary'), calling `done(name, path)` as soon as each exists.

        Raises:
            BuildError: When a step fails, or a product it should have written is missing.
        """
        cargo_bin = ensure_rust(job.root, install=job.install_rust)
        variables = environment(job, cargo_bin)
        job.out.mkdir(parents=True, exist_ok=True)
        with target_lock(job.target):
            self._build(job, names, done, variables)

    @staticmethod
    def _build(
        job: Job, names: frozenset[str], done: Callable[[str, pathlib.Path], None], variables: Mapping[str, str]
    ) -> None:
        """Every step that reads or writes the shared target: restore, compile, package, publish, archive."""
        if job.family is not None:
            restore_warm(job.family, job.target, job.root, job.manifest)

        steps: list[Step] = []
        if 'wheel' in names:
            before = set(job.out.glob('*.whl'))
            steps.append(stream(wheel_command(job, env.uv()), variables, job.root, 'wheel', job.registry))
            made = sorted(set(job.out.glob('*.whl')) - before) or sorted(job.out.glob('*.whl'))
            if not made:
                raise BuildError(f'maturin finished but wrote no wheel into {job.out}')

            check_wheel(made[-1])
            done('wheel', made[-1])

        if 'binary' in names:
            command = binary_command(job, with_wheel='wheel' in names)
            steps.append(stream(command, variables, job.root, 'binary', job.registry))
            binary = job.out / 'the'
            try:
                shutil.copy2(job.target / 'release' / 'the', binary)
            except OSError as error:
                raise BuildError(f'cargo finished but the binary could not be copied: {error}') from error

            done('binary', binary)

        if 'wheel' in names and 'binary' in names:
            print(f'the second build step compiled {len(steps[1].compiled)} crates (0 means full sharing)', flush=True)

        if job.family is not None:
            compiled = sum(len(step.compiled) for step in steps)
            save_warm(job.family, job.target, job.manifest, compiled=compiled, skip=skip_dep_info)
