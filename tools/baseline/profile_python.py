r"""Profiles the Python `zte` pipeline: the baseline for every thought-embeddings speed and memory claim.

Two probes, each run on the machine whose numbers it reports:

- `ingest`: parses one ZuCo `results*.mat` with the Python loader (`zte.data.io.mat_loader.extract_file`) and records
  wall time, file size and peak resident memory.
- `frontend`: one training step (forward and backward) of the flagship raw-EEG frontend (`RawConformer`, built from
  `experiments/flagship/zte_raw_aligned.yaml`) on a batch shaped exactly as Python builds it: 128 sentences padded to
  the longest, every word window 105 x 350 samples, under the same device and precision rules Python uses. It
  records the median step time and peak device memory. The frontend is the dominant cost of a step; the spatial
  mixer and subject adapter are left out and the report says so.

Run it inside the Python `zte` environment, so the measured code is the code that produced the published results:

    uv run --project ../zte python tools/baseline/profile_python.py --probe all \
        --mat ../zte/res/data/zuco_extracted/<...>/resultsZAB_SR.mat --out res/baseline/python_m5.json

The Python repository is found from `--zte-root`, else `$THE_ZTE_ROOT`, else a `zte` directory beside this
repository, so the command works from any folder on any machine that keeps that layout.

Example:
    >>> lengths = synthetic_lengths(4, seed=0)
    >>> len(lengths), all(3 <= n <= 43 for n in lengths)
    (4, True)
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# (not this repo's Rust-backed package) and `torch` is installed, so neither resolves here.
# pyright: reportMissingImports=false

import argparse
import csv
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Final, Literal, TypedDict, get_args

type Device = Literal['auto', 'cpu', 'cuda', 'mps']
"""The device the frontend probe runs on; `auto` lets the Python `zte` pick, as its training does."""

type Probe = Literal['ingest', 'frontend', 'all']
"""Which probes to run."""

ZTE_ROOT_ENV: Final[str] = 'THE_ZTE_ROOT'
"""The environment variable naming the Python `zte` repository."""

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
"""The thought-embeddings workspace holding this script."""

FLAGSHIP_CONFIG: Final[Path] = Path('experiments/flagship/zte_raw_aligned.yaml')
"""The flagship experiment's configuration, relative to the `zte` repository."""

ZAB_SR_WORDS: Final[Path] = Path('res/_zstage/real/ZAB_SR_words.csv')
"""ZAB's sentiment-reading word table, relative to the `zte` repository: the real sentence lengths."""

N_CHANNELS: Final[int] = 105
"""EEG channels in a ZuCo 1.0 recording, the frontend's input width."""

SYNTHETIC_WORDS: Final[tuple[int, int]] = (3, 43)
"""The shortest and longest sentence, in words, of ZAB SR: the range synthetic lengths are drawn from."""


class ProbeIngest(TypedDict):
    """The ingest probe's report.

    Attributes:
        file (str): The `.mat` file's name.
        size_mib (float): Its size in MiB.
        seconds (float): Wall time of the Python loader.
        mib_per_s (float | None): Throughput, or None if the load took no measurable time.
        words (int): Word rows the loader extracted.
        sentences (int): Sentence rows the loader extracted.
        peak_rss_mib_before (float): Peak resident memory before the load, in MiB.
        peak_rss_mib_after (float): Peak resident memory after the load, in MiB.
    """

    file: str
    size_mib: float
    seconds: float
    mib_per_s: float | None
    words: int
    sentences: int
    peak_rss_mib_before: float
    peak_rss_mib_after: float


class ProbeFrontend(TypedDict):
    """The frontend probe's report.

    Attributes:
        device (str): The device's name, as torch reports it.
        device_kind (str): `cpu`, `cuda` or `mps`.
        autocast_dtype (str | None): The mixed-precision dtype, or None at full precision.
        grad_checkpoint (bool): Whether the model recomputes activations in the backward pass.
        sentences (int): Sentences per batch.
        real_words (int): Words in those sentences.
        padded_windows (int): Word windows after padding every sentence to the longest.
        window_samples (int): Samples per word window.
        step_ms_median (float): Median training-step time, in ms.
        step_ms_min (float): Fastest step, in ms.
        step_ms_max (float): Slowest step, in ms.
        steps (int): Timed steps.
        peak_device_mib (float | None): Peak device memory in MiB, or None on the CPU.
        peak_rss_mib (float): Peak resident memory in MiB.
        scope (str): What the step covers and what it leaves out.
        torch (str): The torch version.
    """

    device: str
    device_kind: str
    autocast_dtype: str | None
    grad_checkpoint: bool
    sentences: int
    real_words: int
    padded_windows: int
    window_samples: int
    step_ms_median: float
    step_ms_min: float
    step_ms_max: float
    steps: int
    peak_device_mib: float | None
    peak_rss_mib: float
    scope: str
    torch: str


def default_zte_root() -> Path:
    """Locates the Python `zte` repository without assuming a home-directory layout.

    Returns:
        Path: `$THE_ZTE_ROOT` when set, else `zte` beside this repository.

    Example:
        >>> default_zte_root().name  # with $THE_ZTE_ROOT unset  # doctest: +SKIP
        'zte'
    """
    if value := os.environ.get(ZTE_ROOT_ENV):
        return Path(value).expanduser()

    return PROJECT_ROOT.parent / 'zte'


def default_out(probe: Probe) -> Path:
    """Names the report file under this workspace's `res/`, where every thought-embeddings artifact lives.

    Args:
        probe (Probe): The probe that was run.

    Returns:
        Path: `res/baseline/python-<probe>-<system>-<arch>.json` in the workspace holding this script.

    Example:
        >>> default_out('ingest').relative_to(PROJECT_ROOT).parts[:2]
        ('res', 'baseline')
    """
    return PROJECT_ROOT / 'res' / 'baseline' / f'python-{probe}-{platform.system().lower()}-{platform.machine()}.json'


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Args:
        argv (list[str] | None): The arguments, without the program name; `None` reads `sys.argv`.

    Returns:
        argparse.Namespace: The parsed arguments, `zte_root` resolved to a directory.

    Raises:
        SystemExit: The arguments are invalid, or a probe that needs the `zte` repository cannot find it.

    Example:
        >>> parse_arguments(['--probe', 'ingest', '--steps', '5']).steps
        5
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--probe', choices=get_args(Probe.__value__), default='all', help='Which probe to run.')

    parser.add_argument(
        '--zte-root',
        type=Path,
        default=None,
        help=f'The Python zte repository (default: ${ZTE_ROOT_ENV}, else zte beside this repository).',
    )

    parser.add_argument('--config', type=Path, default=None, help='Experiment YAML (default: the flagship).')
    parser.add_argument('--mat', type=Path, default=None, help='One results*.mat file for the ingest probe.')
    parser.add_argument('--lengths', type=Path, default=None, help='A *_words.csv giving real sentence lengths.')
    parser.add_argument('--device', choices=get_args(Device.__value__), default='auto', help='Device to profile.')
    parser.add_argument('--sentences', type=int, default=128, help='Sentences per batch (the flagship uses 128).')
    parser.add_argument('--steps', type=int, default=10, help='Timed training steps.')
    parser.add_argument('--warmup', type=int, default=3, help='Untimed steps before timing.')
    parser.add_argument('--seed', type=int, default=42, help='Seed for the batch shape and contents.')

    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help=(
            'Write the JSON report here (default: res/baseline/python-<probe>-<system>-<arch>.json in this workspace).'
        ),
    )

    args = parser.parse_args(argv)

    if args.steps < 1 or args.sentences < 1 or args.warmup < 0:
        parser.error('--steps and --sentences must be at least 1, and --warmup at least 0')

    args.zte_root = (args.zte_root or default_zte_root()).expanduser()

    # Only the frontend probe reads the repository; the ingest probe needs just `--mat`.
    if args.probe != 'ingest' and not args.zte_root.is_dir():
        parser.error(f'no Python zte repository at {args.zte_root}: pass --zte-root or set {ZTE_ROOT_ENV}')

    return args


def peak_rss_mib() -> float:
    """Returns this process's peak resident memory in MiB.

    Returns:
        float: Peak resident set size (Linux reports KiB, macOS bytes).

    Example:
        >>> peak_rss_mib() > 0
        True
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    return peak / (1 << 20) if sys.platform == 'darwin' else peak / 1024


def synthetic_lengths(count: int, seed: int) -> list[int]:
    """Draws sentence lengths uniformly from ZAB SR's observed range (`SYNTHETIC_WORDS`: 3 to 43 words).

    Args:
        count (int): How many lengths to draw.
        seed (int): Random seed; the same seed always draws the same lengths.

    Returns:
        list[int]: Sentence lengths in words.

    Example:
        >>> synthetic_lengths(3, seed=0) == synthetic_lengths(3, seed=0)
        True
    """
    rng = random.Random(seed)
    shortest, longest = SYNTHETIC_WORDS

    return [rng.randint(shortest, longest) for _ in range(count)]


def real_lengths(words_csv: Path) -> list[int]:
    """Reads sentence lengths from a per-word table with a `sentence_idx` column.

    Args:
        words_csv (Path): A `*_words.csv` written by the staging extractor.

    Returns:
        list[int]: Words per sentence, in order of each sentence's first word.

    Raises:
        KeyError: The table has no `sentence_idx` column.

    Example:
        >>> real_lengths(Path('ZAB_SR_words.csv'))[:3]  # doctest: +SKIP
        [20, 11, 32]
    """
    with words_csv.open(newline='', encoding='utf-8') as handle:
        counts = Counter(row['sentence_idx'] for row in csv.DictReader(handle))

    return list(counts.values())


def probe_ingest(mat: Path) -> ProbeIngest:
    """Times the Python loader on one `.mat` file.

    Args:
        mat (Path): A ZuCo `results*.mat` file.

    Returns:
        ProbeIngest: Wall time, size, throughput, word count and peak resident memory.
    """
    from zte.data.io import mat_loader  # noqa: PLC0415 -- imported where the probe runs

    bands = ('t1', 't2', 'a1', 'a2', 'b1', 'b2', 'g1', 'g2')
    rss_before = peak_rss_mib()

    started = time.perf_counter()
    extract = mat_loader.extract_file(mat, measures=('TRT',), bands=bands, load_raw=True, raw_window=350)
    seconds = time.perf_counter() - started

    size_mib = mat.stat().st_size / (1 << 20)

    return {
        'file': mat.name,
        'size_mib': round(size_mib, 2),
        'seconds': round(seconds, 3),
        'mib_per_s': round(size_mib / seconds, 2) if seconds else None,
        'words': len(extract.word_rows),
        'sentences': len(extract.sentence_rows),
        'peak_rss_mib_before': round(rss_before, 1),
        'peak_rss_mib_after': round(peak_rss_mib(), 1),
    }


def probe_frontend(args: argparse.Namespace, config_path: Path, lengths: list[int]) -> ProbeFrontend:
    """Times forward and backward of the flagship frontend on a Python-shaped batch.

    Args:
        args (argparse.Namespace): Parsed arguments (device, sentences, steps, warmup, seed).
        config_path (Path): The experiment YAML the frontend is built from.
        lengths (list[int]): The sentence-length distribution batches are drawn from.

    Returns:
        ProbeFrontend: Batch shape, precision, median and spread of step time, and peak device memory.
    """
    import torch  # noqa: PLC0415 -- the ingest probe must not need torch
    from zte.config import ZTEConfig  # noqa: PLC0415
    from zte.device import resolve_device  # noqa: PLC0415
    from zte.models.frontends.raw_conformer import RawConformer  # noqa: PLC0415

    config = ZTEConfig.from_yaml(config_path)
    spec = resolve_device(args.device, config.train.precision)
    window = config.dataset.raw_window
    rng = random.Random(args.seed)
    batch = [rng.choice(lengths) for _ in range(args.sentences)]
    padded_windows = args.sentences * max(batch)

    torch.manual_seed(args.seed)
    model = RawConformer(N_CHANNELS, window, config.model).to(spec.device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.train.lr)
    inputs = torch.randn(padded_windows, N_CHANNELS, window, device=spec.device)

    def synchronise() -> None:
        """Waits for the device's queued work, so a step's time includes it."""
        if spec.kind == 'cuda':
            torch.cuda.synchronize()
        elif spec.kind == 'mps':
            torch.mps.synchronize()

    def step() -> None:
        """Runs one training step: forward under autocast, backward, optimiser update."""
        optimiser.zero_grad(set_to_none=True)

        with torch.autocast(spec.device.type, dtype=spec.autocast_dtype, enabled=spec.use_amp):
            out = model(inputs)

        out.float().pow(2).mean().backward()
        optimiser.step()
        synchronise()

    if spec.kind == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    mps_peak = 0
    times: list[float] = []

    for index in range(args.warmup + args.steps):
        started = time.perf_counter()
        step()

        if index >= args.warmup:
            times.append(time.perf_counter() - started)

        if spec.kind == 'mps':
            mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())

    peak_device_mib = None

    if spec.kind == 'cuda':
        peak_device_mib = torch.cuda.max_memory_allocated() / (1 << 20)
    elif spec.kind == 'mps':
        peak_device_mib = mps_peak / (1 << 20)

    return {
        'device': spec.name,
        'device_kind': spec.kind,
        'autocast_dtype': str(spec.autocast_dtype) if spec.use_amp else None,
        'grad_checkpoint': bool(config.model.grad_checkpoint),
        'sentences': args.sentences,
        'real_words': sum(batch),
        'padded_windows': padded_windows,
        'window_samples': window,
        'step_ms_median': round(statistics.median(times) * 1e3, 2),
        'step_ms_min': round(min(times) * 1e3, 2),
        'step_ms_max': round(max(times) * 1e3, 2),
        'steps': args.steps,
        'peak_device_mib': None if peak_device_mib is None else round(peak_device_mib, 1),
        'peak_rss_mib': round(peak_rss_mib(), 1),
        'scope': 'RawConformer frontend only; spatial mixer and subject adapter excluded',
        'torch': torch.__version__,
    }


def machine_report() -> dict[str, object]:
    """Describes the machine and the moment of the measurement.

    Returns:
        dict[str, object]: The platform fields and the Unix time in milliseconds.
    """
    return {
        'machine': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
        },
        'measured_unix_ms': int(time.time() * 1e3),
    }


def child_command(args: argparse.Namespace, probe: Probe, out: Path) -> list[str]:
    """Builds the command line that runs one probe alone, in a process of its own.

    Args:
        args (argparse.Namespace): The parsed arguments of the parent run.
        probe (Probe): The one probe the child runs.
        out (Path): Where the child writes its report.

    Returns:
        list[str]: The interpreter, this script and every option the probes read.
    """
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        '--probe',
        probe,
        '--zte-root',
        str(args.zte_root),
        '--device',
        args.device,
        '--sentences',
        str(args.sentences),
        '--steps',
        str(args.steps),
        '--warmup',
        str(args.warmup),
        '--seed',
        str(args.seed),
        '--out',
        str(out),
    ]

    for flag, value in (('--config', args.config), ('--mat', args.mat), ('--lengths', args.lengths)):
        if value is not None:
            command += [flag, str(value)]

    return command


def run_probes_apart(args: argparse.Namespace) -> dict[str, object]:
    """Runs the ingest and frontend probes each in a fresh process and merges their reports.

    The peak resident memory a process reports covers its whole life, so probes that shared a process would each
    report the largest peak of them all.

    Args:
        args (argparse.Namespace): The parsed arguments, with `probe` set to `all`.

    Returns:
        dict[str, object]: The first child's machine fields, then each probe's section.

    Raises:
        subprocess.CalledProcessError: A child probe failed.
    """
    report: dict[str, object] = {}

    with tempfile.TemporaryDirectory() as folder:
        for probe in get_args(Probe.__value__):
            if probe == 'all':
                continue

            out = Path(folder) / f'{probe}.json'

            subprocess.run(child_command(args, probe, out), check=True, stdout=subprocess.DEVNULL)

            report = json.loads(out.read_text(encoding='utf-8')) | report

    return report


def main(argv: list[str] | None = None) -> None:
    """Runs the requested probes and prints (and optionally writes) the report.

    Args:
        argv (list[str] | None): The arguments, without the program name; `None` reads `sys.argv`.
    """
    args = parse_arguments(argv)
    zte_root: Path = args.zte_root
    probe: Probe = args.probe

    # Under `all` each probe measures in its own process, so one probe's peak memory never lands in another's.
    report = run_probes_apart(args) if probe == 'all' else machine_report()

    if probe == 'ingest':
        if args.mat is None:
            report['ingest'] = {'skipped': 'pass --mat <results*.mat> to time the loader'}
        else:
            report['ingest'] = probe_ingest(args.mat.expanduser())

    if probe == 'frontend':
        words_csv = args.lengths or zte_root / ZAB_SR_WORDS

        if words_csv.is_file():
            lengths, source = real_lengths(words_csv), str(words_csv)
        else:
            shortest, longest = SYNTHETIC_WORDS
            lengths, source = synthetic_lengths(400, args.seed), f'synthetic: uniform {shortest}-{longest} words'

        config_path = args.config or zte_root / FLAGSHIP_CONFIG
        report['frontend'] = probe_frontend(args, config_path, lengths) | {'lengths_from': source}

    text = json.dumps(report, indent=2)
    print(text)

    out: Path = args.out or default_out(probe)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
