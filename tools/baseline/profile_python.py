"""Profiles the Python `zte` pipeline: the baseline every zte-rs speed and memory claim is measured against.

Two probes, each run on the machine whose numbers it reports:

- `ingest`: parses one ZuCo `results*.mat` with the Python loader (`zte.data.io.mat_loader.extract_file`) and records
  wall time, file size and peak resident memory.
- `frontend`: one training step (forward and backward) of the flagship raw-EEG frontend (`RawConformer`, built from
  `experiments/flagship/zte_raw_aligned.yaml`) on a batch shaped exactly as Python builds it: 128 sentences padded to
  the longest, every word window 105 x 350 samples, under the same device and precision rules Python uses. It
  records the median step time and peak device memory. The frontend is the dominant cost of a step; the spatial
  mixer and subject adapter are left out and the report says so.

Run it inside the Python `zte` environment, so the measured code is the code that produced the published results:

    uv run --project ../zte python tools/baseline/profile_python.py --probe all \\
        --mat ../zte/res/data/zuco_extracted/<...>/resultsZAB_SR.mat --out res/baseline/python_m5.json

The Python repository is found from `--zte-root`, else `$ZTE_PYTHON_ROOT`, else a `zte` directory beside this
checkout, so the command works from any folder on any machine that keeps that layout.

Example:
    >>> lengths = synthetic_lengths(4, seed=0)
    >>> len(lengths), all(3 <= n <= 43 for n in lengths)
    (4, True)

"""

# This script runs inside the Python `zte` environment, not this checkout's: there `zte` is the Python repository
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
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Final, Literal, TypedDict, get_args

type Device = Literal['auto', 'cpu', 'cuda', 'mps']
type Probe = Literal['ingest', 'frontend', 'all']

ZTE_ROOT_ENV: Final[str] = 'ZTE_PYTHON_ROOT'
CHECKOUT: Final[Path] = Path(__file__).resolve().parents[2]
FLAGSHIP_CONFIG: Final[Path] = Path('experiments/flagship/zte_raw_aligned.yaml')
ZAB_SR_WORDS: Final[Path] = Path('res/_zstage/real/ZAB_SR_words.csv')
N_CHANNELS: Final[int] = 105


class ProbeIngest(TypedDict):
    file: str
    size_mib: float
    seconds: float
    mib_per_s: float | None
    words: int
    sentences: int
    peak_rss_mib_before: float
    peak_rss_mib_after: float


class ProbeFrontend(TypedDict):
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
        Path: `$ZTE_PYTHON_ROOT` when set, else `zte` beside this checkout.

    Example:
        >>> os.environ.pop(ZTE_ROOT_ENV, None) and None
        >>> default_zte_root() == CHECKOUT.parent / 'zte'
        True

    """
    if value := os.environ.get(ZTE_ROOT_ENV):
        return Path(value).expanduser()

    return CHECKOUT.parent / 'zte'


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.

    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--probe', choices=get_args(Probe.__value__), default='all', help='Which probe to run.')
    parser.add_argument(
        '--zte-root',
        type=Path,
        default=None,
        help=f'The Python zte repository (default: ${ZTE_ROOT_ENV}, else zte beside this checkout).',
    )
    parser.add_argument('--config', type=Path, default=None, help='Experiment YAML (default: the flagship).')
    parser.add_argument('--mat', type=Path, default=None, help='One results*.mat file for the ingest probe.')
    parser.add_argument('--lengths', type=Path, default=None, help='A *_words.csv giving real sentence lengths.')
    parser.add_argument('--device', choices=get_args(Device.__value__), default='auto', help='Device to profile.')
    parser.add_argument('--sentences', type=int, default=128, help='Sentences per batch (the flagship uses 128).')
    parser.add_argument('--steps', type=int, default=10, help='Timed training steps.')
    parser.add_argument('--warmup', type=int, default=3, help='Untimed steps before timing.')
    parser.add_argument('--seed', type=int, default=42, help='Seed for the batch shape and contents.')
    parser.add_argument('--out', type=Path, default=None, help='Write the JSON report here.')
    args = parser.parse_args()
    args.zte_root = (args.zte_root or default_zte_root()).expanduser()
    # Only the frontend probe reads the repository; the ingest probe needs just `--mat`.
    if args.probe != 'ingest' and not args.zte_root.is_dir():
        parser.error(f'no Python zte repository at {args.zte_root}: pass --zte-root or set {ZTE_ROOT_ENV}')

    return args


def peak_rss_mib() -> float:
    """Returns this process's peak resident memory in MiB.

    Returns:
        float: Peak resident set size (Linux reports KiB, macOS bytes).

    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1 << 20) if sys.platform == 'darwin' else peak / 1024


def synthetic_lengths(count: int, seed: int) -> list[int]:
    """Draws sentence lengths uniformly from ZAB SR's observed range (3 to 43 words).

    Args:
        count (int): How many lengths to draw.
        seed (int): Random seed.

    Returns:
        list[int]: Sentence lengths in words.

    """
    rng = random.Random(seed)
    return [rng.randint(3, 43) for _ in range(count)]


def real_lengths(words_csv: Path) -> list[int]:
    """Reads sentence lengths from a per-word table with a `sentence_idx` column.

    Args:
        words_csv (Path): A `*_words.csv` written by the staging extractor.

    Returns:
        list[int]: Words per sentence.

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
        if spec.kind == 'cuda':
            torch.cuda.synchronize()
        elif spec.kind == 'mps':
            torch.mps.synchronize()

    def step() -> None:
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


def main() -> None:
    """Runs the requested probes and prints (and optionally writes) the report."""
    args = parse_arguments()
    zte_root: Path = args.zte_root
    report: dict[str, Any] = {
        'machine': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python': platform.python_version(),
        },
        'measured_unix_ms': int(time.time() * 1e3),
    }

    probe: Probe = args.probe
    if probe in ('ingest', 'all'):
        if args.mat is None:
            report['ingest'] = {'skipped': 'pass --mat <results*.mat> to time the loader'}
        else:
            report['ingest'] = probe_ingest(args.mat.expanduser())

    if probe in ('frontend', 'all'):
        words_csv = args.lengths or zte_root / ZAB_SR_WORDS
        if words_csv.is_file():
            lengths, source = real_lengths(words_csv), str(words_csv)
        else:
            lengths, source = synthetic_lengths(400, args.seed), 'synthetic: uniform 3-43 words'
        config_path = args.config or zte_root / FLAGSHIP_CONFIG
        report['frontend'] = probe_frontend(args, config_path, lengths) | {'lengths_from': source}

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
