r"""Writes the Verdict parity fixtures: seeded synthetic readings scored by the Python `zte`'s own functions.

The Rust `the-verdict` crate must reproduce every deterministic number the frozen Python system computes. This script
builds small seeded cases (`case-*.npz`, see `cases.py`), calls the Python instruments themselves on them
(`oracle.py`), and records every output beside the exact function, arguments and `zte` git commit in
`expected.json`. Nothing here re-implements a metric: a number in `expected.json` is a number `zte` returned.

Run it inside the Python `zte` environment, so the instruments are the ones that produced the published numbers:

    cd ../zte && uv run python ../thought-embeddings/tools/verdict-parity/generate.py

The `zte` repository is found from `--zte-root`, else `$THE_ZTE_ROOT`, else a `zte` directory beside this
repository. Nothing is downloaded and nothing is committed; the files land in
`crates/the-verdict/tests/fixtures/parity/` unless `--out` says otherwise.
"""

# This script runs inside the Python `zte` environment, not this repository's: there `zte` is the Python repository
# and resolves, which it does not here.
# pyright: reportMissingImports=false

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
from cases import Spec, make_case, save_case
from oracle import (
    KS,
    Json,
    binomial_cases,
    bootstrap_cases,
    case_block,
    chance_cases,
    kernel_cases,
)

ZTE_ROOT_ENV: Final[str] = 'THE_ZTE_ROOT'
"""The environment variable naming the Python `zte` repository."""

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
"""The thought-embeddings workspace holding this script."""

FIXTURE_DIR: Final[Path] = PROJECT_ROOT / 'crates' / 'the-verdict' / 'tests' / 'fixtures' / 'parity'
"""Where the fixtures are written by default."""

MAX_FIXTURE_BYTES: Final[int] = 500_000
"""The size the whole fixture directory must stay under."""


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description='Write the Verdict parity fixtures from the Python zte instruments.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--zte-root', type=Path, default=None, help=f'The zte repository (else ${ZTE_ROOT_ENV}).')
    parser.add_argument('--out', type=Path, default=FIXTURE_DIR, help='The fixture directory to write.')
    parser.add_argument('--seed', type=int, default=20261114, help='Base seed of every case.')

    return parser.parse_args()


def zte_root(argument: Path | None) -> Path:
    """Finds the Python `zte` repository from the argument, the environment, or the folder beside this one.

    Args:
        argument (Path | None): The `--zte-root` value.

    Returns:
        Path: The repository root.

    Raises:
        SystemExit: If no candidate holds `src/zte`.
    """
    candidates = [argument, Path(value) if (value := os.environ.get(ZTE_ROOT_ENV)) else None]
    candidates.append(PROJECT_ROOT.parent / 'zte')

    for candidate in candidates:
        if candidate is not None and (candidate / 'src' / 'zte').is_dir():
            return candidate.resolve()

    raise SystemExit(f'No zte repository found: pass --zte-root or set ${ZTE_ROOT_ENV}.')


def git_state(root: Path) -> dict[str, Json]:
    """Reads the `zte` commit and whether its working tree has changes, read-only.

    Args:
        root (Path): The `zte` repository.

    Returns:
        dict[str, Json]: `commit` and `dirty` (tracked-file changes only).
    """
    commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True)
    status = subprocess.run(
        ['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
        capture_output=True,
        text=True,
        check=True,
    )

    return {'commit': commit.stdout.strip(), 'dirty': bool(status.stdout.strip())}


def specs(seed: int) -> list[Spec]:
    """The cases written: a realistic one and a small one made to tie heavily.

    Args:
        seed (int): The base seed.

    Returns:
        list[Spec]: The recipes.
    """
    return [
        Spec(name='main', n_subjects=6, n_texts=40, dim=16, seed=seed),
        Spec(name='ties', n_subjects=3, n_texts=14, dim=3, seed=seed + 1, quantise=True, missing=0.15),
    ]


def directory_bytes(path: Path) -> int:
    """Sums the size of the files directly inside a directory.

    Args:
        path (Path): The directory.

    Returns:
        int: Total bytes.
    """
    return sum(file.stat().st_size for file in path.iterdir() if file.is_file())


def main() -> None:
    """Generates the cases, runs the `zte` instruments on them and writes `expected.json`."""
    args = parse_arguments()
    root = zte_root(args.zte_root)
    sys.path.insert(0, str(root / 'src'))

    rb = importlib.import_module('zte.evaluation.audit.rebaseline')
    sb = importlib.import_module('zte.evaluation.audit.scoreboard')

    args.out.mkdir(parents=True, exist_ok=True)
    cases: dict[str, Json] = {}
    for spec in specs(args.seed):
        case = make_case(spec)
        file = f'case-{spec.name}.npz'
        save_case(case, args.out / file)

        # Score what was written, not what was in memory, so a dtype lost in the file shows up here.
        with np.load(args.out / file) as blob:
            if not np.array_equal(blob['embeddings'], case.embeddings):
                raise SystemExit(f'{file}: the embeddings read back from the archive differ from the ones written.')

        cases[spec.name] = case_block(case, file, sb, rb)

    expected: dict[str, Json] = {
        'meta': {
            'zte_root_name': root.name,
            'zte_git': git_state(root),
            'generator': 'tools/verdict-parity/generate.py',
            'seed': args.seed,
            'numpy': np.__version__,
            'ks': list(KS),
            'tolerance': {
                'deterministic': 'relative 1e-9',
                'bootstrap_ci': 'lo and hi differ with the RNG; compare within 0.03 absolute, the mean exactly',
            },
            'layout': 'zte-extract sentence .npz (embeddings, meta_columns, meta__<column>) plus content_id, '
            'word_pieces and the text_* tables; see the generator docstring',
        },
        'first_hit_under_ties': kernel_cases(sb),
        'binomial_tail': binomial_cases(sb),
        'chance_rank_percentile': chance_cases(sb),
        'bootstrap_ci': bootstrap_cases(sb, args.seed),
        'cases': cases,
    }
    (args.out / 'expected.json').write_text(json.dumps(expected, indent=1, allow_nan=False) + '\n', encoding='utf-8')

    total = directory_bytes(args.out)
    print(f'wrote {len(cases)} cases and expected.json to {args.out} ({total / 1024:.0f} KiB)')
    if total > MAX_FIXTURE_BYTES:
        raise SystemExit(f'fixtures are {total} bytes, over the {MAX_FIXTURE_BYTES} byte budget')


if __name__ == '__main__':
    main()
