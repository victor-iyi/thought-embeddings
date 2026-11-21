"""Counts the crossings into the native module of the probe's scripts, and times two of them without a profiler.

Each script runs in a demo workspace written into a throwaway folder, with its set-up outside the count. The count is
a `sys.setprofile` function that counts the `c_call` events whose callee belongs to the native module; the crossings
such a function cannot see (getters, the steps of a loop over a native iterator, `len`, and calls of a native class)
are counted by the script where it makes them, and reported apart as `slots`.

The profile function slows every call, so the wall time of a profiled run is not the script's. The fold scripts and the
follow script run a second time, each in a workspace of its own, with no profile function: their wall times are
`journey/py-fold-prep` (the one-call form), `journey/py-fold-prep/old-path` (the single calls) and
`journey/py-follow-10k`. A script may also keep a count of its own (`notes`), such as the
lines the follow script reached.

Run it from `bindings/python`, with a store of its own:

    THE_NO_DOTENV=1 uv run python benchmarks/crossings.py --out crossings.json

Two probes beside it count threads rather than crossings, each run the same way:

| Script | Row | Measure |
| --- | --- | --- |
| `aio_concurrent.py` | `aio/3-concurrent` | Python threads three awaited builds park: `start_build`, `to_thread` |
| `tasks_gathered.py` | `tasks/200-gathered` | threads 200 gathered Task-thread calls start; a second batch adds none |

The stage rows of the batch forms:

| Script | Row | Measure |
| --- | --- | --- |
| `fold_prep_one_call.py` | `fold-prep/one-call` | crossings of a whole fold set-up: the `View` and one `View.prepare` |
| `batches_epoch.py` | `batches/epoch/prefetch-0`, `/prefetch-1` | crossings and wall time of one pass, fixed step |
"""

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import batches_epoch
import encode_loop
import fold_prep
import fold_prep_one_call
import follow_10k
import obtain_calls
import read_a_run
import records
import run_read
import weights_to_torch
from tally import Scenario, Tally

# The obtain script runs last: it points the process's proxy variables at a refused port, which nothing after needs.
SCENARIOS: Final[tuple[Scenario, ...]] = (
    read_a_run.SCENARIO,
    encode_loop.SCENARIO,
    encode_loop.ENCODER_SCENARIO,
    weights_to_torch.SCENARIO,
    fold_prep.SCENARIO,
    fold_prep_one_call.SCENARIO,
    *batches_epoch.SCENARIOS,
    run_read.SCENARIO,
    records.SCENARIO,
    follow_10k.SCENARIO,
    obtain_calls.SCENARIO,
)
"""The scripts, in the order they run."""

PLAIN_ROWS: Final[dict[str, str]] = {
    fold_prep_one_call.NAME: 'journey/py-fold-prep',
    fold_prep.NAME: 'journey/py-fold-prep/old-path',
    records.NAME: records.NAME,
    follow_10k.NAME: follow_10k.NAME,
}
"""The scripts timed again without a profiler, and the name each wall time goes by."""


@dataclass(frozen=True, slots=True)
class Result:
    """What one script counted.

    Attributes:
        script: The script's name.
        calls: Calls into the native module that the profile function saw.
        slots: Crossings the script counted itself.
        seconds: Wall time of the counted part, with the profile function on.
        plain_seconds: Wall time of the counted part with no profile function, for a script of `PLAIN_ROWS`; None
            otherwise.
        by_name: Calls by the function called, most first.
        notes: The script's own counts, by name.
    """

    script: str
    calls: int
    slots: int
    seconds: float
    plain_seconds: float | None
    by_name: dict[str, int]
    notes: dict[str, int]


def run(scenario: Scenario, *, profile: bool) -> tuple[Tally, float]:
    """Runs one script in a workspace of its own and times its counted part.

    Args:
        scenario (Scenario): The script.
        profile (bool): Whether the counted part runs under the profile function.

    Returns:
        tuple[Tally, float]: What was counted, and the wall time of the counted part in seconds.
    """
    tally = Tally()

    with tempfile.TemporaryDirectory() as folder:
        return tally, scenario.execute(Path(folder), tally, profile)


def probe() -> list[Result]:
    """Runs every script profiled, and those of `PLAIN_ROWS` again without a profile function.

    Returns:
        list[Result]: One result for each script, in order.
    """
    results = []

    for scenario in SCENARIOS:
        tally, seconds = run(scenario, profile=True)
        plain = run(scenario, profile=False)[1] if scenario.name in PLAIN_ROWS else None

        results.append(
            Result(
                script=scenario.name,
                calls=tally.calls,
                slots=tally.slots,
                seconds=seconds,
                plain_seconds=plain,
                by_name=dict(tally.names.most_common()),
                notes=dict(tally.notes),
            )
        )

    return results


def table(results: list[Result]) -> str:
    """Lays the results out as a table.

    Args:
        results (list[Result]): What `probe` returned.

    Returns:
        str: The table, one line for each script, and the plain wall times.
    """
    lines = [f'{"script":<22}{"calls":>8}{"slots":>8}{"wall s":>10}']

    for result in results:
        lines.append(f'{result.script:<22}{result.calls:>8}{result.slots:>8}{result.seconds:>10.3f}')

    for result in results:
        if result.plain_seconds is not None:
            lines.append(f'{PLAIN_ROWS[result.script]}: {result.plain_seconds:.3f} s with no profile function')

    for result in results:
        for name, count in result.notes.items():
            lines.append(f'{result.script} {name}: {count}')

    return '\n'.join(lines)


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `out`, the file the JSON goes to.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True, help='the file to write one JSON object per script to')

    return parser.parse_args()


def main() -> None:
    """Runs the probe, writes the JSON and prints the table."""
    arguments = parse_arguments()
    results = probe()

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text('\n'.join(json.dumps(asdict(result)) for result in results) + '\n')

    print(table(results))


if __name__ == '__main__':
    main()
