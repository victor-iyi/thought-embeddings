"""Read a finished run: its listing, events, a training curve, validation and held-out scorecards, and its lineage.

The script works in a demo workspace written into a throwaway folder: a tiny text encoder in its registry and
synthetic datasets in its store, so nothing is downloaded. The catalogue and the registry are found from the working
directory, so the calls that read them run inside the workspace.

Run it from `bindings/python`:

    uv run python examples/runs/read_a_run.py
"""

import argparse
import collections
import contextlib
import tempfile

import the


def main() -> None:
    """Trains one planned run of the demo experiment, then reads everything a store holds of it."""
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        demo = the.demo_workspace(root)
        store = the.Store(demo.store)

        with contextlib.chdir(demo.root):
            plan = the.train.plan(store, demo.experiment, demo.dataset, arms=['base'], folds=['S1'], seeds=[1])
            the.train.run(store, plan[0], device='flex')

        # 1. Nothing below needs the workspace: the store holds the run.
        summary = the.runs.ls(store, state='finished')[0]
        print(f'1. {summary.name}: {summary.state}, {summary.done} {summary.unit}s on {summary.device}')

        # 2. Open it by a prefix of its key; its events by kind.
        run = the.runs.open(store, summary.key[:12])
        kinds = collections.Counter(event.kind for event in run.events())
        print(f'2. {sum(kinds.values())} events: {dict(sorted(kinds.items()))}')

        # 3. A training curve, as read-only arrays.
        loss = run.series('loss/total')
        print(f'3. loss/total over {len(loss)} points: {loss.values[0]:.4f} -> {loss.values[-1]:.4f}')

        # 4. Validation scorecards on the text gallery, each at the update it was scored, with its chance level; the
        #    held-out subject is never among them. Every card is scored on the same basis, printed once.
        basis = ''

        for unit, card in run.scorecards(label='text'):
            score, basis = str(card.rank_percentile).splitlines()[:2]
            print(f'4. validation at update {unit}, text gallery: {score}')

        print(f'   {basis.strip()}')

        # 5. The held-out report, scored once after the run finished.
        print(f'5. held out: {", ".join(sorted(run.report()))}')

        # 6. The lineage, checked without moving anything.
        lineage = the.runs.verify(store, run.key)
        print(f'6. lineage clean: {lineage.clean}, {lineage.links} segment(s), attempts {list(lineage.attempts)}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
