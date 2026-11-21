"""Print the package version and where every thought-embeddings crate stands, as `the bench` does.

Each crate belongs to one phase of the plan, and is marked built once that phase's gate has passed.

Run it from `bindings/python`:

    uv run python examples/host/crate_status.py
"""

import argparse

import the


def main() -> None:
    """Prints the version, then one row per crate: name, phase, built, summary."""
    parse_arguments()

    # 1. The version of the installed package, the same as the Rust workspace's.
    print(f'thought_embeddings {the.__version__}\n')

    # 2. One row per crate, in phase order.
    print(f'{"crate":<12} {"phase":>5}  {"built":<5}  summary')

    for crate in the.crates():
        built = 'yes' if crate.built else 'no'
        print(f'{crate.name:<12} {crate.phase:>5}  {built:<5}  {crate.summary}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
