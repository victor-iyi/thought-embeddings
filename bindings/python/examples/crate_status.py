"""Print where every thought-embeddings crate stands against the implementation plan, as `the bench` does.

Run it from `bindings/python`:

    uv run python examples/crate_status.py

"""

import the


def main() -> None:
    """Prints the version and one row per crate: name, phase, built, summary."""
    print(f'thought_embeddings {the.__version__}\n')
    print(f'{"crate":<12} {"phase":>5}  {"built":<5}  summary')
    for crate in the.crates():
        built = 'yes' if crate.built else 'no'
        print(f'{crate.name:<12} {crate.phase:>5}  {built:<5}  {crate.summary}')


if __name__ == '__main__':
    main()
