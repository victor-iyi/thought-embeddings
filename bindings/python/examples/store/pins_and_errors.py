"""Pin an artifact by name, then see the `StoreError` that every refused store call raises.

A pin names an artifact, and `the store gc` on the command line keeps what is pinned. The Python store has no `gc`
of its own. Every refusal is a `StoreError` with the store's message, never a silent fallback.

Run it from `bindings/python`:

    uv run python examples/store/pins_and_errors.py                       # a scratch store, deleted on exit
    uv run python examples/store/pins_and_errors.py --root /tmp/the-pins  # keep the store to inspect its pins
"""

import argparse
import tempfile
from collections.abc import Callable
from pathlib import Path

from the import Store, StoreError


def main() -> None:
    """Pins an artifact, lists the pins, then tries each kind of refused call."""
    args = parse_arguments()

    with tempfile.TemporaryDirectory() as scratch:
        store = Store(args.root or Path(scratch) / 'store')

        # 1. Make an artifact and pin it by name. Pinning the same name again moves the pin.
        key, _ = store.put_bytes('demo.model', 'weights.bin', b'\x00' * 64)

        store.pin('best-model', key)
        print(f'pins:                        {store.pins()}')

        # 2. Each of these is refused with a StoreError.
        attempt('verify a malformed key', lambda: store.verify('not-a-key'))
        attempt('pin an unknown artifact', lambda: store.pin('missing', '0' * 64))
        attempt('pin with a bad name', lambda: store.pin('bad name', key))
        attempt('name that leaves the dir', lambda: store.put_bytes('demo.model', '../escape.bin', b'x'))
        attempt('parameters that are not JSON', lambda: store.put_bytes('demo.model', 'w.bin', b'x', '{oops'))

        # 3. A key the store does not hold is not an error for `path`: it answers None.
        attempt('path of an unknown key', lambda: store.path('0' * 64, 'weights.bin'))


def attempt(label: str, action: Callable[[], object]) -> None:
    """Runs `action` and prints its result, or the `StoreError` it raised.

    Args:
        label (str): What is being tried, for the printout.
        action (Callable[[], object]): The store call to make.
    """
    try:
        print(f'{label:<28} ok: {action()!r}')
    except StoreError as error:
        print(f'{label:<28} StoreError: {error}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `root`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=None, help='Store directory (default: a temporary one).')

    return parser.parse_args()


if __name__ == '__main__':
    main()
