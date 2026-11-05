"""Pin artifacts so garbage collection keeps them, and handle the `StoreError` every store failure raises.

Run it from `bindings/python`:

    uv run python examples/pins_and_errors.py

"""

import tempfile
from collections.abc import Callable
from pathlib import Path

from zte import Store, StoreError


def attempt(label: str, action: Callable[[], object]) -> None:
    """Runs `action` and prints its result, or the `StoreError` it raised.

    Args:
        label (str): What is being attempted, for the printout.
        action (Callable[[], object]): The store call to make.

    """
    try:
        print(f'{label:<28} ok: {action()!r}')
    except StoreError as error:
        print(f'{label:<28} StoreError: {error}')


def run(root: Path) -> None:
    """Pins an artifact, lists pins, then triggers each kind of refusal.

    Args:
        root (Path): The store directory; created if it does not exist.

    """
    store = Store(root)
    key, _ = store.put_bytes('demo.model', 'weights.bin', b'\x00' * 64)

    store.pin('best-model', key)
    print(f'pins:                        {store.pins()}')

    # Each of these is refused with a StoreError rather than silently doing something else.
    attempt('verify a malformed key', lambda: store.verify('not-a-key'))
    attempt('pin an unknown artifact', lambda: store.pin('missing', '0' * 64))
    attempt('pin with a bad name', lambda: store.pin('bad name', key))
    attempt('name that leaves the dir', lambda: store.put_bytes('demo.model', '../escape.bin', b'x'))
    attempt('parameters that are not JSON', lambda: store.put_bytes('demo.model', 'w.bin', b'x', '{oops'))

    # A key the store does not hold is not an error for `path`: it answers None.
    attempt('path of an unknown key', lambda: store.path('0' * 64, 'weights.bin'))


def main() -> None:
    """Runs the walkthrough on a scratch store that is deleted afterwards."""
    with tempfile.TemporaryDirectory() as scratch:
        run(Path(scratch) / 'store')


if __name__ == '__main__':
    main()
