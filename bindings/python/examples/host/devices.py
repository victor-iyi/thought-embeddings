"""Which devices this build can open, how a device is named, and what a refused name says.

A wheel is built with the portable CPU backend, `flex`; a GPU build adds more (see `the.compute.BUILT`). The script
needs no data and opens no store.

Run it from `bindings/python`:

    uv run python examples/host/devices.py
    uv run python examples/host/devices.py --device cuda:1
"""

import argparse

import the


def main() -> None:
    """Lists the backends and devices, resolves the one asked for, and shows what a bad name says."""
    arguments = parse_arguments()

    # 1. The closed sets: every backend a name can start with, and the ones this build holds.
    print(f'1. backends {the.compute.BACKENDS}; this build holds {the.compute.BUILT}')

    # 2. Every device the compiled-in backends report.
    for device in the.compute.devices():
        memory = 'shared with the host' if device.unified_memory else f'{device.memory_bytes} bytes'
        print(f'2. {device.id}: {device.name}, memory {memory}, floats {list(device.floats)}')

    # 3. One device by name: `auto` takes the first backend of this build that reports one.
    chosen = the.compute.resolve(arguments.device)
    print(f'3. {arguments.device!r} resolves to {chosen.id}, fingerprint {chosen.fingerprint[:12]}')

    # 4. A name that does not parse is refused with the choices, and a backend this build lacks is refused, never
    #    replaced by the CPU.
    for name in ('tpu', 'cuda'):
        try:
            # `tpu` is no device at all: the type says so, and the run-time check refuses it the same way.
            the.compute.resolve(name)  # type: ignore[arg-type]
        except the.compute.ComputeError as error:
            print(f'4. {name!r}: {str(error)[:90]}...')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments: `device`.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--device', default='auto', help='the device to resolve (default: auto)')

    return parser.parse_args()


if __name__ == '__main__':
    main()
