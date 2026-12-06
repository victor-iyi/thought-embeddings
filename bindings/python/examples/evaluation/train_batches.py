"""From a dataset to the batches a model trains on: a frame in one fold, a fitted transform, packed batches.

Everything runs in Rust; every array here is a read-only NumPy view of Rust memory, with no copy. The dataset is a
small synthetic one built into a throwaway store, so the script needs no data.

Run it from `bindings/python`:

    uv run python examples/evaluation/train_batches.py
"""

import argparse
import tempfile

import the


def main() -> None:
    """Builds the synthetic cohort, then walks from a frame to a fit to batches, printing each step."""
    parse_arguments()

    with tempfile.TemporaryDirectory() as root:
        store = the.Store(root)

        # 1. Five subjects' cued trials with class labels, 64-channel EEG at 1 kHz, no gaze.
        the.view.synthetic(store, 'trial_cohort', 'trials')
        view = the.view.View(store, 'trials')
        epochs = view.epochs('trial', view.stream('neural'))
        masks = view.masks(epochs, 'trial')
        splits = view.splits('loso', 'trial')
        print(f'1. {len(epochs)} trial epochs, {len(splits.folds)} folds')

        # 2. The epochs read against the common average at 250 Hz, inside fold 0.
        frame = view.frame(epochs, reference='average', rate=250).fold(masks, splits, 0)
        train, test = frame.role('train'), frame.role('test')
        print(f'2. frame: {len(frame.channels)} channels at {frame.rate_hz} Hz; {len(train)} train, {len(test)} test')

        # 3. A z-score fitted on the training epochs: stored once, typed by its frame and what it saw.
        zscore = frame.fit('zscore')
        print(f'3. z-score: {zscore.basis}, {len(zscore.shift())} channel means, {zscore.outcome}')

        # 4. One training step: 8 epochs, unpadded; epoch i is rows offsets[i]:offsets[i + 1].
        batch = frame.pack(train[:8], zscore)
        first = batch.samples[batch.offsets[0] : batch.offsets[1]]
        label = view.text(int(batch.texts[0]))
        print(f'4. step: {batch.samples.shape} samples, first epoch {first.shape}, label {label!r}')

        # 5. The next step refills a buffer of the same batch that no array holds (it keeps up to three).
        frame.pack(train[8:16], zscore, out=batch)
        print(f'5. next step into the same batch: {len(batch)} epochs, read-only: {not batch.samples.flags.writeable}')

        # 6. Euclidean alignment per subject sees the held-out subject's own epochs: its basis is enrollment.
        aligned = frame.fit('euclidean')
        print(f'6. alignment: {len(aligned.groups)} subjects, {aligned.basis}, matrix {aligned.matrix(0).shape}')

        # 7. Band power per epoch, channel and band, gathered for the batch's epochs in its order.
        power = frame.band_power()
        features = power.take(batch.epochs)
        print(f'7. band power {power.bands}: {power.values.shape}; this batch gets {features.shape}')


def parse_arguments() -> argparse.Namespace:
    """Defines and parses the command-line arguments.

    Returns:
        argparse.Namespace: The parsed arguments (there are none besides `--help`).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    return parser.parse_args()


if __name__ == '__main__':
    main()
