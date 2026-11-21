"""Batches of a frame's epochs, one after another: the loop every training step needs, written once.

`Frame.pack` fills one batch; `Batches` walks a list of epoch rows in steps of a size, optionally shuffled the same way
for the same seed, and refills one `Batch` each step, so a loop that keeps no array of the last step reuses its buffers.
With `prefetch` a native thread packs the next step while the loop uses the current one.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Final

from .._native import view as _native

# NumPy loads when the first `Batches` is made, not with the package: store-only users never pay for it.
if TYPE_CHECKING:
    import numpy
    from numpy.typing import ArrayLike, NDArray


_PREFETCHES: Final = (0, 1, 2)
"""The steps `Batches` may pack ahead of the one in use: none, one, or two (the ring holds three buffers)."""


class Batches:
    """The epochs of a frame in batches of a size, each step packed through an optional fit.

    Iterating again starts a new pass; with `shuffle` each pass orders the rows differently but the same way for the
    same `seed`. The batch each step yields is refilled by the next step when no array of it is held (see
    `Frame.pack`), so hold nothing across steps unless you mean to.

    With `prefetch` of 1 or 2 a thread packs that many steps ahead of the one you are using, into buffers nothing holds:
    the batches are the same for every value. Closing the iterator, or dropping it, stops the thread.

    Example:
        >>> from the import view
        >>> _ = view.synthetic(store, 'trial_cohort', 'cohort')
        >>> cohort = view.View(store, 'cohort')
        >>> epochs = cohort.epochs('trial', cohort.stream('neural'))
        >>> frame = cohort.frame(epochs, reference='average')
        >>> steps = view.Batches(frame, frame.all, size=8, drop_last=True)
        >>> len(steps), [len(batch) for batch in steps][:2]
        (6, [8, 8])
    """

    def __init__(  # noqa: PLR0913 - the sampler's options, all but the first two keyword-only
        self,
        frame: _native.Frame,
        rows: ArrayLike,
        fit: _native.Fitted | None = None,
        *,
        size: int,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
        prefetch: int = 1,
    ) -> None:
        """Plans the steps; nothing is packed until iteration.

        Args:
            frame (_native.Frame): The frame the epochs are rows of.
            rows (ArrayLike): The epochs to walk, as rows of the epochs table, in order.
            fit (_native.Fitted | None): A fit made in `frame`, applied to every step; none when None.
            size (int): Epochs per step.
            shuffle (bool): Whether each pass visits the rows in a new random order.
            seed (int): The shuffling's seed; a pass's order depends on it and the pass's number only.
            drop_last (bool): Whether to leave out the final step when it is shorter than `size`.
            prefetch (int): How many steps may be packed ahead of the one in use: 0 packs each step when it is asked
                for, 1 or 2 pack ahead on a thread.

        Raises:
            ValueError: `size` is not positive, or `prefetch` is not 0, 1 or 2.
        """
        import numpy  # noqa: PLC0415

        if size < 1:
            message = f'size must be at least 1, not {size}'

            raise ValueError(message)

        if prefetch not in _PREFETCHES:
            message = f'prefetch must be 0, 1 or 2, not {prefetch}'

            raise ValueError(message)

        self.frame = frame
        self.rows: NDArray[numpy.uint32] = numpy.asarray(rows, dtype=numpy.uint32).reshape(-1)
        self.fit = fit
        self.size = size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.prefetch = prefetch
        self._passes = 0

    def __len__(self) -> int:
        """The steps in a pass.

        Returns:
            int: The number of batches iteration yields.
        """
        whole, rest = divmod(len(self.rows), self.size)

        return whole + (1 if rest and not self.drop_last else 0)

    def __iter__(self) -> Iterator[_native.Batch]:
        """Packs and yields each step of a new pass.

        Yields:
            _native.Batch: The next step's batch, refilled in place when its arrays are no longer held.
        """
        import numpy  # noqa: PLC0415

        order = self.rows

        if self.shuffle:
            order = order[numpy.random.default_rng([self.seed, self._passes]).permutation(len(order))]

        self._passes += 1

        if self.prefetch == 0:
            batch: _native.Batch | None = None

            for step in range(len(self)):
                chunk = order[step * self.size : (step + 1) * self.size]
                batch = self.frame.pack(chunk, self.fit, batch)

                yield batch

            return

        # The order is fixed above, so the steps are the same whatever `prefetch` is.
        ahead = _native.PackAhead(
            self.frame, order, self.size, self.drop_last, self.fit, _native.Batch(), self.prefetch
        )

        try:
            yield from ahead
        finally:
            # A generator that is never finished is closed late by the garbage collector: stop the thread now.
            ahead.close()

    def __repr__(self) -> str:
        """The plan: how many epochs, the step size and the options.

        Returns:
            str: The text.
        """
        return (
            f'Batches(epochs={len(self.rows)}, size={self.size}, steps={len(self)}, shuffle={self.shuffle}, '
            f'drop_last={self.drop_last})'
        )


__all__ = ['Batches']
