"""What the crossing probe counts: calls into the native module, and the crossings a profile function cannot see."""

import collections
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, Final

NATIVE: Final[tuple[str, ...]] = ('_native', 'thought_embeddings')
"""What the `__module__` of a native function or class starts with.

A native function names its submodule of the extension (`_native.runs`); a native class is re-exported by the
package module that wraps it (`thought_embeddings.view`).
"""


def is_native(callee: object) -> bool:
    """Tells whether a callee belongs to the native module.

    Args:
        callee (object): What a `c_call` event names: a function, or a method bound to its object.

    Returns:
        bool: True for a function of the native module, or a method of an object whose type is the module's.
    """
    module = getattr(callee, '__module__', None)

    if isinstance(module, str) and module.startswith(NATIVE):
        return True

    owner = getattr(callee, '__self__', None)

    return owner is not None and type(owner).__module__.startswith(NATIVE)


def is_native_type(value: object) -> bool:
    """Tells whether a value is an instance of a class of the native module.

    Args:
        value (object): Any object.

    Returns:
        bool: True when its type is defined in the native module.
    """
    return type(value).__module__.startswith(NATIVE)


class Tally:
    """Counts crossings into the native module.

    A profile function sees a `c_call` event for each call of a native function or method. It sees nothing for a
    getter, for the step of a loop over a native iterator, for `len` of a native object or for the call of a native
    class. The script counts those itself, where it does them, with `get`, `walk`, `size` and `made`; they are the
    `slots`.
    """

    def __init__(self) -> None:
        """Starts with nothing counted."""
        self.calls = 0
        self.slots = 0
        self.names: collections.Counter[str] = collections.Counter()
        self.notes: dict[str, int] = {}

    def profile(self, frame: FrameType, event: str, arg: Any) -> None:  # noqa: ANN401
        """The function `sys.setprofile` calls: counts a `c_call` whose callee is native.

        Args:
            frame (FrameType): The frame the event happened in.
            event (str): The kind of event.
            arg (Any): For a `c_call`, the callee.
        """
        del frame

        if event == 'c_call' and is_native(arg):
            self.calls += 1
            self.names[f'{getattr(arg, "__module__", "?")}.{getattr(arg, "__qualname__", "?")}'] += 1

    def get(self, owner: object, name: str) -> object:
        """Reads an attribute, and counts a slot when its owner is native.

        Args:
            owner (object): The object to read.
            name (str): The attribute.

        Returns:
            object: The attribute's value.
        """
        if is_native_type(owner):
            self.slots += 1

        return getattr(owner, name)

    def walk[T](self, items: Iterable[T]) -> Iterator[T]:
        """Iterates, and counts a slot for each step when the iterable is native.

        Args:
            items (Iterable[T]): What to loop over.

        Yields:
            T: Each item.
        """
        native = is_native_type(items)

        for item in items:
            if native:
                self.slots += 1

            yield item

    def size(self, owner: Any) -> int:  # noqa: ANN401
        """The length of an object, counting a slot when it is native.

        Args:
            owner (Any): The object.

        Returns:
            int: Its length.
        """
        if is_native_type(owner):
            self.slots += 1

        return len(owner)

    def made[T](self, build: Callable[[], T]) -> T:
        """Calls a native class to make an object, counting one slot: a class call fires no `c_call` event.

        Args:
            build (Callable[[], T]): A function that makes the object.

        Returns:
            T: What it made.
        """
        self.slots += 1

        return build()


@dataclass(frozen=True, slots=True)
class Scenario:
    """One script of the probe.

    Attributes:
        name: The script's name.
        execute: Sets the script up in a workspace under a folder, runs its counted part (with the profile function
            on or off, as the flag says), and returns the wall time of the counted part in seconds.
    """

    name: str
    execute: Callable[[Path, Tally, bool], float]


def timed[T](
    prepare: Callable[[Path], T], measure: Callable[[T, Tally], None], folder: Path, tally: Tally, *, profile: bool
) -> float:
    """Sets a script up outside the count, then runs and times its counted part.

    Args:
        prepare (Callable[[Path], T]): Makes everything the counted part needs, in a workspace under the folder.
        measure (Callable[[T, Tally], None]): The counted part.
        folder (Path): Where the workspace goes.
        tally (Tally): Where the crossings are counted.
        profile (bool): Whether the counted part runs under the profile function.

    Returns:
        float: The wall time of the counted part, in seconds.
    """
    state = prepare(folder)
    started = time.perf_counter()

    if profile:
        profiled(tally, lambda: measure(state, tally))
    else:
        measure(state, tally)

    return time.perf_counter() - started


def profiled(tally: Tally, work: Callable[[], None]) -> None:
    """Runs `work` with the tally as the profile function.

    Args:
        tally (Tally): Where the crossings are counted.
        work (Callable[[], None]): What to run.
    """
    sys.setprofile(tally.profile)

    try:
        work()
    finally:
        sys.setprofile(None)
