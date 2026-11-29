"""Renders `the.aio`, the awaitable form of every long call, from `_native.AWAITABLES` and the sync wrappers.

Each entry of the list names an area of `the.aio`, the name there, the sync name it mirrors and the native call inside
that sync name. The area's file gets one `async def` per entry: the sync function's own source, its `def` made
`async def` and its one call of the native replaced by `await started(<the start_ twin>, ..., cancel=cancel)`, so
argument handling and result conversion exist once, in the sync wrapper. A sync name that is the native itself, or a
method of a native class, is rendered from its definition in the generated stub `_native/<area>.pyi`. The tool also
writes the `the` typing shell of every file it renders.

Run it through its entry point, `tools/aio-gen/aio_gen.py`, which says how.

Example:
    >>> from aio_render.model import entries
    >>> all(entry.name and entry.native for entry in entries())
    True
"""
