"""Child-side helpers of the notebooks: they run in the Python 3.14 kernel that imports `the`.

Nothing is imported here, so each module loads only when a notebook asks for it.
"""

# `__all__` names the submodules without importing them, which is what keeps the package lazy.
# pyright: reportUnsupportedDunderAll=false

__all__ = [
    'bundle',
    'controls',
    'diagnostics',
    'feed',
    'figures',
    'frames',
    'plans',
    'predicates',
    'resources',
    'session',
    'status',
    'theme',
    'typed',
    'workspaces',
]
