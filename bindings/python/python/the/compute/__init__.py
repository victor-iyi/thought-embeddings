"""`the.compute`: the same module as `thought_embeddings.compute` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.compute import *
from thought_embeddings.compute import __all__ as __all__
