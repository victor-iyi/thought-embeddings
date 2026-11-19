"""`the.weights`: the same module as `thought_embeddings.weights` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.weights import *
from thought_embeddings.weights import __all__ as __all__
