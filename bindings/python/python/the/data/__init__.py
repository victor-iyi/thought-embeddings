"""`the.data`: the same module as `thought_embeddings.data` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.data import *
from thought_embeddings.data import __all__ as __all__
