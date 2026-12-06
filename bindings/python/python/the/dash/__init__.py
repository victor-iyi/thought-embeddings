"""`the.dash`: the same module as `thought_embeddings.dash` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.dash import *
from thought_embeddings.dash import __all__ as __all__
