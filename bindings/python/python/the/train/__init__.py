"""`the.train`: the same module as `thought_embeddings.train` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.train import *
from thought_embeddings.train import __all__ as __all__
