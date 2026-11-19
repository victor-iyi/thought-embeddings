"""`the.nn`: the same module as `thought_embeddings.nn` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.nn import *
from thought_embeddings.nn import __all__ as __all__
