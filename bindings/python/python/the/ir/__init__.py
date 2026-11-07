"""`the.ir`: the same module as `thought_embeddings.ir` (a typing shell).

At run time `import the` aliases this name to the real module, so this file never executes.
"""

from thought_embeddings.ir import *
from thought_embeddings.ir import __all__ as __all__
