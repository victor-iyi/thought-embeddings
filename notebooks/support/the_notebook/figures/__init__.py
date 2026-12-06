"""The standard figures, from frames to plotly figures: chance and floors drawn, scratch and fixtures marked.

They are aggregate figures over score rows, never a single card's score bar: `frames.card` shows that card as the
system rendered it at export, with its basis.
"""

from ._common import FigureError
from .dynamics import POINTS, resources, throughput, training
from .floors import ladder
from .geometry import embedding_map, heatmap
from .scores import arms, forest, rank_percentiles

__all__ = [
    'POINTS',
    'FigureError',
    'arms',
    'embedding_map',
    'forest',
    'heatmap',
    'ladder',
    'rank_percentiles',
    'resources',
    'throughput',
    'training',
]
