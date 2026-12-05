"""The dashboard's colours as a plotly template, light and dark, and the footer every figure carries."""

import functools
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, Literal

import plotly.graph_objects as go
import plotly.io as pio

type Mode = Literal['light', 'dark']
"""Which of the two themes."""

TOKENS_CSS: Final[PurePosixPath] = PurePosixPath('crates/the-dash/assets/styles/tokens.css')
"""The dashboard's token file, relative to the workspace root."""

FONT: Final[str] = 'Poppins, system-ui, sans-serif'
"""The dashboard's font stack."""

# A copy of the dashboard's colour tokens (light, dark), used when the workspace's CSS file is not at hand (a bundle
# read on another machine). A test compares it with the CSS file, so the two cannot drift apart.
FALLBACK: Final[Mapping[str, tuple[str, str]]] = {
    'page': ('#F7F8FB', '#0F1218'),
    'surface': ('#FFFFFF', '#171B24'),
    'surface-sunk': ('#F0F2F7', '#131720'),
    'surface-raised': ('#FFFFFF', '#1D2230'),
    'rule': ('#E4E8F0', '#262C3A'),
    'rule-strong': ('#C9D0DD', '#3A4254'),
    'text': ('#161A26', '#E8ECF4'),
    'text-muted': ('#5A6478', '#9AA3B5'),
    'header': ('#1E2536', '#E8ECF4'),
    'surface-hover': ('#F3F5F9', '#20263A'),
    'accent': ('#0B7A70', '#2DD4A7'),
    'accent-hover': ('#09665E', '#5EE0BE'),
    'accent-ink': ('#FFFFFF', '#0F1218'),
    'danger': ('#BE3150', '#FB7185'),
    'danger-hover': ('#A12843', '#FD9AA9'),
    'danger-ink': ('#FFFFFF', '#0F1218'),
    'role-model': ('#0E9488', '#2DD4A7'),
    'role-held-out': ('#D9455F', '#FB7185'),
    'role-chance': ('#5D6871', '#667183'),
    'role-floor': ('#49505D', '#BAC4D6'),
    'role-caution': ('#BB8005', '#D99A2B'),
    'role-content': ('#5F51C7', '#A69AF5'),
    'role-evaluation': ('#3B7DD8', '#4486CE'),
    'series-1': ('#0B74B5', '#3286C8'),
    'series-2': ('#B94700', '#D55E00'),
    'series-3': ('#009369', '#009E73'),
    'series-4': ('#C3719F', '#DA86B5'),
    'series-5': ('#B57600', '#E69F00'),
    'series-6': ('#2994C7', '#56B4E9'),
    'series-7': ('#70478A', '#82589D'),
    'series-8': ('#B94D8D', '#CD60A0'),
    'ramp-1': ('#EAF5F3', '#132A28'),
    'ramp-2': ('#BFE3DD', '#17433D'),
    'ramp-3': ('#86CABF', '#1D6457'),
    'ramp-4': ('#3FA393', '#26957F'),
    'ramp-5': ('#127A70', '#2DD4A7'),
    'ramp-ink-1': ('#161A26', '#E8ECF4'),
    'ramp-ink-2': ('#161A26', '#E8ECF4'),
    'ramp-ink-3': ('#161A26', '#E8ECF4'),
    'ramp-ink-4': ('#161A26', '#0F1218'),
    'ramp-ink-5': ('#FFFFFF', '#0F1218'),
    'skeleton': ('#E9EDF4', '#1F2431'),
    'skeleton-sheen': ('#F6F8FB', '#2A3140'),
}

SYMBOLS: Final[tuple[str, ...]] = (
    'circle',
    'square',
    'diamond',
    'triangle-up',
    'x',
    'cross',
    'triangle-down',
    'star',
)
"""Marker per series, in series order: colour is never the only carrier."""

DASHES: Final[tuple[str, ...]] = ('solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot', 'solid', 'dash')
"""Line dash per series, in series order."""

TOKEN: Final[re.Pattern[str]] = re.compile(
    r'--([a-z0-9-]+):\s*light-dark\(\s*(#[0-9A-Fa-f]{6})\s*,\s*(#[0-9A-Fa-f]{6})\s*\)'
)
"""One `--name: light-dark(#light, #dark)` declaration."""


@dataclass(frozen=True, slots=True)
class Palette:
    """The colours of one theme, by role."""

    page: str
    surface: str
    rule: str
    rule_strong: str
    text: str
    muted: str
    model: str
    held_out: str
    chance: str
    floor: str
    caution: str
    content: str
    evaluation: str
    series: tuple[str, ...]
    ramp: tuple[str, ...]


def workspace() -> Path | None:
    """The workspace root: `THE_NB_ROOT`, else the folder above this file that holds the catalogue."""
    named = os.environ.get('THE_NB_ROOT', '')
    if named:
        return Path(named)

    for folder in Path(__file__).resolve().parents:
        if (folder / 'experiments' / 'catalog.toml').is_file():
            return folder

    return None


def parse(css: str) -> dict[str, tuple[str, str]]:
    """Every `light-dark` colour token of a CSS text: name -> (light, dark), hex in upper case."""
    return {match[1]: (match[2].upper(), match[3].upper()) for match in TOKEN.finditer(css)}


@functools.cache
def tokens(path: Path | None = None) -> Mapping[str, tuple[str, str]]:
    """The colour tokens from the dashboard's CSS file when it can be read, else the copy kept here."""
    if path is None:
        root = workspace()
        path = root / TOKENS_CSS if root is not None else None

    if path is not None and path.is_file():
        found = parse(path.read_text(encoding='utf-8'))
        if found:
            return found

    return FALLBACK


def palette(mode: Mode = 'light') -> Palette:
    """The colours of one theme."""
    side = 0 if mode == 'light' else 1
    values = tokens()

    def colour(name: str) -> str:
        return values.get(name, FALLBACK[name])[side]

    return Palette(
        page=colour('page'),
        surface=colour('surface'),
        rule=colour('rule'),
        rule_strong=colour('rule-strong'),
        text=colour('text'),
        muted=colour('text-muted'),
        model=colour('role-model'),
        held_out=colour('role-held-out'),
        chance=colour('role-chance'),
        floor=colour('role-floor'),
        caution=colour('role-caution'),
        content=colour('role-content'),
        evaluation=colour('role-evaluation'),
        series=tuple(colour(f'series-{index}') for index in range(1, 9)),
        ramp=tuple(colour(f'ramp-{index}') for index in range(1, 6)),
    )


def template(mode: Mode = 'light') -> go.layout.Template:
    """One plotly template from the dashboard's tokens: surfaces, rules, text, series order, ramp and font."""
    colours = palette(mode)
    steps = len(colours.ramp) - 1
    sequential = [[index / steps, colour] for index, colour in enumerate(colours.ramp)]
    diverging = [[0.0, colours.series[0]], [0.5, colours.surface], [1.0, colours.series[1]]]
    axis = {
        'gridcolor': colours.rule,
        'linecolor': colours.rule_strong,
        'zerolinecolor': colours.rule_strong,
        'tickcolor': colours.rule_strong,
        'title': {'font': {'color': colours.muted}},
        'automargin': True,
    }

    return go.layout.Template(
        layout={
            'font': {'family': FONT, 'color': colours.text, 'size': 13},
            'title': {'font': {'size': 16, 'color': colours.text}, 'x': 0.0, 'xanchor': 'left'},
            'paper_bgcolor': colours.surface,
            'plot_bgcolor': colours.surface,
            'colorway': list(colours.series),
            'colorscale': {'sequential': sequential, 'diverging': diverging},
            'xaxis': axis,
            'yaxis': axis,
            'legend': {'bgcolor': 'rgba(0,0,0,0)', 'font': {'color': colours.text}},
            'hoverlabel': {'font': {'family': FONT}},
            'margin': {'l': 64, 'r': 24, 't': 64, 'b': 120},
        }
    )


def apply(mode: Mode = 'light') -> str:
    """Registers `the-light` and `the-dark` with plotly and makes `mode`'s the default; returns its name."""
    for each in ('light', 'dark'):
        pio.templates[f'the-{each}'] = template(each)

    name = f'the-{mode}'
    pio.templates.default = name

    return name


def footer(  # noqa: PLR0913 - the options are keyword-only
    figure: go.Figure,
    *,
    dataset: str,
    gallery: str,
    basis: str,
    chance: str,
    n: str,
    status: object | None,
    mode: Mode = 'light',
) -> go.Figure:
    """Writes the dataset, gallery, basis, chance, n and the status strip under the figure, and returns it."""
    colours = palette(mode)
    strip = str(status) if status is not None else 'status: not supplied (pass the status strip)'
    line = f'dataset {dataset} | gallery {gallery} | basis {basis} | chance {chance} | n {n}'
    figure.add_annotation(
        name='footer',
        text=f'{line}<br>{strip}',
        xref='paper',
        yref='paper',
        x=0.0,
        y=-0.14,
        xanchor='left',
        yanchor='top',
        align='left',
        showarrow=False,
        font={'size': 10.5, 'color': colours.muted},
    )
    figure.update_layout(margin={'b': 130})

    return figure
