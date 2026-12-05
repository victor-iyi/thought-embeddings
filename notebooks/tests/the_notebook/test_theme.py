"""The theme: the same colours as the dashboard's tokens, light and dark, and a footer under every figure."""

import pathlib

import plotly.graph_objects as go
import plotly.io as pio
from the_notebook import theme

TOKENS = pathlib.Path(__file__).resolve().parents[3] / 'crates' / 'the-dash' / 'assets' / 'styles' / 'tokens.css'
"""The dashboard's token file in this workspace."""


def test_the_fallback_table_equals_the_dashboards_token_file() -> None:
    parsed = theme.parse(TOKENS.read_text(encoding='utf-8'))

    assert parsed == dict(theme.FALLBACK)


def test_tokens_fall_back_to_the_copy_when_the_file_is_absent(tmp_path: pathlib.Path) -> None:
    found = theme.tokens(tmp_path / 'missing.css')

    assert found is theme.FALLBACK


def test_the_template_carries_the_series_order_surfaces_and_font() -> None:
    light = theme.template('light').to_plotly_json()['layout']
    colours = theme.palette('light')

    assert list(light['colorway']) == list(colours.series)
    assert light['paper_bgcolor'] == colours.surface == '#FFFFFF'
    assert light['font']['family'] == theme.FONT


def test_dark_and_light_differ_in_surface_and_text() -> None:
    light, dark = theme.palette('light'), theme.palette('dark')

    assert (light.surface, light.text) != (dark.surface, dark.text)
    assert dark.surface == '#171B24'


def test_apply_registers_both_templates_and_sets_the_default() -> None:
    name = theme.apply('dark')

    assert name == 'the-dark'
    assert pio.templates.default == 'the-dark'
    assert 'the-light' in pio.templates


def test_series_markers_and_dashes_cover_every_series_colour() -> None:
    count = len(theme.palette().series)

    assert len(theme.SYMBOLS) == count
    assert len(theme.DASHES) == count


def test_the_footer_names_dataset_gallery_basis_chance_n_and_status() -> None:
    figure = theme.footer(
        go.Figure(),
        dataset='zuco1',
        gallery='text_length_band:1',
        basis='positives one_text',
        chance='0.0225',
        n='16 scored queries',
        status='device: flex:0',
    )

    (note,) = [note for note in figure.to_plotly_json()['layout']['annotations'] if note.get('name') == 'footer']
    for part in ('zuco1', 'text_length_band:1', 'one_text', '0.0225', '16 scored queries', 'device: flex:0'):
        assert part in note['text']


def test_a_footer_without_a_status_strip_says_so() -> None:
    figure = theme.footer(go.Figure(), dataset='d', gallery='g', basis='b', chance='c', n='n', status=None)

    assert 'status: not supplied' in figure.to_plotly_json()['layout']['annotations'][0]['text']
