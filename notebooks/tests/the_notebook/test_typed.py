"""Checked reads of loose values: a form's choice among a literal's values and a recipe's field by path."""

import pathlib

import pytest

pytestmark = pytest.mark.needs_the

the = pytest.importorskip('the')

from the_notebook import session, typed  # noqa: E402


def test_the_choices_are_the_values_of_the_packages_literal_types() -> None:
    assert typed.TEXT_LEVELS == ('sentence', 'label', 'word')
    assert 'cross-reader' in typed.GALLERIES
    assert 'fixation' in typed.EVENT_KINDS


def test_a_value_among_the_choices_comes_back_and_any_other_stops_naming_the_field() -> None:
    assert typed.one_of('word', typed.TEXT_LEVELS, 'level') == 'word'

    with pytest.raises(session.Stop, match="level is 'page': choose one of sentence, label, word"):
        typed.one_of('page', typed.TEXT_LEVELS, 'level')


def test_a_recipe_field_is_read_by_its_dotted_path_and_checked_for_its_type(tmp_path: pathlib.Path) -> None:
    made = the.demo_workspace(tmp_path)
    demo = the.train.Recipe.load(tmp_path / 'experiments' / 'recipes' / f'{made.experiment}.toml')
    recipe = demo.replace({'eval.resamples': 7, 'text.level': 'sentence'})

    assert typed.recipe_field(recipe, 'eval.resamples', int) == 7
    assert typed.recipe_field(recipe, 'text.level', str) == 'sentence'
    with pytest.raises(session.Stop, match='no field'):
        typed.recipe_field(recipe, 'eval.missing', int)
    with pytest.raises(session.Stop, match='not of type int'):
        typed.recipe_field(recipe, 'text.level', int)
