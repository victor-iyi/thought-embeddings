"""Setup code run where the user's Python cells run: making a generated workspace, reading the package's facts."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

from the_colab import workspace
from the_colab.session.steps import part


def in_child(code: str, local: bool) -> None:
    """Run setup code where the user's cells run: in the host when it has the package, else in the Python child."""
    if local:
        exec(compile(code, '<the_colab>', 'exec'), {})  # noqa: S102 - code written by this module, never user input
    else:
        part('bridge').run(code)


@dataclass(frozen=True, slots=True)
class Made:
    """A generated workspace as the child made it: its path, the store it was made with, its fixture mark."""

    path: pathlib.Path
    store: pathlib.Path | None
    fixture: bool


def ensure_workspace(place: workspace.Working, folder: pathlib.Path, local: bool) -> Made:
    """Have the child make (or find) a generated workspace and report where it is and which store it uses."""
    answer = folder / 'workspace.json'
    answer.unlink(missing_ok=True)
    code = (
        'def _the_colab_ensure():\n'
        '    import json, pathlib\n'
        '    from the_notebook import workspaces\n'
        f'    made = workspaces.ensure({place.spec!r})\n'
        '    store = workspaces.store_of(made)\n'
        "    facts = {'path': str(made), 'store': store and str(store), 'fixture': workspaces.is_fixture(made)}\n"
        f'    pathlib.Path({str(answer)!r}).write_text(json.dumps(facts), encoding="utf-8")\n'
        '_the_colab_ensure()\n'
        'del _the_colab_ensure\n'
    )
    in_child(code, local)
    facts = json.loads(answer.read_text(encoding='utf-8'))
    store = facts.get('store')

    return Made(pathlib.Path(facts['path']), pathlib.Path(store) if store else None, bool(facts.get('fixture')))


def facts(folder: pathlib.Path, local: bool) -> dict[str, object]:
    """The package's version and built backends as the child sees them."""
    answer = folder / 'package.json'
    code = (
        'def _the_colab_facts():\n'
        '    import json, pathlib\n'
        '    try:\n'
        '        import the\n'
        "        facts = {'version': the.__version__, 'built': list(the.compute.BUILT)}\n"
        '    except Exception as error:\n'
        "        facts = {'error': repr(error)}\n"
        f'    pathlib.Path({str(answer)!r}).write_text(json.dumps(facts), encoding="utf-8")\n'
        '_the_colab_facts()\n'
        'del _the_colab_facts\n'
    )
    try:
        in_child(code, local)
        found = json.loads(answer.read_text(encoding='utf-8'))
    except Exception as error:  # noqa: BLE001 - the card says what failed instead of stopping the notebook
        return {'error': repr(error)}

    return found if isinstance(found, dict) else {'error': 'unreadable'}
