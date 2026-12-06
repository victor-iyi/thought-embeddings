"""The tier budget: what the rest of a plan will put on the tier, from what its first finished run left there."""

import contextlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import the

from .. import session
from ..session import size, stop


@dataclass(frozen=True, slots=True)
class TierProjection:
    """What the rest of a plan will put on the tier, projected from the first run that finished there.

    Attributes:
        run: The observed run's key, or None when no run has finished.
        states: Bytes of its states found on the tier.
        segments: Bytes of its segments found on the tier.
        pending: Runs of the plan not finished yet.
        projected: `(states + segments) x pending`.
        free: Free bytes of the tier's file system.
        budget: The byte budget stated for the tier, if any.
        reason: The projection in one line, with what it assumes.
    """

    run: str | None
    states: int
    segments: int
    pending: int
    projected: int
    free: int
    budget: int | None
    reason: str

    @property
    def fits(self) -> bool:
        """Whether the projected bytes fit the free space and the budget."""
        return self.projected <= self.free and (self.budget is None or self.projected <= self.budget)

    def require(self) -> None:
        """Stops when the projection does not fit.

        Raises:
            Stop: The projected bytes exceed the free space or the budget.
        """
        if not self.fits:
            stop(f'The tier would not hold the plan: {self.reason}. Lower exec.tier_every or free space.')

    def __str__(self) -> str:
        """The projection in one line."""
        return self.reason


def tier_bytes(tier: Path, key: str) -> int | None:
    """Bytes of one artifact in the tier folder; None when the tier does not hold it."""
    folder = tier / 'objects' / key[:2] / key
    if not folder.is_dir():
        return None

    return sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())


def _run_keys(run: the.runs.Run, scratch: Path) -> tuple[list[str], list[str]]:
    """A run's state keys (from its `state` events) and segment keys (from its exported chain)."""
    states = [str(event.data['state']) for event in run.events(kinds=['state']) if 'state' in event.data]
    exported = run.export(scratch / f'{run.key[:16]}.json', format='json')
    chain = json.loads(exported.read_text(encoding='utf-8')).get('chain') or []
    exported.unlink(missing_ok=True)

    return states, [str(link['key']) for link in chain if isinstance(link, dict) and 'key' in link]


def tier_projection(
    store: the.Store,
    plan: the.train.Plan,
    tier: Path,
    *,
    budget: int | None = None,
) -> TierProjection:
    """Projects the tier bytes of a plan's pending runs from the states and segments its first finished run left there.

    Note:
        The projection holds for the cadence that run used (`exec.tier_every`, `exec.checkpoint.secs`); the system
        prints a local disk bound only and never removes artifacts from a tier.
    """
    listed = the.runs.ls(store, plan=plan.key)
    pending = sum(summary.state != 'finished' for summary in listed)
    free = shutil.disk_usage(tier).free
    finished = [summary for summary in listed if summary.state == 'finished']
    states = segments = 0
    observed: str | None = None

    # Never beside the tier: outside a session the run exports go to a temporary folder, removed afterwards.
    folder = session.current().folder
    with contextlib.ExitStack() as stack:
        base = folder if folder is not None else Path(stack.enter_context(tempfile.TemporaryDirectory()))
        scratch = base / 'tier-projection'
        scratch.mkdir(parents=True, exist_ok=True)

        for summary in finished:
            state_keys, segment_keys = _run_keys(the.runs.open(store, summary.key), scratch)
            state_bytes = [found for key in state_keys if (found := tier_bytes(tier, key)) is not None]
            segment_bytes = [found for key in segment_keys if (found := tier_bytes(tier, key)) is not None]
            if state_bytes or segment_bytes:
                observed, states, segments = summary.key, sum(state_bytes), sum(segment_bytes)
                break

    per_run = states + segments
    projected = per_run * pending
    limit = f', budget {size(budget)}' if budget is not None else ''
    reason = (
        f'run {observed[:12]} left {size(states)} of states and {size(segments)} of segments on the tier; '
        f'{pending} pending run(s) x {size(per_run)} = {size(projected)} against {size(free)} free{limit} '
        '(at the cadence that run used)'
        if observed is not None
        else f'no run of plan {plan.key[:12]} has finished on the tier yet: nothing to project from'
    )

    return TierProjection(
        run=observed,
        states=states,
        segments=segments,
        pending=pending,
        projected=projected,
        free=free,
        budget=budget,
        reason=reason,
    )
