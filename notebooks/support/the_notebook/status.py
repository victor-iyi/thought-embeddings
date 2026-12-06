"""The status strip every result table and figure carries: what has not been checked or measured yet."""

import html
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from . import session

if TYPE_CHECKING:
    import the

type Parity = Literal['passed', 'failed', 'none', 'not looked up']
"""An encoder's parity as the system recorded it: no `text.parity` record is `none`; no store to look in is the last."""

PARITIES: Final[frozenset[str]] = frozenset({'passed', 'failed', 'none', 'not looked up'})
"""Every parity word."""

# The backends the reference tests have run on; any other device's first result is its first run anywhere.
CHECKED_BACKENDS: Final[frozenset[str]] = frozenset({'flex', 'metal'})
"""Backends whose numbers the system's tests have checked."""

PARITY_KIND: Final[str] = 'text.parity'
"""The artifact kind of a text encoder's parity record."""

PARITY_FILE: Final[str] = 'parity.json'
"""The record's file."""


class StatusError(ValueError):
    """A recorded status strip lacks a field or holds a value of another shape."""


@dataclass(frozen=True, slots=True)
class Encoder:
    """A text encoder a result rests on, and its parity record.

    Attributes:
        name: The registry entry.
        revision: The commit its files are, when known.
        parity: What the system's parity records say of that name and revision.
    """

    name: str
    revision: str | None
    parity: Parity


@dataclass(frozen=True, slots=True)
class Status:
    """What a result rests on that is not yet checked, read from the system's own records.

    Attributes:
        devices: The devices the results came from, distinct; empty when not known.
        devices_checked: Whether every one of those devices' backends has run the reference tests; None when unknown.
        encoders: The text encoders, distinct, each with its parity.
        scratch: Whether any result comes from a recipe outside the catalogue.
        fixture: Whether the data is synthetic.
        device_used: Whether anything shown used a device; False says `none used` rather than `unknown`.
    """

    devices: tuple[str, ...]
    devices_checked: bool | None
    encoders: tuple[Encoder, ...]
    scratch: bool
    fixture: bool
    device_used: bool = True

    def marks(self) -> tuple[str, ...]:
        """The strip's marks, one short phrase each, in a fixed order."""
        named = [
            device
            if _backend(device) in CHECKED_BACKENDS
            else f'{device}, first run (never checked by the reference tests)'
            for device in self.devices
        ]
        marks = [
            f'device: {"; ".join(named)}' if named else 'device: unknown' if self.device_used else 'device: none used',
        ]
        marks += [f'encoder parity: {encoder.parity} ({encoder.name})' for encoder in self.encoders] or [
            'encoder parity: none'
        ]

        if self.scratch:
            marks.append('scratch: a recipe outside the catalogue')

        if self.fixture:
            marks.append('fixture: synthetic data')

        return tuple(marks)

    def to_dict(self) -> dict[str, object]:
        """The strip as plain values, as a bundle's manifest records it."""
        return {
            'devices': list(self.devices),
            'devices_checked': self.devices_checked,
            'encoders': [
                {'name': encoder.name, 'revision': encoder.revision, 'parity': encoder.parity}
                for encoder in self.encoders
            ],
            'scratch': self.scratch,
            'fixture': self.fixture,
            'device_used': self.device_used,
            'marks': list(self.marks()),
        }

    @staticmethod
    def from_dict(record: Mapping[str, object]) -> Status:
        """The strip a manifest recorded, read back exactly; only `device_used`, which older strips lack, is defaulted.

        Raises:
            StatusError: A field is missing or of another shape.
        """
        devices, encoders = _strings(record, 'devices'), record.get('encoders')
        if not isinstance(encoders, list):
            raise StatusError('the status strip has no `encoders` list')

        checked = record.get('devices_checked')
        if checked is not None and not isinstance(checked, bool):
            raise StatusError('`devices_checked` is not a boolean or null')

        # A strip recorded before the field existed came from a bundle's run cards, so a device was used.
        used = record.get('device_used', True)
        if not isinstance(used, bool):
            raise StatusError('`device_used` is not a boolean')

        return Status(
            devices=devices,
            devices_checked=checked,
            encoders=tuple(_encoder(item) for item in encoders),
            scratch=_flag(record, 'scratch'),
            fixture=_flag(record, 'fixture'),
            device_used=used,
        )

    def __str__(self) -> str:
        """The strip as one line."""
        return 'status | ' + ' | '.join(self.marks())

    def _repr_html_(self) -> str:
        """The strip as one line of HTML."""
        items = ''.join(
            f'<span style="margin-right:1em;white-space:nowrap">{html.escape(mark)}</span>' for mark in self.marks()
        )

        return (
            '<div class="the-notebook-status" style="font:12px monospace;padding:2px 6px;'
            f'border-left:3px solid currentColor;opacity:.85">status {items}</div>'
        )


def _flag(record: Mapping[str, object], name: str) -> bool:
    """A boolean field that must be present."""
    value = record.get(name)
    if not isinstance(value, bool):
        raise StatusError(f'the status strip has no boolean `{name}`')

    return value


def _strings(record: Mapping[str, object], name: str) -> tuple[str, ...]:
    """A list-of-strings field that must be present."""
    value = record.get(name)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise StatusError(f'the status strip has no list of strings `{name}`')

    return tuple(str(item) for item in value)


def _encoder(item: object) -> Encoder:
    """One recorded encoder."""
    if not isinstance(item, Mapping):
        raise StatusError('an encoder of the status strip is not an object')

    name, revision, parity = item.get('name'), item.get('revision'), item.get('parity')
    if not isinstance(name, str) or not (revision is None or isinstance(revision, str)) or parity not in PARITIES:
        raise StatusError(f'the encoder {item!r} of the status strip does not read')

    return Encoder(name=name, revision=revision, parity=parity)


def _backend(device: str) -> str:
    """The backend part of a device name (`cuda:0` -> `cuda`)."""
    return device.split(':', 1)[0]


def parities(store: the.Store, models: Iterable[tuple[str, str | None]]) -> dict[tuple[str, str | None], Parity]:
    """What the store's `text.parity` records say of each (name, revision); found, never computed.

    Note:
        Every record of a name and revision counts, one per reference file: one failed record reads `failed`. A
        revision of None matches a record of any revision.
    """
    wanted = set(models)
    found: dict[tuple[str, str | None], list[bool]] = {model: [] for model in wanted}
    if not wanted:
        return {}

    for key in store.keys():
        artifact = store.artifact(key)
        if artifact is None or artifact.kind != PARITY_KIND:
            continue

        report = json.loads(artifact.path(PARITY_FILE).read_text(encoding='utf-8'))
        failures = report.get('failures')
        for name, revision in wanted:
            if report.get('model') == name and revision in (None, report.get('revision')):
                found[name, revision].append(isinstance(failures, list) and not failures)

    return {model: 'none' if not passed else 'passed' if all(passed) else 'failed' for model, passed in found.items()}


def _text(card: Mapping[str, object]) -> tuple[str, str | None] | None:
    """The (name, revision) of a run card's or a targets card's text encoder."""
    text = card.get('text', card)
    if not isinstance(text, Mapping) or not isinstance(name := text.get('name'), str):
        return None

    revision = text.get('revision')

    return name, revision if isinstance(revision, str) else None


def _device(card: Mapping[str, object]) -> str | None:
    """The device id a run card names."""
    device = card.get('device')
    found = device.get('id') if isinstance(device, Mapping) else None

    return found if isinstance(found, str) and found else None


def strip(  # noqa: PLR0913 - the strip's sources, all keyword-only
    *,
    cards: Sequence[Mapping[str, object]] = (),
    store: the.Store | None = None,
    targets: Mapping[str, object] | None = None,
    device: str | None = None,
    scratch: bool | None = None,
    fixture: bool | None = None,
) -> Status:
    """The status strip from run cards (or a text-targets card) and the store's parity records.

    Note:
        Use it where results are made; a bundle's own strip is `bundle.load(path).status()`. Without a store the
        parity reads `not looked up`, never `none`. With no card, no targets card and no device, nothing shown used a
        device, and the strip says `device: none used`; `auto` or a card without a device id stays `unknown`.

    Args:
        cards: The run cards (each JSON export's `card`); every device, encoder and scratch mark among them counts.
        store: Where the encoders' parity records are looked up.
        targets: A text-targets card (`the.text.targets(...).card`), when no run card is at hand.
        device: The device, when no card names one.
        scratch: Overrides the cards' scratch marks.
        fixture: Overrides the session's fixture mark.
    """
    texts = [found for card in (*cards, *([targets] if targets else [])) if (found := _text(card)) is not None]
    texts = list(dict.fromkeys(texts))
    devices = [found for card in cards if (found := _device(card)) is not None]
    if not devices and device not in (None, '', 'auto'):
        devices = [str(device)]

    devices = list(dict.fromkeys(devices))
    looked = parities(store, texts) if store is not None else {}

    return Status(
        devices=tuple(devices),
        devices_checked=all(_backend(found) in CHECKED_BACKENDS for found in devices) if devices else None,
        encoders=tuple(
            Encoder(name, revision, looked.get((name, revision), 'not looked up')) for name, revision in texts
        ),
        scratch=scratch if scratch is not None else any(card.get('scratch') is True for card in cards),
        fixture=fixture if fixture is not None else session.current().fixture,
        device_used=bool(cards) or targets is not None or device not in (None, ''),
    )
