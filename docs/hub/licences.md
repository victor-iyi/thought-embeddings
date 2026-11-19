# Licences

Every registry entry carries a licence, and an entry without one is refused when the registry is read. A model that
would pass its licence on to your work should say so before it is used.

The code is `crates/the-hub/src/licence.rs`.

## Classes

An SPDX identifier is sorted into one of four [licence classes](../glossary.md#licence-class) by `classify`:

| Class | Which identifiers | What it means |
| --- | --- | --- |
| `permissive` | a list: `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `cc0-1.0`, `cc-by-4.0`, `cc-by-3.0`, `zlib`, `bsl-1.0` | use and redistribution with at most an attribution |
| `share_alike` | any with `-sa` or `gpl`, and `mpl-2.0`, `eupl-1.2` | derived work must carry the same licence |
| `non_commercial` | any with `-nc`, `non-commercial` or `noncommercial` | commercial use is excluded |
| `unknown` | anything else | not known, which is treated as the strictest case |

The comparison ignores case and leading or trailing spaces. The classes are ordered by strictness, so the strictest
of several is their maximum (`strictest`). A result that rests on several models takes the strictest class among
them; none at all is `permissive`.

The registry stores the class beside the identifier (`license_class`). When `the models pin` finds that the Hub states
another licence than the registry does, it prints a note, works the class out again and writes the Hub's licence
([The model hub](README.md)).

## The gate

`check(entry, accepted)` decides whether a model may be used, given the names of the models whose licence the owner
accepted:

| Class | Answer |
| --- | --- |
| `permissive` | `Open`: used freely |
| `share_alike` | `Flagged`: allowed, and every card that lists the model says so |
| `non_commercial`, `unknown` | `Accepted` only if the model's name is in `accepted`; otherwise `LicenceNotAccepted` |

The error names the model, its licence and its class.

## What is wired today

The gate and the classes are library code with tests (`crates/the-hub/tests/registry.rs`). No host passes an accepted
list yet: the command line has no flag for it, though the error's text suggests one, and the Python package has none
either. The registry as it stands holds `mit` and `apache-2.0` entries only, so nothing meets the gate. The gate is the
place a non-permissive entry would be stopped, and wiring a list to it is the next step before one is added.

Meanwhile the licence is never hidden:

- `the models ls` prints each entry's licence, and `the models show` its class.
- A text-targets artifact's card records the model's name, commit, licence and class (`license`, `license_class`),
  so a number built on a model always travels with the licence it came under ([Text targets](../models/text.md)).
- A run's card keeps that card under `text`.

## A weights file you write

A file written by `the weights export` carries the run's key and the weights digest in its metadata (`the.run` and
`the.weights`, `crates/the-train/src/export.rs`). The run's card holds the card of the text model it was trained
towards, with that model's licence and class. An exported file grants no licence by itself: read the card of the run it
came from before it is shared.
