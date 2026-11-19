# Local areas

A store holds artifacts. It also keeps a little state that belongs beside it on one machine and is not an artifact: a
tuning cache, a partial download, a run's live journal. This state lives in [local areas](../glossary.md#local-area). This page also covers
**claims**, the other thing a store's tier keeps for more than one machine.

## The areas

An area is a folder, `<store root>/local/<area>/`, made the first time it is asked for. `Store::local(area)`
(`crates/the-store/src/store/local.rs`) returns it.

| Area | Name in code | Holds | Kept by |
| --- | --- | --- | --- |
| `downloads` | `areas::DOWNLOADS` | partial downloads, and scratch folders a model pin reads in; old ones are pruned | `the-hub`, `the-ingest` |
| `compute` | `areas::COMPUTE` | the compute runtime's tuning folders, one per build; old ones are pruned | `the-compute` ([Devices](../compute/devices.md)) |
| `live` | `areas::LIVE` | the live folders of runs in progress: a run's lock, status and unsealed journal | `the-runs` ([Runs](../runs/README.md)) |

The names are written once, in `crates/the-store/src/areas.rs`, so every crate that reads or prunes an area names the
same folder.

An area name is one lowercase word (`a` to `z`). Anything else, such as `../escape`, is refused with `InvalidPath`.

## What an area is not

An area sits beside `objects/`, never inside it. So:

| Operation | Looks in an area? |
| --- | --- |
| `Store::keys`, `Store::scan` | no |
| `the store ls` | no |
| `the store push` (to a remote tier) | no: an area is never pushed; each local copy is verified first, and a corrupt one is quarantined, never uploaded |
| `the store gc` | no: it sweeps `objects/`, `tmp/`, `quarantine/` and `sources/` |
| `the store verify` | no: there is no manifest to check |
| `the store status` | yes: it reports the bytes of each |

What an area keeps, and for how long, is its owner's to decide. The store only gives it a place.

```sh
the store status --json
```

```text
{
  "root": "...",
  "artifacts": 0,
  ...
  "quarantined": 0,
  "set_aside": 0,
  "local": {
    "compute": 0
  },
  "remote": null
}
```

`local` is bytes per area (`Store::local_sizes`), counted from regular files only, at any depth, without following
links. The plain-text `the store status` does not print `set_aside` or `local` yet; the JSON form has both.

## Set aside, and quarantine

A copy that is [set aside](../glossary.md#set-aside) goes to the same folder as a corrupt one.

`quarantine/` holds two kinds of entry. One is an artifact that failed its check, kept so you can look at it. The other is
a local copy that lost to the tier's: a key published with `Determinism::Recipe` whose tier copy holds another output
(the first published copy wins). `Store::set_aside(key, output)` moves that copy to `quarantine/` as
`<key>-aside-<suffix>`, only when its manifest's output hash is the one the caller read. The key then reads as absent
locally, so the next `get` fetches the tier's copy. The tier is never touched and nothing is deleted. `the store
status` counts the first kind as `quarantined` and the second as `set_aside`. Garbage collection sweeps both by age.

## Replacing a small file

`the_store::write_replacing(path, bytes, sync)` (`crates/the-store/src/store/staging.rs`) replaces a small file whole.
It writes a uniquely named hidden file beside the target and renames it over it, and removes the hidden file if a step
fails. A reader sees the old file or the new one, never half of either.

The clock every crate reads is `the_store::now_unix_ms` and `now_unix_s` (`crates/the-store/src/clock.rs`): one place,
so a lifetime in a claim and a timestamp in a journal agree.

## Claims

A **[claim](../glossary.md#claim)** is a note on a remote tier that says "I am working on this name." It is advice, never a lock. A run's claim
is named by its key's hex, and a worker that holds it is the one that should continue the run.

A claim is a file in the tier's `claims/` folder:

| File | Holds |
| --- | --- |
| `claims/<name>.json` | the claim: owner, host, process id, when it lapses, and a small note for people and pages |
| `claims/<name>.request` | a request someone left for the holder, such as a stop; handed to the holder at its next renewal |

The calls are `Tier::claim`, `renew`, `release`, `claims` and `request` (`crates/the-store/src/tier.rs`).

```mermaid
flowchart TD
  c["claim(name, owner)"] --> f{"claims/name.json?"}
  f -->|"none"| mine["created exclusively: Mine"]
  f -->|"live, same owner"| mine
  f -->|"live, another owner"| theirs["Theirs(claim)"]
  f -->|"expired"| take["moved aside, then created:<br/>TakenOver { from }"]
```

- **Created by exclusive create.** Two claimers on one name cannot both win. A takeover moves the stale claim aside by
  rename first.
- **Every tier opens by testing it.** `DirTier::open` makes `claims/` if missing, creates an empty
  `claims/.probe-<suffix>`, tries to create it again and removes it. Where the second create does not fail, exclusive
  create does not work on that mount: the tier keeps no claims and still works for artifacts, and `claim` answers
  `Unsupported`.
- **A claim lapses.** A run's claim lives 120 seconds unless renewed, and its holder renews every 30
  (`LIFETIME`, `RENEW_EVERY` in `crates/the-runs/src/claims.rs`). So four renewals fit in one lifetime. Expiry
  compares wall clocks across machines, which is why the lifetime is long against their drift.
- **A name is a pin name** that does not start with a dot. A dot file in a mounted folder is a file browser's or the
  tier's own probe, never a claim.
- **An owner is never empty.** `claim`, `renew` and `release` refuse an empty owner with `EmptyClaimOwner` before they
  touch a file. The empty owner is how the tier reads a claim file that another claimer has created and not written yet.

### A claim another claimer has not finished writing

A mounted folder can show a new file's name before its content. So a file that does not parse is first of all a claim
being made: `claim` answers `Theirs` with an empty owner, and a page should print "not written yet". It still counts as
live for two minutes after its last write (`UNWRITTEN_LIFETIME`). Past that, it is what a claimer that died between
creating and writing left, and it is taken over like any expired claim.

### What a caller must tell apart

| Call | Answer | Means | The caller |
| --- | --- | --- | --- |
| `renew` | `Err(ClaimLost { holder })` | the tier answered, and the owner no longer holds the name: it lapsed and `holder` took it over, or it was released | stops what the claim covered (a run stops as superseded) |
| `renew` | any other error | the tier could not be read or written; nothing is known about who holds the name | never fails a run; tries again at the next renewal |
| `request` | `Ok(false)` | no one holds the name, or the tier keeps no claims | nothing was left |

A tier whose `claims/` folder is gone, such as a drive that dropped away under a running worker, is an I/O error on
every claim call. It is never "no one holds it". A missing claim file counts as released only while the folder that
would hold it is there. So a release at shutdown can fail with `Io` when the drive is gone: log it and go on, because
the claim lapses by itself.

## Errors the store reports

Beside the older ones in [Internals](internals.md), claims add these variants of `StoreError`
(`crates/the-store/src/error/mod.rs`):

| Variant | When |
| --- | --- |
| `ClaimLost` | a renewal finds the owner no longer holds the name, or a claimer took it over during the renewal |
| `EmptyClaimOwner` | a claim, renewal or release names an empty owner |
| `InvalidPinName` | a claim name that is not a pin name, or starts with a dot |
| `NothingToPush` | `Store::push_one` finds no verified local copy of the key |

A dropped tier is `Io`, as above.
