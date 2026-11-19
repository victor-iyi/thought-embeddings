# Testing the dashboard: reference pages and the snapshot

The checklist for the pages that read reference data, and for the snapshot. The set-up, the four views and the
states of the synthetic store are in [Testing the dashboard](testing.md#set-up-for-the-checklist).

The synthetic store also holds, for these pages:

| What                                                                 | Where           |
| -------------------------------------------------------------------- | --------------- |
| a device `synthetic:0` held by a running and a paused run, with a tuning state | Devices |
| this machine's own devices (`metal:0` on Apple silicon), idle        | Devices         |
| two registry entries: a pinned one with four files not fetched, a candidate with none | Models |
| two parts slots, two datasets (one not built), two catalogue experiments | Library     |
| the plans `berger` and `demo`, each with its Matrix link             | Library         |
| the plan artifact `9b232ebd` for `berger` (its prefix opens it)      | Store           |

On this page:

- [Devices](#devices)
- [Models](#models)
- [Library](#library)
- [Store](#store)
- [The snapshot](#the-snapshot)

## Devices

- [ ] One card for each device, with its reading now (use, memory, power, temperature) or "no reading for it".
- [ ] `synthetic:0` lists the paused and the running run that hold it (glyph, link, provenance chip), its tuning state as
      size, time written and a digest chip, and says the holding run recorded no samples.
- [ ] A device nothing runs on says why it is idle: "idle: 1 pending run has not started", "idle: no pending runs" or
      "idle: its run is paused".
- [ ] "Backends built in" lists `synthetic`. "This machine" shows processor use, memory and pressure with units and a
      "read <time>" chip. A reading sent without a source shows the "no source" chip and no numbers.
- [ ] A holder that is a scratch run carries the scratch badge. "Workers and claims" says the tier has not been listed
      (no tier here). No precision check is shown anywhere.

## Models

- [ ] A table of the registry: name, role, commit (the repository at the first eight digits), licence with its class
      and a badge for each flag (gated, non-commercial, unknown), whether it is fetched ("0 of 4 files, 194 B to fetch"
      with `the models fetch NAME` and Copy), size and parity.
- [ ] Both entries say "parity not verified". At phone width the table scrolls inside its box.

## Library

- [ ] One panel for each slot: part, version, each field with its default (`width = required` for a field with none),
      and the capabilities it needs as chips.
- [ ] Datasets: `demo` built, `planned` marked "not built". Experiments: `berger` 2 arms x 3 folds x 2 seeds = 12 runs,
      with a Matrix link; the other with "none pinned". Plans in this store, each with a Matrix link and a provenance chip.
- [ ] A host that lists no parts shows "The host listed no parts."

## Store

- [ ] `#/store` alone shows the finder and "Sizes and collection": totals with a live source chip, a bar for each kind and
      each local area with a Table button, what a collection would free, and the commands that print the same. None is
      run by the page.
- [ ] `#/store/9b232ebd` shows the artifact: its kind `train.plan`, the full key with Copy, size, time written,
      determinism, the recipe with one chip for each input, the files with their BLAKE3, and the pins that reach it.
- [ ] A provenance chip anywhere opens this page on its key. A key nothing matches says "No such artifact" and the page
      stays usable. At phone width long digests wrap.

## The snapshot

Make one, then open the file straight from disk: no server, no network.

```sh
cargo run -p the-dash --example serve_synthetic -- --snapshot FILE.html
```

- [ ] A banner says it is a snapshot of 12 runs, when it was taken, and that it is read-only. The top bar says "control
      off", and no run has a Pause, Resume, Stop or Seal button. Nothing changes with the network off.
- [ ] Matrix shows `berger` with both arms, three folds and two seeds. Runs lists the twelve runs and no other.
- [ ] A run opens on every tab; the curves draw, the Table buttons work, the x axis switches.
- [ ] Every provenance chip shows its eight digits and opens Store; keys the snapshot holds open, others say "No such
      artifact". Compare opens on a pair of the first six and on the first eight together; another choice says "This
      snapshot does not hold that answer".
- [ ] Devices says "No devices here". The export link of a run's records and the "Component kit" link are plain text.
- [ ] The file holds no address: search it in a text editor for `://`, `<link` and ` src=`. There must be none.
- [ ] The live pill reads "silent" or "quiet" and keeps growing: the heartbeat of a snapshot is the one it was taken with.
