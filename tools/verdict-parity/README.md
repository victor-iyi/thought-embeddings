# tools/verdict-parity

Writes the references the Rust `the-verdict` crate must reproduce. Every script runs inside the frozen Python `zte`
environment, so the instruments are the ones that produced the published numbers. Nothing here is imported by the
package or run by a required CI job, and nothing is downloaded.

| File           | What it does                                                                                                                                                            |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `generate.py`  | The command line: builds the synthetic cases, calls `zte` on them and writes `expected.json` and the `case-*.npz` files into `crates/the-verdict/tests/fixtures/parity` |
| `cases.py`     | The synthetic cases: the recipe (`Spec`), the readings and text tables, the planted ties, and the `.npz` layout                                                         |
| `oracle.py`    | The calls into `zte`: each result block records the function, its arguments and what `zte` returned                                                                     |
| `export.py`    | Embeds a real checkpoint's dataset and writes the archive `reference.py` scores                                                                                         |
| `reference.py` | Scores a real exported archive with the same `zte` instruments and writes its `expected.json` (`--dump-scores` also writes the similarities)                            |

## Run

```sh
cd ../zte && uv run python ../thought-embeddings/tools/verdict-parity/generate.py
```

The `zte` repository is found from `--zte-root`, else `$THE_ZTE_ROOT`, else a `zte` folder beside this repository.
Then check Rust against the fixtures with `cargo test -p the-verdict`.

For a real checkpoint, run `export.py` and then `reference.py`; each script's `--help` lists its options.
