#!/usr/bin/env bash
# Runs every check, in order; CI runs this same script. Usage: scripts/check.sh [--rust-only]
set -euo pipefail
cd "$(dirname "$0")/.."

echo '==> portability'
# The repository must work from any folder on any machine, so no file it holds may name one user's home directory.
# Covers macOS, Linux, root and Windows homes, and `~/` (one user's layout, even when relative to their home).
home_paths='((/Users|/home)/[A-Za-z0-9._-]+/|/root/|[A-Za-z]:\\Users\\|~/)'
if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  echo 'skipped: not a git checkout'
# `--no-pager`: in a terminal git would page the (usually empty) result and wait for a key.
elif git --no-pager grep --untracked -nIE "$home_paths" -- ':!*.lock' ':!scripts/check.sh'; then
  echo 'home paths above: derive them (the workspace root, $HOME, an environment variable) instead' >&2
  exit 1
fi

# A venv is not relocatable: its console scripts and activate scripts keep the folder it was built in, so after the
# repository moves the scripts fail to spawn and activating sets a stale `VIRTUAL_ENV`. Sync the venv in the current
# folder, recreating it (`--reinstall` alone leaves the activate scripts behind) when it names another one.
sync_venv() {
  if [[ -f .venv/bin/activate ]] && ! grep -qF "VIRTUAL_ENV='$PWD/.venv'" .venv/bin/activate; then
    echo "$PWD/.venv was built in another folder; recreating it"
    uv venv --quiet --clear
    uv sync --quiet --locked
  else
    uv sync --quiet --locked
  fi
}

echo '==> rustfmt'
cargo fmt --all -- --check
echo '==> clippy'
cargo clippy --workspace --all-targets -- -D warnings

echo '==> private docs (every item, public or private, carries a doc comment)'
# Its own target dir: the lint and feature set differ from the pass above, and sharing one would make each pass
# invalidate the other's cache on every run.
CARGO_TARGET_DIR=target/clippy-docs cargo clippy --workspace --lib --bins --examples --all-features -- -D warnings \
  -W clippy::missing_docs_in_private_items
echo '==> tests'
# the-py is an extension module: its tests run under pytest below, against the maturin build. It holds no Rust unit
# tests (its pure logic lives in the library crates), so the workspace builds once, under one feature set.
cargo test --workspace --exclude the-py

echo '==> examples (the self-contained ones: synthetic or committed inputs, no res/data)'
# `cargo test` above built every example in the dev profile, so these only run. Several assert what they print and
# zuco_parity exits non-zero when parity fails, so each one is a checked contract; a failure prints its output. The
# examples that need real data (ir_matches_l2, sentence_eeg, `--file` and `--pinned` modes) and the benchmarks that
# take a scratch folder (fingerprint, npy_throughput, publish_latency) are not run here, nor `progress`, which only
# sleeps to show a bar (telemetry has its own tests).
run_example() {
  local package="$1" example="$2" log
  shift 2
  if ! log="$(cargo run --quiet --package "$package" --example "$example" -- "$@" 2>&1)"; then
    echo "$log"
    echo "example $example of $package failed: cargo run -p $package --example $example -- $*" >&2
    exit 1
  fi
  echo "ok: $package $example${*:+ $*}"
}
run_example the-store walkthrough
run_example the-ir lower_and_read
run_example the-adapter mat_tree
run_example the-adapter mat_stream --synthetic 2
run_example the-adapter mat73_read
run_example the-adapter hdf5_walk
run_example the-ingest csv_dataset
run_example the-data zuco_walkthrough --dataset zuco1
run_example the-data zuco_walkthrough --dataset zuco2
run_example the-data zuco1_l2
run_example the-data zuco_parity
run_example the pipeline
# zuco_fixture regenerates the Python tests' committed fixture, which must come out byte for byte.
# Scratch stays under res/ (git-ignored), as everything thought-embeddings makes does.
mkdir -p res/tmp
fixture_out="$(mktemp -d res/tmp/fixture.XXXXXX)"
trap 'rm -rf "$fixture_out"' EXIT
run_example the-data zuco_fixture "$fixture_out"
for committed in bindings/python/tests/fixtures/zuco/*.mat; do
  cmp "$committed" "$fixture_out/$(basename "$committed")"
done
echo 'ok: zuco_fixture output equals bindings/python/tests/fixtures/zuco'

echo '==> docs'
# `-D warnings` covers rustdoc's lints; cargo's own warnings (two targets documenting to one path) are caught here.
doc_log="$(RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --quiet 2>&1)" || { echo "$doc_log"; exit 1; }
if [[ -n "$doc_log" ]]; then
  echo "$doc_log"
  echo 'cargo doc printed warnings'
  exit 1
fi

if [[ "${1:-}" == '--rust-only' ]]; then
  echo 'rust checks passed'
  exit 0
fi

# pyright below resolves the parity oracle's imports (scipy, blake3) from its own venv (pyrightconfig.json), so that
# venv must exist first; on a fresh clone (CI) it would not until the parity step.
echo '==> parity oracle venv'
(cd tools/parity && sync_venv)

echo '==> python package (build, stubs, ruff, pytest)'
(
  cd bindings/python
  sync_venv
  # The .pyi stubs are generated from the extension; fail if they no longer match it.
  uv run cargo run --quiet --package the-stub-gen -- --check
  uv run ruff format --check . ../../tools
  uv run ruff check . ../../tools
  # Docstring sections against the signatures: `Args:` and `Returns:` carry the annotated types.
  uv run pydoclint --quiet . ../../tools
  # The editor's view: Pylance and pyright report nothing, for this package and tools/ (pyrightconfig.json).
  uv run pyright -p ../../pyrightconfig.json
  # `python -m` avoids console-script shebangs: they keep the path a venv was built at, so a moved repository breaks them.
  uv run python -m pytest -q
)

echo '==> parity oracle (pytest; ruff runs above, over tools/)'
(
  cd tools/parity
  uv run python -m pytest -q
)

echo 'all checks passed'
