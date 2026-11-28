#!/usr/bin/env bash
# Runs every check, in order; CI runs this same script.
# Usage: scripts/check.sh [--rust-only | --rust-lint | --rust-test | --python-only | --docs-only]
# CI splits the work into jobs with the flags; without one, everything runs. `--rust-only` is `--rust-lint` (rustfmt,
# clippy, docs) and `--rust-test` (every test, benchmark and example) together. `--docs-only` is the cheap set: the
# portability scan, the tests that read the docs (links, citations) and `cargo doc`. Optional environment:
#   TESTGUARD_CACHE    a folder for testguard's result cache (a test binary that passed is skipped while nothing it
#                      can read has changed); unset, every binary runs.
#   TESTGUARD_REPORT   where testguard writes its JSON report: every test binary, bench target and example.
#   TESTGUARD_THREADS  one thread count for every test binary: 1 for the nightly single-thread pass, 0 to leave the
#                      count unpinned (every binary uses all cores, as the nightly all-cores pass does); unset, each
#                      binary gets its budget's count or a fair share of the cores (at least two where there are two).
# Each `==>` heading says how many seconds the phase before it took (bash's `SECONDS`), and a background group says
# its own when it is joined.
set -euo pipefail
cd "$(dirname "$0")/.."

run_lint=1
run_test=1
run_python=1
run_docs_only=0
case "${1:-}" in
  '') ;;
  --rust-only) run_python=0 ;;
  --rust-lint) run_test=0 run_python=0 ;;
  --rust-test) run_lint=0 run_python=0 ;;
  --python-only) run_lint=0 run_test=0 ;;
  --docs-only)
    run_lint=0
    run_test=0
    run_python=0
    run_docs_only=1
    ;;
  *)
    echo "usage: scripts/check.sh [--rust-only | --rust-lint | --rust-test | --python-only | --docs-only]" >&2
    exit 2
    ;;
esac
run_rust=$((run_lint || run_test))

# Scratch for this run, under res/ (git-ignored, like everything the system makes): the logs of the background groups
# below and the output of the zuco_fixture example. One trap ends the groups still running and removes it.
mkdir -p res/tmp
scratch="$(mktemp -d res/tmp/check.XXXXXX)"

cleanup() {
  local pidfile pid
  for pidfile in "$scratch"/*.pid; do
    [[ -f "$pidfile" ]] || continue
    pid="$(< "$pidfile")"
    # The group's own children, then the subshell that runs it.
    pkill -P "$pid" 2> /dev/null || true
    kill "$pid" 2> /dev/null || true
  done
  rm -rf "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

phase_started=$SECONDS
heading() {
  echo "==> $1 (the phase before took $((SECONDS - phase_started)) s)"
  phase_started=$SECONDS
}

# Runs the function `$2` in the background, with its output in a log of the scratch folder. `join_group` waits for it,
# prints the log and fails the check with the group's status. `set -e` holds inside the function: it is called as a
# plain command of the subshell, never from an `if`, `||` or `&&`.
start_group() {
  local name="$1" fn="$2"
  (
    started=$SECONDS
    trap 'echo $((SECONDS - started)) > "$scratch/$name.secs"' EXIT
    "$fn"
  ) > "$scratch/$name.log" 2>&1 &
  echo "$!" > "$scratch/$name.pid"
}

join_group() {
  local name="$1" title="$2" status=0 seconds
  [[ -f "$scratch/$name.pid" ]] || return 0
  wait "$(< "$scratch/$name.pid")" || status=$?
  rm -f "$scratch/$name.pid"
  seconds="$(cat "$scratch/$name.secs" 2> /dev/null || echo '?')"
  echo "==> $title (in the background: $seconds s)"
  cat "$scratch/$name.log"
  if ((status != 0)); then
    echo "$title failed with status $status" >&2
    exit "$status"
  fi
}

heading 'closures.lock'
# First, and with no cargo call behind it: the file's `lock` and `manifests` lines must be the hashes of Cargo.lock and
# the manifests. A stale file would stop every build below at the-store's build script; here it fails with the fix.
cargo run --quiet --package the-testguard -- closures --check

# The tree scans: no file names one user's home directory, and no `res/` folder sits outside the workspace root. They
# read the tree, so they run in the background while cargo builds, and are joined before the first step that runs a
# test (a test may make a transient file or folder while they look).
scan_tree() {
  # The repository must work from any folder on any machine, so no file it holds may name one user's home directory.
  # Covers macOS, Linux, root and Windows homes, and `~/` (one user's layout, even when relative to their home).
  local home_paths='((/Users|/home)/[A-Za-z0-9._-]+/|/root/|[A-Za-z]:\\Users\\|~/)'
  if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo 'skipped: not inside a git work tree'
  # `--no-pager`: in a terminal git would page the (usually empty) result and wait for a key.
  elif git --no-pager grep --untracked -nIE "$home_paths" -- ':!*.lock' ':!scripts/check.sh'; then
    echo 'home paths above: derive them (the workspace root, $HOME, an environment variable) instead' >&2
    exit 1
  fi

  # Everything the system makes lives under the workspace's own `res/`. A folder of that name anywhere else is a store
  # opened by a relative path from a sub-folder: git ignores it, so it would fill up unseen.
  local stray_res
  stray_res="$(
    find . \( -path ./target -o -path ./.git -o -path ./res -o -name .venv \) -prune -o -type d -name res -print
  )"
  if [[ -n "$stray_res" ]]; then
    echo "$stray_res"
    echo 'a res/ folder outside the workspace root: move what it holds under ./res, or remove it' >&2
    exit 1
  fi
}

# A venv is not relocatable: its console scripts and activate scripts keep the folder it was built in, so after the
# repository moves the scripts fail to spawn and activating sets a stale `VIRTUAL_ENV`. Sync the venv in the current
# folder, recreating it (`--reinstall` alone leaves the activate scripts behind) when it names another one. Extra
# arguments go to `uv sync`.
sync_venv() {
  if [[ -f .venv/bin/activate ]] && ! grep -qF "VIRTUAL_ENV='$PWD/.venv'" .venv/bin/activate; then
    echo "$PWD/.venv was built in another folder; recreating it"
    uv venv --quiet --clear
    uv sync --quiet --locked "$@"
  else
    uv sync --quiet --locked "$@"
  fi
}

# The Python linters need the packages' dependencies and no build of the extension: pyright reads the package from its
# source folder (pyrightconfig.json) and the stubs of the native module. So this group syncs both venvs with
# dependencies only (no cargo build, which would fight the Rust phase for the target folder) and runs them with
# `--no-sync`. The Python phase syncs again, with the project, after this group is joined: two `uv` processes must
# never sync one venv at once.
python_lint() {
  (cd tools/parity && sync_venv --inexact --no-install-project)
  (
    cd bindings/python
    sync_venv --inexact --no-install-project
    uv run --no-sync ruff format --check . ../../tools
    uv run --no-sync ruff check . ../../tools
    # Docstring sections against the signatures: `Args:` and `Returns:` carry the annotated types.
    uv run --no-sync pydoclint --quiet . ../../tools
    # The editor's view: Pylance and pyright report nothing, for this package and tools/ (pyrightconfig.json).
    uv run --no-sync pyright -p ../../pyrightconfig.json
  )
}

start_group scan scan_tree
if ((run_python)); then
  start_group lint python_lint
fi

# `-D warnings` covers rustdoc's lints; cargo's own warnings (two targets documenting to one path) are caught here.
cargo_doc() {
  local doc_log
  doc_log="$(RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --quiet 2>&1)" || { echo "$doc_log"; exit 1; }
  if [[ -n "$doc_log" ]]; then
    echo "$doc_log"
    echo 'cargo doc printed warnings'
    exit 1
  fi
}

# With nothing to overlap in the Python-only run, both groups are joined at once; the gain of the groups is the run
# that also builds Rust.
if ((!run_rust && !run_docs_only)); then
  join_group scan 'portability and stray res/ scan'
  join_group lint 'python lint (ruff, pydoclint, pyright)'
fi

# The stand-alone guard builds the facade, so the whole workspace in the test profile. A full run carries it among
# the test binaries through testguard, and runs it once more on its own, uncached, when testguard keeps a result
# cache; the docs-only run, where testguard does not run, is the other place it runs on its own.
if ((run_docs_only)); then
  join_group scan 'portability and stray res/ scan'
  heading 'docs tests (links, citations, and the stand-alone guard: no file names another project)'
  cargo test --quiet --package the --test docs_citations --test standalone
  heading 'docs'
  cargo_doc
fi

if ((run_lint)); then
  heading 'rustfmt'
  cargo fmt --all -- --check
  heading 'clippy (with a doc comment on every item, public or private: the workspace lints ask for it)'
  cargo clippy --workspace --all-targets -- -D warnings
  # The workspace build above switches on every feature some member asks for. Built on its own, the `the` binary links
  # the-bench without the suites that need test writers; this pass keeps that build compiling and clean.
  cargo clippy --package the-cli -- -D warnings
  # Every workspace build turns on the `net` feature of the-ingest and the-hub (the facade asks for it, and so do their
  # own dev-dependencies), so only a library built on its own shows that the socket code is gated cleanly.
  heading 'clippy and docs without the network stack'
  cargo clippy --package the-ingest --lib -- -D warnings
  cargo clippy --package the-hub --lib -- -D warnings
  cargo clippy --package the-text --package the-dash --package the-io --lib -- -D warnings
  RUSTDOCFLAGS='-D warnings' cargo doc --package the-ingest --package the-hub --no-deps --quiet

  heading 'docs'
  cargo_doc
fi

if ((run_rust)); then
  join_group scan 'portability and stray res/ scan'
fi

if ((run_test)); then
  heading 'tests, benchmarks and examples (through testguard: memory budgets, timing, and the result cache)'
  # One cargo build and one pass for everything that runs. Every test executable (unit and integration) and
  # every bench target (each through its own `main`, on tiny inputs: nothing is measured or saved) runs in a measuring
  # child, and so does every example below. Binaries share the machine only while their memory budgets in
  # ci/budgets.toml fit it; one over its budget fails the run, and the table says which. `--tests --bench '*'` is one
  # `cargo test --no-run` for the lib, bin, integration and bench targets together; cargo builds no example for an
  # explicit selection, so testguard builds them once, in one `cargo build --examples`, with the same packages and
  # features. Doctests are not executables, so cargo runs them below. the-py is an extension module: its tests run
  # under pytest, against the maturin build. It holds no Rust unit tests (its pure logic lives in the library crates),
  # so the workspace builds once.
  guard_args=()
  [[ -n "${TESTGUARD_CACHE:-}" ]] && guard_args+=(--cache "$TESTGUARD_CACHE")
  [[ -n "${TESTGUARD_REPORT:-}" ]] && guard_args+=(--report "$TESTGUARD_REPORT")
  [[ -n "${TESTGUARD_THREADS:-}" ]] && guard_args+=(--threads "$TESTGUARD_THREADS")

  # The folder cargo builds into, asked of cargo once: a `build.target-dir` setting moves it, as `CARGO_TARGET_DIR`
  # does.
  target_dir="$(cargo metadata --no-deps --format-version 1 | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')"
  if [[ -z "$target_dir" ]]; then
    echo 'cargo metadata named no target directory' >&2
    exit 1
  fi

  # The examples that run here are the self-contained ones: synthetic or committed inputs, no res/data. Several assert
  # what they print and zuco_parity exits non-zero when parity fails, so each one is a checked contract; a failure
  # prints its output. Not run: the examples and modes that need real data (ir_matches_l2, `--file`, `--dataset` of the
  # view examples), the timing examples (open_throughput), and `progress`, which only sleeps to show a bar (telemetry
  # has its own tests). They are built once, with the features of the whole workspace together. The nightly job builds
  # each one under its own package's features, which is the proof that it builds the way a reader would run it.
  # A new example joins with one line here and one row in ci/budgets.toml (`--require-budgets` refuses it without).
  # Each one runs from the workspace root. The view examples run on the synthetic dataset they build when given no
  # `--dataset`. zuco_fixture regenerates the Python tests' committed fixture, which must come out byte for byte; its
  # scratch stays under res/, in this run's scratch folder.
  fixture_out="$scratch/fixture"
  mkdir -p "$fixture_out"
  example_args=(
    --example 'the-io:bridge'
    --example 'the-store:walkthrough'
    --example 'the-store:resume'
    --example 'the-store:early_cutoff'
    --example 'the-ir:lower_and_read'
    --example 'the-ir:adopt_part'
    --example 'the-ir:stream_span'
    --example 'the-adapter:mat_tree'
    --example 'the-adapter:mat_stream --synthetic 2'
    --example 'the-adapter:mat73_read'
    --example 'the-adapter:hdf5_walk'
    --example 'the-ingest:csv_dataset'
    --example 'the-ingest:resume_build'
    --example 'the-data:zuco_walkthrough --dataset zuco1'
    --example 'the-data:zuco_walkthrough --dataset zuco2'
    --example 'the-data:zuco1_l2'
    --example 'the-data:zuco_parity'
    --example 'the-view:fold_to_samples'
    --example 'the-view:train_batches'
    --example 'the-verdict:trial_gallery'
    --example 'the-verdict:reading_gallery'
    --example 'the-compute:devices'
    --example 'the-nn:cost'
    --example 'the-nn:encoder_shapes'
    --example 'the-nn:weight_formats'
    --example 'the-text:tiny_text_targets'
    --example 'the-formats:inspect'
    --example 'the-runs:read_events'
    --example 'the-train:scratch_run'
    --example 'the-train:swap_a_part'
    --example 'the-train:pause_resume'
    --example 'the-train:bandit'
    --example 'the-dash:serve_synthetic'
    --example 'the:demo_workspace'
    --example 'the:pipeline'
    --example 'the:epochs'
    --example 'the:masks'
    --example 'the:splits'
    --example 'the:sentence_eeg'
    --example "the-data:zuco_fixture $fixture_out"
  )

  # testguard is built once and its binary is run, not `cargo run`. Under `cargo run` it would hand the cargo it
  # starts its own `CARGO_MANIFEST_DIR` and `CARGO_PKG_*`. A build script that watches those variables (`ring`'s does)
  # then runs again at every switch between a cargo started here and one testguard starts, and every crate above it
  # is compiled again.
  cargo build --quiet --package the-testguard
  "$target_dir/debug/testguard" run --require-budgets ${guard_args[@]+"${guard_args[@]}"} "${example_args[@]}" -- \
    --workspace --exclude the-py --tests --bench '*'

  for committed in bindings/python/tests/fixtures/zuco/*.mat; do
    cmp "$committed" "$fixture_out/$(basename "$committed")"
  done
  echo 'ok: zuco_fixture output equals bindings/python/tests/fixtures/zuco'

  # testguard's cache key covers the compiled code and the tracked files other than `.rs`, but the guard also reads
  # `.rs` files as text, untracked files and a few ignored ones, so a cached pass proves nothing about them. With a
  # cache, the guard runs again here, uncached; without one, testguard has just run it.
  if [[ -n "${TESTGUARD_CACHE:-}" ]]; then
    heading 'stand-alone guard (uncached: it reads files the result cache does not key on)'
    # The same selection testguard built, so every crate keeps its features and nothing is compiled again;
    # `--package the` alone would resolve other features and rebuild most of the workspace.
    cargo test --quiet --workspace --exclude the-py --test standalone
  fi
  heading 'doctests'
  cargo test --quiet --doc --workspace --exclude the-py
fi

if ((run_python)); then
  join_group lint 'python lint (ruff, pydoclint, pyright)'

  # pyright above resolves the parity oracle's imports (scipy, blake3) from its own venv (pyrightconfig.json), so that
  # venv exists by now; this syncs it with its project, for the parity oracle's tests below.
  heading 'parity oracle venv'
  (cd tools/parity && sync_venv)

  heading 'python package (build, stubs, pytest)'
  (
    cd bindings/python
    sync_venv
    # The .pyi stubs are generated from the extension; fail if they no longer match it.
    uv run cargo run --quiet --package the-stub-gen -- --check
    # `python -m` avoids console-script shebangs: they keep the path a venv was built at, so a moved repository breaks them.
    uv run python -m pytest -q
  )

  heading 'npy files against numpy (the reference reader and writer of the format)'
  # Ignored under plain `cargo test`, which has no numpy; the package's venv, synced above, does.
  THE_NUMPY_PYTHON="$PWD/bindings/python/.venv/bin/python" cargo test --quiet --package the-store --test npy -- --ignored

  heading 'parity oracle (pytest; ruff runs in the lint group, over tools/)'
  (
    cd tools/parity
    uv run python -m pytest -q
  )
fi

echo "all checks passed (the last phase took $((SECONDS - phase_started)) s; $SECONDS s in all)"
