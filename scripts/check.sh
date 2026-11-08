#!/usr/bin/env bash
# Runs every check, in order; CI runs this same script. Usage: scripts/check.sh [--rust-only]
set -euo pipefail
cd "$(dirname "$0")/.."

echo '==> portability'
# The checkout must work from any folder on any machine, so no file it holds may name one user's home directory.
# Covers macOS, Linux, root and Windows homes, and `~/` (one user's layout, even when relative to their home).
home_paths='((/Users|/home)/[A-Za-z0-9._-]+/|/root/|[A-Za-z]:\\Users\\|~/)'
if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then
  echo 'skipped: not a git checkout'
# `--no-pager`: in a terminal git would page the (usually empty) result and wait for a key.
elif git --no-pager grep --untracked -nIE "$home_paths" -- ':!*.lock' ':!scripts/check.sh'; then
  echo 'home paths above: derive them (checkout root, $HOME, an environment variable) instead' >&2
  exit 1
fi

# A venv is not relocatable: its console scripts keep the folder it was built in, so after the checkout moves they fail
# to spawn. Sync the venv in the current folder, rebuilding it when its scripts name another one.
sync_venv() {
  local shebang
  shebang="$(head -n 1 .venv/bin/pytest 2> /dev/null || true)"
  if [[ -n "$shebang" && "$shebang" != "#!$PWD/.venv/bin/python"* ]]; then
    echo "$PWD/.venv was built in another folder; reinstalling it"
    uv sync --quiet --locked --reinstall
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
# venv must exist first; on a fresh checkout (CI) it would not until the parity step.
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
  # `python -m` avoids console-script shebangs: they keep the path a venv was built at, so a moved checkout breaks them.
  uv run python -m pytest -q
)

echo '==> parity oracle (pytest; ruff runs above, over tools/)'
(
  cd tools/parity
  uv run python -m pytest -q
)

echo 'all checks passed'
