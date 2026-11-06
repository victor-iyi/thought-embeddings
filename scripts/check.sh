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

echo '==> rustfmt'
cargo fmt --all -- --check
echo '==> clippy'
cargo clippy --workspace --all-targets -- -D warnings
echo '==> tests'
# zte-py is an extension module: its tests run under pytest below, against the maturin build. It holds no Rust unit
# tests (its pure logic lives in the zte crates), so the workspace builds once, under one feature set.
cargo test --workspace --exclude zte-py
echo '==> docs'
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --quiet

if [[ "${1:-}" == '--rust-only' ]]; then
  echo 'rust checks passed'
  exit 0
fi

echo '==> python package (build, stubs, ruff, pytest)'
(
  cd bindings/python
  uv sync --quiet --locked
  # The .pyi stubs are generated from the extension; fail if they no longer match it.
  uv run cargo run --quiet --package zte-stub-gen -- --check
  uv run ruff format --check . ../../tools
  uv run ruff check . ../../tools
  # Docstring sections against the signatures: `Args:` and `Returns:` carry the annotated types.
  uv run pydoclint --quiet . ../../tools
  # `python -m` avoids console-script shebangs: they keep the path a venv was built at, so a moved checkout breaks them.
  uv run python -m pytest -q
)

echo '==> parity oracle (pytest; ruff runs above, over tools/)'
(
  cd tools/parity
  uv sync --quiet --locked
  uv run python -m pytest -q
)

echo 'all checks passed'
