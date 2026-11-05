#!/usr/bin/env bash
# Runs every check, in order; CI runs this same script. Usage: scripts/check.sh [--rust-only]
set -euo pipefail
cd "$(dirname "$0")/.."

echo '==> rustfmt'
cargo fmt --all -- --check
echo '==> clippy'
cargo clippy --workspace --all-targets -- -D warnings
echo '==> tests'
# zte-py is an extension module; its tests run under pytest below, against the maturin build.
cargo test --workspace --exclude zte-py
echo '==> docs'
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --quiet

if [[ "${1:-}" == '--rust-only' ]]; then
  echo 'rust checks passed'
  exit 0
fi

echo '==> python package (build, ruff, pytest)'
(
  cd bindings/python
  uv sync --quiet --locked
  uv run ruff format --check . ../../tools
  uv run ruff check . ../../tools
  uv run pytest -q
)

echo 'all checks passed'
