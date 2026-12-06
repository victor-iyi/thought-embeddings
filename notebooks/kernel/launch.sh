#!/bin/bash
# The launcher of the Rust kernel `the-rust`: what its kernelspec runs. No Python runs here.
#
#   launch.sh CONNECTION_FILE
#
# It never builds. It takes a free build folder (a clone of the template `setup.sh` built), points evcxr at it and
# becomes `evcxr_jupyter`. When the template is missing, built for other settings, or older than a source, it
# refuses with one line that names the fix.
#
# `setup.sh` sources this file for the functions the two share; nothing runs when it is sourced.
set -euo pipefail

# The most kernels that run at once: each one holds a build folder of its own.
SLOTS=3
# Seconds a launcher waits for another launcher to finish choosing its slot.
CHOOSE_WAIT_S=20

KERNEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd "$KERNEL_DIR/../.." && pwd -P)"
SETUP="$KERNEL_DIR/setup.sh"
HELPER="$ROOT/notebooks/rust/the-notebook"
POOL="$ROOT/target/evcxr"
TEMPLATE="$POOL/template"
MARKER_NAME=".built"

# Says why on one line of stderr, and stops.
refuse() {
  echo "the-rust: refused: $1" >&2
  exit 1
}

# Refuses unless this file sits in a workspace: the folder that holds experiments/catalog.toml.
require_workspace() {
  [[ -f "$ROOT/experiments/catalog.toml" ]] \
    || refuse "$ROOT holds no experiments/catalog.toml, so it is not the workspace this file belongs to"
}

# The toolchain the workspace pins.
toolchain() {
  sed -n 's/^channel *= *"\(.*\)"/\1/p' "$ROOT/rust-toolchain.toml"
}

# The backend features a kernel is built with unless told otherwise: the GPU this machine has (Metal on a Mac, CUDA
# where an NVIDIA driver answers), else the CPU.
default_features() {
  if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "metal"
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo "cuda"
  fi
}

# The evcxr_jupyter release this file's kernels are built for and proven on.
EVCXR_VERSION="0.23.0"
# The SHA-256 of that release's binary for x86_64 Linux, as its GitHub release archive holds it.
EVCXR_LINUX_SHA256="faab0370dac1ec07218bf24c1f5054e3110c5e64a7b507b834e4ece01d539355"

# The SHA-256 of the file $1.
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# The installed evcxr_jupyter's version: as cargo recorded it, or the pinned release's when the binary is that
# release's own (the release has no --version); empty otherwise.
evcxr_version() {
  local found binary
  found="$(cargo install --list 2>/dev/null | sed -n 's/^evcxr_jupyter v\([^:]*\):.*/\1/p')"
  binary="$(command -v evcxr_jupyter 2>/dev/null || true)"

  if [[ -z "$found" ]] && [[ -n "$binary" ]] && [[ "$(sha256_of "$binary")" == "$EVCXR_LINUX_SHA256" ]]; then
    found="$EVCXR_VERSION"
  fi

  echo "$found"
}

# Puts rustup's tools on PATH (a Jupyter started from a desktop has no shell profile) and names the toolchain,
# since a notebook's folder has no rust-toolchain.toml above it.
use_toolchain() {
  if ! command -v cargo >/dev/null 2>&1; then PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"; fi

  RUSTUP_TOOLCHAIN="$(toolchain)"
  export PATH RUSTUP_TOOLCHAIN
}

# The settings a built kernel holds for, one per line, for the features $1: what the marker must say.
settings() {
  printf 'features=%s\ntoolchain=%s\nhost=%s\nevcxr_jupyter=%s\n' \
    "$1" "$RUSTUP_TOOLCHAIN" "$(rustc -vV | sed -n 's/^host: //p')" "$(evcxr_version)"
}

# The value of the key $2 in the marker file $1.
marker_value() {
  sed -n "s/^$2=//p" "$1"
}

# The dependency line of the helper crate with the features $1 (comma-separated; `testing` is on by default there).
dep_line() {
  local list="" feature

  for feature in ${1//,/ }; do list="$list\"$feature\", "; done

  echo "the-notebook = { path = \"$HELPER\", features = [${list%, }] }"
}

# The flags cells are compiled with: evcxr's own, and on macOS the link flag a GPU backend needs under its
# dynamic linking.
kernel_rustflags() {
  if [[ "$(uname -s)" == "Darwin" ]] && [[ -n "$1" ]]; then
    echo "-Cprefer-dynamic -Clink-arg=-Wl,-U,__mh_execute_header"
  else
    echo "-Cprefer-dynamic"
  fi
}

# The wrapper workspace's manifest: evcxr's scratch crate and the anchor are its members, and evcxr's own dev
# profile sits at the workspace root, because a member's profile is ignored.
render_workspace() {
  command cat <<'EOF'
# Written by notebooks/kernel; never edited by hand.
[workspace]
resolver = "3"
members = ["evcxr", "anchor"]

[profile.dev]
opt-level = 2
debug = false
strip = "debuginfo"
rpath = true
lto = false
debug-assertions = true
codegen-units = 16
panic = "unwind"
incremental = true
overflow-checks = true
EOF
}

# The anchor's manifest for the features $1: it depends on the helper exactly as the kernel does, so the lock
# keeps every package while evcxr's crate has no dependency yet.
render_anchor() {
  command cat <<EOF
[package]
name = "evcxr-anchor"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
$(dep_line "$1")
EOF
}

# evcxr's init file for the features $1. The system linker is named because evcxr otherwise picks mold or lld
# where it finds one, and lld adds a flag: every crate would then build a second time at kernel start.
render_init() {
  local flags
  flags="$(kernel_rustflags "$1")"

  echo ":linker system"
  if [[ "$flags" != "-Cprefer-dynamic" ]]; then echo ":build_env RUSTFLAGS=$flags"; fi
  echo ":dep $(dep_line "$1")"
}

# Writes stdin to $1 unless the file already holds that text, so cargo sees no edit on a restart.
write_file() {
  local path="$1" text
  text="$(command cat)"

  if [[ -f "$path" ]] && [[ "$(command cat "$path")" == "$text" ]]; then return 0; fi

  mkdir -p "$(dirname "$path")"
  printf '%s\n' "$text" >"$path.tmp.$$"
  mv -f "$path.tmp.$$" "$path"
}

# Writes the wrapper workspace of the build folder $1 for the features $2.
write_wrapper() {
  render_workspace | write_file "$1/Cargo.toml"
  render_anchor "$2" | write_file "$1/anchor/Cargo.toml"
  echo "//! Keeps the helper crate in the lock while evcxr's crate has no dependency." \
    | write_file "$1/anchor/src/lib.rs"
  render_init "$2" | write_file "$1/config/init.evcxr"
}

# Whether the wrapper workspace of the build folder $1 is the one this file writes for the features $2.
wrapper_matches() {
  [[ "$(command cat "$1/Cargo.toml" 2>/dev/null)" == "$(render_workspace)" ]] \
    && [[ "$(command cat "$1/anchor/Cargo.toml" 2>/dev/null)" == "$(render_anchor "$2")" ]] \
    && [[ "$(command cat "$1/config/init.evcxr" 2>/dev/null)" == "$(render_init "$2")" ]]
}

# Gives the build folder $1 the helper's lock, so every start resolves as the helper's own build does and
# nothing a cell added to the lock outlives its kernel.
seed_lock() {
  command cp "$HELPER/Cargo.lock" "$1/Cargo.lock"
}

# The member folders of the workspace outside crates/, as the root manifest lists them.
outside_members() {
  sed -n '/^members = \[/,/^\]/p' "$ROOT/Cargo.toml" | sed -n 's/^ *"\([^"*]*\)",\{0,1\} *$/\1/p'
}

# Prints the first source of the kernel that is newer than the marker $1; nothing when it is up to date.
# Beyond the crates, the helper and the locks: the store crate's build script reads closures.lock and every member
# manifest, and the data crate compiles datasets/registry.toml in, so a change to any of them is a rebuild too.
newer_source() {
  local marker="$1" file member

  for file in rust-toolchain.toml Cargo.toml Cargo.lock closures.lock datasets/registry.toml \
    notebooks/rust/the-notebook/Cargo.toml notebooks/rust/the-notebook/Cargo.lock; do
    if [[ "$ROOT/$file" -nt "$marker" ]]; then echo "$file"; return 0; fi
  done

  for member in $(outside_members); do
    if [[ "$ROOT/$member/Cargo.toml" -nt "$marker" ]]; then echo "$member/Cargo.toml"; return 0; fi
  done

  # Dot files and folders are a desktop's and an editor's own (.DS_Store, swap files, .ipynb_checkpoints), and a
  # notebook saved beside the sources is never compiled, so neither makes the kernel stale.
  (cd "$ROOT" && find crates notebooks/rust/the-notebook/src -type f -not -path '*/.*' -not -name '*.ipynb' \
    -newer "$marker" -print -quit)
}

# Why the template cannot serve a kernel as it is; nothing when it can.
template_fault() {
  local marker="$TEMPLATE/$MARKER_NAME" features built now newer

  if [[ ! -f "$marker" ]]; then echo "the kernel is not built"; return 0; fi

  features="$(marker_value "$marker" features)"
  built="$(command grep -v '^built=' "$marker" | tr '\n' ' ')"
  now="$(settings "$features" | tr '\n' ' ')"

  # The marker alone cannot vouch for its own features line: the build folder must hold the files they lead to.
  if [[ "$built" != "$now" ]]; then
    echo "the kernel was built for other settings (built: ${built% }; now: ${now% })"
  elif ! wrapper_matches "$TEMPLATE" "$features"; then
    echo "the kernel was built for other settings (its build folder does not hold what features=$features needs)"
  else
    newer="$(newer_source "$marker")"
    if [[ -n "$newer" ]]; then echo "$newer changed after the kernel was built"; fi
  fi
}

# Whether the process $1 is a kernel of this file, or a launcher about to become one.
kernel_alive() {
  [[ "$1" =~ ^[0-9]+$ ]] && ps -p "$1" -o command= 2>/dev/null | command grep 'evcxr_jupyter\|launch\.sh' >/dev/null
}

# The pids of the live kernels that hold a slot, separated by spaces.
live_kernels() {
  local n pid found=""

  for ((n = 1; n <= SLOTS; n++)); do
    pid="$(command cat "$POOL/slot-$n.pid" 2>/dev/null || true)"
    if kernel_alive "$pid"; then found="$found$pid "; fi
  done

  echo "${found% }"
}

# Gives the first slot no live kernel holds to the process $1 and prints its number; prints nothing when all are held.
choose_slot() {
  local n pid

  for ((n = 1; n <= SLOTS; n++)); do
    pid="$(command cat "$POOL/slot-$n.pid" 2>/dev/null || true)"
    if kernel_alive "$pid"; then continue; fi

    echo "$1" >"$POOL/slot-$n.pid"
    echo "$n"
    return 0
  done
}

# Takes the first free slot for this process and sets SLOT to its number; fails when all are held. Two launchers
# never choose at once: the choice runs under a file lock, which the system drops with the process that holds it,
# so a launcher killed while it chose leaves nothing to clear away.
take_slot() {
  local lock="$POOL/.choosing.lock" locked

  if [[ "$(uname -s)" == "Darwin" ]]; then
    locked=(lockf -s -k -t "$CHOOSE_WAIT_S" "$lock")
  else
    locked=(flock -w "$CHOOSE_WAIT_S" "$lock")
  fi

  # The lock tools run a command, not a function: a second bash reads this file and chooses in this pool.
  # shellcheck disable=SC2016
  SLOT="$("${locked[@]}" "$BASH" -c 'source "$1"; POOL="$2"; choose_slot "$3"' _ "${BASH_SOURCE[0]}" "$POOL" "$$")" \
    || refuse "no build folder could be chosen in $CHOOSE_WAIT_S s (another kernel is starting): start this one again"

  [[ -n "$SLOT" ]]
}

# Makes the build folder $1 a clone of the template unless it already is one of this very build. A clone shares
# its blocks with the template where the file system can, so it costs seconds and little disk.
clone_template() {
  local slot="$1" marker="$TEMPLATE/$MARKER_NAME"

  if [[ -f "$slot/$MARKER_NAME" ]] && cmp -s "$slot/$MARKER_NAME" "$marker"; then
    # evcxr keeps a copy of every cell it ran and never removes one: the last kernel's go before this one starts,
    # so a slot holds one session's cells at most.
    find "$slot/evcxr/target" -maxdepth 3 -type f -name 'libcode_*' -exec rm -f {} +
    return 0
  fi

  # Cloned beside the slot and renamed, so a clone cut short is never taken for a whole one.
  find "$POOL" -maxdepth 1 -name "$(basename "$slot").new.*" -exec rm -rf {} +
  rm -rf "$slot"

  # The copy keeps every file's time: cargo compares them, and a file that looks newer than the build that used it
  # makes a kernel start compile its crate again, and every crate above it.
  if [[ "$(uname -s)" == "Darwin" ]]; then
    command cp -cRp "$TEMPLATE" "$slot.new.$$"
  else
    command cp -R --preserve=mode,timestamps,links --reflink=auto "$TEMPLATE" "$slot.new.$$"
  fi

  mv "$slot.new.$$" "$slot"

  # The template was built again while it was cloned: the clone may hold half of each build.
  cmp -s "$slot/$MARKER_NAME" "$marker" || refuse "the kernel was rebuilt while this one started: start it again"
}

# Exports what evcxr and its cargo need to work in the build folder $1.
kernel_env() {
  local sysroot host paths
  sysroot="$(rustc --print sysroot)"
  host="$(rustc -vV | sed -n 's/^host: //p')"

  export EVCXR_TMPDIR="$1/evcxr"
  export EVCXR_CONFIG_DIR="$1/config"

  # evcxr copies each cell's library out of the folder cargo built it in, which breaks rustc's relative rpath to
  # the toolchain's libstd, and it starts the toolchain's cargo directly (no rustup proxy), so the strip step
  # cannot find libLLVM: name the folders to the loader.
  paths="$sysroot/lib/rustlib/$host/lib"
  if [[ -d "$1/evcxr/target/$host/debug/deps" ]]; then paths="$paths:$1/evcxr/target/$host/debug/deps"; fi
  paths="$paths:$sysroot/lib"

  if [[ "$(uname -s)" == "Darwin" ]]; then
    export DYLD_FALLBACK_LIBRARY_PATH="$paths${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
  else
    export LD_LIBRARY_PATH="$paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
}

# Starts the kernel on the connection file $1.
main() {
  local connection="${1:?usage: launch.sh CONNECTION_FILE}" fault features slot log

  require_workspace
  use_toolchain
  command -v evcxr_jupyter >/dev/null 2>&1 || refuse "evcxr_jupyter is not installed: run $SETUP"

  fault="$(template_fault)"
  if [[ -n "$fault" ]]; then refuse "$fault: run $SETUP"; fi
  features="$(marker_value "$TEMPLATE/$MARKER_NAME" features)"

  take_slot \
    || refuse "all $SLOTS kernel build folders are in use (kernels $(live_kernels)): shut a Rust notebook down first"
  slot="$POOL/slot-$SLOT"
  log="$POOL/slot-$SLOT.log"

  clone_template "$slot"
  seed_lock "$slot"
  kernel_env "$slot"

  # One log per slot, started again with each kernel: the kernel's own messages, cargo's lines among them. The log
  # before it is kept once, since Jupyter starts a kernel that died again and the reason is in the older log.
  if [[ -f "$log" ]]; then mv -f "$log" "$log.1"; fi
  echo "$(date '+%F %T') kernel $$ in slot $SLOT, features [$features], connection $connection" >"$log"

  exec evcxr_jupyter --control_file "$connection" 2>>"$log"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main "$@"; fi
