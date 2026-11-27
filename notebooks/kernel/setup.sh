#!/bin/bash
# Sets the Rust kernel `the-rust` up on this machine. Run it from a terminal, once, and again whenever the kernel
# refuses to start; a step that is already done says `found, skipped`.
#
#   setup.sh [--features LIST] [--jobs N]
#   setup.sh --remove
#
#   --features LIST   backend features of the helper crate, comma-separated; "" builds the CPU backend only
#                     (default: what the kernel was built with; on a first build metal on macOS, none on Linux)
#   --jobs N          cargo's parallel jobs for the build (default: cargo's own choice)
#   --remove          remove the kernelspec and the kernel's build folders
#
# It installs nothing: when a tool is missing it prints the command that installs it and stops.
set -euo pipefail

# shellcheck source=notebooks/kernel/launch.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/launch.sh"

# The evcxr_jupyter release the kernel is built for and proven on.
EVCXR_VERSION="0.22.0"
# The kernelspec's name, which a notebook's metadata carries, and the name Jupyter shows.
KERNEL_NAME="the-rust"
DISPLAY_NAME="Rust (the)"

# Prints one line of a step: its name, then what happened.
say() {
  printf '%-11s %s\n' "$1" "$2"
}

# Says what the step $1 lacks ($2), then stops.
stop() {
  say "$1" "$2" >&2
  exit 1
}

# Prints how to call this file.
usage() {
  sed -n '2,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
}

# Checks the tools the kernel needs; installs none.
check_tools() {
  local channel="$RUSTUP_TOOLCHAIN"

  command -v rustup >/dev/null 2>&1 \
    || stop tools "rustup is missing. Install it from https://rustup.rs and run this again"
  rustup toolchain list | command grep "^$channel-" >/dev/null \
    || stop tools "toolchain $channel is missing. Run: rustup toolchain install $channel --component rust-src"
  rustup component list --toolchain "$channel" --installed | command grep '^rust-src' >/dev/null \
    || stop tools "rust-src is missing. Run: rustup component add rust-src --toolchain $channel"
  [[ "$(evcxr_version)" == "$EVCXR_VERSION" ]] || stop tools \
    "evcxr_jupyter $EVCXR_VERSION is missing. Run: cargo install --locked evcxr_jupyter --version $EVCXR_VERSION"
  command -v jupyter >/dev/null 2>&1 || stop tools "jupyter is missing. Install JupyterLab and run this again"

  say tools "found: toolchain $channel with rust-src, evcxr_jupyter $EVCXR_VERSION, jupyter"
}

# Writes evcxr's scratch crate in the template as evcxr itself will once it has read the init file (same name,
# kind and dependency), with a body that names the helper, so the build compiles and links what a kernel asks for.
write_scratch_crate() {
  mkdir -p "$TEMPLATE/evcxr/src"

  command cat >"$TEMPLATE/evcxr/Cargo.toml" <<EOF
[package]
name = "ctx"
version = "1.0.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]
path = "src/lib.rs"

[dependencies]
$(dep_line "$1")
EOF

  command cat >"$TEMPLATE/evcxr/src/lib.rs" <<'EOF'
//! A stand-in until evcxr writes its scratch crate: it names the helper crate, so a build links it.

/// The number of compute backends built in.
pub fn built() -> usize {
  the_notebook::the::compute::BUILT.len()
}
EOF
}

# Runs the toolchain's cargo in the template's scratch crate as evcxr runs it: cargo and rustc by path, the target
# folder inside the scratch crate, the host triple named, evcxr's flags.
kernel_cargo() {
  local sysroot host
  sysroot="$(rustc --print sysroot)"
  host="$(rustc -vV | sed -n 's/^host: //p')"

  (
    # Never from another folder: `target` below is relative, and must stay inside the template.
    cd "$TEMPLATE/evcxr" || exit 1
    # Exported, not passed through `env`: that is a protected binary on macOS and would drop the loader path.
    export CARGO_TARGET_DIR=target CARGO_BUILD_BUILD_DIR=target RUSTC="$sysroot/bin/rustc"
    RUSTFLAGS="$(kernel_rustflags "$FEATURES")"
    export RUSTFLAGS
    "$sysroot/bin/cargo" "$1" --target "$host"
  )
}

# The packages of the lock file $1, one per line and sorted: name, version, checksum.
lock_packages() {
  awk '
    /^\[\[package\]\]/ { if (name != "") print name, version, checksum; name = version = checksum = "" }
    /^name = / { name = $3 }
    /^version = / { version = $3 }
    /^checksum = / { checksum = $3 }
    END { if (name != "") print name, version, checksum }
  ' "$1" | sort
}

# The packages the helper's lock holds at a version the root lock lacks while the root lock holds another version
# of the same semver line, as `name version; `: nothing when the two agree. A name or a semver line only the helper's
# lock holds (what polars and plotly bring) is no drift.
lock_drift() {
  awk '
    function line(v,  p) {
      split(v, p, ".")
      if (p[1] != "0") return p[1]
      if (p[2] != "0") return "0." p[2]
      return "0.0." p[3]
    }
    /^name = / { name = $3 }
    /^version = / {
      gsub(/"/, "", name); gsub(/"/, "", $3)
      if (FNR == NR) { held[name " " $3] = 1; lines[name " " line($3)] = 1 }
      else if (!((name " " $3) in held) && ((name " " line($3)) in lines)) printf "%s %s; ", name, $3
    }
  ' "$ROOT/Cargo.lock" "$HELPER/Cargo.lock"
}

# Builds the template for the features in FEATURES unless it is built for them and up to date, proves that a
# kernel start would compile nothing, and writes the marker last.
build_template() {
  local marker="$TEMPLATE/$MARKER_NAME" stamp="$TEMPLATE/.building" fault drifted began again compiled added

  fault="$(template_fault)"
  if [[ -z "$fault" ]] && [[ "$(marker_value "$marker" features)" != "$FEATURES" ]]; then
    fault="the kernel was built with features [$(marker_value "$marker" features)]"
  fi

  if [[ -z "$fault" ]]; then
    say template "found, skipped: built with features [$FEATURES], no source is newer"
    say check "found, skipped: the marker stands for a start that compiles nothing"
    return 0
  fi

  # The build is seeded with the helper's lock: were the root lock to move on, the kernel would be built on the old
  # versions without a word.
  drifted="$(lock_drift)"
  if [[ -n "$drifted" ]]; then
    stop template "not built: notebooks/rust/the-notebook/Cargo.lock holds versions the root Cargo.lock has moved \
from (${drifted%; }). Re-derive that lock (its README says how) and run this again"
  fi

  say template "building with features [$FEATURES] ($fault)"
  began=$(date +%s)

  # No marker while it builds, so no kernel starts on half a build. The stamp keeps the time the build began.
  mkdir -p "$TEMPLATE"
  rm -f "$marker"
  touch "$stamp"

  write_wrapper "$TEMPLATE" "$FEATURES"
  write_scratch_crate "$FEATURES"
  seed_lock "$TEMPLATE"
  kernel_env "$TEMPLATE"

  # The second pass is the one evcxr runs for the message of a cell that does not compile: run here once, it costs
  # such a cell seconds instead of a check of every dependency.
  if ! { kernel_cargo build && kernel_cargo check; } 2>&1 | tee "$POOL/build.log"; then
    stop template "failed after $(($(date +%s) - began)) s: cargo's lines above say why ($POOL/build.log keeps them)"
  fi

  say template "built in $(($(date +%s) - began)) s"

  # Cargo's own answer: asked to build again, it must find nothing to compile.
  again="$(kernel_cargo build 2>&1)" || stop check "failed: cargo could not build again right after the build: $again"
  compiled="$(printf '%s\n' "$again" | command grep -c '^ *Compiling' || true)"
  if [[ "$compiled" != "0" ]]; then
    stop check "failed: cargo compiled $compiled crates again right after the build, so a kernel start would build"
  fi

  # Cargo drops from the seeded lock what these features do not use, and adds the wrapper's two crates. Any other
  # package it added is one the helper's lock lacks: that lock no longer fits its manifests.
  added="$(comm -13 <(lock_packages "$HELPER/Cargo.lock") <(lock_packages "$TEMPLATE/Cargo.lock") \
    | command grep -v '^"ctx" \|^"evcxr-anchor" ' | tr '\n' ';' || true)"
  if [[ -n "$added" ]]; then
    stop check "failed: cargo resolved packages that notebooks/rust/the-notebook/Cargo.lock lacks ($added). \
Re-derive that lock (its README says how) and run this again"
  fi

  say check \
    "a kernel start compiles nothing: cargo found 0 crates to compile, and resolved no package the helper's lock lacks"

  # Dated at the build's start, so a source that changed while it built counts as newer.
  { settings "$FEATURES"; echo "built=$(date -u '+%Y%m%dT%H%M%SZ').$$"; } >"$marker.new"
  touch -r "$stamp" "$marker.new"
  mv "$marker.new" "$marker"
  rm -f "$stamp"
}

# The kernelspec: Jupyter runs the launcher with the connection file. Its one absolute path is this workspace's.
render_kernelspec() {
  local launcher
  launcher="$(printf '%s' "$KERNEL_DIR/launch.sh" | sed 's/\\/\\\\/g; s/"/\\"/g')"

  command cat <<EOF
{
  "argv": ["$launcher", "{connection_file}"],
  "display_name": "$DISPLAY_NAME",
  "language": "rust",
  "interrupt_mode": "message"
}
EOF
}

# Writes the kernelspec into Jupyter's data folder (JUPYTER_DATA_DIR moves it) unless it is there already.
write_kernelspec() {
  local path
  path="$(jupyter --data-dir)/kernels/$KERNEL_NAME/kernel.json"

  if [[ -f "$path" ]] && [[ "$(command cat "$path")" == "$(render_kernelspec)" ]]; then
    say kernelspec "found, skipped: $path"
    return 0
  fi

  render_kernelspec | write_file "$path"
  say kernelspec "written: $path"
}

# Removes the kernelspec and every build folder of the kernel, unless a kernel is running.
remove_kernel() {
  local spec live
  spec="$(jupyter --data-dir)/kernels/$KERNEL_NAME"
  live="$(live_kernels)"

  if [[ -n "$live" ]]; then stop remove "refused: kernels $live are running. Shut the Rust notebooks down first"; fi

  if [[ -d "$spec" ]]; then
    rm -f "$spec/kernel.json"
    rmdir "$spec"
    say kernelspec "removed: $spec"
  else
    say kernelspec "not there, skipped: $spec"
  fi

  if [[ -d "$POOL" ]]; then
    rm -rf "$POOL"
    say template "removed: $POOL"
  else
    say template "not there, skipped: $POOL"
  fi
}

# Reads the options, then runs the steps in order.
main() {
  local remove=0 chosen=0

  while (($# > 0)); do
    case "$1" in
      --features) FEATURES="${2?--features needs a list, which may be empty}"; chosen=1; shift 2 ;;
      --features=*) FEATURES="${1#--features=}"; chosen=1; shift ;;
      --jobs) export CARGO_BUILD_JOBS="${2:?--jobs needs a number}"; shift 2 ;;
      --jobs=*) export CARGO_BUILD_JOBS="${1#--jobs=}"; shift ;;
      --remove) remove=1; shift ;;
      -h | --help) usage; exit 0 ;;
      *) usage >&2; exit 2 ;;
    esac
  done

  require_workspace
  use_toolchain

  # A rerun keeps the features the kernel was built with, so the fix a refusal names never swaps the backends.
  if ((!chosen)); then
    if [[ -f "$TEMPLATE/$MARKER_NAME" ]]; then
      FEATURES="$(marker_value "$TEMPLATE/$MARKER_NAME" features)"
    else
      FEATURES="$(default_features)"
    fi
  fi

  if ((remove)); then
    remove_kernel
    return 0
  fi

  check_tools
  mkdir -p "$POOL"
  build_template
  write_kernelspec
  say next "open a notebook and choose the kernel \"$DISPLAY_NAME\""
}

main "$@"
