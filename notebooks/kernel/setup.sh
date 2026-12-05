#!/bin/bash
# Sets the Rust kernel `the-rust` up on this machine. Run it from a terminal, once, and again whenever the kernel
# refuses to start; a step that is already done says `found, skipped`.
#
#   setup.sh [--install] [--features LIST] [--jobs N]
#   setup.sh --remove
#
#   --install         install what is missing first: rustup, the pinned toolchain with rust-src, evcxr_jupyter
#   --features LIST   backend features of the helper crate, comma-separated; "" builds the CPU backend only
#                     (default: what the kernel was built with; on a first build metal on macOS, cuda where an
#                     NVIDIA driver answers, else none)
#   --jobs N          cargo's parallel jobs for the build (default: cargo's own choice)
#   --remove          remove the kernelspec and the kernel's build folders
#
# Without --install it installs nothing: when a tool is missing it prints the command that installs it and stops.
set -euo pipefail

# shellcheck source=notebooks/kernel/launch.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)/launch.sh"

# rustup's installer, pinned by version, for the machines --install can set up from nothing (Colab's among them).
RUSTUP_VERSION="1.29.3"
RUSTUP_LINUX_SHA256="b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55"
# The evcxr_jupyter release archive for x86_64 Linux; its binary's own hash is EVCXR_LINUX_SHA256.
EVCXR_LINUX_ARCHIVE_SHA256="c4c9ffa198d79e2e21518061567f1661c452c44702a09fcb5123fdcaeda0af7a"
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
  sed -n '2,15s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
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

  say tools "found: toolchain $channel with rust-src, evcxr_jupyter $EVCXR_VERSION"
}

# Downloads the URL $1 to the file $2 and refuses it unless its SHA-256 is $3.
fetch_pinned() {
  curl --fail --silent --show-error --location --retry 3 --output "$2" "$1" || stop tools "could not download $1"
  [[ "$(sha256_of "$2")" == "$3" ]] || stop tools "refused $1: its SHA-256 is not the pinned one"
}

# Installs what check_tools would find missing. rustup and evcxr_jupyter come from pinned, hash-checked releases on
# x86_64 Linux; elsewhere rustup is left to its own installer and evcxr_jupyter is built by cargo.
install_tools() {
  local channel="$RUSTUP_TOOLCHAIN" host scratch
  host="$(uname -s)-$(uname -m)"
  scratch="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf '$scratch'" RETURN

  if ! command -v rustup >/dev/null 2>&1; then
    [[ "$host" == "Linux-x86_64" ]] || stop tools "rustup is missing. Install it from https://rustup.rs and run this again"

    say tools "installing rustup $RUSTUP_VERSION"
    fetch_pinned "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/x86_64-unknown-linux-gnu/rustup-init" \
      "$scratch/rustup-init" "$RUSTUP_LINUX_SHA256"
    chmod +x "$scratch/rustup-init"
    "$scratch/rustup-init" -y --quiet --no-modify-path --profile minimal --default-toolchain none \
      || stop tools "rustup-init failed"
    PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
  fi

  if ! rustup toolchain list | command grep "^$channel-" >/dev/null; then
    say tools "installing toolchain $channel with rust-src"
    rustup toolchain install "$channel" --profile minimal --component rust-src || stop tools "toolchain install failed"
  elif ! rustup component list --toolchain "$channel" --installed | command grep '^rust-src' >/dev/null; then
    rustup component add rust-src --toolchain "$channel" || stop tools "rust-src install failed"
  fi

  if [[ "$(evcxr_version)" != "$EVCXR_VERSION" ]]; then
    say tools "installing evcxr_jupyter $EVCXR_VERSION"

    if [[ "$host" == "Linux-x86_64" ]]; then
      fetch_pinned "https://github.com/evcxr/evcxr/releases/download/v$EVCXR_VERSION/evcxr_jupyter-v$EVCXR_VERSION-x86_64-unknown-linux-gnu.tar.gz" \
        "$scratch/evcxr.tar.gz" "$EVCXR_LINUX_ARCHIVE_SHA256"
      tar -xzf "$scratch/evcxr.tar.gz" -C "$scratch"
      mkdir -p "${CARGO_HOME:-$HOME/.cargo}/bin"
      install -m 0755 "$scratch"/evcxr_jupyter-*/evcxr_jupyter "${CARGO_HOME:-$HOME/.cargo}/bin/evcxr_jupyter"
    else
      cargo install --locked evcxr_jupyter --version "$EVCXR_VERSION" || stop tools "cargo install evcxr_jupyter failed"
    fi
  fi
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

# Runs the toolchain's cargo command $1 (more arguments after it) in the template's scratch crate as evcxr runs it:
# cargo and rustc by path, the target folder inside the scratch crate, the host triple named, evcxr's flags.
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
    "$sysroot/bin/cargo" "$@" --target "$host"
  )
}

# tracel-llvm-bundler (under the CUDA backend) has cargo watch the mark it leaves on the bundle it installs, and
# writes that mark on its first run: cargo then takes the run as stale, and the next build would compile every crate
# above it again. The mark is an empty file; dated back to the build's start (the file $1), it no longer looks new.
settle_llvm_bundle() {
  find "${XDG_DATA_HOME:-$HOME/.local/share}/tracel" "$HOME/Library/Application Support/tracel" \
    -name .tracel-llvm-installed -newer "$1" -exec touch -r "$1" {} + 2>/dev/null || true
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
  if ! { kernel_cargo build && settle_llvm_bundle "$stamp" && kernel_cargo check; } 2>&1 | tee "$POOL/build.log"; then
    stop template "failed after $(($(date +%s) - began)) s: cargo's lines above say why ($POOL/build.log keeps them)"
  fi

  say template "built in $(($(date +%s) - began)) s"

  # Cargo's own answer: asked to build again, it must find nothing to compile. Verbose, it names each crate it finds
  # dirty and why, and the first of those go into the message.
  again="$(kernel_cargo build --verbose 2>&1)" \
    || stop check "failed: cargo could not build again right after the build: $again"
  printf '%s\n' "$again" >"$POOL/check.log"
  compiled="$(printf '%s\n' "$again" | command grep -c '^ *Compiling' || true)"
  if [[ "$compiled" != "0" ]]; then
    stop check "failed: cargo compiled $compiled crates again right after the build, so a kernel start would build. \
Cargo's first reasons: $(printf '%s\n' "$again" | command grep -m 3 '^ *Dirty ' | sed 's/^ *//' | tr '\n' ' ')\
($POOL/check.log keeps them all)"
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

# Writes the kernelspec into Jupyter's data folder (JUPYTER_DATA_DIR moves it) unless it is there already. Without
# Jupyter it writes none: a notebook reaches the kernel through its setup cells, which need no kernelspec.
write_kernelspec() {
  local path

  if ! command -v jupyter >/dev/null 2>&1; then
    say kernelspec "skipped: no jupyter command, so the kernel is reached only through a notebook's setup cells"
    return 0
  fi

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
  spec="$(jupyter --data-dir 2>/dev/null || echo /nonexistent)/kernels/$KERNEL_NAME"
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
  local remove=0 chosen=0 install=0

  while (($# > 0)); do
    case "$1" in
      --features) FEATURES="${2?--features needs a list, which may be empty}"; chosen=1; shift 2 ;;
      --features=*) FEATURES="${1#--features=}"; chosen=1; shift ;;
      --jobs) export CARGO_BUILD_JOBS="${2:?--jobs needs a number}"; shift 2 ;;
      --jobs=*) export CARGO_BUILD_JOBS="${1#--jobs=}"; shift ;;
      --remove) remove=1; shift ;;
      --install) install=1; shift ;;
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

  if ((install)); then install_tools; fi

  check_tools
  mkdir -p "$POOL"
  build_template
  write_kernelspec
  say next "run a Rust notebook from the top; its setup cells find this kernel"
}

main "$@"
