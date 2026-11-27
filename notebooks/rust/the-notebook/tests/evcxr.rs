//! The crate under real evcxr, as a Rust notebook's cells use it: the context a cell keeps serves later cells, a cell
//! run again opens without an error, a table shows itself through `evcxr_display` rather than `Debug`, and a stop
//! is one line and the end of the cell's process.
//!
//! It drives the `evcxr` REPL (which evaluates cells as `evcxr_jupyter` does) with one cell per line, and is skipped,
//! saying so, when `evcxr` is not on `PATH`. Its build workspace lives beside the test binary's target folder, so a
//! rerun is warm.

use std::error::Error;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use the_notebook::the::testing::demo_workspace;

type TestResult = Result<(), Box<dyn Error>>;

/// The profile evcxr writes into its scratch crate; as a workspace member only the workspace's counts.
const PROFILE: &str = r#"[profile.dev]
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
"#;

/// Whether `program` answers `--version`.
fn on_path(program: &str) -> bool {
  Command::new(program)
    .arg("--version")
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .status()
    .is_ok_and(|status| status.success())
}

/// The build workspace of the evcxr session: `<target>/evcxr-notebook`, with a member `ctx` (evcxr's scratch crate)
/// and a member `anchor` that depends on this crate, so the seeded lock keeps every package before the first `:dep`.
fn build_workspace(crate_dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
  // The test binary is `<target>/debug/deps/evcxr-<hash>`.
  let exe = std::env::current_exe()?;
  let target = exe
    .ancestors()
    .nth(3)
    .ok_or("the test binary is not under a target folder")?;
  let root = target.join("evcxr-notebook");
  let dependency = format!("the-notebook = {{ path = {:?} }}\n", crate_dir.display().to_string());

  for member in ["ctx", "anchor"] {
    std::fs::create_dir_all(root.join(member).join("src"))?;
  }

  std::fs::write(
    root.join("Cargo.toml"),
    format!("[workspace]\nmembers = [\"ctx\", \"anchor\"]\nresolver = \"3\"\n\n{PROFILE}"),
  )?;
  std::fs::write(
    root.join("anchor").join("Cargo.toml"),
    format!("[package]\nname = \"anchor\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[dependencies]\n{dependency}"),
  )?;
  std::fs::write(root.join("anchor").join("src").join("lib.rs"), "")?;

  // A placeholder until evcxr writes its own manifest, so cargo can load the workspace before the first cell.
  if !root.join("ctx").join("Cargo.toml").exists() {
    std::fs::write(
      root.join("ctx").join("Cargo.toml"),
      "[package]\nname = \"ctx\"\nversion = \"1.0.0\"\nedition = \"2024\"\n\n[lib]\npath = \"src/lib.rs\"\n",
    )?;
    std::fs::write(root.join("ctx").join("src").join("lib.rs"), "")?;
  }

  if !root.join("Cargo.lock").exists() {
    std::fs::copy(crate_dir.join("Cargo.lock"), root.join("Cargo.lock"))?;
  }

  Ok(root)
}

// One session, since each evcxr start pays its own load of the crate: every promise is checked on its transcript.
#[test]
fn under_evcxr_one_context_serves_every_cell_a_table_shows_itself_and_a_stop_ends_the_process() -> TestResult {
  if !on_path("evcxr") {
    eprintln!("skipped: evcxr is not on PATH (cargo install --locked evcxr_repl)");
    return Ok(());
  }

  let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
  let root = build_workspace(&crate_dir)?;
  let dir = tempfile::tempdir()?;
  let demo = demo_workspace(&dir.path().join("demo"))?;
  let config = dir.path().join("evcxr-config");
  std::fs::create_dir_all(&config)?;

  let cells = [
    format!(":dep the-notebook = {{ path = {:?} }}", crate_dir.display().to_string()),
    "use the_notebook as nb;".to_owned(),
    "let book = nb::open()?;".to_owned(),
    r#"println!("same context in one cell: {}", std::ptr::eq(nb::open()?, nb::open()?));"#.to_owned(),
    r#"println!("a later cell opens again: {}", nb::open()?.card() == book.card());"#.to_owned(),
    r#"println!("card: {}", book.card());"#.to_owned(),
    r#"println!("--- table");"#.to_owned(),
    "nb::table(&book.plan_frame(&book.plan(\"demo\", \"demo\")?)?)".to_owned(),
    r#"println!("--- stop");"#.to_owned(),
    r#"nb::stop("stopped on purpose");"#.to_owned(),
  ];

  let mut child = Command::new("evcxr")
    .arg("--disable-readline")
    .current_dir(&demo.root)
    .env("EVCXR_TMPDIR", root.join("ctx"))
    .env("EVCXR_CONFIG_DIR", &config)
    .env("THE_NO_DOTENV", "1")
    .env("THE_NB_WORKSPACE", &demo.root)
    .env("THE_STORE", &demo.store)
    .env("THE_NB_DEVICE", "flex")
    .env("THE_NB_FIXTURE", "1")
    .env_remove("THE_NB_SESSION")
    .env_remove("THE_NB_TIER")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()?;

  child
    .stdin
    .take()
    .ok_or("no stdin")?
    .write_all((cells.join("\n") + "\n").as_bytes())?;

  // The REPL prints a `>> ` prompt per cell and an error on stderr: both are set aside before reading the cells' output.
  let output = child.wait_with_output()?;
  let said = strip_colour(&String::from_utf8_lossy(&output.stdout)).replace(">> ", "");
  let errors = strip_colour(&String::from_utf8_lossy(&output.stderr));
  let between = |from: &str, to: &str| -> String {
    let start = said.find(from).map_or(said.len(), |at| at + from.len());
    let end = said[start..].find(to).map_or(said.len(), |at| start + at);

    said[start..end].trim().to_owned()
  };

  assert!(
    said.contains("same context in one cell: true"),
    "a second open is the first one:\n{said}"
  );
  assert!(
    said.contains("a later cell opens again: true"),
    "a cell run again opens the same session without an error:\n{said}"
  );
  assert!(said.contains("card: workspace "), "{said}");
  assert!(
    between("--- table", "--- stop").is_empty(),
    "a table shows itself as HTML, which the REPL does not print, never as its Debug:\n{said}"
  );
  assert!(
    errors.lines().any(|line| line.trim() == "STOP: stopped on purpose"),
    "a stop is its one line:\n{errors}"
  );
  assert!(
    errors.contains("exit status: 1"),
    "a stop ends the cell's process, which is what stops a notebook:\n{errors}"
  );

  Ok(())
}

/// `text` without terminal colour codes.
fn strip_colour(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  let mut chars = text.chars();

  while let Some(c) = chars.next() {
    if c == '\u{1b}' {
      for next in chars.by_ref() {
        if next.is_ascii_alphabetic() {
          break;
        }
      }
    } else {
      out.push(c);
    }
  }

  out
}
