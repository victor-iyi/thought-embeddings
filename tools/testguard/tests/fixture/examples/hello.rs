//! An example whose behaviour the integration tests of testguard steer through environment variables and arguments.

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
  let arguments: Vec<String> = env::args().skip(1).collect();

  if let Some(position) = arguments.iter().position(|argument| argument == "--alloc-mib")
    && let Some(mib) = arguments.get(position + 1).and_then(|text| text.parse::<usize>().ok())
  {
    // Written, not just reserved, so the pages are resident.
    let block = vec![1_u8; mib << 20];

    let touched: u64 = std::hint::black_box(&block).iter().step_by(4096).map(|&byte| u64::from(byte)).sum();

    println!("touched {touched}");
  }

  if let Ok(expected) = env::var("FIXTURE_EXPECT_ARGS")
    && arguments.join(" ") != expected
  {
    eprintln!("the example was given `{}`, not `{expected}`", arguments.join(" "));

    return ExitCode::FAILURE;
  }

  if let Ok(expected) = env::var("FIXTURE_EXPECT_DIR") {
    let here = env::current_dir().and_then(|dir| dir.canonicalize());
    let there = std::path::Path::new(&expected).canonicalize();

    if here.as_ref().ok() != there.as_ref().ok() {
      eprintln!("the example ran in {here:?}, not in {there:?}");

      return ExitCode::FAILURE;
    }
  }

  if env::var_os("FIXTURE_EXAMPLE_FAIL").is_some() {
    eprintln!("the example was told to fail");

    return ExitCode::FAILURE;
  }

  println!("hello");

  ExitCode::SUCCESS
}
