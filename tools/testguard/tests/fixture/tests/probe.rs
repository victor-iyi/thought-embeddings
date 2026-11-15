//! One test whose behaviour the integration tests of testguard steer through environment variables.

use std::env;

#[test]
fn the_probe_does_what_the_environment_says() {
  if let Some(mib) = env::var("FIXTURE_ALLOC_MIB").ok().and_then(|text| text.parse::<usize>().ok()) {
    // Written, not just reserved, so the pages are resident.
    let block = vec![1_u8; mib << 20];

    let touched: u64 = std::hint::black_box(&block).iter().step_by(4096).map(|&byte| u64::from(byte)).sum();

    assert!(touched > 0);
  }

  if let Ok(expected) = env::var("FIXTURE_EXPECT_THREADS") {
    assert_eq!(env::var("RUST_TEST_THREADS").as_deref(), Ok(expected.as_str()));
    assert_eq!(env::var("RAYON_NUM_THREADS").as_deref(), Ok(expected.as_str()));
  }

  assert!(env::var_os("FIXTURE_FAIL").is_none(), "the probe was told to fail");
}
