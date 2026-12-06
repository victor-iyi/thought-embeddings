//! A bench target with the default harness, so `cargo test --bench` runs its one test as an ordinary binary.

#[test]
fn the_quick_bench_has_nothing_to_measure() {
  assert_eq!(1 + 1, 2);
}
