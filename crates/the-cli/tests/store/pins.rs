//! `the store pin`, `pins` and `unpin`: a pin round-trips, and a missing key or an unsafe name is refused.

use the::store::Store;

use crate::common::{text, the};
use crate::{TestResult, publish, the_json};

#[test]
fn pins_round_trip_through_pin_pins_and_unpin() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let key = publish(&store, 0)?.key().to_hex();

  let pin = the(dir.path(), &["--json", "store", "pin", "first.v1", &key])?;
  assert!(pin.status.success(), "{}", text(&pin.stderr));

  assert_eq!(
    text(&pin.stdout),
    format!("{{\n  \"pinned\": \"first.v1\",\n  \"key\": \"{key}\"\n}}\n"),
    "pretty-printed, as every --json document is"
  );

  let (_, pins) = the_json(dir.path(), &["store", "pins"])?;
  assert_eq!(pins, serde_json::json!({ "first.v1": key }));

  let plain = the(dir.path(), &["store", "pins"])?;
  assert_eq!(text(&plain.stdout), format!("first.v1  {key}\n"));

  let (ok, unpinned) = the_json(dir.path(), &["store", "unpin", "first.v1"])?;
  assert!(ok);
  assert_eq!(unpinned, serde_json::json!({ "unpinned": "first.v1" }));

  let (_, pins) = the_json(dir.path(), &["store", "pins"])?;
  assert_eq!(pins, serde_json::json!({}));

  Ok(())
}

#[test]
fn pin_refuses_a_key_the_store_lacks_and_a_name_with_a_separator() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let key = publish(&store, 0)?.key().to_hex();

  let absent = the(dir.path(), &["store", "pin", "name", &"cd".repeat(32)])?;
  assert!(!absent.status.success());
  assert!(text(&absent.stderr).contains("no artifact"), "{}", text(&absent.stderr));

  let bad = the(dir.path(), &["store", "pin", "../escape", &key])?;
  assert!(!bad.status.success(), "a pin name must not leave the pins folder");
  assert!(store.pins()?.is_empty(), "nothing was pinned");

  Ok(())
}
