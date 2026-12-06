//! Lists the devices this build can use and which one `auto` picks.
//!
//! The tuning folder is a temporary one here; a real host passes `Store::local(Area::Compute)`. Run it with a GPU
//! backend compiled in to see that backend listed: `cargo run -p the-compute --features metal --example devices`.

use the_compute::{BUILT, Compute, DeviceSpec, Precision, Settings, devices};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let tuning = tempfile::tempdir()?;
  let settings = Settings::in_dir(tuning.path());

  let built: Vec<&str> = BUILT.iter().map(|backend| backend.name()).collect();
  println!("backends compiled in: {}", built.join(", "));

  for identity in devices(&settings) {
    let floats: Vec<String> = identity.floats.iter().map(ToString::to_string).collect();
    let fingerprint = identity.fingerprint.to_string();
    let fingerprint = fingerprint.get(..16).unwrap_or(&fingerprint);

    println!(
      "  {:<9} {:<24} unified memory: {:<5} floats: {:<20} fingerprint {fingerprint}",
      identity.id,
      identity.name,
      identity.unified_memory,
      floats.join(","),
    );
  }

  let compute = Compute::resolve(Some(DeviceSpec::Auto), &settings)?;
  println!("auto picks: {}", compute.identity().id);

  for precision in Precision::ALL {
    match compute.plan(precision) {
      Ok(plan) => println!(
        "  {precision}: computes in {:?}, loss scale {}",
        plan.compute, plan.loss_scale
      ),
      Err(refused) => println!("  {precision}: refused ({refused})"),
    }
  }

  Ok(())
}
