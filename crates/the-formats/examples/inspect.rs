//! Inspects a weight file of any container without a tensor library: `inspect [PATH]`.
//!
//! With no path it writes a small safetensors file into a temporary folder with this crate's writer and inspects
//! that, so it ends by itself.

use std::collections::BTreeMap;
use std::path::PathBuf;

use the_formats::{Contents, Dtype, TensorView, inspect, safetensors};

/// Inspects the path given, or a file written here, and prints what it holds.
fn main() -> Result<(), Box<dyn std::error::Error>> {
  let scratch = tempfile::tempdir()?;
  let path = if let Some(path) = std::env::args_os().nth(1) {
    PathBuf::from(path)
  } else {
    let path = scratch.path().join("demo.safetensors");
    let (weight, step) = (0.5_f32.to_le_bytes().repeat(6), 7_i64.to_le_bytes());
    let tensors = [
      TensorView {
        name: "linear.weight",
        dtype: Dtype::F32,
        shape: &[2, 3],
        bytes: &weight,
      },
      TensorView {
        name: "step",
        dtype: Dtype::I64,
        shape: &[],
        bytes: &step,
      },
    ];
    let metadata = BTreeMap::from([("producer".to_owned(), "the-formats example".to_owned())]);
    safetensors::write(std::fs::File::create(&path)?, &tensors, &metadata)?;

    path
  };

  let contents = inspect(&path)?;
  print(&path, &contents);

  Ok(())
}

/// Prints the container, the metadata, the tensors or zip entries, and the graph.
fn print(path: &std::path::Path, contents: &Contents) {
  println!("{}: {}", path.display(), contents.format.name());
  for (key, value) in &contents.metadata {
    println!("  meta    {key} = {value}");
  }

  for tensor in &contents.tensors {
    let id = tensor.param_id.map_or_else(String::new, |id| format!("  id {id}"));
    println!(
      "  tensor  {:<28} {:<6} {:<14} {:>10} B at {}{id}",
      tensor.name,
      tensor.dtype,
      format!("{:?}", tensor.shape),
      tensor.len,
      tensor.offset
    );
  }

  for entry in &contents.entries {
    let how = if entry.compressed { "compressed" } else { "stored" };
    println!(
      "  entry   {:<36} {:>10} B at {:<8} {how}",
      entry.name, entry.len, entry.offset
    );
  }

  if let Some(graph) = &contents.graph {
    println!(
      "  graph   `{}` by {}: opset {}, IR {}, {} nodes, {} initializers",
      graph.name, graph.producer, graph.opset, graph.ir_version, graph.nodes, graph.initializers
    );
    for value in graph
      .inputs
      .iter()
      .map(|value| ("input ", value))
      .chain(graph.outputs.iter().map(|value| ("output", value)))
    {
      println!("  {}  {} {} {:?}", value.0, value.1.name, value.1.dtype, value.1.dims);
    }

    let operators: Vec<String> = graph
      .operators
      .iter()
      .map(|(op, count)| format!("{op} x{count}"))
      .collect();
    println!("  ops     {}", operators.join(", "));
  }
}
