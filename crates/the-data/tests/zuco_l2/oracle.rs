//! An independent implementation of the digest specification, shared by the digest, frame and engine tests.

use std::collections::BTreeMap;

use the_adapter::mat::Value;
use the_adapter::parity::{Digest, PatternDigest};

/// The digest specification applied to a value tree directly: the oracle the L2 digest must agree with. Each
/// pattern has its hasher and the count of values fed to it.
#[derive(Default)]
pub(super) struct Oracle(BTreeMap<String, (blake3::Hasher, u64)>);

impl Oracle {
  /// Feeds `parts`, one after another, to `pattern`'s hasher as one value.
  fn feed(&mut self, pattern: String, parts: &[&[u8]]) {
    let entry = self.0.entry(pattern).or_default();

    for part in parts {
      entry.0.update(part);
    }

    entry.1 += 1;
  }

  /// Feeds `value`, whose path pattern is `path`, and everything inside it, depth-first.
  fn visit(&mut self, value: &Value, path: &str) {
    let tag = |name: &str| [(name.len() as u64).to_le_bytes().to_vec(), name.as_bytes().to_vec()].concat();

    let dims_record = |dims: &[u32]| {
      let mut out = (dims.len() as u64).to_le_bytes().to_vec();

      for &d in dims {
        out.extend(u64::from(d).to_le_bytes());
      }

      out
    };

    let Some(dims) = value.dims() else {
      self.feed(
        path.to_owned(),
        &[&tag("empty"), &dims_record(&the_data::zuco::EMPTY_DIMS)],
      );

      return;
    };

    if value.numel() == 0 {
      self.feed(path.to_owned(), &[&tag("empty"), &dims_record(dims)]);
      return;
    }

    match value {
      Value::Struct(s) => {
        self.feed(format!("{path}#dims"), &[&dims_record(dims)]);

        for element in s.elements() {
          for (name, item) in s.fields.iter().zip(element) {
            self.visit(item, &format!("{path}.{name}"));
          }
        }
      }
      Value::Cell(c) => {
        self.feed(format!("{path}#dims"), &[&dims_record(dims)]);

        for item in &c.items {
          self.visit(item, &format!("{path}{{}}"));
        }
      }
      Value::Char(c) => {
        let utf8 = c.text().into_bytes();

        self.feed(
          path.to_owned(),
          &[
            &tag("char"),
            &dims_record(dims),
            &(utf8.len() as u64).to_le_bytes(),
            &utf8,
          ],
        );
      }
      Value::Logical(l) => {
        let bytes: Vec<u8> = l.data.iter().map(|&b| u8::from(b)).collect();
        self.feed(path.to_owned(), &[&tag("logical"), &dims_record(dims), &bytes]);
      }
      Value::Numeric(n) => {
        let imag = n.imag.as_ref().map_or(&[][..], |(_, d)| d.as_bytes());

        self.feed(
          path.to_owned(),
          &[&tag(n.class().name()), &dims_record(dims), n.real.as_bytes(), imag],
        );
      }
      Value::Empty => unreachable!("handled above"),
    }
  }

  /// The digest of a file whose `sentenceData` is `value`.
  pub(super) fn digest(value: &Value) -> Digest {
    let mut oracle = Self::default();
    oracle.visit(value, "sentenceData");

    oracle
      .0
      .into_iter()
      .map(|(name, (hasher, count))| {
        (
          name,
          PatternDigest {
            blake3: the_store::Key::from(hasher.finalize()),
            count,
          },
        )
      })
      .collect()
  }
}
