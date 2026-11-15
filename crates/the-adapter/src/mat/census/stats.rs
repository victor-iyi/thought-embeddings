//! What a census records about one path pattern.

use std::collections::BTreeMap;

use serde::Serialize;

/// The smallest and largest size seen in each dimension, for one number of dims.
///
/// Each dimension is tracked on its own, so `min` and `max` need not be dims any one value had.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{Census, Data, DimsRange, Numeric, Value};
///
/// let mut census = Census::new();
/// let root = census.root("samples");
///
/// for dims in [[3, 1], [1, 5]] {
///   let values = Data::F64(vec![0.0; (dims[0] * dims[1]) as usize]);
///   census.record(root, &Value::Numeric(Numeric::new(dims, values)));
/// }
///
/// // Two-dimensional values were seen, from 1 to 3 rows and from 1 to 5 columns; none was 3 x 5.
/// let range = DimsRange { min: vec![1, 1], max: vec![3, 5] };
/// assert_eq!(census.paths()[root as usize].dims.get(&2), Some(&range));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DimsRange {
  /// Per-dimension minimum.
  pub min: Vec<u32>,
  /// Per-dimension maximum.
  pub max: Vec<u32>,
}

/// Everything recorded about one path pattern.
///
/// # Examples
///
/// Two struct elements, of which the second lacks the field `rate`:
///
/// ```
/// use the_adapter::mat::{Census, Data, Dims, Numeric, Struct, Value};
///
/// let element = |fields: &[&str]| {
///   Value::Struct(Struct {
///     dims: Dims::row(1),
///     fields: fields.iter().map(|&field| field.to_owned()).collect(),
///     values: fields.iter().map(|_| Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::NAN])))).collect(),
///   })
/// };
///
/// let mut census = Census::new();
/// let root = census.root("trial");
/// census.walk(root, &element(&["id", "rate"]));
/// census.walk(root, &element(&["id"]));
/// // The fields that are missing are counted when the census is finished.
/// census.finish();
///
/// let rate = census.child(root, "rate");
/// let stats = &census.paths()[rate as usize];
/// assert_eq!(stats.pattern, "trial.rate");
/// assert_eq!((stats.present, stats.missing, stats.nan, stats.with_nan), (1, 1, 1, 1));
/// assert_eq!(stats.classes.get("double/miDOUBLE"), Some(&1));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PathStats {
  /// The pattern, such as `trials.channel.label`.
  pub pattern: String,
  /// Values with at least one element.
  pub present: u64,
  /// Values of a class with zero elements (a `0 x 0` double, `''`, an empty cell).
  pub zero: u64,
  /// Zero-byte `[]` values (no class at all).
  pub empty: u64,
  /// Struct elements of the parent pattern that lack this field.
  pub missing: u64,
  /// NaN values (real and imaginary parts counted separately).
  pub nan: u64,
  /// Values holding at least one NaN.
  pub with_nan: u64,
  /// Char values holding a code unit above 0x7F.
  pub non_ascii: u64,
  /// Char values holding U+FFFD, the replacement character.
  pub replacement: u64,
  /// Values per `class/storage` (`double/miUINT8`, `char/miUTF8`, `struct`, `empty`, ...).
  pub classes: BTreeMap<String, u64>,
  /// Dims ranges per number of dims.
  pub dims: BTreeMap<usize, DimsRange>,
}
