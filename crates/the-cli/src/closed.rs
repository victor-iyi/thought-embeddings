//! The `clap` value parsers of typed flags: one for every closed set of names, so a flag takes a library enum itself,
//! never a copy of it, and one for a device name, which a backend's closed set and an optional index make.

use std::ffi::OsStr;
use std::marker::PhantomData;
use std::str::FromStr;

use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{Arg, Command, Error};
use the::compute::{Backend, ComputeError};
use the::store::Closed;

/// Reads a flag's value as one of `variants`, by the names their [`Closed`] set gives them.
///
/// The help lists the names in the order of `variants`, and a misspelt value gets clap's own error with its
/// suggestion; the type itself is what the command receives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosedParser<T: 'static> {
  /// The variants the flag takes, in the order the help lists them.
  variants: &'static [T],
}

/// A parser over every variant of `T`: `#[arg(long, value_parser = closed::<Format>())]`.
pub(crate) const fn closed<T: Closed>() -> ClosedParser<T> {
  ClosedParser { variants: T::ALL }
}

/// A parser over only `variants` of `T`, for a flag that takes part of a library's set.
pub(crate) const fn one_of<T: Closed>(variants: &'static [T]) -> ClosedParser<T> {
  ClosedParser { variants }
}

impl<T: Closed + Send + Sync> ClosedParser<T> {
  /// The names the flag takes, as clap checks and lists them.
  fn names(&self) -> PossibleValuesParser {
    PossibleValuesParser::new(self.values())
  }

  /// Each name the flag takes, with its variant's doc summary as the help `--help` prints beside it.
  fn values(&self) -> impl Iterator<Item = PossibleValue> + '_ {
    self.variants.iter().map(|&variant| {
      let value = PossibleValue::new(variant.name());
      let help = T::ALL
        .iter()
        .position(|&other| other == variant)
        .and_then(|at| T::HELP.get(at))
        .filter(|help| !help.is_empty());

      match help {
        Some(&help) => value.help(help),
        None => value,
      }
    })
  }
}

impl<T: Closed + Send + Sync> TypedValueParser for ClosedParser<T> {
  type Value = T;

  fn parse_ref(&self, command: &Command, arg: Option<&Arg>, value: &OsStr) -> Result<T, Error> {
    let name = self.names().parse_ref(command, arg, value)?;

    self
      .variants
      .iter()
      .copied()
      .find(|variant| variant.name() == name)
      .ok_or_else(|| Error::new(ErrorKind::InvalidValue).with_cmd(command))
  }

  fn possible_values(&self) -> Option<Box<dyn Iterator<Item = PossibleValue> + '_>> {
    Some(Box::new(self.values()))
  }
}

/// Reads a device name, `auto` or a backend with an optional `:INDEX`, into `T` with `T`'s own [`FromStr`].
///
/// The help lists `auto` and every backend with its doc summary; a name that does not parse gets the library's error,
/// which lists the choices, as clap's refusal of the value.
///
/// # Examples
///
/// `#[arg(long, value_parser = device::<DeviceSpec>())]`; the test
/// `a_device_flag_takes_a_backend_with_or_without_an_index_and_lists_the_backends` shows it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceParser<T>(PhantomData<fn() -> T>);

/// A parser of device names into `T`: [`the::compute::DeviceSpec`], or a recipe's
/// [`DeviceName`](the::train::recipe::DeviceName), which keeps the spelling.
///
/// # Examples
///
/// See [`DeviceParser`].
pub(crate) const fn device<T>() -> DeviceParser<T> {
  DeviceParser(PhantomData)
}

impl<T: FromStr<Err = ComputeError> + Clone + Send + Sync + 'static> TypedValueParser for DeviceParser<T> {
  type Value = T;

  fn parse_ref(&self, command: &Command, arg: Option<&Arg>, value: &OsStr) -> Result<T, Error> {
    let parse = |text: &str| text.parse::<T>();

    parse.parse_ref(command, arg, value)
  }

  fn possible_values(&self) -> Option<Box<dyn Iterator<Item = PossibleValue> + '_>> {
    let auto = PossibleValue::new("auto").help("The first compiled-in backend that reports a device");
    let backends = Backend::ALL.iter().zip(Backend::HELP).map(|(&backend, help)| {
      let indexed = if backend == Backend::Flex {
        String::new()
      } else {
        format!(" `{backend}:N` names its device N.")
      };
      let built = if backend.is_built() {
        ""
      } else {
        " Not compiled into this build."
      };

      PossibleValue::new(backend.name()).help(format!("{help}{indexed}{built}"))
    });

    Some(Box::new(std::iter::once(auto).chain(backends)))
  }
}

#[cfg(test)]
mod tests {
  use clap::Parser;
  use the::compute::DeviceSpec;
  use the::nn::weights::Format;
  use the::store::Closed;

  use super::{closed, device, one_of};

  /// A command with one flag over a whole set and one over part of it.
  #[derive(Debug, Parser)]
  struct Probe {
    /// Every container.
    #[arg(long, value_parser = closed::<Format>())]
    format: Option<Format>,
    /// Two of them.
    #[arg(long, value_parser = one_of(&[Format::Torch, Format::Safetensors]))]
    from: Option<Format>,
    /// A device.
    #[arg(long, value_parser = device::<DeviceSpec>())]
    device: Option<DeviceSpec>,
  }

  #[test]
  fn a_device_flag_takes_a_backend_with_or_without_an_index_and_lists_the_backends() {
    for (text, spec) in [
      ("auto", DeviceSpec::Auto),
      ("flex", DeviceSpec::FLEX),
      ("flex:0", DeviceSpec::FLEX),
    ] {
      let probe = Probe::try_parse_from(["probe", "--device", text]);

      assert_eq!(probe.ok().and_then(|probe| probe.device), Some(spec), "{text}");
    }

    assert!(Probe::try_parse_from(["probe", "--device", "cuda:1"]).is_ok());

    let refused = Probe::try_parse_from(["probe", "--device", "gpu"]).err();
    let refused = refused.map_or_default(|error| error.to_string());

    assert!(refused.contains("'gpu'") && refused.contains("cuda:1"), "{refused}");

    let help = <Probe as clap::CommandFactory>::command()
      .render_long_help()
      .to_string();

    assert!(
      help.contains("auto") && help.contains("metal") && help.contains("cuda:N"),
      "{help}"
    );
  }

  #[test]
  fn a_flag_takes_every_name_of_its_set_and_nothing_else() {
    for format in Format::ALL {
      let probe = Probe::try_parse_from(["probe", "--format", format.name()]);

      assert_eq!(probe.ok().and_then(|probe| probe.format), Some(format));
    }

    assert!(Probe::try_parse_from(["probe", "--format", "BPK"]).is_err());
    assert!(Probe::try_parse_from(["probe", "--format", "pytorch"]).is_err());
  }

  #[test]
  fn a_flag_over_part_of_a_set_refuses_the_rest_and_lists_only_its_part() {
    let probe = Probe::try_parse_from(["probe", "--from", "torch"]);
    assert_eq!(probe.ok().and_then(|probe| probe.from), Some(Format::Torch));

    let refused = Probe::try_parse_from(["probe", "--from", "onnx"])
      .err()
      .map(|error| error.to_string());
    let refused = refused.unwrap_or_default();

    assert!(refused.contains("[possible values: torch, safetensors]"), "{refused}");
  }

  #[test]
  fn the_long_help_prints_each_value_with_its_doc_summary() {
    let help = <Probe as clap::CommandFactory>::command()
      .render_long_help()
      .to_string();
    let first = Format::HELP
      .iter()
      .find(|help| !help.is_empty())
      .copied()
      .unwrap_or_default();

    assert!(!first.is_empty(), "the container formats carry doc comments");
    assert!(help.contains(first), "{help}");
  }
}
