//! [`Provider`]: what the hosts hand to training, so a run reads text targets without depending on this crate.

use serde_json::Value;
use the_compute::{Backend, Compute, DeviceSpec, Settings};
use the_hub::{ModelEntry, Registry};
use the_store::{BoxError, Cancel, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
use the_view::View;

use crate::TextError;
use crate::encoder::spec;
use crate::pieces::pieces_keyed;
use crate::targets::targets_keyed;
use crate::tokens::Texts;

/// The text provider of the hosts: a registry, and the runtime settings targets are computed under.
///
/// Targets are always computed on Flex in f32, whatever device the host trains on: their key leaves the device out.
/// [`Provider::with_compute`] passes the host's own runtime settings; without it the runtime's tuning state is under
/// the store's local `compute` area, as the hosts set it up.
#[derive(Debug)]
pub struct Provider {
  /// The models a run may name.
  registry: Registry,
  /// The host's device, whose runtime settings Flex is resolved under.
  compute: Option<Compute>,
}

impl Provider {
  /// A provider over `registry`.
  #[must_use]
  pub const fn new(registry: Registry) -> Self {
    Self {
      registry,
      compute: None,
    }
  }

  /// The same provider, computing targets on Flex under `compute`'s runtime settings; `compute` itself is used
  /// only when it is Flex.
  #[must_use]
  pub fn with_compute(mut self, compute: Compute) -> Self {
    self.compute = Some(compute);

    self
  }

  /// The registry.
  #[must_use]
  pub const fn registry(&self) -> &Registry {
    &self.registry
  }

  /// The entry called `model`.
  fn entry(&self, model: &str) -> Result<&ModelEntry, TextError> {
    Ok(self.registry.get(model)?)
  }

  /// The device targets are computed on: Flex, under the host's runtime settings when it gave them.
  fn compute(&self, store: &Store) -> Result<Compute, TextError> {
    match &self.compute {
      Some(compute) if compute.identity().id.backend == Backend::Flex => Ok(compute.clone()),
      // The runtime accepts a second resolve under the settings it was set up with.
      Some(compute) => Ok(Compute::resolve(Some(DeviceSpec::FLEX), compute.settings())?),
      None => Ok(Compute::resolve(
        Some(DeviceSpec::FLEX),
        &Settings::in_dir(store.local(the_store::Area::Compute)?),
      )?),
    }
  }

  /// Builds (or finds) the targets and the piece counts of `view` at `level` under `model`.
  ///
  /// # Errors
  ///
  /// The errors of [`targets`](fn@crate::targets) and [`pieces`](fn@crate::pieces), and [`TextError::Hub`] for an
  /// unknown model.
  pub fn handle(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    cancel: &Cancel,
  ) -> Result<TextHandle, TextError> {
    let entry = self.entry(model)?;
    let compute = self.compute(store)?;

    // The dataset's texts are copied out of the view once, for both artifacts.
    let texts = Texts::of_view(view, level);
    let digest = texts.digest()?;
    let stored = targets_keyed(store, entry, &texts, digest, level, &compute, cancel)?;

    let pieces = if entry.source.file("tokenizer.json").is_some() {
      Some(
        pieces_keyed(store, entry, &texts, digest, level, cancel)?
          .artifact
          .key(),
      )
    } else {
      None
    };

    Ok(TextHandle {
      targets: stored.key(),
      vectors: stored.vectors(),
      dim: stored.dim,
      pieces,
      card: stored.card()?,
      spec: spec(entry)?,
    })
  }
}

impl Provider {
  /// Builds (or finds) the word targets of `view`'s words under `model`, read at hidden layer `layer`
  /// ([`word_targets`](fn@crate::word_targets)), and the words' piece counts.
  ///
  /// # Errors
  ///
  /// The errors of [`word_targets`](fn@crate::word_targets) and [`pieces`](fn@crate::pieces), and
  /// [`TextError::Hub`] for an unknown model.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_store::{Cancel, Store};
  /// use the_text::Provider;
  /// use the_view::View;
  ///
  /// fn layer_six(provider: &Provider, store: &Store, view: &View) -> Result<usize, the_text::TextError> {
  ///   Ok(provider.word_handle(store, view, "e5-base-v2", 6, &Cancel::new())?.dim)
  /// }
  /// ```
  pub fn word_handle(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    layer: usize,
    cancel: &Cancel,
  ) -> Result<TextHandle, TextError> {
    let entry = self.entry(model)?;
    let compute = self.compute(store)?;
    let texts = Texts::of_view(view, TextLevel::Word);
    let stored = crate::words::word_targets(store, entry, &texts, layer, &compute, cancel)?;

    let pieces = if entry.source.file("tokenizer.json").is_some() {
      Some(
        pieces_keyed(store, entry, &texts, texts.digest()?, TextLevel::Word, cancel)?
          .artifact
          .key(),
      )
    } else {
      None
    };

    Ok(TextHandle {
      targets: stored.key(),
      vectors: stored.vectors(),
      dim: stored.dim,
      pieces,
      card: stored.card()?,
      spec: spec(entry)?,
    })
  }
}

impl TextProvider for Provider {
  fn spec(&self, model: &str) -> Result<Value, BoxError> {
    Ok(spec(self.entry(model)?)?)
  }

  fn resolve(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    level: TextLevel,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    Ok(self.handle(store, view, model, level, cancel)?)
  }

  fn resolve_words(
    &self,
    store: &Store,
    view: &View,
    model: &str,
    layer: usize,
    cancel: &Cancel,
  ) -> Result<TextHandle, BoxError> {
    Ok(self.word_handle(store, view, model, layer, cancel)?)
  }
}
