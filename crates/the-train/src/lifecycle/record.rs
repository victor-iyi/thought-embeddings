//! The end of a run: the end state with the best riding along, the `frozen` and `end` lines in the last segment, and
//! the record (`train.run`) with its lineage.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};

use rayon::prelude::*;
use serde_json::{Map, Value, json};
use the_runs::RunsError;
use the_runs::artifacts::{RunParts, publish_run, read_json};
use the_runs::event::{Best, Event, Line, Why};
use the_runs::live::State;
use the_runs::pins;
use the_runs::segment::chain::Link;
use the_runs::segment::{EVENTS, SEGMENT_JSON, SegmentFile, lost_path};
use the_store::{Artifact, Blob, Key, Recipe};

use super::attempt::Attempt;
use super::seal::keep;
use super::{FinishedRun, LAST_UPLOAD, LifecycleError, Supersession, finished};
use crate::error::TrainError;
use crate::recipe::RecipeError;

impl Attempt<'_> {
  /// Freezes selection, publishes the end state and the last segment, then the record once no push has lost; moves
  /// the pins and hands the record to the uploader.
  ///
  /// # Errors
  ///
  /// The errors of the seal and of the record.
  pub(super) fn finish(&mut self) -> Result<Result<FinishedRun, Supersession>, TrainError> {
    let (state, best) = self.publish_states(Why::End)?;

    let frozen = match (self.selection.best(), self.selection.best_state()) {
      (Some(best), Some(state)) => Best { unit: best.unit, state },
      _ => Best {
        unit: self.unit,
        state: state.manifest.key,
      },
    };
    let packed = self.program()?.packed();

    self.sink.emit(
      self.unit,
      Event::Frozen {
        best: frozen,
        packed_before_selection: packed,
      },
    )?;
    self.sink.emit(
      self.unit,
      Event::End {
        state: State::Finished,
        run: Some(self.key),
        output: None,
        error: None,
      },
    )?;
    self.seal_segment(Why::End, &state, best.as_ref())?;

    // Nothing wrong can be published: a segment the tier holds another copy of stops the run before its record.
    let _idle = self.uploader.settle(LAST_UPLOAD);

    if let Some(lost) = self.superseded() {
      return Ok(Err(lost));
    }

    let record = self.publish_record(&state, frozen.state)?;

    pins::finished(&self.life.store, &self.key)?;
    self.uploader.finish(self.key, None);
    tracing::info!(run = %self.key, unit = self.unit, "train run finished");

    Ok(Ok(finished(self.key, record)))
  }

  /// Publishes `train.run`: the selected weights, the last state when the exec settings keep it, the whole log, the
  /// card with its lineage, and `selection.json`.
  ///
  /// # Errors
  ///
  /// [`LifecycleError::MissingState`] or [`LifecycleError::MissingSegment`] for what the store cannot give,
  /// [`LifecycleError::RecipeToml`] for a recipe TOML cannot write, and the store's errors.
  fn publish_record(&self, last: &Artifact, selected: Key) -> Result<Artifact, TrainError> {
    let selected = if selected == last.manifest.key {
      last.clone()
    } else {
      self
        .reading
        .get(&selected)?
        .ok_or(LifecycleError::MissingState(selected))?
    };

    let keys: Vec<Key> = self
      .chain
      .links
      .iter()
      .map(|link| link.key)
      .chain(self.sealed.iter().map(|sealed| sealed.key))
      .collect();

    // Each read verifies the segment's files (and may fetch them from the tier); collected in chain order.
    let reading = &self.reading;
    let segments = keys
      .par_iter()
      .map(|key| match reading.get(key) {
        Ok(Some(segment)) => Ok(segment),
        Ok(None) => Err(TrainError::from(LifecycleError::MissingSegment(*key))),
        Err(error) => Err(error.into()),
      })
      .collect::<Result<Vec<_>, _>>()?;

    let kept = keep(self.life.exec.checkpoint.keep) != the_runs::pins::Keep::Best;
    let card = self.record_card(&selected, &segments)?;
    let selection = self.selection.record()?;
    let recipe_toml = recipe_toml(&self.id.recipe)?;

    let (record, _) = publish_run(
      &self.life.store,
      &self.id.recipe,
      RunParts {
        card: &card,
        recipe_toml: &recipe_toml,
        selected: &selected,
        last: kept.then_some(last),
        files: &[],
        selection: &selection,
        segments: &segments,
      },
    )?;

    Ok(record)
  }

  /// The record's card: the run's card, what this attempt was, the selected state, and the lineage of `segments`
  /// (the chain's, in order).
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] for a segment file that does not read.
  fn record_card(&self, selected: &Artifact, segments: &[Artifact]) -> Result<Value, TrainError> {
    let mut card = match &self.id.card {
      Value::Object(object) => object.clone(),
      _ => Map::new(),
    };

    let lineage = self.lineage();
    let lost_units = self.lost_units(segments)?;
    let best = self.selection.best();

    let fields = [
      ("run", json!(self.key)),
      ("inputs", json!(self.id.bill)),
      (
        "units",
        json!({ "unit": self.id.open.unit, "done": self.unit, "total": self.total }),
      ),
      (
        "attempt",
        json!({ "number": self.joined.attempt.number, "id": self.joined.attempt.id }),
      ),
      ("started_unix_ms", json!(self.started_unix_ms)),
      ("selection", json!(self.selection.best_metric())),
      (
        "selected",
        json!({ "state": selected.manifest.key, "output": selected.manifest.output, "unit": best.map(|best| best.unit) }),
      ),
      ("stopped_early", json!(self.early)),
      ("lost_units", json!(lost_units)),
      ("pauses", json!(lineage.pauses)),
      ("lineage", lineage.json),
    ];

    for (name, value) in fields {
      card.insert(name.to_owned(), value);
    }

    Ok(Value::Object(card))
  }

  /// The units done again over every attempt: the sum of what each attempt's `resume` line said it would do again,
  /// read from `segments`, this attempt's own included.
  ///
  /// An attempt's `resume` line opens its first segment, or, when it sealed none, a lost tail a later segment keeps.
  /// Only those files are read, and an events file only through its opening lines; this attempt's own count is
  /// `joined`'s, so its own segments are read only for the tails they keep.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] for a segment file that does not read.
  fn lost_units(&self, segments: &[Artifact]) -> Result<u64, TrainError> {
    let links = &self.chain.links;

    // The chain parsed every `segment.json` but those of links the tier shadows: only those are read here.
    let shadowed = links
      .par_iter()
      .zip(segments)
      .map(|(link, segment)| match link.segment {
        Some(_) => Ok(None),
        None => read_json::<SegmentFile>(segment, SEGMENT_JSON).map(Some),
      })
      .collect::<Result<Vec<_>, _>>()?;
    let walk = earlier(links, |index, link| {
      link
        .segment
        .as_ref()
        .or_else(|| shadowed.get(index).and_then(Option::as_ref))
    });

    // The files to read: each earlier attempt's first segment's events, and every kept tail.
    let mut reads: Vec<(&Artifact, String, bool)> = Vec::new();

    for step in &walk {
      let Some(segment) = segments.get(step.index) else {
        continue;
      };

      if step.opens {
        reads.push((segment, EVENTS.to_owned(), true));
      }

      reads.extend(step.file.lost.iter().map(|&number| (segment, lost_path(number), false)));
    }

    for (sealed, segment) in self.sealed.iter().zip(segments.iter().skip(links.len())) {
      reads.extend(sealed.lost.iter().map(|&number| (segment, lost_path(number), false)));
    }

    let found = reads
      .par_iter()
      .map(|(segment, name, opening)| resumes(segment, name, *opening))
      .collect::<Result<Vec<_>, _>>()?;

    // One count per attempt: a line read twice (a tail kept by two segments) counts once.
    let mut by_attempt: BTreeMap<u32, u64> = found.into_iter().flatten().collect();
    by_attempt
      .entry(self.joined.attempt.number)
      .or_insert(self.joined.lost_units);

    Ok(by_attempt.values().sum())
  }

  /// Every segment and state with its output hash, every attempt with what it restored, every fork, and the count
  /// of pauses.
  fn lineage(&self) -> Lineage {
    let mut segments = Vec::new();
    let mut attempts: Vec<Value> = Vec::new();
    let mut pauses = 0_u64;

    // Earlier attempts, each named once, by its first segment.
    for Earlier { link, file, opens, .. } in earlier(&self.chain.links, |_, link| link.segment.as_ref()) {
      if opens {
        attempts.push(json!(file.attempt));
      }

      pauses += u64::from(file.why == Why::Pause);
      segments.push(json!({
        "ordinal": link.ordinal,
        "segment": link.key,
        "output": link.output,
        "attempt": file.attempt.number,
        "state": file.state,
        "best": file.best,
        "why": file.why,
      }));
    }

    attempts.push(json!(self.joined.attempt));

    for sealed in &self.sealed {
      pauses += u64::from(sealed.why == Why::Pause);

      let reference = |(key, output, unit): (Key, Key, u64)| json!({ "key": key, "output": output, "unit": unit });
      segments.push(json!({
        "ordinal": sealed.ordinal,
        "segment": sealed.key,
        "output": sealed.output,
        "attempt": self.joined.attempt.number,
        "state": reference(sealed.state),
        "best": sealed.best.map(reference),
        "why": sealed.why,
      }));
    }

    let forks: Vec<Value> = self
      .chain
      .forks
      .iter()
      .map(|fork| json!({ "ordinal": fork.ordinal, "segment": fork.key, "named": fork.named, "held": fork.held }))
      .collect();

    Lineage {
      json: json!({ "segments": segments, "attempts": attempts, "forks": forks }),
      pauses,
    }
  }
}

/// A run's lineage as the record's card writes it.
struct Lineage {
  /// The `lineage` object.
  json: Value,
  /// Segments sealed by a pause.
  pauses: u64,
}

/// One earlier segment of the chain, as the record walks it.
struct Earlier<'s> {
  /// Its place in the chain's links.
  index: usize,
  /// The link.
  link: &'s Link,
  /// Its `segment.json`.
  file: &'s SegmentFile,
  /// Whether it is the first segment its attempt sealed.
  opens: bool,
}

/// The links whose `segment.json` `file_of` gives, in chain order, each marked when it opens its attempt: a link whose
/// attempt differs from the one before is that attempt's first.
fn earlier<'s>(links: &'s [Link], file_of: impl Fn(usize, &'s Link) -> Option<&'s SegmentFile>) -> Vec<Earlier<'s>> {
  let mut previous = None;

  links
    .iter()
    .enumerate()
    .filter_map(|(index, link)| {
      let file = file_of(index, link)?;
      let opens = previous != Some(file.attempt.number);
      previous = Some(file.attempt.number);

      Some(Earlier {
        index,
        link,
        file,
        opens,
      })
    })
    .collect()
}

/// The `resume` lines of `segment`'s compressed file `name` as (attempt, units it does again); with `opening`, only
/// among the `open` and `resume` lines that start the file. Nothing when the segment holds no such file.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] for a file that does not read.
fn resumes(segment: &Artifact, name: &str, opening: bool) -> Result<Vec<(u32, u64)>, TrainError> {
  if !segment.manifest.files.iter().any(|file| file.path == name) {
    return Ok(Vec::new());
  }

  let path = segment.path(name)?;
  let io = |source: std::io::Error| RunsError::Io {
    path: path.clone(),
    source,
  };

  // Streamed: an events file is read only as far as its opening lines.
  let mut found = Vec::new();

  for row in BufReader::new(Blob::open(&path)?).lines() {
    let row = row.map_err(io)?;

    if row.trim().is_empty() {
      continue;
    }

    let line = Line::parse(&row).map_err(|source| RunsError::Json {
      path: path.clone(),
      source,
    })?;

    match line.map(|line| line.event) {
      Some(Event::Resume {
        attempt, lost_units, ..
      }) => found.push((attempt, lost_units)),
      Some(Event::Open(_)) => {}
      _ if opening => break,
      _ => {}
    }
  }

  Ok(found)
}

/// The run's keyed recipe as `recipe.toml`: its parameters, canonical, with every unset (`null`) field left out,
/// since TOML has no null.
///
/// # Errors
///
/// [`LifecycleError::RecipeToml`] when they cannot be written as TOML (a `null` inside an array, a top level that is
/// not a table).
fn recipe_toml(recipe: &Recipe) -> Result<String, LifecycleError> {
  crate::recipe::toml_text(&recipe.params).map_err(|error| match error {
    RecipeError::Unwritable(reason) => LifecycleError::RecipeToml(reason),
    other => LifecycleError::RecipeToml(other.to_string()),
  })
}
