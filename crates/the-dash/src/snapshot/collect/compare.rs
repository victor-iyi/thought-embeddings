//! The Compare page's and the Run page's comparisons: each run against its base arm's run, the recipe paths that
//! differ, and the paired intervals against the first run of each gallery.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{Reader, encode, parse};
use crate::api::ScoreRole;
use crate::error::DashError;

impl Reader<'_> {
  /// Each run against the base arm's run of the same experiment, dataset, fold and seed, which the Run page asks for.
  pub(super) async fn diffs(&mut self, rows: &[Value]) -> Result<(), DashError> {
    for row in rows {
      let base = rows.iter().find(|other| {
        other["key"] != row["key"]
          && other["arm"] == "base"
          && ["experiment", "dataset", "held_out", "seed"]
            .iter()
            .all(|field| other[*field] == row[*field])
      });

      if let (Some(base), Some(key)) = (base, row["key"].as_str()) {
        self
          .maybe_keep(&format!("diff?runs={},{key}", base["key"].as_str().unwrap_or_default()))
          .await?;
      }
    }

    Ok(())
  }

  /// What the Compare page asks for the runs it is opened on, in the order named, with its default metric: the recipe
  /// paths that differ, and each run's paired interval against the first run of its gallery key, for every label and
  /// role.
  pub(super) async fn compare(&mut self, runs: &[String]) -> Result<(), DashError> {
    if runs.len() < 2 {
      return Ok(());
    }

    let diff = format!("diff?runs={}", runs.join(","));

    // The first pass over the whole selection and the pairs inside it can name the same runs.
    if !self.compared.insert(diff.clone()) {
      return Ok(());
    }

    self.maybe_keep(&diff).await?;

    for role in [ScoreRole::Validation, ScoreRole::HeldOut] {
      let mut by_label: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();

      for key in runs {
        for (label, gallery) in self.galleries(key, role) {
          by_label.entry(label).or_default().push((key.clone(), gallery));
        }
      }

      for (label, entries) in by_label {
        let mut first: BTreeMap<&str, &str> = BTreeMap::new();

        for (key, gallery) in &entries {
          let reference = *first.entry(gallery.as_str()).or_insert(key.as_str());

          if reference != key {
            self
              .maybe_keep(&format!(
                "pair?a={key}&b={reference}&label={}&metric=rank_percentile&role={role}",
                encode(&label)
              ))
              .await?;
          }
        }
      }
    }

    Ok(())
  }

  /// Each label of a run and the gallery key its rank-percentile metric was scored on, for `role`: the newest
  /// selection card of a label for validation, the report's card for held out.
  fn galleries(&self, key: &str, role: ScoreRole) -> Vec<(String, String)> {
    let cards: Vec<(String, Value)> = if role == ScoreRole::HeldOut {
      self
        .answers
        .get(&format!("runs/{key}/report"))
        .filter(|answer| answer.status == 200)
        .map(|answer| parse(&answer.body))
        .and_then(|report| {
          let cards = report["cards"].as_object()?;

          Some(
            cards
              .iter()
              .map(|(label, sent)| (label.clone(), sent["card"].clone()))
              .collect(),
          )
        })
        .unwrap_or_default()
    } else {
      let mut newest: BTreeMap<String, Value> = BTreeMap::new();
      let selection = self
        .answers
        .get(&format!("runs/{key}/cards?purpose=selection"))
        .map_or(Value::Null, |answer| parse(&answer.body));

      for sent in selection["cards"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|sent| sent["lost"] != true)
      {
        if let Some(label) = sent["label"].as_str() {
          newest.insert(label.to_owned(), sent["card"].clone());
        }
      }

      newest.into_iter().collect()
    };

    cards
      .into_iter()
      .filter_map(|(label, card)| {
        let metric = card["metrics"]
          .as_array()?
          .iter()
          .find(|metric| metric["name"]["metric"] == "rank_percentile")?;

        Some((label, metric["basis"]["gallery_key"].as_str()?.to_owned()))
      })
      .collect()
  }
}
