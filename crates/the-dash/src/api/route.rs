//! The `GET /api/...` routes, read once from a request's path: every place that dispatches matches on the route.

/// A recording as a path names it: `data/{dataset}/{recording}`, resolved by the route's handler.
///
/// # Examples
///
/// Crate-private: the route test `every_path_the_api_serves_reads_as_its_route_and_no_other_does` reads one from
/// `data/ds/rec/wave`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recording<'a> {
  /// The dataset's id.
  pub(crate) dataset: &'a str,
  /// The recording's id within it.
  pub(crate) recording: &'a str,
}

/// A `GET /api/...` route; a run or an artifact is named as the path names it, and resolved by the route's handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ApiRoute<'a> {
  /// `meta`.
  Meta,
  /// `now`.
  Now,
  /// `runs`.
  Runs,
  /// `runs/{id}`.
  Run(&'a str),
  /// `runs/{id}/series`.
  RunSeries(&'a str),
  /// `runs/{id}/system`.
  RunSystem(&'a str),
  /// `runs/{id}/cards`.
  RunCards(&'a str),
  /// `runs/{id}/report`.
  RunReport(&'a str),
  /// `runs/{id}/events`.
  RunEvents(&'a str),
  /// `runs/{id}/lineage`.
  RunLineage(&'a str),
  /// `runs/{id}/verify`.
  RunVerify(&'a str),
  /// `runs/{id}/export`.
  RunExport(&'a str),
  /// `diff`.
  Diff,
  /// `pair`.
  Pair,
  /// `matrix`.
  Matrix,
  /// `devices`.
  Devices,
  /// `models`.
  Models,
  /// `library`.
  Library,
  /// `store`.
  Store,
  /// `artifacts/{key}`.
  Artifact(&'a str),
  /// `artifacts/{key}/peek`.
  ArtifactPeek(&'a str),
  /// `data`.
  Data,
  /// `data/{dataset}/{recording}`.
  DataRecording(Recording<'a>),
  /// `data/{dataset}/{recording}/events`.
  DataEvents(Recording<'a>),
  /// `data/{dataset}/{recording}/wave`.
  DataWave(Recording<'a>),
  /// `data/{dataset}/{recording}/spectrogram`.
  DataSpectrogram(Recording<'a>),
  /// `data/{dataset}/{recording}/bands`.
  DataBands(Recording<'a>),
  /// `space`.
  SpaceIndex,
  /// `space/compare`.
  SpaceCompare,
  /// `space/{run}`.
  Space(&'a str),
  /// `space/{run}/points`.
  SpacePoints(&'a str),
  /// `space/{run}/neighbours`.
  SpaceNeighbours(&'a str),
  /// `space/{run}/report`.
  SpaceReport(&'a str),
  /// `ops/options`.
  OpsOptions,
  /// `ops/command`.
  OpsCommand,
  /// `jobs`.
  Jobs,
  /// `jobs/{id}`.
  Job(&'a str),
  /// `jobs/{id}/log`.
  JobLog(&'a str),
}

impl<'a> ApiRoute<'a> {
  /// The route of `path`, the segments after `api`; `None` for a path the API does not serve. A static segment is
  /// matched before a name in its place: `space/compare` is the comparison, never a run called `compare`.
  pub(crate) fn parse(path: &[&'a str]) -> Option<Self> {
    let recording = |dataset, recording| Recording { dataset, recording };

    Some(match *path {
      ["meta"] => Self::Meta,
      ["now"] => Self::Now,
      ["runs"] => Self::Runs,
      ["runs", id] => Self::Run(id),
      ["runs", id, "series"] => Self::RunSeries(id),
      ["runs", id, "system"] => Self::RunSystem(id),
      ["runs", id, "cards"] => Self::RunCards(id),
      ["runs", id, "report"] => Self::RunReport(id),
      ["runs", id, "events"] => Self::RunEvents(id),
      ["runs", id, "lineage"] => Self::RunLineage(id),
      ["runs", id, "verify"] => Self::RunVerify(id),
      ["runs", id, "export"] => Self::RunExport(id),
      ["diff"] => Self::Diff,
      ["pair"] => Self::Pair,
      ["matrix"] => Self::Matrix,
      ["devices"] => Self::Devices,
      ["models"] => Self::Models,
      ["library"] => Self::Library,
      ["store"] => Self::Store,
      ["artifacts", key] => Self::Artifact(key),
      ["artifacts", key, "peek"] => Self::ArtifactPeek(key),
      ["data"] => Self::Data,
      ["data", dataset, id] => Self::DataRecording(recording(dataset, id)),
      ["data", dataset, id, "events"] => Self::DataEvents(recording(dataset, id)),
      ["data", dataset, id, "wave"] => Self::DataWave(recording(dataset, id)),
      ["data", dataset, id, "spectrogram"] => Self::DataSpectrogram(recording(dataset, id)),
      ["data", dataset, id, "bands"] => Self::DataBands(recording(dataset, id)),
      ["space"] => Self::SpaceIndex,
      ["space", "compare"] => Self::SpaceCompare,
      ["space", "compare", ..] => return None,
      ["space", run] => Self::Space(run),
      ["space", run, "points"] => Self::SpacePoints(run),
      ["space", run, "neighbours"] => Self::SpaceNeighbours(run),
      ["space", run, "report"] => Self::SpaceReport(run),
      ["ops", "options"] => Self::OpsOptions,
      ["ops", "command"] => Self::OpsCommand,
      ["jobs"] => Self::Jobs,
      ["jobs", id] => Self::Job(id),
      ["jobs", id, "log"] => Self::JobLog(id),
      _ => return None,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::{ApiRoute, Recording};

  #[test]
  fn every_path_the_api_serves_reads_as_its_route_and_no_other_does() {
    assert_eq!(ApiRoute::parse(&["meta"]), Some(ApiRoute::Meta));
    assert_eq!(ApiRoute::parse(&["runs", "a"]), Some(ApiRoute::Run("a")));
    assert_eq!(
      ApiRoute::parse(&["runs", "a", "series"]),
      Some(ApiRoute::RunSeries("a"))
    );
    assert_eq!(
      ApiRoute::parse(&["runs", "a", "export"]),
      Some(ApiRoute::RunExport("a"))
    );
    assert_eq!(ApiRoute::parse(&["artifacts", "k"]), Some(ApiRoute::Artifact("k")));
    assert_eq!(ApiRoute::parse(&["ops", "options"]), Some(ApiRoute::OpsOptions));
    assert_eq!(ApiRoute::parse(&["ops", "command"]), Some(ApiRoute::OpsCommand));
    assert_eq!(ApiRoute::parse(&["jobs", "j1", "log"]), Some(ApiRoute::JobLog("j1")));

    for unknown in [
      &[][..],
      &["report"],
      &["runs", "a", "nothing"],
      &["runs", "a", "series", "more"],
      &["artifacts"],
      &["ops"],
      &["jobs", "j1", "pause"],
    ] {
      assert_eq!(ApiRoute::parse(unknown), None, "{unknown:?}");
    }
  }

  #[test]
  fn every_data_space_and_peek_path_reads_as_its_route_with_its_names() {
    let at = Recording {
      dataset: "ds",
      recording: "rec",
    };

    for (path, route) in [
      (&["data"][..], ApiRoute::Data),
      (&["data", "ds", "rec"], ApiRoute::DataRecording(at)),
      (&["data", "ds", "rec", "events"], ApiRoute::DataEvents(at)),
      (&["data", "ds", "rec", "wave"], ApiRoute::DataWave(at)),
      (&["data", "ds", "rec", "spectrogram"], ApiRoute::DataSpectrogram(at)),
      (&["data", "ds", "rec", "bands"], ApiRoute::DataBands(at)),
      (&["space"], ApiRoute::SpaceIndex),
      (&["space", "compare"], ApiRoute::SpaceCompare),
      (&["space", "r1"], ApiRoute::Space("r1")),
      (&["space", "r1", "points"], ApiRoute::SpacePoints("r1")),
      (&["space", "r1", "neighbours"], ApiRoute::SpaceNeighbours("r1")),
      (&["space", "r1", "report"], ApiRoute::SpaceReport("r1")),
      (&["artifacts", "k", "peek"], ApiRoute::ArtifactPeek("k")),
      (&["store"], ApiRoute::Store),
    ] {
      assert_eq!(ApiRoute::parse(path), Some(route), "{path:?}");
    }
  }

  #[test]
  fn a_data_space_or_peek_path_with_a_segment_missing_extra_or_unknown_is_refused() {
    for refused in [
      &["data", "ds"][..],
      &["data", "ds", "rec", "nothing"],
      &["data", "ds", "rec", "wave", "more"],
      &["data", "ds", "rec", "events", "0"],
      &["space", "r1", "nothing"],
      &["space", "r1", "points", "more"],
      &["space", "compare", "points"],
      &["space", "compare", "a", "b"],
      &["artifacts", "k", "files"],
      &["artifacts", "k", "peek", "path"],
      &["store", "tree"],
    ] {
      assert_eq!(ApiRoute::parse(refused), None, "{refused:?}");
    }
  }
}
