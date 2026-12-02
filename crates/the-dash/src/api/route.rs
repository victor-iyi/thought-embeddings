//! The `GET /api/...` routes, read once from a request's path: every place that dispatches matches on the route.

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
  /// The route of `path`, the segments after `api`; `None` for a path the API does not serve.
  pub(crate) fn parse(path: &[&'a str]) -> Option<Self> {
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
  use super::ApiRoute;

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
}
