#!/usr/bin/env bash
# Prints `true` when a scheduled workflow has something new to test, else `false`.
# Usage: ci/changed.sh RUNS_JSON CURRENT_RUN CURRENT_SHA EVENT
#   RUNS_JSON    the output of `gh run list --workflow W --limit 30 --json databaseId,headSha,conclusion`, newest first
#   CURRENT_RUN  this run's id (`github.run_id`), which the listing may already hold
#   CURRENT_SHA  the head this run would test
#   EVENT        `github.event_name`
# The comparison is with the newest earlier run that finished with a verdict (success, failure or timed_out): a
# cancelled or skipped run says nothing about its head. A head is then tested once, passing or failing, and a run
# started by hand always runs.
set -euo pipefail

if (( $# != 4 )); then
  echo "usage: ci/changed.sh RUNS_JSON CURRENT_RUN CURRENT_SHA EVENT" >&2
  exit 2
fi

runs="$1"
current_run="$2"
current_sha="$3"
event="$4"

if [[ "$event" == workflow_dispatch ]]; then
  echo true
  exit 0
fi

last_head="$(
  jq -r --argjson current "$current_run" '
    [ .[]
      | select(.databaseId != $current)
      | select(.conclusion == "success" or .conclusion == "failure" or .conclusion == "timed_out")
    ][0].headSha // ""
  ' <<< "$runs"
)"

if [[ -z "$last_head" || "$last_head" != "$current_sha" ]]; then
  echo true
else
  echo false
fi
