#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
set -euo pipefail
runner=$(realpath "$(dirname "$0")/../target/release/offline-replay")
cd "${1:?pass the prepared scratch directory}"
export runner
printf '%s\n' {ring,0-1,3-8,nmnist-synfire,nmnist-neurocuda}-{forward,backward} |
  xargs -P 8 -I '{}' bash -euo pipefail -c '
    base=$1
    "$runner" "$base.plan.json" "$base.json" "$base.assignments.json" |
      gzip -n -1 > "$base.replay.jsonl.gz"
    "$runner" "$base.plan.json" "$base.json" "$base.assignments.json" |
      cmp - <(gzip -dc "$base.replay.jsonl.gz")
    sha256sum "$base.replay.jsonl.gz"
  ' replay '{}'
