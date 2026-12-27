#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
set -euo pipefail

if [[ ${1:-} == --one ]]; then
  base=$2
  "$runner" "$base.plan.json" "$base.json" "$base.assignments.json" |
    gzip -n -1 > "$base.replay.jsonl.gz"
  "$runner" "$base.plan.json" "$base.json" "$base.assignments.json" |
    cmp - <(gzip -dc "$base.replay.jsonl.gz")
  sha256sum "$base.replay.jsonl.gz"
  exit
fi

script=$(realpath "$0")
runner=$(realpath "$(dirname "$script")/../target/release/offline-replay")
export runner
cd "${1:?pass the prepared scratch directory}"
printf '%s\n' {ring,0-1,3-8,nmnist-synfire,nmnist-neurocuda}-{forward,backward} |
  xargs -P 8 -n 1 bash "$script" --one
