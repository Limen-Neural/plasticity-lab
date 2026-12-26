#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
set -eu

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mnist=experiments/mnist
python3 "$mnist/replay.py" "$work" --prepare
for pair in 0-1 3-8; do
    experiments/target/release/offline-replay "$mnist/plan.json" "$mnist/$pair.json" > "$work/$pair-forward.jsonl"
    experiments/target/release/offline-replay "$mnist/plan.json" "$work/$pair.json" > "$work/$pair-backward.jsonl"
done
python3 "$mnist/replay.py" "$work" "$@"
