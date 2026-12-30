#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
target=x86_64-unknown-linux-gnu
for version in published candidate; do
    cargo build --locked --release --target "$target" \
        --manifest-path "$version/Cargo.toml" --target-dir "$version/target"
done

printf '%s\n' 'pair,version,pass,workload,phase,steps,spikes,cpu_ns'
for ((pair = 1; pair <= 20; pair++)); do
    versions=(published candidate)
    if ((pair % 2 == 0)); then
        versions=(candidate published)
    fi
    for version in "${versions[@]}"; do
        "./$version/target/$target/release/release-cpu" | while IFS= read -r row; do
            printf '%s,%s,%s\n' "$pair" "$version" "$row"
        done
    done
done
