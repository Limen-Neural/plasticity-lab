#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
set -euo pipefail
export LC_ALL=C

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
metadata=$(cargo metadata --locked --no-deps --format-version 1)
package=$(jq -cer '.packages[] | select(.name == "plasticity-lab")' <<< "$metadata")
export RUSTUP_TOOLCHAIN
RUSTUP_TOOLCHAIN=$(jq -er '.rust_version' <<< "$package")
stem=$(jq -er '"\(.name)-\(.version)"' <<< "$package")
archive="$(jq -er '.target_directory' <<< "$metadata")/package/$stem.crate"
work=$(mktemp -d /tmp/plasticity-lab-package.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT

rustc --version
git rev-parse HEAD
cargo package --locked --all-features

# Compare the actual tarball against a policy independent of Cargo's include list.
# Only Rust files are expected under these trees; data fixtures need an explicit opt-in.
targets=(association evaluation feature_matrix)
{
    # The Spikenaut replay requires data that is available only in a checkout.
    git ls-files -- ':(glob)src/**/*.rs' ':(glob)examples/**/*.rs' ':(glob)tests/**/*.rs' \
        ':(exclude)tests/spikenaut_frozen_replay.rs'
    printf '%s\n' src/lib.rs examples/jsonl_session_observer.rs
    printf 'tests/%s.rs\n' "${targets[@]}"
    printf '%s\n' Cargo.toml Cargo.toml.orig Cargo.lock .cargo_vcs_info.json \
        README.md MIGRATION-0.4.md CHANGELOG.md REUSE.toml LICENSE-MIT LICENSE-APACHE-2.0 \
        LICENSES/MIT.txt LICENSES/Apache-2.0.txt
} > "$work/expected.unsorted"
sort -u "$work/expected.unsorted" | sed "s|^|$stem/|" > "$work/expected"
tar -tzf "$archive" | sort > "$work/actual"
diff -u --label 'expected archive members' --label 'actual archive members' \
    "$work/expected" "$work/actual"
sha256sum "$archive"

tar -xzf "$archive" -C "$work"
export CARGO_TARGET_DIR="$work/target"
(
    cd "$work/$stem"
    run_tests() {
        cargo test --locked --color never "$@" 2>&1 | tee "$work/tests.log"
        for target in "${targets[@]}"; do
            if ! grep -F "Running tests/$target.rs (" "$work/tests.log" > /dev/null; then
                printf 'Packaged test target %s did not run\n' "$target" >&2
                return 1
            fi
        done
    }
    run_tests
    run_tests --all-features
)

mkdir -p "$work/consumer/src"
cd "$work/consumer"
cat > Cargo.toml <<EOF
[package]
name = "archive-consumer"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
plasticity-lab = { path = "../$stem" }
neuromod = "0.8"
limbic-critic = { version = "0.4", optional = true }

[features]
critic = ["dep:limbic-critic", "plasticity-lab/critic"]
EOF
cat > src/main.rs <<'RUST'
use neuromod::SpikingNetwork;
use plasticity_lab::{PlasticityTrainer, TrainingConfig};

fn main() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(2, 1, 4);
    trainer
        .train_step(&mut network, &[0.0; 4], 0.25)
        .expect("training step from the independent consumer");
    assert_eq!(network.global_step, 1);

    #[cfg(feature = "critic")]
    {
        let vector = limbic_critic::ModulatorVector::new(0.75, 0.5, 0.25, 0.125);
        let modulators = plasticity_lab::to_neuromodulators(&vector);
        assert_eq!(modulators.dopamine, vector.dopamine);
        assert_eq!(modulators.serotonin, vector.serotonin);
        assert_eq!(modulators.acetylcholine, vector.acetylcholine);
        assert_eq!(modulators.norepinephrine, vector.norepinephrine);
    }
}
RUST
cargo generate-lockfile
cargo run --locked
cargo run --locked --features critic
cargo tree --locked --features critic --depth 1
