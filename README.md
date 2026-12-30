# plasticity-lab

[![CI](https://github.com/Limen-Neural/plasticity-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Limen-Neural/plasticity-lab/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Limen-Neural/plasticity-lab/branch/main/graph/badge.svg)](https://codecov.io/gh/Limen-Neural/plasticity-lab)
[![crates.io](https://img.shields.io/crates/v/plasticity-lab.svg)](https://crates.io/crates/plasticity-lab)
[![docs.rs](https://docs.rs/plasticity-lab/badge.svg)](https://docs.rs/plasticity-lab)
[![CodeRabbit Reviews](https://img.shields.io/coderabbit/prs/github/Limen-Neural/plasticity-lab?label=CodeRabbit%20Reviews)](https://github.com/Limen-Neural/plasticity-lab/pulls)
[![CodeScene Average Code Health](https://codescene.io/projects/85251/status-badges/average-code-health?component-name=Plasticity-lab)](https://codescene.io/projects/85251/architecture/biomarkers?component=Plasticity-lab)
[![SonarCloud Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=Limen-Neural_plasticity-lab&metric=alert_status)](https://sonarcloud.io/dashboard?id=Limen-Neural_plasticity-lab)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/09d0d99d5e71485bae317ba092e99701)](https://app.codacy.com/gh/Limen-Neural/plasticity-lab/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![CodeFactor grade](https://www.codefactor.io/repository/github/limen-neural/plasticity-lab/badge)](https://www.codefactor.io/repository/github/limen-neural/plasticity-lab)
[![Qlty maintainability](https://qlty.sh/gh/Limen-Neural/projects/plasticity-lab/maintainability.svg)](https://qlty.sh/gh/Limen-Neural/projects/plasticity-lab)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](https://opensource.org/licenses/MIT)

Reusable SNN learning/training orchestration layer: reward-modulated training loops above [`neuromod`](https://github.com/Limen-Neural/neuromod)'s plasticity primitives.

## Table of contents

- [Overview](#overview)
- [Ecosystem overview](#ecosystem-overview)
- [Getting started](#getting-started)
- [Choosing features](#choosing-features)
- [Common patterns](#common-patterns)
- [Architecture brief](#architecture-brief)
- [Scope and ownership boundaries](#scope-and-ownership-boundaries)
- [Cross-language notes](#cross-language-notes)
- [Contributing](#contributing)
- [License / REUSE](#license--reuse)

## Overview

`plasticity-lab` is the reusable **SNN learning/training orchestration layer** for the Limen-Neural stack. It provides a small training loop around [`neuromod::SpikingNetwork`](https://github.com/Limen-Neural/neuromod) — the crate that owns neuron/network dynamics, neuromodulator state, and the foundational classical and reward-modulated STDP primitives. `plasticity-lab` calls and configures those primitives through `neuromod`'s public API; it does not reimplement them.

It is intentionally domain-agnostic:

- Neuron/network dynamics and low-level plasticity primitives (STDP, R-STDP) belong to [`neuromod`](https://github.com/Limen-Neural/neuromod)
- Input encoding belongs to [`axon-encoder`](https://github.com/Limen-Neural/axon-encoder) (not a dependency of this crate — see [Choosing features](#choosing-features))
- Reward shaping belongs to [`limbic-critic`](https://github.com/Limen-Neural/limbic-critic)
- This crate orchestrates the training/session loop, maps rewards or modulator vectors into training steps, and tracks training summaries

If you are new to the Limen-Neural stack, start with [Getting started](#getting-started), then skim [Ecosystem overview](#ecosystem-overview) and [Scope and ownership boundaries](#scope-and-ownership-boundaries) so you know which crate owns which piece.

## Ecosystem overview

| Crate | Role | Language | When to use it |
|-------|------|----------|----------------|
| **plasticity-lab** (this crate) | Training/session orchestration (`train_step`, `run_session`) | Rust | You need a reward-modulated SNN training loop and session metrics |
| [neuromod](https://github.com/Limen-Neural/neuromod) | Core SNN dynamics, neuromodulator types, and foundational (classical + reward-modulated) STDP primitives (`SpikingNetwork`, `NeuroModulators`) | Rust | You need the network, step dynamics, modulator state, or the underlying plasticity rules |
| [limbic-critic](https://github.com/Limen-Neural/limbic-critic) | Reward shaping | Rust | You need shaped / multi-signal rewards instead of raw scalars |
| [axon-encoder](https://github.com/Limen-Neural/axon-encoder) | Input encoding | Rust | You need to turn raw features into spike stimuli — not a dependency of this crate; wire it in yourself |
| [SynapticDistill.jl](https://github.com/Limen-Neural/SynapticDistill.jl) | Distillation / knowledge transfer | **Julia only** | Teacher–student or differentiable distillation — not STDP |

Typical Rust data path:

```text
raw inputs
  → axon-encoder (your own glue code; not a dependency of this crate)
  → plasticity-lab::train_step / run_session
  → neuromod::SpikingNetwork
  ← limbic-critic reward (optional, feature = "critic")
```

See also the ownership boundary with [SynapticDistill.jl](#boundary-with-synapticdistilljl-linear-lim-25) below.

## Getting started

### Prerequisites

- Rust 1.100.1 ([rustup](https://rustup.rs/)) for development, as pinned in `rust-toolchain.toml`
- Rust 1.88.0 minimum for the development branch, including the optional
  `critic` feature. The published 0.3.0 release requires Rust 1.99.0.
- Access to crates.io
- Optional: a VS Code Dev Container setup is included under `.devcontainer/`

In Amp orbs, `.agents/setup` installs the toolchain and components selected by
`rust-toolchain.toml`, fetches locked dependencies, and warms the all-feature
build/test caches. It also makes Cargo available to new login shells. This
library needs no running service, credentials, or resume hook.

CI-tested platforms: Linux, macOS, and Windows (`ubuntu-latest`, `macos-latest`, `windows-latest` in `.github/workflows/ci.yml`). Formatting, `cargo deny`, rustdoc, and coverage (tarpaulin → Codecov) stay Linux-only.

### 1. Add the dependency

The **0.4.0 release candidate** uses the following versions. Until publication,
use the local checkout example below.

```toml
[dependencies]
plasticity-lab = "0.4.0"
neuromod = "0.8"
rand = "0.10"
```

For the published `plasticity-lab = "0.3.0"` release, use `neuromod = "0.7"`
and, if needed, `limbic-critic = "0.3"`.

See the [0.3 to 0.4 migration guide](MIGRATION-0.4.md) for the dependency and API changes. After publication, see the [guide in the 0.4.0 crate source on docs.rs](https://docs.rs/crate/plasticity-lab/0.4.0/source/MIGRATION-0.4.md).

For a consumer using a local checkout of the development branch, use the
checkout and its matching Neuromod version.

```toml
[dependencies]
plasticity-lab = { path = "../plasticity-lab" }
neuromod = "0.8"
rand = "0.10"
```

### 2. Minimal reward-modulated session

```rust
use neuromod::SpikingNetwork;
use plasticity_lab::{PlasticityTrainer, TrainingConfig, TrainingExample};
use rand::{rngs::StdRng, SeedableRng};

fn main() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(4, 2, 8);
    for neuron in &mut network.neurons {
        // `with_dimensions` intentionally creates blank weights. Seed the
        // documented L1 budget equally across input channels before training.
        neuron.weights.fill(2.0 / network.num_channels as f32);
    }

    let batch = vec![TrainingExample {
        stimuli: vec![1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.02],
        reward: 1.0,
    }; 8];

    let mut rng = StdRng::seed_from_u64(0x5EED);
    let summary = trainer
        .run_session_with_rng(&mut network, &batch, &mut rng)
        .unwrap();
    assert!(summary.total_spikes > 0);
    assert!(summary.weight_drifts.iter().flatten().any(|delta| delta.abs() > 1e-5));
    println!(
        "processed={}, avg_reward={}, total_spikes={}",
        summary.steps_processed, summary.avg_reward, summary.total_spikes
    );
}
```

`SpikingNetwork::with_dimensions` deliberately starts with all-zero weights.
That blank topology can step, but it has no active weighted path and therefore
cannot demonstrate learning. The equal-share initialization above distributes
neuromod's current `2.0` L1 weight budget across the input channels; applications
remain responsible for choosing their own topology and initialization policy.

### 3. What you get back

`run_session` returns a [`TrainingSummary`](#architecture-brief) with step counts, average reward, spike totals, and threshold/weight drift relative to the session start.

For a single network step with an external reward, call `train_step` directly (see [Architecture brief](#architecture-brief)).

For per-step telemetry without copying the network, use `run_session_with_observer` (see [Per-step session observer](#per-step-session-observer)).

### 4. Optional integrations

To pull in `limbic-critic` as an optional dep and enable the critic → neuromodulator bridge, enable the `critic` feature — see [Choosing features](#choosing-features). For an end-to-end demonstration (real `TDCritic` over a pinned deterministic trace, seeded explicit-modulator comparison, `train_step_from_critic`, and frozen evaluation), run `cargo run --locked --all-features --example critic_driven_session`; the fixture and results are recorded in [docs/benchmarks/critic-driven-session.md](https://github.com/Limen-Neural/plasticity-lab/blob/main/docs/benchmarks/critic-driven-session.md) (repository copy; `docs/` is not part of the published package).

## Choosing features

| Feature | Default? | What it enables |
|---------|----------|-----------------|
| *(none)* / default | yes | Core loop only: depends on `neuromod` + serde/thiserror/rand |
| `critic` | no | Optional dep on `limbic-critic`, plus the `bridge` module that converts `limbic_critic::ModulatorVector` into `neuromod::NeuroModulators` |
| `wasm-js` | no | Forwards to `neuromod/wasm-js`, selecting `getrandom`'s JavaScript entropy backend for browsers and Web Workers |

```toml
# Registry examples for 0.4.0 after publication
# Core only (recommended first step)
plasticity-lab = "0.4.0"
```

```toml
# With the critic bridge
plasticity-lab = { version = "0.4.0", features = ["critic"] }
limbic-critic = "0.4"
```

```toml
# In a browser or Web Worker (combine with `critic` when needed)
plasticity-lab = { version = "0.4.0", features = ["wasm-js"] }
```

**When to use default:** you already shape rewards and encode inputs yourself (or use plain `f32` stimuli and scalar rewards, as in the getting-started example). This includes any input-encoding needs — `axon-encoder` is a standalone sibling crate you wire in yourself; this crate never depends on it (see [Architecture brief](#architecture-brief)).

With a checkout of the development branch, enable `critic` on the path
dependency and use `limbic-critic = "0.4"` in your application.

**When to enable `critic`:** you want Cargo to resolve `limbic-critic` alongside this crate and use the `bridge` adapter to turn a `ModulatorVector` into a training step via `train_step_from_critic`/`apply_modulator_vector`. The core trainer API does not require the feature; it always takes precomputed `stimuli: &[f32]` and `reward: f32`.

**When to enable `wasm-js`:** your `wasm32-unknown-unknown` application runs
in a browser or Web Worker and should obtain entropy through JavaScript. The
feature only forwards to `neuromod/wasm-js`; it does not change this crate's
training, reward, plasticity, critic, or observer APIs, but it does change the
entropy source used by `neuromod`'s thread-local RNG to the JavaScript backend.
It is not a default because JavaScript bindings are inappropriate for native
consumers and for non-Web WebAssembly hosts. Consumers targeting WASI or
another non-Web host must leave `wasm-js` disabled and select an entropy
backend suitable for their runtime.

Exercise the native configurations locally:

```bash
cargo test
cargo test --all-features
```

CI additionally checks the opt-in browser configurations, both with and
without `critic`, against `wasm32-unknown-unknown` using the lockfile. It also
verifies that `getrandom/wasm_js` appears only when `wasm-js` is enabled.

## Common patterns

### Basic reward-modulated session

Use `TrainingExample` batches and `run_session` when you have a fixed list of stimuli/reward pairs (the [Getting started](#getting-started) example).

### Per-step session observer

`run_session` only returns a final `TrainingSummary`. To receive step index, reward, effective modulators, and spike indices after each successful network step, call `run_session_with_observer`. The event is borrowed (no network copy, no logging crate). Returning an error aborts before the next example; the failing step index and processed count are in `TrainerError::Observer`.

```rust
use neuromod::SpikingNetwork;
use plasticity_lab::{
    PlasticityTrainer, TrainingConfig, TrainingExample, TrainingObserver, TrainingStepEvent,
};

struct SpikeCounter(u64);

impl TrainingObserver for SpikeCounter {
    type Error = &'static str;

    fn on_step(&mut self, event: TrainingStepEvent<'_>) -> Result<(), Self::Error> {
        self.0 += event.spike_indices.len() as u64;
        Ok(())
    }
}

fn main() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(32, 8, 64);
    let batch = vec![TrainingExample {
        stimuli: vec![0.25; 64],
        reward: 0.2,
    }];
    let mut observer = SpikeCounter(0);
    let summary = trainer
        .run_session_with_observer(&mut network, &batch, &mut observer)
        .unwrap();
    assert_eq!(observer.0, summary.total_spikes);
}
```

A JSONL writer belongs in application code, not this crate — see `examples/jsonl_session_observer.rs`.

### Single-step control

Drive the network yourself when rewards are online or adaptive:

```rust
use neuromod::SpikingNetwork;
use plasticity_lab::{PlasticityTrainer, TrainerError, TrainingConfig};

fn main() -> Result<(), TrainerError> {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(32, 8, 64);

    let stimuli = vec![0.3; 64];
    let reward = 0.15; // from your environment or limbic-critic
    let spikes = trainer.train_step(&mut network, &stimuli, reward)?;
    println!("spikes this step: {:?}", spikes);
    Ok(())
}
```

### Custom rewards (with or without limbic-critic)

`plasticity-lab` never computes rewards. Pass a scalar `f32` from your environment or critic:

- Finite positive → dopamine up / norepinephrine down (clamped)
- Finite negative → norepinephrine up / dopamine adjusted (clamped)
- `NaN` or ±infinity → `TrainerError::NonFiniteReward`, before network or caller-owned RNG state changes

Shape rewards in application code or via [`limbic-critic`](https://github.com/Limen-Neural/limbic-critic) when using the `critic` feature.

### Custom input encoding (with or without axon-encoder)

`train_step` / `TrainingExample.stimuli` expect a flat `&[f32]` (or `Vec<f32>`) matching the network’s input size. Encode with your own code or [`axon-encoder`](https://github.com/Limen-Neural/axon-encoder).

### Configuring the trainer

```rust
use plasticity_lab::{RewardMapping, TrainingConfig};

fn main() -> Result<(), plasticity_lab::RewardMappingError> {
    let mapping = RewardMapping::builder()
        .dopamine_gain(0.1)
        .positive_norepinephrine_suppression(0.05)
        .negative_norepinephrine_gain(0.2)
        .build()?;
    let config = TrainingConfig::default().with_reward_mapping(mapping);
    Ok(())
}
```

Those coefficients exactly match the compatibility defaults. The builder
rejects negative, `NaN`, and infinite coefficients, and deserialization applies
the same validation. Older `TrainingConfig` documents that omit
`reward_mapping` continue to load with those defaults in map-based /
self-describing formats such as JSON (`#[serde(default)]` fills missing map
keys). That compatibility is not claimed for positional or non-self-describing
encodings such as bincode or postcard; JSON omission is covered by
`old_and_partial_json_default_missing_reward_mapping_fields`. Set
`use_reward_modulation: false` to step the network without adjusting
neuromodulators from the reward (stimuli still apply), but scalar rewards must
still be finite.

### Plasticity-frozen held-out evaluation

Frozen evaluation has been available since `plasticity-lab 0.3.0`. For 0.4.0,
use `neuromod 0.8` as shown in [Getting started](#getting-started). The
`plasticity-lab 0.2.x` releases do not include it; see `CHANGELOG.md` for the
0.2-to-0.3 migration notes.

Evaluation is caller-owned: prepare a held-out slice of `EvaluationExample`
values, choose the modulators that should drive runtime dynamics, and call
`run_eval` or `run_eval_with_rng`. Evaluation examples intentionally contain
stimuli only—there is no scalar reward and this crate does not infer or create
the train/evaluation split.

```rust
use neuromod::{NeuroModulators, SpikingNetwork};
use plasticity_lab::{EvaluationExample, PlasticityTrainer, TrainingConfig};
use rand::{SeedableRng, rngs::StdRng};

fn main() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(4, 2, 3);
    for neuron in &mut network.neurons {
        neuron.weights.fill(2.0 / network.num_channels as f32);
    }
    let held_out = vec![
        EvaluationExample { stimuli: vec![1.0, 0.8, 0.6] },
        EvaluationExample { stimuli: vec![0.6, 1.0, 0.8] },
    ];
    let modulators = NeuroModulators::default();
    let mut rng = StdRng::seed_from_u64(42);
    let summary = trainer
        .run_eval_with_rng(&mut network, &held_out, &modulators, &mut rng)
        .unwrap();
    assert_eq!(summary.steps_processed, held_out.len());
}
```

The full batch is admitted before its first step. Frozen evaluation advances
input-spike decisions, membrane/model dynamics, clocks, prediction state,
inhibition, and observable spikes, while preserving weights, eligibility
traces, thresholds, adaptive decay state, persistent modulators, and other
plasticity-controlled state. `use_reward_modulation: false` is **not** an
evaluation freeze: it disables scalar reward mapping but still runs normal
plasticity-aware network stepping.

Frozen evaluation also advances spike timestamps and the engine clock. A later
normal training step can use those timestamps for STDP. To keep held-out data
out of resumed training, evaluate on a separate caller-owned network initialized
from the same trained state; this API does not create that copy.

### Delayed-reward association benchmark

`tests/association.rs` is a small **learning benchmark**, not a performance
benchmark: **synthetic, generated by this file, no external data**. Run it from
a repository checkout or from the extracted crate archive:

```bash
cargo test --locked --all-features association -- --nocapture
```

The fixed protocol uses two LIF neurons, no Izhikevich neurons, and four input
channels. Both neurons start with equal-share weights **0.5 per channel** (L1
budget 2.0), threshold 0.12, and otherwise default parameters. Class **A**
activates channels **0–1**; class **B** activates **2–3**. Four training trials
form two balanced A/B pairs in seeded order. Each trial has four stimulus ticks
with reward zero, **K = 8 intervening silent ticks**, then one zero-stimulus
payout tick: last stimulus at tick 4, payout at tick 13. This is **52 training
ticks per condition**. Episodes reset runtime, traces, and dopamine before each
trial, retaining weights/thresholds; nothing resets during the delay.

Aligned labels are **A → 1, B → 0** (reward/omission, not symmetric punishment).
The deterministically shuffled control swaps these labels within each A/B pair:
**A → 0, B → 1**, preserving reward counts, magnitudes, and timing. The third
control keeps aligned labels with `use_reward_modulation: false`. All conditions
start from the same serialized initialization and matched RNG state, and share
stimuli, episode order, split, and delay. No same-step ablation is included.
neuromod owns all STDP: its `RmStdpConfig` uses `tau_eligibility = 100`,
`reward_lr = 8`, and default bounds [0, 2]; `RewardMapping` uses dopamine gain 1
with its other defaults unchanged.

Caller-owned trial IDs are disjoint: **0–3 training**, **100–107 development**,
**200–207 final held-out**. Development seeds are **1, 2, 3**; the predeclared
final seeds are **11, 29, 47, 71, 101**. Each pair shares an amplitude sampled as
base × Uniform[0.9, 1.1): base 0.8 during training and 0.15 during readout to avoid
saturation. Held-out readout has four trials per class, six ticks each (**48
evaluation ticks per condition**), with no fitted decoder.

All streams use `SmallRng`: stimulus/order seed = `seed ^ ((split_start + 1) << 32)`,
training-engine seed = `seed`, evaluation-engine seed = `seed ^ 0xE7A1_0000`.
The split-specific stimulus seeds are disjoint. Engine streams are continuous,
separate from data generation, and matched across conditions. Each readout trial
deserializes its condition's trained checkpoint into independent caller-owned
state, resets runtime, and restores checkpoint traces/persistent modulators that
`reset()` also clears. `run_eval_with_rng` uses explicit default modulators and
preserves every plasticity field bit-for-bit: weights, trace values/time
constants, thresholds, decay rates, STDP config, and persistent modulators.
Assertions verify this plus the untouched original training checkpoint and RNG.
Evaluation state is discarded, never used to resume training.

The success metric is **class-conditional spike-rate discrimination**, D: mean
frozen-evaluation spikes per neuron per tick for A **minus** that rate for B
(range −1 to 1). **Every seed and the arithmetic mean must have aligned D ≥ 0.05
and aligned D − shuffled D ≥ 0.05.** The test also asserts **modulation-disabled
D == 0** for every seed and the mean as a neutral-control symmetry check.
`avg_reward` is not scored; training weight contrast is only a delayed-credit
protocol diagnostic. The metric, seed sets,
split rule, and margins were fixed before development; the first development
protocol passed without tuning, and all parameters were recorded before final
evaluation. The experiment record is preserved in
`docs/benchmarks/delayed-association.md`.

First final evaluation, 2026-10-02, Rust **1.98.1**, registry **neuromod 0.7.0**,
locked **rand 0.10.3**, Linux x86_64 (all seeds reported; no protocol revisions):

| Seed | Aligned D | Shuffled/reversed D | Modulation disabled D | Paired advantage |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.166667 | -0.166667 | 0.000000 | 0.333333 |
| 29 | 0.333333 | -0.333333 | 0.000000 | 0.666667 |
| 47 | 0.250000 | -0.333333 | 0.000000 | 0.583333 |
| 71 | 0.333333 | -0.333333 | 0.000000 | 0.666667 |
| 101 | 0.166667 | -0.208333 | 0.000000 | 0.375000 |
| **Mean** | **0.250000** | **-0.275000** | **0.000000** | **0.525000** |

This demonstrates association on this synthetic protocol, not general task
accuracy or superiority over same-step reward. Keep toolchain and dependency
versions fixed for reproduction; SmallRng is version/target dependent. Future
protocol tuning must use development data and a fresh final split, not these
final results or a weakened margin. The test runs in both existing default and
all-feature CI suites without a benchmark framework or external dataset.

### Reproducible (seeded) replay

`train_step` / `run_session` still use neuromod's convenience thread-local RNG. For a replayable above-threshold session, pass a seeded generator:

```rust
use neuromod::SpikingNetwork;
use plasticity_lab::{PlasticityTrainer, TrainingConfig, TrainingExample};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let mut trainer = PlasticityTrainer::new(TrainingConfig::default());
    let mut network = SpikingNetwork::with_dimensions(32, 8, 64);
    let mut rng = StdRng::seed_from_u64(42);
    let batch = vec![TrainingExample {
        stimuli: vec![0.25; 64],
        reward: 0.2,
    }];
    let summary = trainer
        .run_session_with_rng(&mut network, &batch, &mut rng)
        .unwrap();
    println!("processed={}", summary.steps_processed);
}
```

A starting seed replays a session from the beginning given the same network checkpoint, config, and data. Mid-run resume needs the generator's already-advanced state, or a catch-up pass that replays every prior draw; reseeding from the original seed after a mid-session snapshot does not continue the same stream. `StdRng` traces are for a given `rand` version and target, not a portable cross-platform byte stream.

#### Resuming from a caller-owned checkpoint

After a successful tick, save these together at the same boundary:

- The complete `SpikingNetwork` (including membrane and prediction state, spike
  times, global step, weights, thresholds, eligibility traces and modulators).
  Restore it without calling `reset()`; a delayed reward still needs those traces.
- `TrainingConfig`, including the reward mapping, to construct a fresh trainer.
- The advanced RNG, **separate** from the network. The test below keeps
  `SmallRng` in memory on the same target and `rand` version; its JSON snapshot
  alone cannot resume a process after a restart.
- The exact ordered inputs and rewards (or their pinned source and generation
  settings), and the index of the **next** tick. Include quiet ticks and pending
  payouts. If rewards are scheduled dynamically, save the queue and its timing too.

`TrainingSummary` describes one `run_session_with_rng` call, not the lifetime
of the network. For full-run metrics, add step and spike counts, accumulate
rewards in order in `f64` and divide by the total step count, and measure drift
from the original weights and thresholds. Don't average the two session means
or treat the suffix's starting state as the run's baseline.

The checkout-only `experiments/tests/checkpoint_resume.rs` test uses the pinned
Synfire training samples as one continuous stream. It stops during the second
reward delay, restores the network, config and cursor from JSON, and continues
with the saved RNG. It compares every remaining tick's spikes, the final
serialized network and subsequent RNG draws against uninterrupted training.
Plasticity Lab does not provide a checkpoint format or load replay files.

From a checkout with the locked dependencies cached, run the test offline:

```sh
cargo +1.88.0 test --locked --offline --manifest-path experiments/Cargo.toml --test checkpoint_resume
```

To exercise the same consumer against the packaged 0.4.0 candidate instead,
run from a clean checkout. Extract outside the repository so the consumer's
`..` dependency resolves to the archive, not the working tree:

```sh
cargo +1.88.0 package --locked --offline --all-features
work=$(mktemp -d)
tar -xzf target/package/plasticity-lab-0.4.0.crate -C "$work" --strip-components=1
mkdir -p "$work/experiments/src" "$work/fixtures/external"
cp experiments/Cargo.toml experiments/Cargo.lock experiments/probe.json "$work/experiments/"
cp experiments/src/input.rs "$work/experiments/src/"
cp -R experiments/tests "$work/experiments/"
cp fixtures/external/synfire.json fixtures/external/synfire.pin.json "$work/fixtures/external/"
cargo +1.88.0 test --locked --offline --manifest-path "$work/experiments/Cargo.toml" --test checkpoint_resume
```

`TrainingConfig` only exposes fields that drive an explicit code path in `train_step`. It does not expose a `learning_rate`, homeostasis setpoint, or `batch_size` knob: low-level STDP / homeostasis tuning is owned by `neuromod::SpikingNetwork`, which derives its own learning rate and thresholds from neuromodulator state, and batches are passed directly as `&[TrainingExample]` slices to `run_session` rather than configured. Scalar step APIs now return `TrainerError`, wrapping neuromod's `StepError` as `TrainerError::Step`; this makes invalid rewards explicit and consistent across scalar, explicit-modulator, and critic paths. See `CHANGELOG.md` for migration notes.

## Architecture brief

This section describes **this crate only**. Network dynamics, neuromodulator state, and the underlying classical / reward-modulated STDP primitives live in [neuromod](https://github.com/Limen-Neural/neuromod) — see its own ownership documentation ([neuromod#readme](https://github.com/Limen-Neural/neuromod#scope-and-ownership-boundaries)) for that crate's boundary commitments.

| Item | Role |
|------|------|
| `PlasticityTrainer` | Holds `TrainingConfig`; owns training/session APIs plus frozen `eval_step` / `run_eval` and seeded `*_with_rng` variants |
| `TrainingConfig` | Serializable reward-modulation flag plus a validated `RewardMapping` |
| `TrainingExample` | One sample: `stimuli: Vec<f32>` + `reward: f32` |
| `TrainingSummary` | Session metrics after `run_session` |
| `EvaluationExample` | Caller-owned held-out stimuli with no scalar reward |
| `EvaluationSummary` | Frozen-evaluation step and spike counts |
| `TrainingStepEvent` | Borrowed per-step snapshot for observers (no mutable network access) |
| `TrainingObserver` | Generic callback invoked after each successful session step |
| `RewardMapping` | Validated scalar-reward policy with compatibility-preserving defaults |
| `TrainerError` | `NonFiniteReward`, `EmptyBatch`, `InvalidSample { index, reason }`, wrapped `StepError` from neuromod, or `Observer` abort |
| `SampleInvariant` | Which structural batch-admission check failed (length or non-finite stimulus) |

### `train_step`

1. Reads current neuromodulators from the network.
2. Rejects a non-finite scalar reward before mutation. If `use_reward_modulation` is `true` (default), adjusts dopamine / norepinephrine through the configured `RewardMapping` (clamped to `[0, 1]`). Otherwise leaves modulators unchanged.
3. Calls `network.step(stimuli, &modulators)`.
4. Returns spike indices (`Vec<usize>`) or `TrainerError` (`StepError` is wrapped as `TrainerError::Step`).

### `run_session`

1. Rejects empty batches (`TrainerError::EmptyBatch`) without mutating the network.
2. Preflights every example (stimulus length vs `num_channels`, finite stimuli, finite reward) and returns indexed `TrainerError::InvalidSample` or `TrainerError::NonFiniteReward` on the first failure — still with no mutation.
3. Snapshots thresholds and weights.
4. Calls `train_step` for each `TrainingExample` in slice order.
5. Aggregates spikes and average reward. Every admitted reward is finite.
6. Records per-neuron threshold and weight drifts vs. session start.
7. Returns `TrainingSummary`.

No per-step event is constructed on this path.

### `run_session_with_observer`

Same as `run_session`, plus one `TrainingStepEvent` after each successful `train_step`. Observer failure returns `TrainerError::Observer` and does not step the next example. A failed `train_step` does not emit an event for that example.

### `run_eval` / `run_eval_with_rng`

1. Reject empty batches with `TrainerError::EmptyBatch`.
2. Preflight the network clock capacity and every held-out stimulus for
   dimensions and finite values before the first step; seeded rejection
   consumes no RNG state.
3. Call neuromod's frozen step API with caller-supplied modulators and no
   scalar reward.
4. Aggregate total and per-neuron spike counts in `EvaluationSummary`.
5. Leave plasticity-controlled state bit-identical while runtime dynamics and
   spike observations advance.

### `TrainingSummary` fields

| Field | Meaning |
|-------|---------|
| `steps_processed` | Number of examples run |
| `total_spikes` | Sum of spike events across steps |
| `avg_reward` | Mean reward across admitted examples |
| `threshold_drifts` | Per-neuron Δthreshold over the session |
| `weight_drifts` | Per-neuron per-channel Δweight over the session |
| `per_neuron_spikes` | Spike counts per neuron |

API docs: run `cargo doc --open` (or `cargo doc --no-deps` in CI-friendly environments).

## Scope and ownership boundaries

`plasticity-lab` is the reusable **SNN learning/training orchestration layer** above the low-level plasticity primitives in [`neuromod`](https://github.com/Limen-Neural/neuromod). It is intentionally domain-agnostic, and it does not reimplement plasticity algorithms that `neuromod` already owns.

### Layering

```text
        application / supervisor
                  │
                  │  drives experiments, reads TrainingSummary
                  ▼
             plasticity-lab   (this crate)
                  │  training/session orchestration: train_step,
                  │  run_session, run_session_with_observer,
                  │  reward/modulator-vector mapping,
                  │  batches, metrics, critic bridge adapter
                  ▼
                neuromod
                   SpikingNetwork, neuron/network dynamics,
                   neuromodulator state, foundational classical
                   and reward-modulated STDP primitives
```

### Owns
- Training/session orchestration (`train_step`, `run_session`, `run_session_with_observer`)
- Mapping externally supplied scalar rewards or modulator vectors (e.g. from `limbic-critic`) into a training step
- Training examples / batches (`TrainingExample`)
- Progress and training summaries (`TrainingSummary`)
- Optional per-step session telemetry (`TrainingObserver` / `TrainingStepEvent`) — not logging, metrics, or storage backends
- Training/session metrics and invariants (spike counts, threshold/weight drift, empty-batch rejection, atomic batch preflight)
- The critic → neuromodulator adapter between independently owned crates (the `bridge` module, `critic` feature)
- Checkpoint/session orchestration, if/when it is actually implemented — **not implemented today** (see [Does Not Own](#does-not-own))

### Does Not Own
- Neuron and network dynamics, and `SpikingNetwork` itself — owned by [`neuromod`](https://github.com/Limen-Neural/neuromod)
- Neuromodulator state/types — owned by `neuromod`
- Foundational classical STDP primitives — owned by `neuromod`
- Foundational reward-modulated STDP / eligibility-trace primitives — owned by `neuromod`
- Low-level plasticity configuration applied by the network engine — owned by `neuromod`
- Reward shaping — owned by [`limbic-critic`](https://github.com/Limen-Neural/limbic-critic)
- Input encoding — owned by [`axon-encoder`](https://github.com/Limen-Neural/axon-encoder); this crate does not depend on it
- Differentiable or online distillation and teacher-student knowledge transfer — owned by [`SynapticDistill.jl`](https://github.com/Limen-Neural/SynapticDistill.jl)
- Domain-specific training logic (mining, trading, etc.)
- Checkpointing and model serialization — **not currently implemented** in this crate; do not assume it exists
- Additional project-specific trainer type names beyond the public `PlasticityTrainer` API

### Boundary with neuromod

`plasticity-lab` calls and configures `neuromod`'s plasticity rules through its public API (`SpikingNetwork::step`, `SpikingNetwork::step_frozen`, and `NeuroModulators`) rather than copying the algorithms here. Changes to how STDP, reward-modulated STDP, or the frozen-state guarantee behaves belong in `neuromod`, not in this crate. See [neuromod's own ownership documentation](https://github.com/Limen-Neural/neuromod#scope-and-ownership-boundaries) for its boundary commitments.

### Boundary with SynapticDistill.jl (Linear LIM-25)
- `plasticity-lab` (Rust): training/session orchestration above `neuromod`'s reward-modulated STDP / Hebbian plasticity primitives; it does not implement those primitives itself.
- `SynapticDistill.jl` (Julia): differentiable or online distillation and teacher-student knowledge transfer.
- `SynapticDistill.jl` must not become the home for STDP logic; `plasticity-lab` must not absorb distillation logic.
- A corresponding note should be aligned in `SynapticDistill.jl`.

### Allowed Dependencies
- `neuromod` (network dynamics, neuromodulator state, and low-level plasticity primitives)
- `limbic-critic` (`critic` feature only — for reward shaping via the bridge)
- Serialization libraries
- `rand` (public `Rng` bound for seeded `*_with_rng` replay)

`axon-encoder` is intentionally **not** a dependency: this crate has no code that consumes it, so it isn't retained just to make Cargo resolve it (see #67). Re-add it only if a concrete API surface with tests needs it.

### Forbidden Dependencies
- Domain-specific training logic
- Project-specific naming conventions
- Duplicated STDP/R-STDP rule implementations (call into `neuromod` instead)

(See issues #2, #3, #6, #64 for full planning context and migration notes.)

## Cross-language notes

| Language | Status | Notes |
|----------|--------|-------|
| **Rust** | Supported | This crate; use [Getting started](#getting-started) |
| **Julia** | Sister project | Distillation only in [SynapticDistill.jl](https://github.com/Limen-Neural/SynapticDistill.jl) — not a binding of this crate |
| **Python** | Not planned | No PyO3/maturin bindings exist; tracking issue [#13](https://github.com/Limen-Neural/plasticity-lab/issues/13) was closed as a duplicate without being implemented |

Do not expect a Python package from this repository. There is currently no active plan or open issue tracking Python bindings; if that changes, this README will add a parallel getting-started path.

## Contributing

For coding agents and human contributors:

- [AGENTS.md](https://github.com/Limen-Neural/plasticity-lab/blob/main/AGENTS.md) — project conventions, setup commands, architecture map, allowed deps
- [REVIEW.md](https://github.com/Limen-Neural/plasticity-lab/blob/main/REVIEW.md) — PR review checklist and bot-response expectations
- [RELEASE.md](https://github.com/Limen-Neural/plasticity-lab/blob/main/RELEASE.md) — release preflight checklist and tag/publish process

(Absolute links: these files are excluded from the packaged crate, so a
relative link would be dead when README is read from crates.io/docs.rs.)

Quick local checks:

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
cargo test --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

GitHub Actions runs clippy, build, and test on Linux, macOS, and Windows. `cargo fmt --check`, `cargo deny`, rustdoc, and tarpaulin/Codecov stay Linux-only.

## License / REUSE

Licensed under either of

* Apache License, Version 2.0 ([LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.

This repository follows the [REUSE](https://reuse.software/) specification: SPDX identifiers appear in source headers and bulk path annotations in [`REUSE.toml`](REUSE.toml); canonical license texts live under [`LICENSES/`](LICENSES/).
