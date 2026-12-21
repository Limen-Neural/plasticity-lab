# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Critic-driven session qualification for the optional `critic` feature
  (LIM-1052): runnable example `examples/critic_driven_session.rs` and
  regression coverage `tests/critic_session.rs` drive a real `TDCritic` over
  a pinned deterministic trace, compare the critic-driven session bitwise
  against the seeded explicit-modulator path, exercise
  `train_step_from_critic`, and verify frozen evaluation preserves the
  learned plasticity state on a separate network instance. Qualified against
  the packaged 0.4.0 candidate with registry neuromod 0.8.0 and
  limbic-critic 0.4.0 on Rust 1.100.1 and 1.88.0;
  `docs/benchmarks/critic-driven-session.md` records the fixture, versions,
  and results.

## [0.4.0] - Unpublished

### Dependencies

- Use registry `neuromod 0.8.0` and optional `limbic-critic 0.4.0`. The critic
  bridge uses `ModulatorVector::new` to construct vectors.
- Lower the minimum supported Rust version to 1.88.0, including the optional
  `critic` feature. Pin development and regular CI to Rust 1.100.1.

## [0.3.0] - 2026-11-13

Published to crates.io on 2026-11-13.

### Fixed

- Session reward means now use a wider accumulator so finite extreme rewards
  do not overflow `TrainingSummary::avg_reward` in ordinary, seeded, or observer
  sessions (#115).

### Added

- Synthetic delayed-reward association integration benchmark (LIM-1298): two
  stimulus classes, paired reversed-reward and modulation-disabled controls,
  disjoint caller-owned splits, and frozen spike-rate discrimination on five
  predeclared seeds with a nonzero per-seed/aggregate pass margin. README records
  the complete protocol and every result; evaluation preserves plasticity bits
  and leaves the original training checkpoints/RNGs untouched.

- `EvaluationExample`, `EvaluationSummary`, `eval_step*`, and `run_eval*`
  provide caller-owned held-out evaluation through neuromod's frozen stepping.
  Evaluation takes explicit modulators but no scalar reward, preflights the
  complete batch before mutation or RNG use, advances runtime dynamics and
  spike metrics, and preserves plasticity-controlled state bit-for-bit.
  `use_reward_modulation: false` remains a training option, not an evaluation
  freeze.

- `RewardMapping` and its validated builder make scalar-reward conversion an
  explicit policy. The default dopamine gain (`0.1`), positive-reward
  norepinephrine suppression (`0.05`), and negative-reward norepinephrine gain
  (`0.2`) preserve the previous behavior. Missing mapping fields use those
  defaults, while negative or non-finite coefficients are rejected.
  `TrainingConfig` owns the mapping. Compatibility for an omitted
  `reward_mapping` field is limited to map-based / self-describing formats
  such as JSON (`#[serde(default)]` supplies missing map keys). It is not a
  compatibility guarantee for positional or non-self-describing encodings
  such as bincode or postcard; this crate does not depend on those formats.
  JSON omission is covered by
  `old_and_partial_json_default_missing_reward_mapping_fields`.

- Package metadata now sets `homepage` (the GitHub repository) and
  `documentation` (`https://docs.rs/plasticity-lab`), so crates.io shows
  Homepage and Documentation links from the next release (#123).

### Dependencies

- Require registry `neuromod 0.7.0` for the frozen stepping APIs. The temporary
  Git revision used during development has been removed.

- Minimum supported Rust version raised from 1.98.1 to 1.99.0; the pinned
  toolchain, CI jobs, devcontainer, Cursor, and Devin environments move in
  lockstep.

### Changed (breaking)

- `TrainerError::EmptyBatch` and `TrainerError::InvalidSample` now use
  evaluation-neutral display text (`empty batch` / `invalid sample`) because
  both training and held-out evaluation return these variants.

- `TrainingConfig` gained a public `reward_mapping: RewardMapping` field.
  Downstream one-field struct literals such as
  `TrainingConfig { use_reward_modulation: false }` no longer compile; this
  is an intentional Rust source break for the new public API. In-crate call
  sites already use `..TrainingConfig::default()` or `with_reward_mapping`.
  `TrainingConfig` also no longer implements `Eq`, because `RewardMapping`
  stores `f32` coefficients (`PartialEq` remains).

  **Migration:**

  ```rust
  // Before (0.2.x)
  let config = TrainingConfig { use_reward_modulation: false };

  // After
  let config = TrainingConfig {
      use_reward_modulation: false,
      ..TrainingConfig::default()
  };
  // or: TrainingConfig::default().with_reward_mapping(...)
  ```

  Call sites that required `TrainingConfig: Eq` no longer compile. Do not
  reach for `HashSet<TrainingConfig>` as a substitute; `TrainingConfig` did
  not implement `Hash` before either. Use a `PartialEq` comparison, or drop
  the `Eq` bound:

  ```rust
  // Before (0.2.x)
  fn needs_eq<T: Eq>(_: &T) {}
  needs_eq(&TrainingConfig::default());

  // After
  fn needs_eq<T: PartialEq>(_: &T) {}
  needs_eq(&TrainingConfig::default());
  ```

- Scalar `train_step*` APIs now return `TrainerError` and reject `NaN` and
  ±infinity as `TrainerError::NonFiniteReward` before mutating network or RNG
  state. Batch APIs preflight every reward before the first step. Explicit
  modulator and critic step errors are also wrapped consistently as
  `TrainerError::Step`. `SampleInvariant::InfiniteReward` is removed;
  infinite rewards are no longer a sample-invariant variant.

  **Migration:** callers that previously returned or matched `StepError`
  directly should handle `TrainerError` and match network failures through
  `TrainerError::Step(error)`. Match `SampleInvariant::InfiniteReward` as
  `TrainerError::NonFiniteReward { index }` instead (`index: None` on direct
  steps, `Some(sample_index)` on batch APIs).

## [0.2.1] - 2026-09-19

Published to crates.io on 2026-09-19.

### Added

- Explicit CI coverage for `--no-default-features` and `--features critic`,
  plus `tests/feature_matrix.rs` so optional sister crates cannot silently
  leak into the core API.

### Fixed

- `train_step` now skips neuromodulator updates for all non-finite rewards
  (`NaN` and ±infinity), not only `NaN`. Session preflight still rejects
  infinite rewards; `avg_reward` continues to omit non-finite values.

- The documented starter session now initializes a nonzero equal-share weight
  budget and includes a regression smoke test that proves spikes and weight
  drift occur.

- The Linear release workflow now targets the `plasticity-lab` pipeline by
  name, supports dry runs, and fails closed when the selected release does not
  match the expected crate.

## [0.2.0] - 2026-09-17

Published to crates.io on 2026-09-17.

### Removed (breaking)

- The `integration` feature is renamed `critic`, and no longer pulls
  `axon-encoder` (#67). `axon-encoder` was declared as an optional dependency
  but no code in this crate ever consumed it — it was retained solely to make
  Cargo resolve the sibling crate, which is exactly the kind of feature #67
  flags as not publishable. The bridge to `limbic-critic` is unaffected
  besides the feature name.

  **Migration:**

  ```toml
  # Before
  plasticity-lab = { git = "...", features = ["integration"] }

  # After
  plasticity-lab = { version = "0.2.0", features = ["critic"] }
  ```

  If you were relying on this crate to pull in `axon-encoder` transitively,
  add it directly to your own `Cargo.toml` instead.

- `TrainingConfig::learning_rate`, `TrainingConfig::target_spikes_per_step`,
  `TrainingConfig::homeostasis_strength`, and `TrainingConfig::batch_size` (#66).
  None of these fields were ever read by `SpikenautTrainer` or anything it
  calls; only `use_reward_modulation` drove trainer behavior. Before the first
  crates.io release, a public config should not imply behavior it doesn't
  implement, so the placeholders are removed rather than wired up:
  - Low-level learning rate and homeostasis setpoints are owned by
    `neuromod::SpikingNetwork::step`, which already derives its own learning
    rate and per-neuron threshold targets from the `NeuroModulators` passed in
    (see `neuromod::engine`). There is no supported `neuromod` API to
    externally override those internals yet, so proxying the removed fields
    would have meant inventing new behavior rather than exposing an existing
    one — out of scope for this crate (see AGENTS.md ownership boundaries).
  - `batch_size` had no effect: `run_session` takes the batch directly as a
    `&[TrainingExample]` slice, so its size is whatever the caller passes, not
    something to configure separately.

  **Migration:** if you construct `TrainingConfig` with struct-literal syntax,
  drop the four fields — only `use_reward_modulation` remains:

  ```rust
  // Before
  let config = TrainingConfig {
      learning_rate: 0.01,
      target_spikes_per_step: 0.1,
      homeostasis_strength: 0.001,
      batch_size: 1,
      use_reward_modulation: true,
  };

  // After
  let config = TrainingConfig {
      use_reward_modulation: true,
      ..TrainingConfig::default()
  };
  ```

  Serialized configs (JSON/checkpoints) that still carry the removed fields
  continue to deserialize without error — `TrainingConfig` does not use
  `#[serde(deny_unknown_fields)]`, so the stale keys are silently ignored and
  `use_reward_modulation` (or its default) is read as before.

### Added

- Seeded replay: `PlasticityTrainer::train_step_with_rng`,
  `train_step_with_modulators_and_rng`, and `run_session_with_rng` forward a
  caller RNG into neuromod's stochastic input encoding so above-threshold
  sessions are bit-identical across runs. `rand` is a direct dependency for
  that public `Rng` bound. Sub-threshold `train_step` / `run_session` tests
  remain as the non-RNG baseline.
- An opt-in `wasm-js` feature forwards to `neuromod/wasm-js`, enabling the
  browser and Web Worker entropy backend without adding JavaScript bindings to
  default, native, or non-Web WebAssembly builds.
- Optional per-step session observer: `PlasticityTrainer::run_session_with_observer`
  delivers a borrowed `TrainingStepEvent` (step index, reward, effective
  modulators, spike indices, running counters) after each successful network
  step. `run_session` stays the no-observer compatibility path and does not
  construct events. Observer errors abort before the next step and report the
  failing step index (`TrainerError::Observer`). JSONL serialization lives in
  `examples/jsonl_session_observer.rs`, not in the library.
- **Breaking:** atomic batch preflight on `PlasticityTrainer::run_session`:
  every `TrainingExample` is checked (stimulus length vs the network's
  `num_channels`, finite stimuli, infinite reward) *before* the first
  `train_step`. A malformed sample at index `N` now returns
  `TrainerError::InvalidSample { index, reason }` (`SampleInvariant`) and
  leaves weights, eligibility traces, `global_step`, modulators, and session
  metrics unchanged. Empty batches remain `TrainerError::EmptyBatch`.
  Single-step APIs are unchanged (LIM-1220).

  `TrainerError` is a public exhaustive enum, so adding `InvalidSample`
  is a compile-breaking change for downstream `match` arms that listed only
  `EmptyBatch` and `Step`.

  **Migration:** handle the new variant (or a `_` wildcard) wherever you
  match `TrainerError`:

  ```rust
  // Before
  match err {
      TrainerError::EmptyBatch => { /* ... */ }
      TrainerError::Step(e) => { /* ... */ }
  }

  // After
  match err {
      TrainerError::EmptyBatch => { /* ... */ }
      TrainerError::InvalidSample { index, reason } => { /* ... */ }
      TrainerError::Step(e) => { /* ... */ }
      TrainerError::Observer {
          step_index,
          steps_processed,
          cause,
      } => { /* ... */ }
  }
  ```
- CI: Build & Test matrix on `ubuntu-latest`, `macos-latest`, and
  `windows-latest` (`fail-fast: false`). `cargo fmt --check` (OS-independent)
  and rustdoc stay Linux-only to save runner minutes; musl `cargo-deny`
  stays Linux-only because the install is the musl Linux binary;
  tarpaulin/Codecov stay Linux-only so coverage is not duplicated.
- `bridge` module (`critic` feature): 1:1 adapter from `limbic-critic::ModulatorVector` to `neuromod::NeuroModulators` (`to_neuromodulators`, `from_neuromodulators`, `apply_modulator_vector`) (#17)
- `PlasticityTrainer::train_step_with_modulators` for explicit neuromodulator steps
- `PlasticityTrainer::train_step_from_critic` (`critic`) for critic vectors via the bridge
- Expanded README user guides: getting started, ecosystem map, feature choice, common patterns, architecture brief, cross-language notes (#14)
- Crate- and item-level rustdoc for public API (`TrainingConfig`, `PlasticityTrainer`, `TrainingSummary`, etc.)
- CI step: `cargo doc --no-deps --all-features` with broken-doc-link warnings denied
- `Cargo.toml` package metadata: `repository`, `readme`, `keywords`,
  `categories`, and an explicit package-file allowlist (#68)

### Deprecated

- `SpikenautTrainer` remains available as a deprecated alias for `PlasticityTrainer` to ease migration for existing git consumers, at both `plasticity_lab::SpikenautTrainer` and `plasticity_lab::trainer::SpikenautTrainer` (covering both the crate-root re-export and the direct module path). It is hidden from generated rustdoc (`#[doc(hidden)]`) and not part of the documented public API — it will be removed in a future release, so do not use it in new code.

### Fixed

- `TrainingConfig::use_reward_modulation` now gates reward-to-neuromodulator updates in `train_step` (was documented but always on)
- `TrainingConfig` deserializes missing fields via `#[serde(default)]` so older configs without `use_reward_modulation` still load (`true` by default)
- Trainer reward path uses `norepinephrine` after neuromod removed `cortisol` (API drift on git `main`)

### Removed

- Qodana Cloud scan workflow and `qodana.yaml` (membership expired; Clippy/Codacy remain)
- `tracing` from `[dependencies]` (#67, #68): it had no code in `src/` using
  it. `serde_json` moves from
  `[dependencies]` to `[dev-dependencies]`, since it is only used by
  `config.rs` tests.

### Changed

- **Breaking:** the public trainer type is renamed `SpikenautTrainer` → `PlasticityTrainer` (#65). The crate is pre-1.0 and reusable outside the Spikenaut application, so its primary public type should not carry an application-specific name. Migration: replace `plasticity_lab::SpikenautTrainer` with `plasticity_lab::PlasticityTrainer` in imports and usages; the API surface (`new`, `train_step`, `train_step_with_modulators`, `train_step_from_critic`, `run_session`) is unchanged.
- Documentation-only: clarified crate scope as the SNN learning/training orchestration layer above `neuromod`'s network dynamics and plasticity primitives; removed inaccurate claims that this crate owns STDP/R-STDP implementations or checkpointing/model serialization (README, crate rustdoc, `AGENTS.md`) (#64)
- Dependencies now resolve from crates.io: `neuromod = "0.6.0"` and optional
  `limbic-critic = "0.3.0"`. The `critic` feature remains opt-in.
- License switched from GPL-3.0 to dual MIT/Apache-2.0 (chore for better adoption and to align with Limen-Neural org standard; see #9 and master neuromod#19)
  - Added `LICENSE-MIT` and `LICENSE-APACHE-2.0`
  - Updated `Cargo.toml` with `license = "MIT OR Apache-2.0"`
  - Updated `README.md` license section and added badge
  - Added SPDX-License-Identifier headers to source files
  - Removed old GPL LICENSE

## [0.1.0] - 2026-04 (initial)

### Added

- Generic reward-modulated plasticity loops for SNNs around `neuromod::SpikingNetwork`
- `SpikenautTrainer`, `TrainingConfig`, `TrainingExample`, `TrainingSummary`
- Integration feature for `limbic-critic` and `axon-encoder`
