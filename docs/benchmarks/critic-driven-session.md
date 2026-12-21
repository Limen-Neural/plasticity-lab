# Critic-driven session qualification record

This record preserves the fixture, dependency versions, and results for the
[LIM-1052](https://linear.app/rpd-34/issue/LIM-1052/testintegration-validate-critic-driven-plasticity-lab)
integration qualification of the optional `critic` feature in
plasticity-lab 0.4.0. The runnable artifacts are
`examples/critic_driven_session.rs` (demonstration) and
`tests/critic_session.rs` (regression coverage, `critic` feature only).

## Fixture

The [LIM-1189](https://linear.app/rpd-34/issue/LIM-1189/testinterop-build-an-offline-synfire-and-hugging-face-snn-fixture)
offline synfire/Hugging Face fixture harness was not yet available, so this
qualification pins an interim, self-contained deterministic trace inside the
repository (no external data):

- **Stimulus trace** (`PINNED_TRACE`): 8 ticks, 6 channels, 2 LIF neurons.
  Two channels per group fire per tick, groups rotating 0–1 → 2–3 → 4–5 with
  amplitudes [1.0, 0.8, 0.6, 0.9, 0.7, 0.5, 0.8, 0.6].
- **Observation sequence** (`OBJECTIVES`): objectives
  [0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0, 0.25] with constant volatility 0.1
  (serotonin) and stress 0.2 (norepinephrine), read through a real
  `limbic_critic::TDCritic` with EMA learning rate `alpha = 0.5`.
- **Pinned vectors** (`PINNED_VECTORS`): the exact
  `ModulatorVector` channels per tick, used both as the regression baseline
  for the critic and as the literal `NeuroModulators` for the
  explicit-modulator comparison path.
- **Held-out readout trace** (`HELD_OUT_TRACE`): 4 ticks of simultaneous
  cross-group activations at amplitudes and group combinations the training
  trace never presents — genuinely held-out, not a replay of training ticks.
- **Engine RNG seed**: `0xC1A7` for both compared training paths; `0xE7A1`
  for the frozen readout.
- **Network**: `SpikingNetwork::with_dimensions(2, 0, 6)`, weights 0.5,
  threshold 0.12, `RmStdpConfig { tau_eligibility: 100.0, reward_lr: 8.0,
  ..Default::default() }`.

Fixture revision: introduced in the commit that added this record; the pinned
constants live in `examples/critic_driven_session/fixture.rs` (shared by the
example and `tests/critic_session.rs` via `#[path]` include) and must move
together. When the LIM-1189 harness lands, swap this interim trace for the
harness fixture and re-record.

## What the qualification demonstrates

1. A real `TDCritic` produces the pinned `ModulatorVector`s from the
   deterministic observation sequence within `1e-6` (regression baseline
   against silent mapping changes in `limbic-critic`).
2. The critic-driven session (bridge `to_neuromodulators` +
   `train_step_with_modulators_and_rng`) replays **bitwise** through the
   explicit-modulator path from the same initial network state and RNG
   stream, with the same converted vector values copied field-by-field into
   `NeuroModulators`. This proves the seeded explicit-modulator API is
   deterministic and the bridge mapping is 1:1, independent of platform
   rounding.
3. The pinned decimal baseline tracks the live critic within `1e-6` on every
   platform. `f32::tanh` is platform libm and differs in the last ulp across
   CI targets, so comparing the decimal literals bitwise against the live
   critic — or running the explicit path from the decimal literals while
   requiring bitwise state equality — is not a portable assertion. The
   original revision of this record required exactly that and failed the
   three-OS and MSRV CI jobs on the first push; the comparison was
   redesigned as in points 2–3 and per-tick spike indices still matched the
   critic path on every platform either way.
4. The `train_step_from_critic` entry point steps with deterministic input,
   installs the converted modulators, and drives real plasticity.
5. Frozen evaluation (`run_eval_with_rng`) on a separate network instance
   restored from the trained checkpoint preserves every plasticity bit
   (modulators, R-STDP config, thresholds, decay, weights, eligibility
   traces) across held-out steps (the `HELD_OUT_TRACE` cross-group patterns)
   while advancing runtime dynamics.

## Environment and results

| Item | Value |
| --- | --- |
| plasticity-lab candidate | 0.4.0 (unpublished; version pinned on main by PR #134) |
| neuromod | 0.8.0 (registry) |
| limbic-critic | 0.4.0 (registry, optional `critic` feature) |
| rand | 0.10.5 (registry) |
| Development toolchain | Rust 1.100.1 |
| MSRV toolchain | Rust 1.88.0 (`package.rust-version`) |

Commands and outcomes (both toolchains, locked, unchanged `Cargo.lock`):

| Check | 1.100.1 | 1.88.0 |
| --- | --- | --- |
| `cargo test --locked` | pass | pass |
| `cargo test --locked --all-features` | pass (4 new `critic_session` tests) | pass (4 new `critic_session` tests) |
| `cargo run --locked --all-features --example critic_driven_session` | pass | pass, identical output |
| `cargo fmt --check` | pass | — |
| `cargo clippy --locked --all-targets --all-features -- -D warnings` | pass | — |
| `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features` | pass | — |

The example's per-tick spike indices, weight updates, and frozen-evaluation
summary were identical on 1.100.1 and 1.88.0 (final weights
`[[0.3701166, 0.36966565, 0.3421944, 0.28716806, 0.31509933, 0.31575593]; 2]`,
frozen readout 4 steps / 8 spikes, plasticity preserved).

## First-push CI finding and comparison redesign

The first pushed revision compared the critic path bitwise against an
explicit path built from the pinned *decimal* literals. It passed locally on
x86_64 GNU/Linux but failed `Build & Test` on all three CI operating systems
and the MSRV job at the final bitwise assert: each platform's `f32::tanh`
(libm) rounds at least one of the eight pinned computations one ulp away
from the fixture-generating platform, so the live critic vectors differed
from the decimals by up to `1e-6` while the baseline test's `1e-6` tolerance
still passed. The comparison was redesigned (points 2–3 above): the bitwise
replay uses the critic's actual vector values, and the decimal baseline is
checked tolerantly. Per-tick spike indices matched on every platform both
before and after the redesign.

## Packaged-candidate qualification

Run from the clean qualified commit (see `RELEASE.md` steps 3–5):

| Check | Result |
| --- | --- |
| `cargo package --locked --list --all-features` | pass; `examples/critic_driven_session.rs` and `tests/critic_session.rs` included |
| `cargo package --locked --all-features` | pass |
| `cargo publish --dry-run --locked --all-features` | pass |
| extracted-archive `cargo test --locked` / `--all-features` | pass |
| extracted-package consumer smoke test (Rust 1.88.0, registry siblings, example run) | pass |

The consumer smoke test builds an independent crate against the extracted
0.4.0 package with registry `neuromod = "0.8"` and `limbic-critic = "0.4"`
(`critic` feature enabled) and runs the `critic_driven_session` example on
Rust 1.88.0, reproducing the in-repo output exactly.

## Scope of the evidence

This is qualification of the optional critic integration path on a pinned
synthetic trace, not a general task-accuracy claim. SmallRng/StdRng streams
are target-width dependent; reproduction is claimed for 64-bit targets only,
matching the `tests/association.rs` protocol.
