# Critic-driven session qualification record

This record preserves the fixture, dependency versions, and results for the
[LIM-1052](https://linear.app/rpd-34/issue/LIM-1052/testintegration-validate-critic-driven-plasticity-lab)
integration qualification of the optional `critic` feature in
plasticity-lab 0.4.0. The runnable artifacts are
`examples/critic_driven_session/` (demonstration) and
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
- **Pinned vectors** (`PINNED_VECTORS`): decimal snapshots of the critic's
  `f32` channels per tick, used **only** as the tolerance baseline (checked
  within `1e-6`). The bitwise replay paths use the *live* critic vectors,
  not these decimals — see "What the qualification demonstrates".
- **Held-out readout trace** (`HELD_OUT_TRACE`): 4 ticks of simultaneous
  cross-group activations at amplitudes and group combinations the training
  trace never presents — genuinely held-out, not a replay of training ticks.
- **Engine RNG seed**: `0xC1A7` for both compared training paths; `0xE7A1`
  for the frozen readout.
- **Network**: `SpikingNetwork::with_dimensions(2, 0, 6)`, weights 0.5,
  threshold 0.12, `RmStdpConfig { tau_eligibility: 100.0, reward_lr: 8.0,
  renormalize_weights: false, ..Default::default() }`. Per-step L1
  renormalization is disabled on purpose: neuromod's normal step otherwise
  rescales every weight row toward its L1 budget regardless of reward, so a
  weight-drift assertion could pass without any reward-modulated STDP. With
  the pass off, `apply_stdp` is the only code path that moves a weight, and
  it updates only when dopamine exceeds its rewarding threshold
  (`dopamine_lr >= 1e-6`). A zero-dopamine control session (identical
  vectors, dopamine forced to `0.0`) must therefore keep every weight
  bit-identical to the pinned start — the discriminating control that
  attributes the critic session's weight changes to reward, not
  normalization.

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
3. **Reward, not normalization, drives the weight updates.** The
   zero-dopamine control (identical vectors, dopamine `0.0`, renormalization
   disabled) leaves every weight bit-identical to the pinned start, while
   the critic session under the identical fixture changes weights — the
   change is attributable to critic dopamine driving R-STDP. The
   plasticity-bit snapshot includes the `RmStdpConfig::renormalize_weights`
   policy bit, so freeze and checkpoint checks also cover the
   normalization policy itself.
4. The pinned decimal baseline tracks the live critic within `1e-6` on every
   platform. `f32::tanh` is platform libm and differs in the last ulp across
   CI targets, so comparing the decimal literals bitwise against the live
   critic — or running the explicit path from the decimal literals while
   requiring bitwise state equality — is not a portable assertion. The
   original revision of this record required exactly that and failed the
   three-OS and MSRV CI jobs on the first push; the comparison was
   redesigned as in points 2 and 4 (baseline) and per-tick spike indices
   still matched the critic path on every platform either way.
5. The `train_step_from_critic` entry point installs the converted
   modulators and provably consumes the supplied stimulus, in two distinct
   senses. The regression test constructs `ModulatorVector::new(0.4, 0.1,
   0.5, 0.2)` directly and asserts exact first-tick LIF **output** spikes
   `vec![0, 1]` — LIF firing follows the deterministic stimulus drive
   through the weights, so the output spikes do not depend on the RNG
   draws — plus encoded `input_spike_times` of
   `[step, step, -1, -1, -1, -1]`: with the pinned neuromod 0.8.0 encoding
   (verified against its `encode_input_spikes`), the thread-local RNG
   **samples** one Bernoulli draw per channel with `|stimulus| > 0.01`
   (spiking iff `random_range(0.0..1.0) < |stimulus|`, always true at
   amplitude 1.0; channels at or below the threshold are never drawn), and
   those sampled timestamps feed STDP eligibility, not the output spikes.
   The test also requires
   bitwise state equality with the seeded explicit-modulator path stepped
   from the identical preconditioned state. The plasticity outcome is
   additionally made deterministic by preconditioning nonzero eligibility
   traces before the step: `apply_stdp`'s decay + dopamine-driven update
   then moves weights regardless of which input timestamps are sampled.
   The example's demo prints the LIF output spikes from a later tick
   informationally (they are likewise drive-determined) and keeps only the
   deterministic weight-drift assertion.
6. Frozen evaluation (`run_eval_with_rng`) on a separate network instance
   restored from the trained checkpoint preserves every plasticity bit
   (modulators, R-STDP config including the normalization policy bit,
   thresholds, decay, weights, eligibility traces) across held-out steps
   (the `HELD_OUT_TRACE` cross-group patterns) while advancing runtime
   dynamics. The deserialized instance is verified against the trained state
   *before* the reset, and the reset restores the deserialized instance's
   own modulators and eligibility traces — a serialization defect surfaces
   as a failed fidelity check instead of being masked by values copied from
   the trained network.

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
| `cargo test --locked --all-features` | pass. `critic_session` test count by revision (verified from source): **4** through `9be4d51`/`f5d7ab5`; **5** from `177ac19` (zero-dopamine control added) through `867f868`/`a810482`; **6** from `4f7c6b4` (entry-point test split into the stimulus-consumption and explicit-path tests) through the current head | pass (same) |
| `cargo run --locked --all-features --example critic_driven_session` | pass | pass, identical output |
| `cargo fmt --check` | pass | — |
| `cargo clippy --locked --all-targets --all-features -- -D warnings` | pass | — |
| `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features` | pass | — |

The `—` cells are deliberate: fmt, clippy, and rustdoc are development-toolchain
checks and were not run under the MSRV toolchain; the MSRV gate is the locked
default and all-feature test suites, which pass.

## Evidence pointers

- **Immutable evidence for this qualification:** this record and the PR diff
  at the qualified commit. The per-tick tables and weight snapshots below
  were captured at the recorded commits and are not updated retroactively.
- **Evolving pointer:** the README links this record via
  `blob/main/docs/benchmarks/critic-driven-session.md`, which intentionally
  tracks `main`. Readers reproducing this exact qualification should use the
  record at the qualified commit SHA, not `main`.
- **CI evidence:** recorded per revision below; hosted CI (ubuntu, macOS,
  windows, MSRV, browser WASM, and the quality/check bots) runs the same
  locked commands.

CI runs for this qualification (GitHub Actions,
`Limen-Neural/plasticity-lab`):

| Revision | Run | Outcome |
| --- | --- | --- |
| `d7fccef` (first push; decimal-literal bitwise comparison) | [50921311484](https://github.com/Limen-Neural/plasticity-lab/actions/runs/50921311484) | `Build & Test` failed on ubuntu/macos/windows and `MSRV` at the final bitwise assert; browser WASM passed |
| `e4b9d8e` (redesigned comparison, held-out readout) | [50922604840](https://github.com/Limen-Neural/plasticity-lab/actions/runs/50922604840) | run marked failed: the macOS job was cancelled before testing; ubuntu, windows, MSRV, and browser WASM passed |
| `9be4d51` (first-push findings addressed) | [50924643927](https://github.com/Limen-Neural/plasticity-lab/actions/runs/50924643927) | all 18 checks green (ubuntu, macOS, windows, MSRV, browser WASM, SonarCloud, CodeScene, CodeRabbit, cubic, qlty, DeepSource, Codacy, Codecov) |
| `177ac19` (code-qualified head: renormalization control, checkpoint fidelity, unified bit snapshot) | [51239832825](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51239832825) | ubuntu, windows, MSRV, and browser WASM green; the macOS job was **cancelled before any steps ran** (runner-acquisition error), so macOS is *unverified for `177ac19` in that run* — the `9be4d51` macOS job predates the new checks and cannot substitute for them |
| `fd2dbd4` (record-only edit of this file) | [51242309636](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51242309636) | all 18 checks green **including macOS**, which therefore ran the full strengthened suite (the `177ac19` checks) — the successful macOS evidence for those checks |
| `867f868` (entry-point stimulus-consumption strengthening) | [51245512447](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51245512447) | ubuntu, windows, MSRV, and browser WASM green; the macOS job was again **cancelled before any steps ran** (the same hosted-runner capacity issue), so macOS verification of the entry-point strengthening is still pending a healthy macOS runner — the strengthened assertions were verified locally on Linux (1.100.1 and 1.88.0) and in the extracted archive and consumer crate |
| `4f7c6b4` (entry-point test split; first revision with the six-test suite) | [51271308733](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51271308733) | all 19 checks green **including macOS**, on the six-test suite — completing the three-OS evidence for the strengthened checks |
| `52ff3e9` (merge of main `f0bfce5`: CI archive-qualification gate, `RELEASE.md`; no library or test changes) through `0bf1035` (record-only edits) | [51596542403](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51596542403) at `9e01d31` | all checks green including macOS on the six-test suite; the `0bf1035` run [51597681200](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51597681200) hit the macOS runner cancellation again (all other checks green) |

GitHub's macOS arm64 hosted runners were repeatedly unavailable during this
qualification (the cancellations above are runner-capacity events, not test
failures). Every CI run is linked from the PR's Checks tab, and re-running a
failed macOS job from the Checks tab is the maintainer's one-click remedy.

Qualification of the strengthened entry-point assertions (added at
`867f868`): run [51245512447](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51245512447)
covered them on ubuntu, windows, MSRV, and browser WASM (macOS cancelled
before testing), and run [51271308733](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51271308733)
at `4f7c6b4` — all 19 checks green, **including macOS** — completed the
three-OS evidence on the six-test suite. Selected post-split milestones
(not an exhaustive list): `52ff3e9` merged main `f0bfce5`, bringing the CI
archive-qualification gate and `RELEASE.md` changes with no library or test
changes, and `9e01d31` is the latest revision with a fully green run —
[51596542403](https://github.com/Limen-Neural/plasticity-lab/actions/runs/51596542403),
all checks green **including macOS** on the six-test suite. Later
documentation and comment-only edits (`0bf1035`, `cf3a717`, `71fb66b`) run
under the same CI; every run is linked from the PR's Checks tab.

The example's per-tick spike indices, weight updates, and frozen-evaluation
summary were identical on 1.100.1 and 1.88.0. With renormalization disabled,
critic dopamine grows the weights through reward-modulated STDP instead of a
rescale fighting the update: final weights after the 8-tick session are
`[[0.60041195, 0.59994745, 0.5686549, 0.506525, 0.53761697, 0.5382933]; 2]`
(both neurons; initial `[[0.5; 6]; 2]`), and the zero-dopamine control
leaves `[[0.5; 6]; 2]` bit-identical. Frozen readout 4 steps / 8 spikes,
plasticity preserved.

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
| `cargo package --locked --list --all-features` | pass; `examples/critic_driven_session/` and `tests/critic_session.rs` included |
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
