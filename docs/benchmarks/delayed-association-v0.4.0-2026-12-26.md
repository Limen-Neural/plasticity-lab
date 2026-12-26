# Delayed-reward association v0.4.0 candidate results — 2026-12-26

[LIM-1424](https://linear.app/rpd-34/issue/LIM-1424) repeated the
[historical protocol](delayed-association.md) on the v0.4.0 candidate at
`4bc1c13c7d4f620e48adb2384d9bf3fb48ea460e` ([PR #141](https://github.com/Limen-Neural/plasticity-lab/pull/141)).
The `Cargo.lock` Git blob was `f03172709a8f8fca41f16d2aa2ed7fe2a32c0619`.
The locked registry versions were neuromod 0.8.0, limbic-critic 0.4.0
(with `critic` enabled), and rand 0.10.5. Runs were offline on a Windows
x86-64 CPU (`x86_64-pc-windows-msvc`) with Rust 1.100.1 and 1.88.0 (MSRV).

## README starter

The [minimal reward-modulated session](../../README.md#2-minimal-reward-modulated-session)
ran verbatim as a temporary Cargo example and passed its spike and drift
assertions. With `StdRng` seed `0x5EED`, it processed 8 steps at mean reward
1.0 and emitted 32 spikes (8 per reported neuron). A second run with post-session
readouts found all 32 reported input weights and all weight deltas finite.
Weights started at 0.25 and finished in [0.247095376, 0.251897693].
Maximum absolute drift was 0.002904624. The README starter
[requires at least one absolute weight delta greater than 0.00001](https://github.com/Limen-Neural/plasticity-lab/blob/4bc1c13c7d4f620e48adb2384d9bf3fb48ea460e/README.md#L127-L133)
to demonstrate measurable movement during training. The frozen readout
check applies after training and requires bit-for-bit preservation of the
learned plasticity state.
The instrumented replay gave the same values on both Rust versions.

## Delayed-reward association

```bash
cargo test --locked --offline --all-features association -- --nocapture
cargo +1.88.0 test --locked --offline --all-features association -- --nocapture
```

All six association tests passed on both toolchains. The assay retained four
training trials (IDs 0–3), development IDs 100–107 (seeds 1, 2, 3), and
final held-out IDs 200–207. It used independent split-specific stimulus/order
RNGs, the same eight silent ticks before payout, and the same three conditions
(aligned, balanced pairwise label reversal, and modulation disabled).
The run used the historical parameters, seeds, and margins throughout.

D is held-out class A spikes per neuron per tick minus the class B rate.
Every final seed and the mean passed both fixed margins
(`D_aligned >= 0.05` and `D_aligned - D_shuffled >= 0.05`) and the
disabled control had D = 0 throughout. The scores match the historical
baseline to six decimal places.

| Final seed | Aligned D | Shuffled D | Disabled D | Paired advantage |
| --- | ---: | ---: | ---: | ---: |
| 11 | 0.166667 | -0.166667 | 0.000000 | 0.333333 |
| 29 | 0.333333 | -0.333333 | 0.000000 | 0.666667 |
| 47 | 0.250000 | -0.333333 | 0.000000 | 0.583333 |
| 71 | 0.333333 | -0.333333 | 0.000000 | 0.666667 |
| 101 | 0.166667 | -0.208333 | 0.000000 | 0.375000 |
| **Mean** | **0.250000** | **-0.275000** | **0.000000** | **0.525000** |

A temporary copy of the test on Rust 1.100.1 logged the existing training
and readout summaries and checked checkpoint weights for finiteness. It
reproduced the scores above. All eight weights in each of the 15 final
checkpoints were finite. Across seeds, final weights ranged from
0.360628068 to 0.662654817 (aligned), 0.353270471 to 0.654847622 (shuffled),
and stayed at 0.5 (disabled).

Each cell below shows training spikes, held-out A/B spikes, and maximum
absolute checkpoint weight drift from 0.5, in that order. The aggregate
sums counts and takes the maximum drift across seeds.

| Final seed | Aligned | Shuffled | Disabled |
| --- | --- | --- | --- |
| 11 | 42 · 24/16 · 0.135339 | 40 · 16/24 · 0.146195 | 44 · 24/24 · 0.000000 |
| 29 | 40 · 24/8 · 0.152055 | 42 · 8/24 · 0.154848 | 44 · 24/24 · 0.000000 |
| 47 | 38 · 24/12 · 0.162655 | 44 · 8/24 · 0.146730 | 48 · 24/24 · 0.000000 |
| 71 | 40 · 24/8 · 0.147733 | 40 · 8/24 · 0.154796 | 44 · 24/24 · 0.000000 |
| 101 | 38 · 24/16 · 0.145719 | 40 · 14/24 · 0.139125 | 40 · 24/24 · 0.000000 |
| **Aggregate** | **198 · 120/60 · 0.162655** | **206 · 54/120 · 0.154848** | **220 · 120/120 · 0.000000** |

For all 120 final readout trials (five seeds × three conditions × eight
trials), the existing assertions verified bitwise equality of plasticity
state before and after frozen readout against the trained state. Readout
advanced runtime for six ticks per trial. The serialized training
checkpoint was byte-identical after each condition's readout and all
training RNG states matched their pre-evaluation clones.

## Verification scope

The full locked default and all-feature suites, formatting, and all-feature
Clippy passed locally on Rust 1.100.1. The candidate evidence covers this
synthetic CPU fixture on one 64-bit Windows target. The extra association
diagnostics were collected on Rust 1.100.1 only. Temporary probes were removed
after the runs. The historical result and checked-in fixtures remain as
recorded in the tested revision.
