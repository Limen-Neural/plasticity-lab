# Offline experiments

From the checkout root, cache the locked dependencies once if needed. The
The [paired N-MNIST experiment](nmnist/README.md) uses real event-camera recordings and native CPU reference checks.
runner is a private test utility with its own lockfile. Replay needs only the
two JSON files per model, the plan, this checkout and cached Rust crates.

```sh
cargo +1.88.0 fetch --locked --manifest-path experiments/Cargo.toml
cargo +1.88.0 test --locked --offline --manifest-path experiments/Cargo.toml
cargo +1.88.0 run --locked --offline --manifest-path experiments/Cargo.toml -- experiments/probe.json fixtures/external/synfire.json > synfire.jsonl
```

Rust 1.88.0 is the minimum. For the other probes replace the final input
with `fixtures/external/mlp.json`, `fixtures/external/synfire-cnn.json` or
`fixtures/external/neurocuda-cnn.json` and choose a separate output path.
Check the exit status before consuming output. The writer streams one complete
seed/condition record at a time. Discard partial output after a failed run.

The [Synfire temporal learning report](synfire/README.md) includes the fixed
plan, all five seeds and raw results for each control.

For the real MNIST digit pairs, see the [NeuroCUDA protocol](mnist/README.md)
and its per-seed results. The synthetic bar probe is not a classification test.

The [cross-model validity report](validity/README.md) compares aligned rewards
with matched controls on the pinned Synfire, MNIST and N-MNIST replays.

## Input contract

Use [the probe pins and traces](../fixtures/external/README.md) as examples.
The runner reads `name.pin.json` beside `name.json`. The trace SHA-256 covers
exact file bytes. Keep JSON line endings LF. The pin records source and
simulation conventions. Generation verifies the source graph separately.

A trace has a channel count and ordered samples. Each sample has a unique ID,
a split (`train`, `development`, `held_out`), a binary label and an array
of ticks. Each tick is a strictly increasing list of zero-based spike indices.
Use an empty list for a quiet tick. All samples share the pin's duration and
flattened shape. The dense readout supports 1 through 65,536 channels.
Supply both labels in every split and balance training labels
with at least two training samples per label.
Keep preprocessing external. To test order sensitivity, reorder the training
samples and update the trace digest in a separate pin.

## Protocol v1

The [smoke plan](probe.json) supplies seeds, threshold, reward learning rate,
input spike probability, reward delay and shift in ticks. Each seed initializes
one LIF readout with weights uniform in [0.01, 0.06), per-step renormalization
disabled and other parameters from neuromod 0.8.0. Use separate seeded StdRng
streams for initialization, reward shuffling, training and evaluation. The
seed, plan, input order and initial state are matched across conditions.
Active channels receive the plan's stimulus amplitude and inactive channels
receive zero. Neuromod uses that amplitude for predictive drive and as the
probability of a sampled input timestamp above its 0.01 cutoff. Use a value
in (0.01, 1]. The initial LIF threshold must be in [0.05, 0.50]. The engine adapts it during
training and restores the trained value after each evaluation tick.

Reset runtime, traces and modulators at each training sample boundary while
retaining learned weights and thresholds. Follow the trace with delay_ticks
quiet steps and one payout step. Training trials are limited to 4,096 ticks
including the trace, delay and payout step. This bounds the dense readout
work per sample even when the delay is mistyped. Reward pulses last one step. Conditions are

- `untrained` skips training.
- `aligned` assigns +1 to label 1 and −1 to label 0.
- `reversed` negates each assignment.
- `shuffled` permutes assignments while preserving balance and excluding both aligned and reversed assignments.
- `shifted` advances payout by shift_ticks on the same input.
- `modulation_disabled` offers aligned rewards with reward modulation off.
- `final_reward_only` pays +1 only on the last label-1 training sample.
  Subsequent label-0 samples still run with zero reward. After a reset,
  a negative pulse leaves dopamine at zero, so paying only a trailing
  negative label would remove the single positive learning opportunity.

Evaluation visits development and held-out samples in file order with a new
RNG stream. Each starts with fresh runtime and restored traces/modulators.
The record includes the number of ticks checked. Every evaluation tick must
preserve the trained plasticity bits, including all weights. Drift aborts replay
and reports the sample and tick.

## Timing a reward inside a trace

By default the anchor is the first tick after the trace. An optional
`reward_events` list instead supplies a zero-based anchor tick inside each
training sample, in training ID order. Each sample still has one pulse and the
same tail length. The payout tick is anchor + delay_ticks, less shift_ticks
for the shifted control. Set `shift_ticks` in `1..=delay_ticks`. The event selects
timing only, with polarity still determined by the label and condition.

For the LIM-1197 timing smoke check, run this one-seed plan.

```sh
cargo +1.88.0 run --locked --offline --manifest-path experiments/Cargo.toml -- experiments/synfire-events.json fixtures/external/synfire.json > events.jsonl
```

The positive events mark channels 0–9 on their second pass. The negative
events mark channels 20–29 on their second pass. With seed 7, probe-1 has
a positive event at tick 6, paid at 8 aligned and 7 shifted. Both ticks
have continuing input. The trace, seed, initial state and RNG streams are
matched. This checks wiring only. LIM-1197 owns the final phase choice,
trial design, seeds and metrics.

## Raw results

Each JSON line has schema `plasticity-lab.replay.v1`, the entire pin and plan,
seed, condition, initial-state SHA-256, ordered training IDs, offered reward
schedule, L1 weight change, frozen-state check and per-sample outputs. RNG
markers are the next u64 after each phase. The output encodes `seed`,
`evaluation_seed`, `plan.seeds` entries and both RNG markers as decimal
strings so readers using floating-point JSON numbers can join runs exactly.
Input plans accept unsigned 64-bit seeds as integers or decimal strings. Compare training markers among
trained controls and evaluation markers across all conditions. Training outputs
include the quiet tail. The untrained baseline emits only evaluation outputs.

Use split and ID to join samples. LIM-1197 can group zero-based spike ticks by
phase. LIM-1198 can compare input counts and readout spike counts by label.
LIM-1193 can pair the same IDs across model pins. LIM-1425 can group records
by trace hash, seed and condition. Keep every seed, including outputs marked
silent (zero spikes) or saturated (a spike on every tick). These synthetic
probes exercise the protocol. Each experiment defines its own scoring rule,
dataset, model-specific preprocessing and final plan.
