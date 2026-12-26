# Synfire temporal learning · LIM-1197

**Negative result.** The aligned mean was −0.152381. Aligned won zero of
five paired comparisons, tied once (seed 42) and lost four. The predeclared
rule required both of the following. Neither criterion passed.

1. The mean of the aligned target rate minus its own off-target rate must
   exceed zero. The observed mean was −32/210.
2. The aligned score must strictly exceed the shifted score on at least four
   seeds. It did so on 0/5.

The separate paired contrast (aligned minus shifted) was also negative at
−14/210. Keep this result in LIM-1425.

## Held-out results

Each cell shows the target firing rate minus the off-target firing rate in
spikes per active tick. Compare the exact integer numerators (7 × target
spikes − 2 × off-target spikes) over 42 before rounding. The last column
averages the five unrounded scores.

| Condition | 7 | 19 | 42 | 73 | 101 | Mean |
| --- | --- | --- | --- | --- | --- | ---: |
| untrained | 2/6 − 11/21 = -0.1905 | 2/6 − 10/21 = -0.1429 | 2/6 − 9/21 = -0.0952 | 0/6 − 10/21 = -0.4762 | 2/6 − 11/21 = -0.1905 | -0.219048 |
| aligned | 4/6 − 19/21 = -0.2381 | 4/6 − 13/21 = 0.0476 | 4/6 − 10/21 = 0.1905 | 0/6 − 19/21 = -0.9048 | 4/6 − 11/21 = 0.1429 | -0.152381 |
| reversed | 4/6 − 19/21 = -0.2381 | 4/6 − 13/21 = 0.0476 | 4/6 − 10/21 = 0.1905 | 0/6 − 19/21 = -0.9048 | 4/6 − 11/21 = 0.1429 | -0.152381 |
| shuffled | 4/6 − 19/21 = -0.2381 | 4/6 − 13/21 = 0.0476 | 4/6 − 10/21 = 0.1905 | 0/6 − 19/21 = -0.9048 | 4/6 − 11/21 = 0.1429 | -0.152381 |
| shifted | 4/6 − 17/21 = -0.1429 | 4/6 − 11/21 = 0.1429 | 4/6 − 10/21 = 0.1905 | 0/6 − 17/21 = -0.8095 | 4/6 − 10/21 = 0.1905 | -0.085714 |
| modulation_disabled | 2/6 − 11/21 = -0.1905 | 2/6 − 10/21 = -0.1429 | 2/6 − 9/21 = -0.0952 | 0/6 − 10/21 = -0.4762 | 2/6 − 11/21 = -0.1905 | -0.219048 |
| final_reward_only | 2/6 − 11/21 = -0.1905 | 2/6 − 11/21 = -0.1905 | 2/6 − 11/21 = -0.1905 | 2/6 − 11/21 = -0.1905 | 2/6 − 11/21 = -0.1905 | -0.190476 |

Aligned and shifted fired on the same number of target ticks in every pair
(16/30 pooled). Aligned fired on 72/105 off-target ticks versus 65/105 for
shifted. The paired mean difference was −0.066667. The reversed and shuffled
controls reproduced every aligned held-out spike tick despite different L1
weight changes. The untrained and modulation-disabled scores also matched.
The data give no evidence of an advantage from aligning rewards here.

All 2,800 frozen evaluation ticks preserved plasticity bits. None of the
training, development or held-out samples in the 35 records was silent or
saturated over its full duration. Seed 73 missed every target in the primary
pair but fired off target. No output or seed was discarded.

## Protocol

The [issue](https://linear.app/rpd-34/issue/LIM-1197) records the choices
made before scoring. Use the [pinned Synfire ring](../../fixtures/external/synfire.pin.json)
and [generation convention](../../fixtures/external/README.md) from main
`6bddae6`. A unit pulse on channels 0–9 at tick i starts probe-i. Feedback
advances one group of ten per tick and wraps after channels 40–49. Each
20-tick sample starts from zero. A tick is one discrete update.

The [plan](plan.json) combines the existing event schedule with the five
seeds from [probe.json](../probe.json). Use the [shared runner](../README.md)
unchanged. Training uses probes 0–3 in order. On the second pass, mark
channels 0–9 positive on probes 1 and 3 and 20–29 negative on probes 0 and 2.
Aligned rewards follow two ticks later at 9, 8, 11, 10 in sample order.
Shifted pays the same rewards at 8, 7, 10, 9. The two conditions share the
input stream, initial state and RNG streams. After reset a negative reward
leaves dopamine at zero. It does not supply symmetric negative learning.

Probes 4–5 are development only. Pool probes 6–7 by active tick, excluding
13 quiet pre-pulse ticks. Target ticks are 6, 11, 16 and 7, 12, 17 respectively.
Other active groups are off target. The split holds out pulse onsets on one
synthetic ring. The earlier harness smoke check already used these stimuli
and the seed-7 timing plan. These are repeated synthetic patterns with
different onsets, so this test cannot establish generalization to new rings.

Separately, the frozen reference check sets weights to 0.1 on all channels
or only on channels 0–9 with zero elsewhere. With threshold 0.3 and amplitude
0.8 on probe-0, the all-channel readout saturated at 20/20. The selective
readout fired at 0, 5, 10, 15. Both repeated twice each at seeds 7 and 19.
These fixed weights are excluded from training and scoring.

## Reproduce

From the repository root with the locked crates cached, use the following
commands. The test replays the runner, compares every byte with the
[35 raw records](results.jsonl), checks pairing and prints the table.

~~~sh
cargo +1.88.0 run --locked --offline --manifest-path experiments/Cargo.toml -- experiments/synfire/plan.json fixtures/external/synfire.json > synfire.jsonl
cargo +1.88.0 test --locked --offline --manifest-path experiments/Cargo.toml runner::synfire -- --nocapture
~~~

The LF-delimited JSONL SHA-256 on Rust 1.88.0 and 1.101.0 was
`e8675db15acd72500b2b142ef4052a047ad9920d695d75cc15d6a7a4e1b480d6`.
