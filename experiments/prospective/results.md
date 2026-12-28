# LIM-1425 locked evaluation results

The [2026-12-27 protocol](protocol.md) was published in commit `137ed3b`
before generating the fresh traces. None of the five benchmarks met the
pre-registered attribution gate. The findings below apply to the locked
readouts and cannot support a release claim of alignment-specific learning.

- **Synthetic Synfire.** Aligned phase contrast averaged −0.1700 in both
  orders and tied both reversed and the named shuffled control at all seeds.
  All six reward assignments met or exceeded the aligned statistic in both
  orders. The active-channel count is constant after onset, giving zero
  input-only contrast despite the deterministic phase encoded in channel IDs.
- **MNIST.** Forward p-values of 0.001 and 0.002 cleared the 0.01 cutoff.
  Both pairs remained below chance for every aligned seed and order.
  Forward aligned-minus-shuffled gains averaged 0.00083 for 0–1 and
  0.00461 for 3–8, below the 0.02 minimum. The ranking shifts associated
  with aligned rewards did not meet the criterion for useful learning.
- **N-MNIST.** Aligned AUROC was 0.14583 for the Synfire prefix and 0.00000
  for NeuroCUDA on every seed in both orders. Both forward permutation
  p-values were 1.000. Synfire aligned, reversed and shuffled tied, and
  145 of 240 aligned outputs saturated in each order. NeuroCUDA saturation
  depended on reward condition even though aligned AUROC stayed at zero.
  Reversing training changed the final paid example on both extractors
  with zero change in aligned AUROC on every seed.

The digit permutation p-values compare the aligned statistic with the
pre-registered distribution of balanced reward schedules. Aligned reward
signs alternate in both training orders. The balanced draws can change sign
runs, reward recency, and the last positive payout. Those timing differences
can affect an order-sensitive readout, so the permutation comparison alone
cannot isolate reward–label alignment. The locked attribution gate still
failed for every benchmark.

## Integrity and leakage checks

Each replay ran twice. All 40,370 records reproduced byte for byte, and all
72,125,680 frozen evaluation ticks preserved plasticity state. The checks
matched initialization, RNG markers, reward timing and assigned values
within seed and order. The N-MNIST native pool checks covered 229,376 Synfire
and 3,670,016 NeuroCUDA values. See the pinned [input hashes](inputs.sha256)
and [replay hashes](replay.sha256).

Fresh digit holdouts were disjoint from the previous readout splits by ID,
and no held-out raw example duplicated retained training or development
bytes. The prior exposure of the frozen extractors to those examples is
unknown. Synthetic Synfire varies onset in the same deterministic ring.
Seed SD is conditional on this split and does not estimate uncertainty from
a different dataset or checkpoint.

## Per-seed measurements

Seed SD describes paired variation on fixed examples. The ceiling column applies only to the synthetic ring and counts outputs firing on every post-onset tick. Permutation tests compare integer score numerators. Backward p-values are descriptive.

### ring-forward

Permutation p = 1.0000 (6/6 assignments at least as high as aligned). Final positive payout: `probe-3`. Frozen-state checks: 7,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| shuffled | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| shifted | -0.24375 | 0.10000 | 0.13125 | -0.75000 | 0.13125 | -0.04375 ± 0.04739 | 0 | 0 / 0 / 0 |
| final_reward_only | -0.10000 | -0.10000 | -0.10000 | -0.10000 | -0.10000 | -0.07000 ± 0.42682 | 3 | 0 / 0 / 0 |
| modulation_disabled | -0.10000 | -0.30000 | 0.02500 | -0.46875 | -0.10000 | +0.01875 ± 0.30870 | 3 | 0 / 0 / 0 |
| untrained | -0.10000 | -0.30000 | 0.02500 | -0.46875 | -0.10000 | +0.01875 ± 0.30870 | 3 | 0 / 0 / 0 |
| input_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | -0.17000 ± 0.42682 | 3 | — |

### ring-backward

Permutation p = 1.0000 (6/6 assignments at least as high as aligned). Final positive payout: `probe-1`. Frozen-state checks: 7,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| shuffled | -0.27500 | 0.06875 | 0.13125 | -0.87500 | 0.10000 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| shifted | -0.24375 | 0.10000 | 0.13125 | -0.75000 | 0.13125 | -0.04375 ± 0.04739 | 0 | 0 / 0 / 0 |
| final_reward_only | -0.10000 | -0.10000 | -0.10000 | -0.10000 | -0.10000 | -0.07000 ± 0.42682 | 3 | 0 / 0 / 0 |
| modulation_disabled | -0.10000 | -0.30000 | 0.02500 | -0.46875 | -0.10000 | +0.01875 ± 0.30870 | 3 | 0 / 0 / 0 |
| untrained | -0.10000 | -0.30000 | 0.02500 | -0.46875 | -0.10000 | +0.01875 ± 0.30870 | 3 | 0 / 0 / 0 |
| input_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | -0.17000 ± 0.42682 | 3 | — |

Aligned, backward minus forward: +0.00000, +0.00000, +0.00000, +0.00000, +0.00000 (+0.00000 ± 0.00000 SD).

Aligned minus final-only, backward minus forward: +0.00000, +0.00000, +0.00000, +0.00000, +0.00000 (+0.00000 ± 0.00000 SD).

Attribution gate: **did not pass** (effect criteria: forward fail, backward fail).

### 0-1-forward

Permutation p = 0.0010 (0/999 assignments at least as high as aligned). Final positive payout: `t10k-5281`. Frozen-state checks: 12,876,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.04333 | 0.03723 | 0.04285 | 0.04285 | 0.05286 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | 0.04004 | 0.03760 | 0.03833 | 0.04199 | 0.04785 | +0.00266 ± 0.00233 | 4 | 0 / 0 / 0 |
| shuffled | 0.04309 | 0.03674 | 0.03809 | 0.04395 | 0.05310 | +0.00083 ± 0.00228 | 3 | 0 / 0 / 0 |
| shifted | 0.04333 | 0.03723 | 0.04285 | 0.04285 | 0.05310 | -0.00005 ± 0.00011 | 0 | 0 / 0 / 0 |
| final_reward_only | 0.03320 | 0.05005 | 0.06287 | 0.09143 | 0.10120 | -0.02393 ± 0.02501 | 1 | 3 / 0 / 0 |
| modulation_disabled | 0.03845 | 0.04041 | 0.05554 | 0.04578 | 0.08130 | -0.00847 ± 0.01278 | 1 | 5 / 0 / 0 |
| untrained | 0.03845 | 0.04041 | 0.05554 | 0.04578 | 0.08130 | -0.00847 ± 0.01278 | 1 | 5 / 0 / 0 |
| input_only | 0.03162 | 0.03162 | 0.03162 | 0.03162 | 0.03162 | +0.01221 ± 0.00564 | 5 | — |

### 0-1-backward

Permutation p = 0.0010 (0/999 assignments at least as high as aligned). Final positive payout: `t10k-5005`. Frozen-state checks: 12,876,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.04333 | 0.04224 | 0.04285 | 0.04236 | 0.05286 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | 0.04004 | 0.03760 | 0.03809 | 0.04199 | 0.05225 | +0.00273 ± 0.00213 | 5 | 0 / 0 / 0 |
| shuffled | 0.04309 | 0.03674 | 0.03809 | 0.04443 | 0.05359 | +0.00154 ± 0.00339 | 3 | 0 / 0 / 0 |
| shifted | 0.04333 | 0.04224 | 0.04285 | 0.04236 | 0.05310 | -0.00005 ± 0.00011 | 0 | 0 / 0 / 0 |
| final_reward_only | 0.03320 | 0.04956 | 0.06287 | 0.09143 | 0.10120 | -0.02292 ± 0.02586 | 1 | 3 / 0 / 0 |
| modulation_disabled | 0.03845 | 0.04041 | 0.05554 | 0.04578 | 0.08130 | -0.00757 ± 0.01344 | 2 | 5 / 0 / 0 |
| untrained | 0.03845 | 0.04041 | 0.05554 | 0.04578 | 0.08130 | -0.00757 ± 0.01344 | 2 | 5 / 0 / 0 |
| input_only | 0.03162 | 0.03162 | 0.03162 | 0.03162 | 0.03162 | +0.01311 ± 0.00457 | 5 | — |

Aligned, backward minus forward: +0.00000, +0.00500, +0.00000, -0.00049, +0.00000 (+0.00090 ± 0.00230 SD).

Aligned minus final-only, backward minus forward: +0.00000, +0.00549, +0.00000, -0.00049, +0.00000 (+0.00100 ± 0.00252 SD).

Attribution gate: **did not pass** (effect criteria: forward fail, backward fail).

### 3-8-forward

Permutation p = 0.0020 (1/999 assignments at least as high as aligned). Final positive payout: `t10k-5343`. Frozen-state checks: 12,876,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.40588 | 0.44470 | 0.42065 | 0.38159 | 0.43604 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | 0.39294 | 0.42419 | 0.41797 | 0.37781 | 0.41455 | +0.01228 ± 0.00890 | 5 | 0 / 0 / 0 |
| shuffled | 0.40051 | 0.43835 | 0.42017 | 0.37781 | 0.42896 | +0.00461 ± 0.00262 | 5 | 0 / 0 / 0 |
| shifted | 0.40588 | 0.44470 | 0.43262 | 0.38159 | 0.43604 | -0.00239 ± 0.00535 | 0 | 0 / 0 / 0 |
| final_reward_only | 0.41260 | 0.43115 | 0.45044 | 0.46289 | 0.42896 | -0.01943 ± 0.03836 | 2 | 0 / 0 / 0 |
| modulation_disabled | 0.38550 | 0.45142 | 0.42871 | 0.46899 | 0.41565 | -0.01228 ± 0.04423 | 2 | 5 / 0 / 0 |
| untrained | 0.38550 | 0.45142 | 0.42871 | 0.46899 | 0.41565 | -0.01228 ± 0.04423 | 2 | 5 / 0 / 0 |
| input_only | 0.36316 | 0.36316 | 0.36316 | 0.36316 | 0.36316 | +0.05461 ± 0.02509 | 5 | — |

### 3-8-backward

Permutation p = 0.0010 (0/999 assignments at least as high as aligned). Final positive payout: `t10k-5003`. Frozen-state checks: 12,876,800 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.40588 | 0.44470 | 0.43860 | 0.38159 | 0.43311 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| reversed | 0.38953 | 0.41833 | 0.41797 | 0.37781 | 0.41455 | +0.01714 ± 0.00834 | 5 | 0 / 0 / 0 |
| shuffled | 0.40051 | 0.43835 | 0.42065 | 0.37781 | 0.42322 | +0.00867 ± 0.00565 | 5 | 0 / 0 / 0 |
| shifted | 0.40588 | 0.44470 | 0.43860 | 0.38159 | 0.43311 | +0.00000 ± 0.00000 | 0 | 0 / 0 / 0 |
| final_reward_only | 0.41260 | 0.43115 | 0.45044 | 0.46289 | 0.42896 | -0.01643 ± 0.03757 | 2 | 0 / 0 / 0 |
| modulation_disabled | 0.38550 | 0.45142 | 0.42871 | 0.46899 | 0.41565 | -0.00928 ± 0.04492 | 3 | 5 / 0 / 0 |
| untrained | 0.38550 | 0.45142 | 0.42871 | 0.46899 | 0.41565 | -0.00928 ± 0.04492 | 3 | 5 / 0 / 0 |
| input_only | 0.36316 | 0.36316 | 0.36316 | 0.36316 | 0.36316 | +0.05762 ± 0.02645 | 5 | — |

Aligned, backward minus forward: +0.00000, +0.00000, +0.01794, +0.00000, -0.00293 (+0.00300 ± 0.00845 SD).

Aligned minus final-only, backward minus forward: +0.00000, +0.00000, +0.01794, +0.00000, -0.00293 (+0.00300 ± 0.00845 SD).

Attribution gate: **did not pass** (effect criteria: forward fail, backward fail).

### nmnist-synfire-forward

Permutation p = 1.0000 (999/999 assignments at least as high as aligned). Final positive payout: `Train/1/00175.bin`. Frozen-state checks: 5,150,720 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| reversed | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| shuffled | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| shifted | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| final_reward_only | 0.03299 | 0.07552 | 0.07639 | 0.09028 | 0.07986 | +0.07483 ± 0.02205 | 5 | 0 / 101 / 0 |
| modulation_disabled | 0.08941 | 0.04601 | 0.07292 | 0.07986 | 0.08333 | +0.07153 ± 0.01691 | 5 | 0 / 71 / 0 |
| untrained | 0.08941 | 0.04601 | 0.07292 | 0.07986 | 0.08333 | +0.07153 ± 0.01691 | 5 | 0 / 71 / 0 |
| input_only | 0.00174 | 0.00174 | 0.00174 | 0.00174 | 0.00174 | +0.14410 ± 0.00000 | 5 | — |

### nmnist-synfire-backward

Permutation p = 1.0000 (999/999 assignments at least as high as aligned). Final positive payout: `Train/1/00004.bin`. Frozen-state checks: 5,150,720 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| reversed | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| shuffled | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| shifted | 0.14583 | 0.14583 | 0.14583 | 0.14583 | 0.14583 | +0.00000 ± 0.00000 | 0 | 0 / 145 / 0 |
| final_reward_only | 0.03299 | 0.07899 | 0.07639 | 0.07986 | 0.08333 | +0.07552 ± 0.02101 | 5 | 0 / 102 / 0 |
| modulation_disabled | 0.08941 | 0.04601 | 0.07292 | 0.07986 | 0.08333 | +0.07153 ± 0.01691 | 5 | 0 / 71 / 0 |
| untrained | 0.08941 | 0.04601 | 0.07292 | 0.07986 | 0.08333 | +0.07153 ± 0.01691 | 5 | 0 / 71 / 0 |
| input_only | 0.00174 | 0.00174 | 0.00174 | 0.00174 | 0.00174 | +0.14410 ± 0.00000 | 5 | — |

Aligned, backward minus forward: +0.00000, +0.00000, +0.00000, +0.00000, +0.00000 (+0.00000 ± 0.00000 SD).

Aligned minus final-only, backward minus forward: +0.00000, -0.00347, +0.00000, +0.01042, -0.00347 (+0.00069 ± 0.00571 SD).

Attribution gate: **did not pass** (effect criteria: forward fail, backward fail).

### nmnist-neurocuda-forward

Permutation p = 1.0000 (999/999 assignments at least as high as aligned). Final positive payout: `Train/1/00175.bin`. Frozen-state checks: 5,150,720 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 4 / 0 |
| reversed | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 102 / 0 |
| shuffled | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 54 / 0 |
| shifted | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 4 / 0 |
| final_reward_only | 0.00000 | 0.00087 | 0.00000 | 0.00000 | 0.00000 | -0.00017 ± 0.00039 | 0 | 0 / 0 / 0 |
| modulation_disabled | 0.00000 | 0.00000 | 0.00087 | 0.00000 | 0.02083 | -0.00434 ± 0.00923 | 0 | 0 / 0 / 0 |
| untrained | 0.00000 | 0.00000 | 0.00087 | 0.00000 | 0.02083 | -0.00434 ± 0.00923 | 0 | 0 / 0 / 0 |
| input_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | — |

### nmnist-neurocuda-backward

Permutation p = 1.0000 (999/999 assignments at least as high as aligned). Final positive payout: `Train/1/00004.bin`. Frozen-state checks: 5,150,720 ticks.

| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | Silent / saturated / post-onset ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| aligned | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 3 / 0 |
| reversed | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 102 / 0 |
| shuffled | 0.00000 | 0.00000 | 0.00087 | 0.00000 | 0.00000 | -0.00017 ± 0.00039 | 0 | 0 / 52 / 0 |
| shifted | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | 0 / 4 / 0 |
| final_reward_only | 0.00000 | 0.00087 | 0.00000 | 0.00000 | 0.00000 | -0.00017 ± 0.00039 | 0 | 0 / 0 / 0 |
| modulation_disabled | 0.00000 | 0.00000 | 0.00087 | 0.00000 | 0.02083 | -0.00434 ± 0.00923 | 0 | 0 / 0 / 0 |
| untrained | 0.00000 | 0.00000 | 0.00087 | 0.00000 | 0.02083 | -0.00434 ± 0.00923 | 0 | 0 / 0 / 0 |
| input_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0 | — |

Aligned, backward minus forward: +0.00000, +0.00000, +0.00000, +0.00000, +0.00000 (+0.00000 ± 0.00000 SD).

Aligned minus final-only, backward minus forward: +0.00000, +0.00000, +0.00000, +0.00000, +0.00000 (+0.00000 ± 0.00000 SD).

Attribution gate: **did not pass** (effect criteria: forward fail, backward fail).
