# Cross-model learning validity · LIM-1425

The 245 pinned records provide no controlled evidence that label-aligned,
delayed rewards improved held-out performance across these benchmarks.
The [decision rules](protocol.md) define the minimum effects, split, seeds
and permutation plan. This was a retrospective analysis of published replays.

- **Synthetic Synfire.** Aligned fell short of its original target-phase
  criterion and lost to shifted rewards on four seeds, with one tie. Shuffled
  and reversed reproduced every aligned held-out spike tick. The split varies
  onset on one deterministic ring, limiting generalization.
- **MNIST 0–1.** The positive digit (1) generally elicited fewer spikes, even
  before training. Aligned AUROC stayed near 0.035 in both orders.
  Final-reward-only scored higher on four seeds in each order.
- **MNIST 3–8.** Aligned gained about 0.048 AUROC over the untrained and
  disabled readouts in both orders. Its advantage over shuffled was about
  0.003 and shifted slightly exceeded aligned on average in each order.
  Shuffled exactly matched all 128 aligned held-out spike counts for seeds 7
  and 42 forward and seeds 7 and 19 backward. The final-only control trailed
  aligned on all five seeds for both orders in this pinned experiment.
- **N-MNIST.** Synfire feature readouts gained 0.03125 AUROC over untrained,
  but shifted, shuffled and reversed had identical held-out count vectors
  to aligned at every seed. Aligned saturated on 135/240 readout examples.
  The input-only baseline had AUROC 0 for both extractors. NeuroCUDA produced
  AUROC 0 for every condition and seed despite differing output vectors and
  saturation counts. The fixed score orientation indicates inverse ranking
  on this split. Retuning sign or gain would require a new validation split.

MNIST reversed the training sequence and changed the last rewarded positive
while holding evaluation fixed. The aligned mean moved by less than 0.001
AUROC for each pair and the final-only gap barely moved. This probes recency
for two orders. A single order is available in each Synfire and N-MNIST
replay. Those order effects and a fresh permutation test remain unmeasured.

## Replay and split checks

Recomputed all four SHA-256 digests against the [handoff](https://linear.app/rpd-34/issue/LIM-1425).
The two N-MNIST streams were recovered by grouping the original LF-delimited
bytes by model, preserving order. Checked the seed/condition grids, pairing,
evaluation IDs and RNG markers. Regenerated the committed MNIST CSV byte for
byte from the replay records and pinned traces. No frozen plasticity drift was
recorded over 432,880 evaluation ticks (development and held out combined).
There were no silent held-out readouts. The Synfire fixed-weight saturation
positive control is outside the training grid.

The exact MNIST feature traces and N-MNIST source-file hashes have no
cross-split duplicate in their respective manifests. This audits the readout
splits only. Independence from the pretrained extractors' training examples
and from exploratory sample selection was not established. Repeated phase
patterns on the synthetic ring and the reuse of all held-out IDs in this
synthesis limit external validity. Shift, reversal and shuffle also do not
supply symmetric positive and negative learning because the protocol's
dopamine floor clips a negative pulse after reset.

Release claims can cite seeded control replay, the observed frozen-plasticity
checks and the benchmark-specific changes in scores. The results do not
support a claim of robust alignment-dependent learning, classifier accuracy
gains or transfer across extractors. The independent synthetic association
benchmark and release-target verification have their own scope.

## Per-seed results

W/T/L counts aligned wins, ties and losses. Exact vectors count matched seeds
with identical held-out per-example spike counts (spike ticks for synthetic
Synfire). Silent and saturated counts pool the held-out examples across
seeds. Sample SD describes paired seed variation on fixed inputs.

Generate the tables from the repository root with Python 3.11+ and the
original [paired N-MNIST JSONL artifact](https://app.replicas.dev/artifacts/6089a073-d42f-4cab-9b49-476cbfae8fe8).

```sh
replicas artifact download 6089a073-d42f-4cab-9b49-476cbfae8fe8 /tmp/paired-nmnist.jsonl
python3 -B experiments/validity/analyze.py < /tmp/paired-nmnist.jsonl
```

### Synthetic Synfire

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | -0.19048 | -0.14286 | -0.09524 | -0.47619 | -0.19048 | -0.21905 | +0.06667 ± 0.31335 | 3/0/2 | 0/5 | 0 / 0 |
| aligned | -0.23810 | 0.04762 | 0.19048 | -0.90476 | 0.14286 | -0.15238 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| reversed | -0.23810 | 0.04762 | 0.19048 | -0.90476 | 0.14286 | -0.15238 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| shuffled | -0.23810 | 0.04762 | 0.19048 | -0.90476 | 0.14286 | -0.15238 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| shifted | -0.14286 | 0.14286 | 0.19048 | -0.80952 | 0.19048 | -0.08571 | -0.06667 ± 0.04259 | 0/1/4 | 1/5 | 0 / 0 |
| modulation_disabled | -0.19048 | -0.14286 | -0.09524 | -0.47619 | -0.19048 | -0.21905 | +0.06667 ± 0.31335 | 3/0/2 | 0/5 | 0 / 0 |
| final_reward_only | -0.19048 | -0.19048 | -0.19048 | -0.19048 | -0.19048 | -0.19048 | +0.03810 ± 0.45226 | 3/0/2 | 0/5 | 0 / 0 |

Frozen-state checks passed on 2,800 evaluation ticks.

### MNIST 0-1 (forward)

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.02637 | 0.03418 | 0.02197 | 0.04199 | 0.05066 | 0.03503 | -0.00032 ± 0.01119 | 1/0/4 | 0/5 | 0 / 0 |
| aligned | 0.01990 | 0.02649 | 0.04126 | 0.04028 | 0.04565 | 0.03472 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| reversed | 0.01892 | 0.02588 | 0.02368 | 0.03589 | 0.03918 | 0.02871 | +0.00601 ± 0.00691 | 5/0/0 | 0/5 | 0 / 0 |
| shuffled | 0.01892 | 0.02563 | 0.03662 | 0.03967 | 0.04419 | 0.03301 | +0.00171 ± 0.00167 | 5/0/0 | 0/5 | 0 / 0 |
| shifted | 0.02026 | 0.02734 | 0.04126 | 0.04028 | 0.04553 | 0.03494 | -0.00022 ± 0.00040 | 1/2/2 | 2/5 | 0 / 0 |
| modulation_disabled | 0.02637 | 0.03418 | 0.02197 | 0.04199 | 0.05066 | 0.03503 | -0.00032 ± 0.01119 | 1/0/4 | 0/5 | 0 / 0 |
| final_reward_only | 0.03479 | 0.01758 | 0.04883 | 0.06055 | 0.06995 | 0.04634 | -0.01162 ± 0.01308 | 1/0/4 | 0/5 | 0 / 0 |
| input only | 0.01160 | 0.01160 | 0.01160 | 0.01160 | 0.01160 | 0.01160 | +0.02312 ± 0.01096 | 5/0/0 | — | — |

Frozen-state checks passed on 89,600 evaluation ticks.

### MNIST 0-1 (backward)

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.02637 | 0.03418 | 0.02197 | 0.04199 | 0.05066 | 0.03503 | -0.00042 ± 0.01120 | 1/0/4 | 0/5 | 0 / 0 |
| aligned | 0.01990 | 0.02649 | 0.04126 | 0.03979 | 0.04565 | 0.03462 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| reversed | 0.01892 | 0.02588 | 0.02368 | 0.03662 | 0.03918 | 0.02886 | +0.00576 ± 0.00700 | 5/0/0 | 0/5 | 0 / 0 |
| shuffled | 0.01892 | 0.02637 | 0.03430 | 0.03613 | 0.04419 | 0.03198 | +0.00264 ± 0.00275 | 5/0/0 | 0/5 | 0 / 0 |
| shifted | 0.01990 | 0.02649 | 0.04126 | 0.03979 | 0.04553 | 0.03459 | +0.00002 ± 0.00005 | 1/4/0 | 4/5 | 0 / 0 |
| modulation_disabled | 0.02637 | 0.03418 | 0.02197 | 0.04199 | 0.05066 | 0.03503 | -0.00042 ± 0.01120 | 1/0/4 | 0/5 | 0 / 0 |
| final_reward_only | 0.03479 | 0.01758 | 0.04883 | 0.06055 | 0.06995 | 0.04634 | -0.01172 ± 0.01316 | 1/0/4 | 0/5 | 0 / 0 |
| input only | 0.01160 | 0.01160 | 0.01160 | 0.01160 | 0.01160 | 0.01160 | +0.02302 ± 0.01090 | 5/0/0 | — | — |

Frozen-state checks passed on 89,600 evaluation ticks.

### MNIST 3-8 (forward)

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.39026 | 0.43616 | 0.42444 | 0.44873 | 0.38623 | 0.41716 | +0.04763 ± 0.02846 | 5/0/0 | 0/5 | 0 / 0 |
| aligned | 0.47241 | 0.46216 | 0.45068 | 0.47729 | 0.46143 | 0.46479 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| reversed | 0.46191 | 0.45789 | 0.45081 | 0.46216 | 0.45569 | 0.45769 | +0.00710 ± 0.00588 | 4/0/1 | 0/5 | 0 / 0 |
| shuffled | 0.47241 | 0.46094 | 0.45068 | 0.46729 | 0.45569 | 0.46140 | +0.00339 ± 0.00439 | 3/2/0 | 2/5 | 0 / 0 |
| shifted | 0.47241 | 0.46216 | 0.45581 | 0.48218 | 0.46143 | 0.46680 | -0.00200 ± 0.00274 | 0/3/2 | 3/5 | 0 / 0 |
| modulation_disabled | 0.39026 | 0.43616 | 0.42444 | 0.44873 | 0.38623 | 0.41716 | +0.04763 ± 0.02846 | 5/0/0 | 0/5 | 0 / 0 |
| final_reward_only | 0.36768 | 0.38989 | 0.42432 | 0.39722 | 0.41284 | 0.39839 | +0.06641 ± 0.03005 | 5/0/0 | 0/5 | 0 / 0 |
| input only | 0.39746 | 0.39746 | 0.39746 | 0.39746 | 0.39746 | 0.39746 | +0.06733 ± 0.01039 | 5/0/0 | — | — |

Frozen-state checks passed on 89,600 evaluation ticks.

### MNIST 3-8 (backward)

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.39026 | 0.43616 | 0.42444 | 0.44873 | 0.38623 | 0.41716 | +0.04841 ± 0.02783 | 5/0/0 | 0/5 | 0 / 0 |
| aligned | 0.47241 | 0.46094 | 0.45581 | 0.47729 | 0.46143 | 0.46558 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 0 |
| reversed | 0.46191 | 0.45471 | 0.45081 | 0.46216 | 0.45349 | 0.45662 | +0.00896 ± 0.00402 | 5/0/0 | 0/5 | 0 / 0 |
| shuffled | 0.47241 | 0.46094 | 0.45068 | 0.47205 | 0.45569 | 0.46235 | +0.00322 ± 0.00295 | 3/2/0 | 2/5 | 0 / 0 |
| shifted | 0.47241 | 0.46094 | 0.45581 | 0.47876 | 0.46143 | 0.46587 | -0.00029 ± 0.00066 | 0/4/1 | 4/5 | 0 / 0 |
| modulation_disabled | 0.39026 | 0.43616 | 0.42444 | 0.44873 | 0.38623 | 0.41716 | +0.04841 ± 0.02783 | 5/0/0 | 0/5 | 0 / 0 |
| final_reward_only | 0.36768 | 0.38989 | 0.42432 | 0.39722 | 0.41541 | 0.39890 | +0.06667 ± 0.02877 | 5/0/0 | 0/5 | 0 / 0 |
| input only | 0.39746 | 0.39746 | 0.39746 | 0.39746 | 0.39746 | 0.39746 | +0.06812 ± 0.00892 | 5/0/0 | — | — |

Frozen-state checks passed on 89,600 evaluation ticks.

**0-1 order sensitivity.**
Last positive in forward order: `t10k-5281`.
Last positive in backward order: `t10k-5005`.
Aligned AUROC, backward minus forward: +0.00000, +0.00000, +0.00000, -0.00049, +0.00000 (mean -0.00010 ± 0.00022 SD).
Aligned minus final-only gap, backward minus forward: +0.00000, +0.00000, +0.00000, -0.00049, +0.00000 (mean -0.00010 ± 0.00022 SD).

**3-8 order sensitivity.**
Last positive in forward order: `t10k-5343`.
Last positive in backward order: `t10k-5003`.
Aligned AUROC, backward minus forward: +0.00000, -0.00122, +0.00513, +0.00000, +0.00000 (mean +0.00078 ± 0.00249 SD).
Aligned minus final-only gap, backward minus forward: +0.00000, -0.00122, +0.00513, +0.00000, -0.00256 (mean +0.00027 ± 0.00291 SD).

### N-MNIST synfire

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.03125 | 0.02083 | 0.03125 | 0.03125 | 0.04167 | 0.03125 | +0.03125 ± 0.00737 | 5/0/0 | 0/5 | 0 / 94 |
| aligned | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 135 |
| reversed | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 135 |
| shuffled | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 135 |
| shifted | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | 0.06250 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 135 |
| modulation_disabled | 0.03125 | 0.02083 | 0.03125 | 0.03125 | 0.04167 | 0.03125 | +0.03125 ± 0.00737 | 5/0/0 | 0/5 | 0 / 94 |
| final_reward_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.06250 ± 0.00000 | 5/0/0 | 0/5 | 0 / 120 |
| input only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.06250 ± 0.00000 | 5/0/0 | — | — |

Frozen-state checks passed on 35,840 evaluation ticks.

### N-MNIST neurocuda

| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| untrained | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 0/5 | 0 / 0 |
| aligned | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 5/5 | 0 / 9 |
| reversed | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 0/5 | 0 / 115 |
| shuffled | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 0/5 | 0 / 83 |
| shifted | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 2/5 | 0 / 10 |
| modulation_disabled | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 0/5 | 0 / 0 |
| final_reward_only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | 0/5 | 0 / 0 |
| input only | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | +0.00000 ± 0.00000 | 0/5/0 | — | — |

Frozen-state checks passed on 35,840 evaluation ticks.
